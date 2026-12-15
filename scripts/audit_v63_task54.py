"""Train-calendar task interventions and matched end-to-end dispatch comparisons."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from evaluation.solar_accounting import readings
from safe_rl_v2.v63_repair import RepairController
from scripts.audit_v63_repair import days, replay, verify_sources
from scripts.ranked_experiment import atomic_json
from scripts.report_v63 import comparison
from scripts.train_task_opportunity_head import steps


class FixedStorage(RepairController):
    """Replay an archived raw command. Physical feasibility is still recomputed."""

    def __init__(self, *args, commands, **kwargs):
        super().__init__(*args, **kwargs)
        self.commands = commands

    def act_env(self, env, state):
        raw, order, detail = super().act_env(env, state)
        raw[-1] = self.commands[env.task_step]
        detail["fixed_raw_storage"] = float(raw[-1])
        return raw, order, detail


def primary(native, scratch, **kw):
    return replay(
        native, scratch, first=1, placement=True, stock_value=True, group_budget=True, **kw
    )


def battery_tape(base):
    return {s["task_step"]: s["raw"][-1] for s in steps(base[1:4])}


def probes(off, scratch):
    native = days("v63", off)
    base = primary(native, scratch)
    orig = steps(base)
    meter = readings(base)
    price = meter["price"].reshape(-1, 48)
    high = np.zeros_like(price, dtype=bool)
    np.put_along_axis(high, np.argsort(price, kind="stable", axis=1)[:, -12:], True, axis=1)
    pools, counts = {}, {}
    for i, s in enumerate(orig[48:192], 48):
        if meter["spill"][i] > 1e-7:
            band = "spill"
        elif meter["grid"][i] > 1e-7:
            band = (
                "high_grid"
                if high.ravel()[i]
                else "cheap_grid"
                if meter["low"][i]
                else "other_grid"
            )
        else:
            band = "no_grid"
        count = counts.setdefault(
            band, dict(slots=0, rows=0, unique_workload=0, choice=0, can_increase=0, can_reduce=0)
        )
        count["slots"] += 1
        for r in s["task_decision"]["decisions"]:
            count["rows"] += 1
            a = r["options"]
            k = r["a_raw"]
            if a[-1] - a[0] < 1e-6:
                count["unique_workload"] += 1
                continue
            count["choice"] += 1
            count["can_increase"] += int(k < len(a) - 1)
            count["can_reduce"] += int(k > 0)
            pools.setdefault(band, []).append((a[-1] - a[0], i, r))
    tape = battery_tape(base)
    cases = {}
    for band, pool in pools.items():
        _, i, r = max(pool, key=lambda v: (v[0], -v[1], v[2]["id"]))
        s = orig[i]
        alts = []
        for j, q in enumerate(r["options"]):
            ds = (
                base
                if j == r["a_raw"]
                else primary(
                    native,
                    scratch,
                    controller_factory=FixedStorage,
                    commands=tape,
                    flip=(s["task_step"], r["id"], j),
                )
            )
            changed = steps(ds)
            if any(
                t["served"] != u["served"] or t["end_kwh"] != u["end_kwh"]
                for t, u in zip(orig[:i], changed[:i], strict=True)
            ):
                raise ValueError("task fork prefix changed")
            if any(
                t["raw"][-1] != u["raw"][-1]
                for t, u in zip(orig[48:192], changed[48:192], strict=True)
            ):
                raise ValueError("fixed raw battery changed")
            paired = comparison(base, ds)
            x = next(x for x in changed[i]["task_decision"]["decisions"] if x["id"] == r["id"])
            if (
                x["a_raw"] != j
                or x["options"] != r["options"]
                or x["law"] != r["law"]
                or not paired["matched"]
            ):
                raise ValueError("unmatched task intervention")
            alts.append(
                dict(
                    index=j,
                    request=q,
                    executed=changed[i]["served"].get(r["id"], 0.0),
                    bill_saved=paired["bill"],
                    spill_saved=paired["spill_saved"],
                    wear_bill_saved=paired["wear_bill"],
                    site_delta=changed[i]["idc_kwh"] - s["idc_kwh"],
                )
            )
        cases[band] = dict(slot=i + 1, job=r["id"], original=r["a_raw"], arms=alts)
        print(off, band, [round(a["bill_saved"], 4) for a in alts], flush=True)
    return dict(counts=counts, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(1)
    verify_sources()
    with TemporaryDirectory() as t:
        atomic_json(a.output, {off: probes(off, Path(t)) for off in (0, 92)})
