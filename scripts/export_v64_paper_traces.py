"""Export the first preregistered 2025 window, after checking archived six-day meters."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from envs.mixed_cloud import mixed_queue
from evaluation.solar_accounting import readings
from scripts.compare_retained_v63 import totals
from scripts.direct_service_windows import controlled_rollout
from scripts.ranked_experiment import digest, replay_calendar
from scripts.ranked_train_inputs import ROOT
from scripts.test_frozen_v64_calendar import SPEC, blind_loader, model
from scripts.train_task_opportunity_head import trajectory
from scripts.v64_inputs import load, same_jobs, signature


def main(out, *, include_milp=False):
    torch.set_num_threads(1)
    spec_path = SPEC.with_name("v64-blind-2025.json")
    spec = json.loads(spec_path.read_text())
    date = pd.Timestamp(spec["start_dates"][0])
    origins = [int((pd.Timestamp(d) - pd.Timestamp(spec["history_start"])).days + i) * 48
               for d in spec["start_dates"] for i in range(6)]
    inputs = blind_loader(ROOT, spec_path, spec, origins)
    dates = origins[:6]
    q = mixed_queue(dates[0])
    archive = json.loads((ROOT / "runs" / spec["run"] / "window_01.json").read_text())
    archive = {r["arm"]: r for r in archive["records"]}
    arms = ["joint0", "joint_rule", "battery0"]
    if include_milp:
        from evaluation.joint_rolling_milp import RollingMILP
        from scripts.audit_grid_pv_training import sha

        run = ROOT / "runs/v64_joint_milp_2025_dec05a"
        reg = json.loads((run / "registration.json").read_text())
        if reg["solver_source"] != sha(ROOT / "evaluation/joint_rolling_milp.py"):
            raise ValueError("Solver differs from the published comparison")
        receipt = json.loads((run / "window_01.json").read_text())
        if receipt["failures"] or receipt["status"] != [[0, 192]]:
            raise ValueError("Unexpected rolling optimization receipt")
        archive["milp"] = next(r for r in receipt["records"] if r["arm"] == "milp")
        arms.append("milp")
    out.mkdir(parents=True, exist_ok=True)
    series, checks = [], {}
    with TemporaryDirectory() as tmp, replay_calendar("test", origins, inputs), torch.no_grad():
        for arm in arms:
            runner = trajectory if arm == "joint_rule" else controlled_rollout
            ctrl = RollingMILP() if arm == "milp" else model(arm, spec)
            days = runner(ctrl, load("train")["scenario"], dates, q,
                          spec["execution_seed"], Path(tmp), arm)
            measured = totals(days)
            old = archive[arm]
            assert old["queue_sha"] == digest(q) and old["date"] == date.date().isoformat()
            for key, val in measured.items():
                np.testing.assert_allclose(val, old[key], rtol=0, atol=1e-7, err_msg=key)
            if arm == "joint0":
                jobs = signature(days)
            assert same_jobs(jobs, days)
            m = readings(days)
            slots = [s for d in days for s in d["action_trace"]]
            batt_out = np.array([s["discharge_kwh"] for s in slots])
            np.testing.assert_allclose(m["grid"] + m["pv"] + batt_out,
                                       m["site"] + m["charge"] + m["spill"], rtol=0, atol=1e-7)
            np.testing.assert_allclose(m["direct"] + m["solar_charge"] + m["spill"], m["pv"],
                                       rtol=0, atol=1e-7)
            df = pd.DataFrame(dict(arm=arm, time=pd.date_range(date, periods=len(slots),freq="30min",
                                                              tz=spec["timezone"]),
                                   price=m["price"], work=m["work"],
                                   start_kwh=[s["bounds"]["start_kwh"] for s in slots],
                                   end_kwh=[s["end_kwh"] for s in slots], discharge_kw=batt_out*2))
            for key in ("grid","pv","site","direct","solar_charge","charge","spill"):
                df[key+"_kw"] = m[key]*2
            df["net_charge_kw"] = df.charge_kw - df.discharge_kw
            series.append(df)
            checks[arm] = measured
    pd.concat(series, ignore_index=True).to_csv(out/"六日逐槽电表.csv", index=False)
    (out/"六日核验.json").write_text(json.dumps(checks, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--include-milp", action="store_true")
    args = parser.parse_args()
    main(args.out, include_milp=args.include_milp)
