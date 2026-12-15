"""Score the issued day-ahead forecasts before policy response or economic evaluation."""

import pandas as pd

from evaluation.v64_forecast_stress import perturb
from scripts.evaluate_v64_section34 import DES, ROOT, calendar, errors


def main():
    records = []
    for year in (2024, 2025):
        spec, _, read = calendar(year)
        for level, amp in DES["levels"].items():
            if level == "unsettled":
                continue
            repeats = [0] if level == "base" else DES["replicates"]
            for repeat in repeats:
                batch = []
                for start in spec["start_days"]:
                    for pos in range(4):
                        origin = 48 * (start + pos)
                        day = read(origin)
                        if level != "base":
                            day, _ = perturb(day, origin, amp, (year, start, repeat, pos), DES)
                        batch.append(errors(day))
                total = pd.DataFrame(batch).sum()
                records.append(
                    dict(
                        year=year,
                        level=level,
                        repeat=repeat,
                        windows=len(spec["start_days"]),
                        slots=int(total.slots),
                        daylight_slots=int(total.light_slots),
                        price_mae_sgd_kwh=total.price_abs / total.slots,
                        pv_mae_kw=total.pv_abs_kw / total.slots,
                        pv_nmae=100 * total.pv_abs_kw / (60 * total.slots),
                        daylight_nmae=100 * total.daylight_abs_kw / (60 * total.light_slots),
                        price_nmae=100 * total.price_abs / (0.188 * total.slots),
                    )
                )
    folder = ROOT / "docs/research/2026-12-05-v64-section34"
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(folder / "预测输入误差核验.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(records).query("level=='base'").to_string(index=False))


if __name__ == "__main__":
    main()
