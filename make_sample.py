"""Write data/sample/{train,val,test}: SYNTHETIC bills in the organisers' format.

Lets anyone run the project without the private dataset. These are not real households,
so scores measured on this file say nothing about real accuracy.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from train import CITIES, EXP, GEN, GROSS, IMP, TABLE, city_for

ROOT = Path(__file__).parent


def main(n=300, seed=7):
    rng = np.random.default_rng(seed)
    season = np.array([.75, .8, 1, 1.25, 1.35, 1.25, 1.1, 1.05, 1.05, .95, .75, .7])
    rows = []
    for i in range(n):
        div = rng.choice(["Cuttack Division", "Puri Division", "Angul Division", "Bhubaneswar Division"])
        kw = float(rng.choice([1, 3, 3.2, 5], p=[.4, .35, .2, .05]))
        load, roof = max(1., round(kw)), np.clip(rng.normal(.85, .12), .3, 1.1)
        base, day = rng.lognormal(np.log(90 + 45 * load), .4), np.clip(rng.normal(.26, .06), .1, .5)
        start = pd.Timestamp("2026-01-15") + pd.Timedelta(days=int(rng.integers(0, 200)))
        noted = rng.random() > .3  # capacity is often not recorded in the real file either
        for posted in pd.date_range("2025-10-05", periods=12, freq="MS") + pd.Timedelta(days=int(rng.integers(0, 25))):
            m = posted.month - 1
            on = np.clip((posted - start).days, 0, 30) / 30
            gen = kw * CITIES[city_for(div)]["yield"][m - 1] * roof * on * rng.normal(1, .08)
            use = base * season[m] * rng.normal(1, .1)
            direct = min(gen, use * day)
            imp, exp = use - direct, gen - direct
            rows.append({"cons_code": f"SYN{i:04d}", "division": div, "sol_inst_pack": kw if noted else 0.,
                         "bill_load": load, "sanc_load": load, "gen_sol_met_date": start, "net_sol_met_date": start,
                         "pstng_date_new": posted, IMP: round(imp), "tot_imp_units_kvh": round(imp * 1.02),
                         EXP: round(exp), "tot_exp_units_kvh": round(exp * 1.02), GEN: float(round(gen)),
                         "tot_sol_gen_units_kvh": round(gen * 1.02), GROSS: round(max(0, imp - exp))})
    d = pd.DataFrame(rows)
    home = d["cons_code"].str[3:].astype(int) / n
    for name, lo, hi in (("train", 0, .7), ("val", .7, .85), ("test", .85, 1)):
        part = d[(home >= lo) & (home < hi)]
        if name == "test":
            part = part.drop(columns=[GEN, "tot_sol_gen_units_kvh", GROSS])
        (ROOT / "data/sample" / name).mkdir(parents=True, exist_ok=True)
        part.to_parquet(ROOT / "data/sample" / name / TABLE)
    print(f"Wrote data/sample: {n} synthetic homes, {len(d)} bills")


if __name__ == "__main__":
    main()
