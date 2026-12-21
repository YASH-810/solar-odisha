"""Train and score both models on the organisers' split. Runs fully offline.

    python train.py data/private/statement_5

1. Meter model: generation in each past bill, from meter readings. This is the scored task.
   Writes data/private/predictions_test.csv for the hidden test set.
2. Planner model: how real roofs perform against the PVGIS estimate, using only facts a new
   customer knows (size and load). This feeds the calculator.
"""
import argparse
import json
import os
from datetime import date
from pathlib import Path

# One thread: on a small dataset, OpenMP threads fight for busy cores and run far slower.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).parent
TABLE = "rooftop_solar_monthly.parquet"
GEN, GROSS = "tot_sol_gen_units_kwh", "gross_cons_units"
IMP, EXP = "tot_imp_units_kwh", "tot_exp_units_kwh"
CITIES = json.loads((ROOT / "data/irradiance.json").read_text())["cities"]
MONTH_DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
# Nearest PVGIS point for each division. Anything unlisted uses Bhubaneswar.
NEAREST = {"angul": "Angul", "talcher": "Angul", "dhenkanal": "Angul", "puri": "Puri", "nimapara": "Puri",
           "cuttack": "Cuttack", "salipur": "Cuttack", "athagad": "Cuttack", "jagatsing": "Cuttack",
           "paradeep": "Cuttack", "kendrapara": "Cuttack", "marshaghai": "Cuttack"}
METER_FEATURES = ["pv", "active_days", "days", "age", "month", "cap", "load", "sanc", "expected", "imp", "exp",
                  "imp_kvah", "exp_kvah", "exp_per_pv", "home_exp_per_pv", "before_use", "drop"]
PLAN_FEATURES = ["cap", "load"]


def city_for(division):
    d = str(division).lower()
    return next((c for k, c in NEAREST.items() if k in d), "Bhubaneswar")


def pv_between(city, end, days):
    """PVGIS kWh per kW over the `days` days before each `end` date."""
    out = np.zeros(len(end))
    for c in np.unique(city):
        daily = np.concatenate([np.full(int(round(n)), y / n) for y, n in zip(CITIES[c]["yield"], MONTH_DAYS)])
        total = np.concatenate([[0], np.cumsum(np.tile(daily, 2))])
        m = city == c
        stop = np.minimum(end[m], 365) + 365
        out[m] = total[stop] - total[stop - days[m]]
    return out


def prepare(raw):
    """One feature row per bill, in the original order. Uses no withheld column."""
    d = raw.reset_index(drop=True)
    d = d.assign(_row=d.index).sort_values(["cons_code", "pstng_date_new"], kind="stable")
    home = d["cons_code"]
    f = pd.DataFrame(index=d.index)
    posted = d["pstng_date_new"]
    start = d[["gen_sol_met_date", "net_sol_met_date"]].max(axis=1)
    gap = (posted - posted.groupby(home).shift()).dt.days
    days = gap.where(gap.between(1, 92), 30)
    f["days"] = days
    f["age"] = (posted - start).dt.days
    active = np.minimum(days, f["age"].clip(lower=0)).fillna(0)
    f["active_days"] = active
    f["month"] = posted.dt.month
    f["pv"] = pv_between(d["division"].map(city_for).to_numpy(), posted.dt.dayofyear.fillna(1).astype(int).to_numpy(),
                         active.astype(int).to_numpy())
    f["cap"] = d["sol_inst_pack"].where(d["sol_inst_pack"] > 0)  # 0 means "not recorded"
    f["load"], f["sanc"] = d["bill_load"], d["sanc_load"]
    f["expected"] = f["cap"] * f["pv"]
    f["imp"], f["exp"] = d[IMP], d[EXP]
    f["imp_kvah"], f["exp_kvah"] = d["tot_imp_units_kvh"], d["tot_exp_units_kvh"]
    pv = f["pv"].where(f["pv"] > 5)
    f["exp_per_pv"] = f["exp"] / pv
    f["home_exp_per_pv"] = (f["exp"].where(pv.notna())).groupby(home).transform("sum") / pv.groupby(home).transform("sum")
    before = f["age"] <= 0
    daily = (f["imp"].where(before)).groupby(home).transform("sum") / days.where(before).groupby(home).transform("sum")
    f["before_use"] = daily * days          # what this home used per bill before solar
    f["drop"] = f["before_use"] - f["imp"]  # how far its grid import has fallen since
    return f.sort_index()


def gbm(loss="absolute_error", **kw):
    p = dict(max_iter=250, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=20, random_state=0)
    return HistGradientBoostingRegressor(loss=loss, **{**p, **kw})


def fit_meter(f, gen):
    # Learn the part used at home; the exported part is already metered.
    return gbm().fit(f[METER_FEATURES], gen - f["exp"])


def predict_meter(model, f):
    est = model.predict(f[METER_FEATURES]) + f["exp"]
    return np.maximum(est, f["exp"]).to_numpy()  # a panel cannot export more than it makes


def plan_rows(f, gen):
    """Full bills from working systems with a believable recorded size."""
    ok = (gen > 0) & f["cap"].between(.9, 20) & (f["active_days"] >= 25) & (f["days"] <= 36) & (f["pv"] > 0)
    ratio = gen / f["expected"]
    return ok & (ratio < 1.6)  # beyond this the size or the reading is wrong


def fit_plan(X, ratio, weight):
    small = dict(max_iter=80, max_leaf_nodes=6, min_samples_leaf=60)
    models = {"mid": gbm(**small)}
    models["low"], models["high"] = (gbm("quantile", quantile=q, **small) for q in (.1, .9))
    return {k: m.fit(X[PLAN_FEATURES], ratio, sample_weight=weight) for k, m in models.items()}


def predict_plan(plan, X):
    """Low, mid, high performance against PVGIS. Always ordered, never negative."""
    p = {k: m.predict(X[PLAN_FEATURES]) for k, m in plan["models"].items()}
    return {"low": np.maximum(0, np.minimum(p["low"] - plan["widen"], p["mid"])), "mid": p["mid"],
            "high": np.maximum(p["high"] + plan["widen"], p["mid"])}


def yields(plan, city, load_kw, sizes, months):
    """{kw: {low, mid, high: monthly kWh per kW}} for the calculator."""
    r = predict_plan(plan, pd.DataFrame({"cap": [float(s) for s in sizes], "load": float(load_kw)}))
    base = np.array([CITIES[city]["yield"][m - 1] for m in months])
    return {kw: {k: (v[i] * base).tolist() for k, v in r.items()} for i, kw in enumerate(sizes)}


def compare(baseline, model, actual):
    b, m = float(np.abs(baseline - actual).mean()), float(np.abs(model - actual).mean())
    return {"bills": len(actual), "baseline_mae": round(b, 2), "model_mae": round(m, 2),
            "improvement_pct": round(100 * (b - m) / b, 1)}


def monthly_yield(month, gen, cap):
    """Average kWh per kW by calendar month (total over total, so tiny systems do not dominate)."""
    ok = cap.notna()
    return gen[ok].groupby(month[ok]).sum() / cap[ok].groupby(month[ok]).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder holding train/, val/ and test/")
    folder = Path(ap.parse_args().folder)
    raw = {s: pd.read_parquet(folder / s / TABLE).reset_index(drop=True) for s in ("train", "val", "test")}
    ids = {s: set(d["cons_code"]) for s, d in raw.items()}
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]), \
        "a household appears in two splits"
    synthetic = all(str(i).startswith("SYN") for i in ids["train"])
    f = {s: prepare(d) for s, d in raw.items()}
    ft, fv, tr, va = f["train"], f["val"], raw["train"], raw["val"]
    gen, gv = tr[GEN], va[GEN]

    # ---- 1. Meter model
    folds = list(GroupKFold(5).split(ft, groups=tr["cons_code"]))
    oof = np.zeros(len(ft))
    for a, b in folds:
        oof[b] = predict_meter(fit_meter(ft.iloc[a], gen.iloc[a]), ft.iloc[b])
    meter = fit_meter(ft, gen)
    pred = predict_meter(meter, fv)
    # Deck baseline: capacity x average monthly yield of the training consumers.
    by_month = monthly_yield(ft["month"], gen, ft["cap"])
    base = (fv["month"].map(by_month) * fv["cap"]).fillna(0).to_numpy()
    # Harder baseline: the same idea, but it knows when each system was switched on.
    on, on_v = ft["active_days"] > 0, fv["active_days"] > 0
    on_month = monthly_yield(ft["month"][on], gen[on], ft["cap"][on])
    typical = ft["cap"][on].median()
    base2 = (fv["month"].map(on_month).fillna(on_month.mean()) * fv["cap"].fillna(typical) * on_v).to_numpy()
    live = on_v.to_numpy()
    grid = (va[IMP] - va[EXP]).to_numpy()
    gross = va[GROSS].to_numpy()
    running = (gen > 0).to_numpy()
    net_label = np.maximum(0, tr[IMP] - tr[EXP])

    # ---- 2. Planner model
    pt, pv_ = plan_rows(ft, gen), plan_rows(fv, gv)
    X, ratio, w = ft[pt], gen[pt] / ft["expected"][pt], ft["expected"][pt]
    miss = np.zeros(len(X))
    for a, b in GroupKFold(5).split(X, groups=tr["cons_code"][pt]):
        p = predict_plan({"models": fit_plan(X.iloc[a], ratio.iloc[a], w.iloc[a]), "widen": 0}, X.iloc[b])
        miss[b] = np.maximum(p["low"] - ratio.iloc[b], ratio.iloc[b] - p["high"])
    # Widen the range until it covers 80% of bills from homes the model had not seen.
    plan = {"models": fit_plan(X, ratio, w), "widen": float(max(0, np.quantile(miss, .8)))}
    Xv = fv[pv_]
    p = predict_plan(plan, Xv)
    act_v = gv[pv_].to_numpy()
    plan_month = monthly_yield(X["month"], gen[pt], X["cap"])
    plan_base = (Xv["month"].map(plan_month).fillna(plan_month.mean()) * Xv["cap"]).to_numpy()
    use = (tr[IMP] - tr[EXP] + gen)
    share = ((gen - tr[EXP]) / use)[pt & (tr[EXP] > 0) & (use > 0)].clip(0, 1)

    metrics = {
        "synthetic": synthetic, "trained_on": date.today().isoformat(), "target_improvement_pct": 15,
        "scored_on": f"official validation split, {len(ids['val'])} households never used in training",
        "households": {s: len(i) for s, i in ids.items()},
        "generation": {
            "all_bills_vs_deck_baseline": compare(base, pred, gv.to_numpy()),
            "all_bills_vs_switch_on_baseline": compare(base2, pred, gv.to_numpy()),
            "solar_running_vs_switch_on_baseline": compare(base2[live], pred[live], gv.to_numpy()[live]),
            "train_cv_mae": round(float(np.abs(oof - gen).mean()), 2)},
        "consumption": {
            "energy_balance_vs_deck_baseline": compare(base + grid, pred + grid, gv.to_numpy() + grid),
            "utility_field_mae": {"energy_balance": round(float(np.abs(pred + grid - gross).mean()), 2),
                                  "net_units": round(float(np.abs(np.maximum(0, grid) - gross).mean()), 2)}},
        "planner": {**compare(plan_base, p["mid"] * Xv["expected"].to_numpy(), act_v),
                    "training_bills": int(pt.sum()), "training_homes": int(tr["cons_code"][pt].nunique()),
                    "months_seen": sorted(int(m) for m in X["month"].unique()),
                    "range_coverage_pct": round(float(100 * np.mean(
                        (act_v >= p["low"] * Xv["expected"]) & (act_v <= p["high"] * Xv["expected"]))), 1),
                    "median_performance_vs_pvgis": round(float(ratio.median()), 3)},
        "data_findings": {
            "bills_with_zero_generation_pct": round(float(100 * (gen == 0).mean()), 1),
            "generating_bills_without_capacity_pct": round(float(100 * ft["cap"].isna()[running].mean()), 1),
            "generating_bills_where_gross_equals_net_pct": round(float(100 * (
                (net_label - tr[GROSS]).abs() <= 1)[running].mean()), 1)},
        "day_share": [round(float(v), 3) for v in share.quantile([.1, .5, .9])],
    }
    joblib.dump({"plan": plan, "metrics": metrics}, ROOT / "model.joblib")
    if not synthetic:
        (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    te = raw["test"]
    est = predict_meter(meter, f["test"])
    kvah = tr["tot_sol_gen_units_kvh"][running].sum() / gen[running].sum()
    out = te[["cons_code", "pstng_date_new"]].assign(**{
        GEN: est.round(1), "tot_sol_gen_units_kvh": (est * kvah).round().astype(int),
        GROSS: np.maximum(0, te[IMP] - te[EXP]).round().astype(int),
        "energy_balance_consumption_kwh": (est + te[IMP] - te[EXP]).round(1)})
    assert len(out) == len(te) and out[GEN].notna().all()
    out.to_csv(folder.parent / "predictions_test.csv", index=False)
    print(f"Wrote {folder.parent / 'predictions_test.csv'} ({len(out)} bills)")
    if synthetic:
        print("SYNTHETIC DATA: do not quote these scores as results.")


if __name__ == "__main__":
    main()
