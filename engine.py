"""Bills, net metering, subsidy and payback. Pure functions, no I/O except loading rules.

Months are always in financial-year order: April first, March last.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).parent
FY_MONTHS = [4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]


def load_rules():
    # Read on every call so an edited rules.json applies without a restart.
    return json.loads((ROOT / "rules.json").read_text(encoding="utf-8"))


def bill(units, load_kw, category, rules):
    """Monthly bill in rupees for grid units, before electricity duty."""
    t = rules["tariff"]
    c = t["categories"][category]
    energy, floor = 0.0, 0
    for upto, rate in c["slabs"]:
        top = units if upto is None else min(units, upto)
        energy += max(0, top - floor) * rate
        floor = upto if upto is not None else floor
    fixed = c["fixed_first_kw"] + max(0, math.ceil(load_kw) - 1) * c["fixed_additional_kw"]
    gross = energy + fixed - units * t["on_time_rebate_per_unit"]
    return gross * (1 - t["digital_rebate_pct"] / 100)


def units_from_bill(rupees, load_kw, category, rules):
    """Invert bill() by bisection. Returns 0 if the amount is below the fixed charge."""
    lo, hi = 0.0, 1.0
    while bill(hi, load_kw, category, rules) < rupees:
        hi *= 2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bill(mid, load_kw, category, rules) < rupees else (lo, mid)
    return lo


def net_meter(generation, consumption, day_share, cap_share):
    """One financial year of net metering.

    Returns monthly rows. Each satisfies consumption = generation + import - export.
    """
    rows, credit = [], 0.0
    for gen, cons in zip(generation, consumption):
        direct = min(gen, cons * day_share)
        imp, exp = cons - direct, gen - direct
        net = imp - exp - credit
        credit = max(0.0, -net)
        rows.append({"generation": gen, "consumption": cons, "import": imp, "export": exp,
                     "billed": max(0.0, net), "credit": credit})
    offset = sum(consumption) - sum(r["billed"] for r in rows)
    # ponytail: anything offset beyond the cap is billed in March, which lands in higher
    # slabs and so understates savings. Match the DISCOM's own settlement when confirmed.
    rows[-1]["billed"] += max(0.0, offset - cap_share * sum(consumption))
    return rows


def subsidy(kw, category, cost, rules):
    """List of subsidy lines, with the total never above system cost."""
    lines, left = [], cost
    for s in rules["subsidy"]:
        if category not in s["applies_to"]:
            continue
        amount, floor = 0.0, 0
        for upto, rate in s["per_kw_steps"]:
            amount += max(0, min(kw, upto) - floor) * rate
            floor = upto
        amount = min(amount, left)
        left -= amount
        lines.append({"name": s["name"], "amount": amount, "status": s["status"]})
    return lines


def lifetime(net_cost, first_year_saving, kw, a):
    """(payback in years or None, total gain over system life)."""
    balance, payback = -net_cost, None
    if balance >= 0:
        payback = 0.0
    for year in range(a["life_years"]):
        flow = first_year_saving * (1 - a["degradation_pct_year"] / 100) ** year - a["om_per_kw_year"] * kw
        if payback is None and flow > 0 and balance + flow >= 0:
            payback = year + -balance / flow
        balance += flow
    return payback, balance


def evaluate(kw, yields, consumption, load_kw, category, day_share, rules, quote=None):
    """Full result for one system size.

    yields: {"low"|"mid"|"high": 12 monthly kWh per kW}, FY order.
    quote: the consumer's own vendor quote in rupees for THIS size, or None.
    """
    guide, a = rules["cost"], rules["assumptions"]
    cap = rules["net_metering"]["offset_cap_share_of_consumption"]
    before = sum(bill(u, load_kw, category, rules) for u in consumption)
    # Pessimistic case pairs low sun with high price, and the reverse.
    price = {"low": guide["high_per_kw"], "mid": guide["mid_per_kw"], "high": guide["low_per_kw"]}
    out = {"kw": kw, "bill_before": before, "within_load": kw <= max(1, load_kw)}
    cases = ("low", "mid", "high")
    metered = {c: net_meter([y * kw for y in yields[c]], consumption, day_share, cap) for c in cases}
    # The March cap charge can make a sunnier year cost slightly more, because it lands in a
    # higher slab. Sorting keeps the poor case the poorest.
    afters = dict(zip(cases, sorted((sum(bill(r["billed"], load_kw, category, rules) for r in metered[c])
                                     for c in cases), reverse=True)))
    for case in cases:
        cost = quote if quote is not None else price[case] * kw
        lines = subsidy(kw, category, cost, rules)
        net_cost = cost - sum(x["amount"] for x in lines)
        rows, after = metered[case], afters[case]
        payback, gain = lifetime(net_cost, before - after, kw, a)
        out[case] = {"generation": sum(r["generation"] for r in rows),
                     "import": sum(r["import"] for r in rows),
                     "export": sum(r["export"] for r in rows),
                     "unused_credit": rows[-1]["credit"],
                     "bill_after": after, "saving": before - after, "cost": cost,
                     "subsidy": lines, "net_cost": net_cost,
                     "payback_years": payback, "lifetime_gain": gain, "months": rows}
    return out


def recommend(options, roof_kw=None):
    """Best size on the PESSIMISTIC case. None means solar is not clearly worth it."""
    fits = [o for o in options if o["within_load"] and (roof_kw is None or o["kw"] <= roof_kw)]
    good = [o for o in fits if o["low"]["payback_years"] is not None and o["low"]["lifetime_gain"] > 0]
    return max(good, key=lambda o: o["low"]["lifetime_gain"])["kw"] if good else None
