"""Web app: consumer calculator plus the DISCOM solar desk. Run with run.bat or `uvicorn app:app`."""
import os
import secrets
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal

import joblib
from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field

import engine
from train import CITIES as SUN, yields

ROOT = Path(__file__).parent
DB = Path(os.environ.get("SOLAR_DB", ROOT / "enquiries.db"))
BUNDLE = joblib.load(ROOT / "model.joblib")
CITIES = list(SUN)
City = Literal[tuple(CITIES)]
Category = Literal["domestic", "general_purpose"]
Status = Literal["new", "contacted", "applied", "closed"]

DESK_PASSWORD = os.environ.get("DESK_PASSWORD")
if not DESK_PASSWORD:
    DESK_PASSWORD = secrets.token_urlsafe(9)
    print(f"\n  Solar desk login for this run:  user desk  password {DESK_PASSWORD}\n", flush=True)

app = FastAPI(title="Odisha rooftop solar calculator")


def db():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS enquiries(
        id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, name TEXT, phone TEXT,
        location TEXT, category TEXT, kw REAL, yearly_kwh REAL, status TEXT DEFAULT 'new')""")
    return closing(con)


class Household(BaseModel):
    location: City
    category: Category = "domestic"
    load_kw: float = Field(gt=0, le=100)
    basis: Literal["units", "rupees"] = "units"
    summer: float = Field(gt=0, le=200000, description="A typical April to June month")
    other: float = Field(gt=0, le=200000, description="A typical month in the rest of the year")
    daytime: Literal["away", "mixed", "home"] = "mixed"
    roof_sqm: float | None = Field(None, gt=0, le=10000)
    quote: float | None = Field(None, gt=0, le=1e8)
    quote_kw: float | None = Field(None, gt=0, le=100)


@app.post("/api/calculate")
def calculate(h: Household):
    rules = engine.load_rules()
    a = rules["assumptions"]
    summer, other = h.summer, h.other
    if h.basis == "rupees":
        summer, other = (engine.units_from_bill(v, h.load_kw, h.category, rules) for v in (summer, other))
        if min(summer, other) < 1:
            raise HTTPException(422, "That bill is no more than the fixed charge for this load. Check the amount or enter units.")
    use = [summer if m in (4, 5, 6) else other for m in engine.FY_MONTHS]
    share = BUNDLE["metrics"]["day_share"][["away", "mixed", "home"].index(h.daytime)]
    roof_kw = h.roof_sqm / a["roof_sqm_per_kw"] if h.roof_sqm else None
    per_kw_quote = h.quote / h.quote_kw if h.quote and h.quote_kw else None
    sun = yields(BUNDLE["plan"], h.location, h.load_kw, range(1, a["max_kw"] + 1), engine.FY_MONTHS)
    options = [engine.evaluate(kw, sun[kw], use, h.load_kw, h.category, share, rules,
                               per_kw_quote and per_kw_quote * kw) for kw in sun]
    for o in options:
        o["fits_roof"] = roof_kw is None or o["kw"] <= roof_kw
    return {"recommended_kw": engine.recommend(options, roof_kw), "options": options,
            "yearly_use": sum(use), "months": engine.FY_MONTHS, "day_share": share}


@app.get("/api/info")
def info():
    return {"rules": engine.load_rules(), "metrics": BUNDLE["metrics"], "cities": CITIES}


class Enquiry(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    phone: str = Field(pattern=r"^[6-9]\d{9}$")
    location: City
    category: Category
    kw: float = Field(gt=0, le=100)
    yearly_kwh: float = Field(ge=0, le=1e6)
    consent: Literal[True]


@app.post("/api/enquiries", status_code=201)
def create_enquiry(e: Enquiry):
    # ponytail: no rate limit. Add one at the reverse proxy before a public launch.
    with db() as con, con:
        cur = con.execute("INSERT INTO enquiries(name,phone,location,category,kw,yearly_kwh) VALUES(?,?,?,?,?,?)",
                          (e.name.strip(), e.phone, e.location, e.category, e.kw, e.yearly_kwh))
        return {"id": cur.lastrowid}


def officer(cred: Annotated[HTTPBasicCredentials, Depends(HTTPBasic())]):
    ok = secrets.compare_digest(cred.username.encode(), b"desk")
    ok &= secrets.compare_digest(cred.password.encode(), DESK_PASSWORD.encode())
    if not ok:
        raise HTTPException(401, "Wrong login", {"WWW-Authenticate": "Basic"})


@app.get("/api/desk", dependencies=[Depends(officer)])
def desk():
    with db() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM enquiries ORDER BY id DESC LIMIT 500")]
        areas = [dict(r) for r in con.execute(
            """SELECT location, COUNT(*) enquiries, SUM(kw) kw, SUM(yearly_kwh)/1000 mwh
               FROM enquiries WHERE status != 'closed' GROUP BY location ORDER BY kw DESC""")]
    for r in rows:
        r["phone"] = "******" + r["phone"][-4:]
    return {"enquiries": rows, "areas": areas}


@app.get("/api/desk/{eid}/phone", dependencies=[Depends(officer)])
def phone(eid: int):
    with db() as con:
        row = con.execute("SELECT phone FROM enquiries WHERE id=?", (eid,)).fetchone()
    if not row:
        raise HTTPException(404, "No such enquiry")
    return {"phone": row["phone"]}


class StatusChange(BaseModel):
    status: Status


@app.put("/api/desk/{eid}", dependencies=[Depends(officer)])
def set_status(eid: int, s: StatusChange):
    with db() as con, con:
        if not con.execute("UPDATE enquiries SET status=? WHERE id=?", (s.status, eid)).rowcount:
            raise HTTPException(404, "No such enquiry")
    return {"ok": True}


@app.get("/desk", dependencies=[Depends(officer)])
def desk_page():
    return FileResponse(ROOT / "static/desk.html")


@app.get("/")
def home():
    return FileResponse(ROOT / "static/index.html")
