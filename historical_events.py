"""Documented BOJ decisions and explicitly assumed historical shock mappings."""
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from calibrate_boj import calibrate
from config import WINDOWS, assumptions, get_reference, rows
from model import Parameters
from scenario_engine import Baseline, Path, quarter_add

d = date.fromisoformat
CRISIS = "https://www.boj.or.jp/en/mopo/outline/cfc.htm"
DEC08 = "https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_2008/g081219.pdf"
MAR09 = "https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_2009/g090318.pdf"
QQE = "https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_2014/g141031.pdf"


@dataclass(frozen=True)
class Event:
    name: str
    pre_event: date
    start: date
    horizon: int
    shock_note: str
    policy_note: str
    decisions: tuple


EVENTS = (
    Event("Global financial crisis · 2008", d("2008-04-01"), d("2008-07-01"), 6,
          "Lower expected productivity (A₂) illustrates the drop in the economic outlook after September 15, 2008.",
          "The model replays the announced overnight rate cuts. JGB purchases are documented below for context.",
          (("2008-10-31","Overnight call-rate target","0.5% → 0.3% annual",CRISIS),
           ("2008-12-19","Overnight call-rate target","0.3% → 0.1% annual",CRISIS),
           ("2008-12-19","JGB outright purchase pace","¥14.4tn → ¥16.8tn/year",DEC08),
           ("2009-03-18","JGB outright purchase pace","¥16.8tn → ¥21.6tn/year; effective March",MAR09))),
    Event("Oil-price decline and QQE expansion · 2014", d("2014-07-01"), d("2014-10-01"), 5,
          "Lower expected inflation (πᵉ) illustrates one way the oil-price decline could affect the model.",
          "The class model does not translate JGB purchases into a broad-money change. The QQE decisions are listed "
          "below for context. Enter a money-supply scenario to compare a hypothetical policy response.",
          (("2014-10-31","JGB holdings growth guideline","about ¥50tn → ¥80tn/year",QQE),
           ("2014-10-31","Monetary-base growth guideline","about ¥60–70tn → ¥80tn/year (context only)",QQE),
           ("2014-10-31","JGB purchase maturity","average remaining maturity about 7–10 years (context only)",QQE))),

)


def historical_events():
    lo,hi=WINDOWS["historical"]
    return tuple(e for e in EVENTS if lo<=e.pre_event.year and
                 quarter_add(e.start,e.horizon-1).year<=hi)


def period_baseline(kind="future"):
    ref=get_reference(kind)
    return Baseline(ref.name,ref.params)


@lru_cache(maxsize=len(EVENTS))
def historical_baseline(event):
    values = calibrate(rows(), assumptions(event.pre_event))
    return Baseline(f"Japan pre-event · {event.pre_event:%Y-%m}",
                    Parameters(**values["parameters"]))


def event_shocks(event):
    if event == EVENTS[0]:
        return (Path("a2",-3,d("2008-09-15"),4,"Decaying"),)
    if event == EVENTS[1]:
        return (Path("pi_e",-.25,event.start,2,"Decaying"),)
    raise ValueError("No class-model shock is defined for this event.")


def actual_policy(event):
    if event == EVENTS[0]:
        overnight0 = float(rows()[event.pre_event]["BOJ_Policy_Rate_Proxy"])
        return (
            Path("overnight",100*(0.3-overnight0),d("2008-10-31"),end=d("2008-12-19")),
            Path("overnight",100*(0.1-overnight0),d("2008-12-19"),shape="Permanent"),
        )
    return ()


def observed(event):
    previous = rows()[event.pre_event]
    for t in range(event.horizon):
        q = quarter_add(event.start,t)
        data = rows().get(q)
        if not data:
            continue
        yield {
            "Quarter": q, "GDP index": 100*float(data["Real_GDP"])/float(rows()[event.pre_event]["Real_GDP"]),
            "Price index": 100*float(data["CPI"])/float(rows()[event.pre_event]["CPI"]),
            "Inflation (% q/q)": 100*(float(data["CPI"])/float(previous["CPI"])-1),
            "Short rate (% annual)": float(data["BOJ_Policy_Rate_Proxy"]),
        }
        previous = data
