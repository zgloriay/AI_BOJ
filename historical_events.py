"""Documented BOJ decisions and explicitly assumed historical shock mappings."""
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path as File
from types import SimpleNamespace

from calibrate_boj import calibrate, read_rows
from config import BASELINE_DATE, get_baseline
from model import Parameters
from scenario_engine import Baseline, Path, quarter_add

MASTER = File(__file__).with_name("BOJ_Master_Dataset.csv")
d = date.fromisoformat
CRISIS = "https://www.boj.or.jp/en/mopo/outline/cfc.htm"
DEC08 = "https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_2008/g081219.pdf"
MAR09 = "https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_2009/g090318.pdf"
YCC = "https://www.boj.or.jp/en/mopo/mpmsche_minu/minu_2022/g221220.pdf"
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
          "September 15, 2008: assumed external demand −3% of baseline GDP (four-quarter half-life) "
          "and a +100 bp financing wedge (three-quarter half-life). These are illustrative, not estimates.",
          "Replays the announced overnight targets and incremental JGB purchase pace. Credit programs, foreign currency "
          "operations and fiscal measures are outside this replay. Purchases are modeled as net additions relative to the prior pace.",
          (("2008-10-31","Overnight call-rate target","0.5% → 0.3% annual",CRISIS),
           ("2008-12-19","Overnight call-rate target","0.3% → 0.1% annual",CRISIS),
           ("2008-12-19","JGB outright purchase pace","¥14.4tn → ¥16.8tn/year",DEC08),
           ("2009-03-18","JGB outright purchase pace","¥16.8tn → ¥21.6tn/year; effective March",MAR09))),
    Event("Oil-price decline and QQE expansion · 2014", d("2014-07-01"), d("2014-10-01"), 5,
          "Replays the later phase of the oil-price decline, relative to 2014 Q3. Quarterly Brent deviations "
          "feed a marginal-cost wedge with editable pass-through; the event is not identified as the cause of QQE.",
          "Replays the increase in the announced annual pace of JGB holdings. The separate ¥80tn annual "
          "monetary-base guideline, longer JGB maturity and risk asset purchases are recorded or described "
          "but not stacked as extra model shocks. This is a replay of the announced pace, not realized purchases.",
          (("2014-10-31","JGB holdings growth guideline","about ¥50tn → ¥80tn/year",QQE),
           ("2014-10-31","Monetary-base growth guideline","about ¥60–70tn → ¥80tn/year (context only)",QQE),
           ("2014-10-31","JGB purchase maturity","average remaining maturity about 7–10 years (context only)",QQE))),
    Event("Yield curve control band widening · 2022", d("2022-07-01"), d("2022-10-01"), 3,
          "A financing spread shock uses the quarterly change in the U.S. federal funds rate from 2022 Q3, "
          "with 15% pass-through to the Japanese annual term premium. This is a scenario mapping.",
          "The December 20 change widened the 10-year band from approximately ±0.25 to ±0.50 percentage points "
          "around zero. The replay approximates the upper side only, with a day-weighted ceiling in 2022 Q4. "
          "The −0.1% tiered reserve rate was unchanged and is not a new overnight target. No-change keeps "
          "the old upper ceiling; an explicitly chosen alternative replaces the modeled ceiling.",
          (("2022-12-20","YCC band around 0%","±0.25 → ±0.50 percentage points",YCC),
           ("2022-12-20","Policy-Rate Balances","−0.1% annual, unchanged (context only)",YCC))),
)


@lru_cache(maxsize=1)
def rows():
    return read_rows(MASTER)


def original_baseline():
    return Baseline("Original Japan baseline · 2026 Q1", get_baseline(),
                    float(rows()[BASELINE_DATE]["JGB_10Y_Yield"]))


@lru_cache(maxsize=len(EVENTS))
def historical_baseline(event):
    original = get_baseline()
    values = calibrate(rows(), SimpleNamespace(
        date=event.pre_event, beta=original.beta, eta=original.eta, mu=original.mu,
        money=1., hours=16, gov_share=None, labor_share=None, expected_annual_pct=None))
    return Baseline(f"Japan pre-event · {event.pre_event:%Y-%m}",
                    Parameters(**values["parameters"]), float(rows()[event.pre_event]["JGB_10Y_Yield"]))


def event_shocks(event, oil_pass=0.15):
    if event == EVENTS[0]:
        start = d("2008-09-15")
        return (Path("nx",-3,start,4,"Decaying"), Path("financing",100,start,3,"Decaying"))
    if event == EVENTS[2]:
        fed = float(rows()[event.pre_event]["Fed_Funds_Rate"])
        values = tuple(15*(float(rows()[quarter_add(event.start,t)]["Fed_Funds_Rate"])-fed)
                       for t in range(event.horizon))
        return (Path("financing",0,event.start,shape="Custom",custom=values),)
    oil0 = float(rows()[event.pre_event]["Brent_Oil_Price"])
    oil = tuple(100*(float(rows()[quarter_add(event.start,t)]["Brent_Oil_Price"])/oil0-1)
                for t in range(event.horizon))
    return (Path("cost_wedge",0,event.start,shape="Custom",custom=tuple(oil_pass*v for v in oil)),)


def actual_policy(event):
    if event == EVENTS[0]:
        overnight0 = float(rows()[event.pre_event]["BOJ_Policy_Rate_Proxy"])
        return (
            Path("overnight",100*(0.3-overnight0),d("2008-10-31"),end=d("2008-12-19")),
            Path("overnight",100*(0.1-overnight0),d("2008-12-19"),shape="Permanent"),
            Path("qe",0.6,d("2008-12-19"),end=d("2009-03-01")),
            Path("qe",1.8,d("2009-03-01"),shape="Permanent"),
        )
    if event == EVENTS[2]:
        q1=quarter_add(event.start,1)
        weight=(q1-d("2022-12-20")).days/(q1-event.start).days
        return (Path("ycc",.25+.25*weight,event.start),
                Path("ycc",.50,q1,shape="Permanent"))
    return (Path("qe",7.5,d("2014-10-31"),shape="Permanent"),)


def no_change_policy(event):
    return (Path("ycc",.25,event.start,shape="Permanent"),) if event==EVENTS[2] else ()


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
            "Long rate (% annual)": float(data["JGB_10Y_Yield"]),
        }
        previous = data
