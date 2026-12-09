"""Japan reference equilibria for the historical and future calibration windows."""
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from calibrate_boj import fit_normalized_equilibrium, quarter_inputs, read_rows
from model import Parameters

MASTER = Path(__file__).with_name("BOJ_Master_Dataset.csv")
WINDOWS = {
    "historical": (2000, 2016),
    "future": (2024, 2026),
}


@dataclass(frozen=True)
class Reference:
    name: str
    params: Parameters
    long_annual: float
    quarters: tuple[date, ...]

    @property
    def coverage(self):
        def label(q):
            return f"{q.year} Q{(q.month-1)//3+1}"
        return f"{label(self.quarters[0])}–{label(self.quarters[-1])}, {len(self.quarters)} quarters"


def assumptions(q):
    return SimpleNamespace(date=q,beta=.9975,eta=7.,mu=.65,money=1.,hours=16,
                           gov_share=None,labor_share=None,expected_annual_pct=None)


@lru_cache(maxsize=1)
def rows():
    return read_rows(MASTER)


@lru_cache(maxsize=2)
def get_reference(kind="future"):
    start,end = WINDOWS[kind]
    dates = tuple(sorted(q for q in rows() if start <= q.year <= end))
    if not dates:
        raise ValueError(f"No master data in {start}–{end}")
    # Average quarterly targets, then solve a single consistent normalized reference.
    inputs = [quarter_inputs(rows(),assumptions(q)) for q in dates]
    keys = ("gov_share","labor_share","short","inflation_expectation")
    fit = [mean(item[k] for item in inputs) for k in keys]
    p, _, _, _ = fit_normalized_equilibrium(assumptions(None),*fit)
    long_annual = mean(float(rows()[q]["JGB_10Y_Yield"]) for q in dates)
    return Reference(f"{kind.title()} baseline · {start}–{end}",p,long_annual,dates)


def get_baseline(kind="future"):
    return get_reference(kind).params
