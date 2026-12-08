"""Load the validated 2026 Q1 Japan baseline from the checked-in data."""
from datetime import date
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from calibrate_boj import calibrate, read_rows
from model import Parameters

BASELINE_LABEL = "Japan baseline calibrated to quarter targets"
BASELINE_PERIOD = "2026 Q1 (rates are quarterly)"
BASELINE_DATE = date(2026, 1, 1)


@lru_cache(maxsize=1)
def get_baseline():
    master = Path(__file__).resolve().with_name("BOJ_Master_Dataset.csv")
    assumptions = SimpleNamespace(
        date=BASELINE_DATE, beta=0.9975, eta=7.0, mu=0.65, money=1.0,
        hours=16, gov_share=None, labor_share=None, expected_annual_pct=None,
    )
    result = calibrate(read_rows(master), assumptions)
    return Parameters(**result["parameters"])
