"""Fit one observed quarter and validate the no-shock structural equilibrium."""
import argparse
import calendar
import csv
import re
import io
import json
import math
from dataclasses import asdict
from datetime import date
from pathlib import Path
from zipfile import ZipFile

from model import Parameters, baseline_checks, solve


def read_rows(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            names = [n for n in z.namelist() if Path(n).name == "BOJ_Master_Dataset.csv"]
            if len(names) != 1:
                raise ValueError("Expected exactly one BOJ_Master_Dataset.csv")
            data = z.read(names[0]).decode("utf-8-sig")
    else:
        data = path.read_text(encoding="utf-8-sig")
    rows = {}
    for row in csv.DictReader(io.StringIO(data)):
        dt = date(*map(int, row["Date"].replace("/", "-").split("-")))
        if dt in rows:
            raise ValueError(f"Duplicate observation: {dt}")
        rows[dt] = row
    return rows


def quarter_rate(annual_pct):
    """Equivalent quarterly rate; treats the annual quote as effective annual."""
    return math.expm1(math.log1p(annual_pct / 100) / 4)


def government_share(t, sources):
    with (sources / "esri.csv").open(encoding="cp932", newline="") as f:
        table = list(csv.reader(f))
    header = next(row for row in table if "GovernmentConsumption" in row)
    year = None
    for row in table:
        m = re.fullmatch(r"(?:(\d{4})/\s*)?(1|4|7|10)-\s*\d+\.", row[0].strip()) if row else None
        if not m:
            continue
        year = int(m[1]) if m[1] else year
        if (year, int(m[2])) == (t.year, t.month):
            val = lambda col: float(row[header.index(col)].replace(",", ""))
            return (val("GovernmentConsumption") + val("PublicInvestment")) / val("GDP(Expenditure Approach)")
    raise ValueError(f"No ESRI spending data for {t}; pass --gov-share")


def quarter_inputs(rows, a):
    t = a.date
    if t not in rows or t.month not in (1, 4, 7, 10) or t.day != 1:
        raise ValueError("Choose an available quarter-start date (YYYY-MM-DD)")
    prev = date(t.year - int(t.month == 1), (t.month - 4) % 12 + 1, 1)
    r = rows[t]
    y = price = 1.0  # Real GDP and CPI indexed to their own base-quarter values.
    y_base, cpi_base = float(r["Real_GDP"]), float(r["CPI"])
    i = quarter_rate(float(r["BOJ_Policy_Rate_Proxy"]))
    sources = Path(__file__).resolve().parent / "sources"
    gov = a.gov_share if a.gov_share is not None else government_share(t, sources)
    labor = a.labor_share
    if labor is None:
        from estimate_history import load
        q = f"{t.year}Q{(t.month-1)//3+1}"
        row = load(sources / "chi_quarterly.csv").get(q)
        if row is None:
            raise ValueError(f"No hours worked for {q}; pass --labor-share")
        if not 0 < a.hours <= 24:
            raise ValueError("--hours must be in (0, 24]")
        days = sum(calendar.monthrange(t.year, m)[1] for m in range(t.month, t.month+3))
        labor = float(row["Hours_Worked"]) / (days*a.hours)
    exp = a.expected_annual_pct
    if exp is None:
        row = read_rows(sources / "Expected_Inflation_Quarterly.csv").get(prev)
        if row is None:
            raise ValueError(f"No inflation expectation for {prev}; pass --expected-annual-pct")
        exp = float(row["Expected_Inflation_1Y"])
    pi = quarter_rate(exp)
    if not (0 < labor < 1 and 0 <= gov < 1 and
            0 < a.beta <= 1 and a.eta > 1 and 0 < a.mu < 1 and a.money > 0
            and y_base > 0 and cpi_base > 0 and 1+i-pi > 0):
        raise ValueError("Invalid structural inputs, baseline indices or gross real rate")
    return {"gov_share":gov, "labor_share":labor, "expected_annual_pct":exp,
            "gdp_index_base":y_base, "cpi_index_base":cpi_base,
            "short":i, "inflation_expectation":pi}


def fit_normalized_equilibrium(a, gov, labor, i, pi):
    """Recover structural parameters from quarterly targets with Y=P=1."""
    y = price = 1.
    g = y * gov
    a1 = y / labor
    a2 = 4 * (1+i-pi) * math.sqrt(a.beta*(y-g)/(2+a.beta))
    k = (y-g)*a.beta/(2+a.beta)
    c = y-g-k
    p = Parameters(beta=a.beta, eta=a.eta, mu=a.mu, a1=a1, a2=a2,
                   money=a.money, g=g, pi_e=pi, p_sticky=price,
                   lam=a.money*(1+i)/(price*y),
                   chi=(a.eta-1)/a.eta*(a1-y)/c)
    eq = solve(p, reference_y=y)
    errors = baseline_checks(p, eq)
    targets = {"y": y, "i": i, "p": price, "labor": labor}
    if not all(math.isclose(getattr(eq,key),val,abs_tol=1e-8) for key,val in targets.items()
               ) or not all(abs(v)<1e-8 for v in errors.values()):
        raise ValueError("Equilibrium failed baseline checks")
    return p, eq, targets, errors


def calibrate(rows, a):
    values = quarter_inputs(rows, a)
    gov, labor, exp = (values[k] for k in ("gov_share","labor_share","expected_annual_pct"))
    p, eq, targets, errors = fit_normalized_equilibrium(
        a, gov, labor, values["short"], values["inflation_expectation"])
    t = a.date
    return {"date": t.isoformat(), "model_period": "quarter",
            "assumptions": "Beta, eta and mu are model inputs. Money, GDP and CPI are normalized by default. Baseline fit is by construction.",
            "inputs": {"gov_share": gov, "labor_share": labor, "expected_annual_pct": exp,
                       "available_hours_per_day": a.hours if a.labor_share is None else None},
            "expectations_source": "prior-quarter Nakajima" if a.expected_annual_pct is None else "user supplied annual rate",
            "gdp_index_base": values["gdp_index_base"], "cpi_index_base": values["cpi_index_base"],
            "annual_policy_rate_pct": float(rows[t]["BOJ_Policy_Rate_Proxy"]),
            "parameters": asdict(p), "equilibrium_quarterly_decimal_rates": asdict(eq),
            "targets": targets, "residuals": errors}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, nargs="?", default=Path(__file__).resolve().parent / "BOJ_Master_Dataset.csv")
    ap.add_argument("--date", type=date.fromisoformat, default=date(2026,1,1))
    ap.add_argument("--beta", type=float, default=0.9975, help="quarterly discount factor")
    ap.add_argument("--eta", type=float, default=7, help="elasticity (>1)")
    ap.add_argument("--mu", type=float, default=.65, help="sticky share, strictly between 0 and 1")
    ap.add_argument("--gov-share", type=float, help="override ESRI G/GDP")
    ap.add_argument("--labor-share", type=float, help="override hours-based labor share")
    ap.add_argument("--hours", type=float, default=16, help="available hours per calendar day")
    ap.add_argument("--money", type=float, default=1, help="normalized nominal money stock")
    ap.add_argument("--expected-annual-pct", type=float, help="override the prior-quarter Nakajima expectation")
    args = ap.parse_args()
    print(json.dumps(calibrate(read_rows(args.data), args), indent=2, allow_nan=False))
