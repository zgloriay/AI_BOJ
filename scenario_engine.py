"""Quarterly comparative statics using the course IS–LM parameters."""
from dataclasses import dataclass, replace
from datetime import date
from math import isfinite

from scipy.optimize import brentq

from calibrate_boj import quarter_rate
from model import Parameters, Equilibrium, baseline_checks, solve, solve_rate_target

CHANNELS = {
    "a1": "Current productivity A₁ (%)",
    "a2": "Expected future productivity A₂ (%)",
    "beta": "Discount factor β (percentage points)",
    "pi_e": "Expected inflation (quarterly pp)",
    "money": "Broad money supply (%)",
    "g": "Government purchases (%)",
}
INSTRUMENTS = {
    "overnight": "Overnight target change (annual bp)",
    "money": "Money supply M (% change)",
    "fiscal": "Government purchases (% change)",
}
METRICS = {
    "output": "Output (% vs selected baseline)",
    "inflation": "Inflation (quarter-on-quarter %)",
    "short": "Short rate (annual %)",
}


def quarter_add(q, n):
    year, month = divmod(q.year * 12 + q.month - 1 + n * 3, 12)
    return date(year, month + 1, 1)


def annual_pct(rate):
    return 100 * ((1 + rate)**4 - 1)


@dataclass(frozen=True)
class Path:
    channel: str
    size: float
    start: date
    duration: int = 1
    shape: str = "Temporary"
    custom: tuple = ()
    announcement: date | None = None
    end: date | None = None

    def value(self, q):
        nxt = quarter_add(q, 1)
        if self.shape == "Custom":
            for k, value in enumerate(self.custom):
                origin = self.start.replace(day=1, month=((self.start.month-1)//3)*3+1)
                if q == quarter_add(origin, k):
                    days = (nxt - max(q, self.start)).days
                    return value * days / (nxt-q).days if days > 0 else None
            return None
        anticipation = 0
        if self.channel == "a2" and self.announcement and self.announcement < self.start:
            anticipation = max(0, (min(nxt,self.start)-max(q,self.announcement)).days)
        end = self.end
        if end is None and self.shape == "Temporary":
            origin = self.start.replace(day=1, month=((self.start.month-1)//3)*3+1)
            end = quarter_add(origin, self.duration)
        left = max(q, self.start)
        right = min(nxt, end) if end else nxt
        active_days = max(0,(right-left).days)
        if not active_days and not anticipation:
            return None
        weight = active_days/(nxt-q).days
        if self.shape == "Decaying":
            quarters = max(0, (q.year-self.start.year)*4 + (q.month-1)//3 - (self.start.month-1)//3)
            weight *= 0.5 ** (quarters/self.duration)
        return self.size * (weight+anticipation/(nxt-q).days)


@dataclass(frozen=True)
class Baseline:
    name: str
    params: Parameters
    paths: tuple = ()


@dataclass(frozen=True)
class Result:
    quarter: date
    params: Parameters
    eq: Equilibrium
    inflation: float
    overnight_target: float | None
    residual: float


def shock_params(p, shocks):
    return replace(p, a1=p.a1*(1+shocks.get("a1",0)/100),
                   a2=p.a2*(1+shocks.get("a2",0)/100),
                   g=p.g*(1+shocks.get("g",0)/100),
                   money=p.money*(1+shocks.get("money",0)/100),
                   pi_e=p.pi_e+shocks.get("pi_e",0)/100,
                   beta=p.beta+shocks.get("beta",0)/100)


def simulate(baseline, start, horizon, shocks=(), policies=()):
    """Solve each dated scenario with a fixed sticky-price reference."""
    if not 1 <= horizon <= 40 or start.day != 1 or start.month not in (1,4,7,10):
        raise ValueError("Use a quarter start and a horizon of 1–40 quarters.")
    if any(p.channel not in CHANNELS for p in (*baseline.paths,*shocks)) or any(
            p.channel not in INSTRUMENTS for p in policies):
        raise ValueError("Choose a parameter or policy supported by the course model.")
    for path in (*baseline.paths,*shocks,*policies):
        if path.duration < 1 or not all(isfinite(x) for x in (path.size,*path.custom)):
            raise ValueError("Each path needs a positive duration and finite magnitudes.")
    params = replace(baseline.params,nx=0.,cost_wedge=0.,financing=0.)
    anchor = solve(params)
    last_p = anchor.p
    result = []
    for t in range(horizon):
        q = quarter_add(start,t)
        changes, policy = {}, {}
        for paths, values in ((baseline.paths+tuple(shocks),changes),(policies,policy)):
            for path in paths:
                value = path.value(q)
                if value is not None:
                    values[path.channel] = values.get(path.channel,0.)+value
        p = shock_params(params,changes)
        p = replace(p,g=p.g*(1+policy.get("fiscal",0.)/100),
                    money=p.money*(1+policy.get("money",0.)/100))
        if not (0<p.beta<=1 and p.g>=0 and min(p.money,p.a1,p.a2)>0):
            raise ValueError(f"{q}: the changes imply invalid class-model parameters.")
        overnight = None
        if "overnight" in policy:
            if "money" in changes or "money" in policy:
                raise ValueError(f"{q}: choose either a fixed overnight rate or a money supply change.")
            overnight = annual_pct(anchor.i)+policy["overnight"]/100
            p, eq = solve_rate_target(p,quarter_rate(overnight))
        else:
            eq = solve(p,reference_y=anchor.y)
        residual = max(abs(v) for v in baseline_checks(p,eq).values())
        if not isfinite(residual) or residual>1e-7:
            raise ValueError(f"{q}: failed equilibrium checks.")
        result.append(Result(q,p,eq,100*(eq.p/last_p-1),overnight,residual))
        last_p=eq.p
    return tuple(result)


def metric(row, base, name):
    if name == "output":
        return 100*(row.eq.y/base.eq.y-1)
    if name == "short":
        return annual_pct(row.eq.i)
    if name == "inflation":
        return row.inflation
    raise ValueError("Unsupported target")


def solve_target(baseline, start, horizon, shocks, policies, lever, bounds,
                 goal, target, evaluation, reference):
    """Find a feasible root using only the chosen lever; hold other policies fixed."""
    if not bounds[0] < bounds[1] or not 0 <= evaluation < horizon:
        raise ValueError("Choose increasing magnitude bounds and a quarter in the simulation.")
    if lever.shape == "Custom":
        raise ValueError("Target solving needs a policy schedule with one adjustable magnitude.")
    affected_quarters = [quarter_add(start, evaluation)]
    if goal == "inflation" and evaluation > 0:
        affected_quarters.append(quarter_add(start, evaluation - 1))
    if all(lever.value(q) is None for q in affected_quarters):
        raise ValueError(
            "The selected policy is inactive in the target quarter"
            + (" and the preceding quarter" if goal == "inflation" and evaluation > 0 else "")
            + ". Extend its duration or choose an evaluation quarter while it is active."
        )
    def path(value):
        return simulate(baseline,start,horizon,shocks,
                        (*policies, replace(lever,size=value)))
    def error(value):
        return metric(path(value)[evaluation],reference[evaluation],goal)-target
    from numpy import linspace
    grid = sorted(set(linspace(*bounds, 13)) | ({0.} if bounds[0]<=0<=bounds[1] else set()))
    hits, previous, sampled, failures = [], None, [], []
    for value in grid:
        try:
            err = error(value)
            sampled.append(err + target)
            if abs(err) < 1e-6:
                hits.append(value)
            if previous and err*previous[1] < 0:
                try:
                    root = brentq(error, previous[0], value, xtol=1e-7)
                    if abs(error(root)) < 1e-6:
                        hits.append(root)
                except ValueError:
                    pass
            previous = (value,err)
        except (ValueError,OverflowError) as exc:
            failures.append(str(exc))
            previous = None
    if not hits:
        if not sampled:
            raise ValueError("No feasible policy path within these bounds. " + failures[0])
        raise ValueError(
            f"Target {target:.4g} could not be matched. Sampled feasible values for {METRICS[goal]} "
            f"range from {min(sampled):.4g} to {max(sampled):.4g} within the selected policy bounds. "
            "Try a different instrument, target or policy bounds."
        )
    magnitude = min(hits, key=abs)
    return magnitude, path(magnitude)
