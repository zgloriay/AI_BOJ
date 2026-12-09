"""Rolling conditional equilibria for events and user-selected interventions."""
from dataclasses import dataclass, replace
from datetime import date
from math import isfinite

from scipy.optimize import brentq

from calibrate_boj import quarter_rate
from model import Parameters, Equilibrium, baseline_checks, solve, solve_rate_target

CHANNELS = {
    "a1": "Current productivity A₁ (%)",
    "a2": "Expected future productivity A₂ (%)",
    "cost_wedge": "Real marginal cost wedge (%)",
    "financing": "Financing spread (annual bp)",
    "nx": "Net external demand (% of baseline GDP)",
    "beta": "Discount factor β (percentage points)",
    "pi_e": "Expected inflation (quarterly pp)",
    "money": "Broad money supply (%)",
    "g": "Government purchases (%)",
}
INSTRUMENTS = {
    "overnight": "Overnight target change (annual bp)",
    "omo": "Net OMO liquidity outstanding (¥ trillion)",
    "qe": "Net JGB holdings added per full quarter (¥ trillion)",
    "ycc": "10-year JGB yield ceiling (annual %)",
    "fiscal": "Government purchases (% change)",
}
METRICS = {
    "output": "Output (% vs selected baseline)",
    "inflation": "Inflation (quarter-on-quarter %)",
    "short": "Short rate (annual %)",
    "long": "10-year financing rate (annual %)",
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
        # A ceiling is a level applied in every quarter it overlaps.
        return self.size if self.channel == "ycc" else self.size * (weight+anticipation/(nxt-q).days)


@dataclass(frozen=True)
class Transmission:
    price_carry: float = 0.35
    broad_money_per_tn: float = 0.08   # % broad money / ¥tn reserve equivalent
    qe_base_per_tn: float = 1.0        # ¥tn base per ¥tn of outstanding net holdings
    qe_term_bp_per_tn: float = 0.45   # annual bp per ¥tn outstanding
    short_to_long: float = 0.6
    loan_pass: float = 0.5
    runoff: float = 0.10


@dataclass(frozen=True)
class Baseline:
    name: str
    params: Parameters
    long_annual: float
    paths: tuple = ()


@dataclass(frozen=True)
class Result:
    quarter: date
    params: Parameters
    eq: Equilibrium
    inflation: float
    long_annual: float
    base_change: float | None
    holdings: float
    qe_flow: float
    omo: float
    overnight_target: float | None
    ycc_ceiling: float | None
    fiscal_pct: float
    residual: float


def shock_params(p, shocks, base_y):
    return replace(p, a1=p.a1*(1+shocks.get("a1",0)/100),
                   a2=p.a2*(1+shocks.get("a2",0)/100),
                   nx=p.nx+base_y*shocks.get("nx",0)/100,
                   cost_wedge=p.cost_wedge+shocks.get("cost_wedge",0)/100,
                   g=p.g*(1+shocks.get("g",0)/100),
                   money=p.money*(1+shocks.get("money",0)/100),
                   pi_e=p.pi_e+shocks.get("pi_e",0)/100,
                   beta=p.beta+shocks.get("beta",0)/100)


def simulate(baseline, start, horizon, shocks=(), policies=(), assumptions=Transmission()):
    """Re-solve all equations each quarter with lagged prices and JGB holdings."""
    if not 1 <= horizon <= 40 or start.day != 1 or start.month not in (1,4,7,10):
        raise ValueError("Use a quarter start and a horizon of 1–40 quarters.")
    tr = assumptions
    if not (0 <= tr.price_carry <= 1 and 0 <= tr.runoff <= 1 and
            min(tr.broad_money_per_tn, tr.qe_base_per_tn, tr.qe_term_bp_per_tn,
                tr.short_to_long, tr.loan_pass) >= 0):
        raise ValueError("The transmission settings are out of bounds.")
    if any(p.channel not in CHANNELS for p in (*baseline.paths,*shocks)) or any(
            p.channel not in INSTRUMENTS for p in policies):
        raise ValueError("Unknown event channel or policy instrument.")
    for p in (*baseline.paths, *shocks, *policies):
        if p.duration < 1 or not all(isfinite(x) for x in (p.size, *p.custom)):
            raise ValueError("Each path needs a positive duration and finite magnitudes.")
    anchor = solve(baseline.params)
    last_p, last_y, holdings = anchor.p, anchor.y, 0.
    result = []
    for t in range(horizon):
        q = quarter_add(start, t)
        multi = {}
        for path in (*baseline.paths,*shocks):
            value = path.value(q)
            if value is not None:
                multi[path.channel] = multi.get(path.channel, 0.) + value
        pp = shock_params(baseline.params, multi, anchor.y)
        pp = replace(pp, p_sticky=baseline.params.p_sticky*(last_p/anchor.p)**tr.price_carry)
        active = {}
        for path in policies:
            value = path.value(q)
            if value is not None:
                active.setdefault(path.channel, []).append(value)
        for instrument in ("ycc", "omo"):
            if len(active.get(instrument, [])) > 1:
                raise ValueError(f"{q}: use a single {instrument.upper()} schedule at a time.")
        qe_paths = [p for p in policies if p.channel == "qe" and p.value(q) is not None]
        qe_paths.sort(key=lambda p:p.start)
        for left, right in zip(qe_paths,qe_paths[1:]):
            if left.end is None or left.end > right.start:
                raise ValueError(f"{q}: overlapping JGB purchase schedules would double-count purchases.")
        if "ycc" in active and "qe" in active:
            raise ValueError(f"{q}: choose a JGB flow or a yield ceiling; YCC determines its own purchases.")
        fixed = "overnight" in active
        if fixed and ("omo" in active or "money" in multi):
            raise ValueError(f"{q}: broad money accommodates the rate target; remove the simultaneous money or OMO target.")
        get = lambda k: sum(active.get(k, []))
        overnight = annual_pct(anchor.i)+get("overnight")/100 if fixed else None
        omo, fiscal = get("omo"), get("fiscal")
        pp = replace(pp,g=pp.g*(1+fiscal/100))
        if not (0 < pp.beta <= 1 and pp.g >= 0 and pp.money > 0 and min(pp.a1,pp.a2)>0):
            raise ValueError(f"{q}: combined shocks imply invalid spending, money, preferences or productivity.")
        kept = holdings*(1-tr.runoff)
        spread = multi.get("financing",0.)/100

        def equilibrium(flow):
            stock = kept + flow
            if stock < -1e-8:
                raise ValueError(f"{q}: net sales exceed the modeled additional JGB holdings.")
            reserve = omo + tr.qe_base_per_tn*stock
            term_shift = spread - tr.qe_term_bp_per_tn*stock/100
            finance = tr.loan_pass * (quarter_rate(baseline.long_annual+term_shift)
                                      - quarter_rate(baseline.long_annual))
            # With an overnight peg, accommodation offsets reserve injections as needed.
            p = replace(pp, financing=pp.financing+finance,
                        money=pp.money*(1+tr.broad_money_per_tn*reserve/100) if not fixed else pp.money)
            if fixed:
                p, eq = solve_rate_target(p, quarter_rate(overnight))
            else:
                eq = solve(p, reference_y=last_y)
            long_rate = baseline.long_annual + term_shift + tr.short_to_long*(annual_pct(eq.i)-annual_pct(anchor.i))
            return p, eq, long_rate, reserve

        flow = get("qe")
        ceiling = active.get("ycc", [None])[0]
        if ceiling is not None and equilibrium(0.)[2] > ceiling:
            cap = 100.   # modeled feasibility bound, not a statement about BOJ capacity
            if equilibrium(cap)[2] > ceiling:
                raise ValueError(f"{q}: ceiling cannot be reached within the ¥{cap:.0f}tn quarterly purchase limit.")
            flow = brentq(lambda f: equilibrium(f)[2]-ceiling, 0, cap, xtol=1e-6)
        p, eq, long_rate, reserve = equilibrium(flow)
        residual = max(abs(v) for v in baseline_checks(p, eq).values())
        if not isfinite(residual) or residual > 1e-7:
            raise ValueError(f"{q}: failed market-clearing and optimality checks.")
        holdings = kept+flow
        result.append(Result(q,p,eq,100*(eq.p/last_p-1),long_rate,
                             None if fixed else reserve, holdings, flow, omo,
                             overnight, ceiling, fiscal,residual))
        last_p,last_y = eq.p,eq.y
    return tuple(result)


def metric(row, base, name):
    if name == "output":
        return 100*(row.eq.y/base.eq.y-1)
    if name == "short":
        return annual_pct(row.eq.i)
    if name == "long":
        return row.long_annual
    if name == "inflation":
        return row.inflation
    raise ValueError("Unsupported target")


def solve_target(baseline, start, horizon, shocks, policies, lever, bounds,
                 goal, target, evaluation, reference, assumptions=Transmission()):
    """Find a feasible root using only the chosen lever; hold other policies fixed."""
    if not bounds[0] < bounds[1] or not 0 <= evaluation < horizon:
        raise ValueError("Choose increasing magnitude bounds and a quarter in the simulation.")
    if lever.shape == "Custom":
        raise ValueError("Target solving needs a policy schedule with one adjustable magnitude.")
    def path(value):
        return simulate(baseline,start,horizon,shocks,
                        (*policies, replace(lever,size=value)),assumptions)
    def error(value):
        return metric(path(value)[evaluation],reference[evaluation],goal)-target
    from numpy import linspace
    grid = sorted(set(linspace(*bounds, 13)) | ({0.} if bounds[0]<=0<=bounds[1] else set()))
    hits, previous = [], None
    for value in grid:
        try:
            err = error(value)
            if abs(err) < 1e-6:
                hits.append(value)
            if previous and err*previous[1] < 0:
                try:
                    hits.append(brentq(error, previous[0], value, xtol=1e-7))
                except ValueError:
                    pass
            previous = (value,err)
        except (ValueError,OverflowError):
            previous = None
    if not hits:
        raise ValueError("No feasible crossing found for the selected instrument and target in those bounds.")
    magnitude = min(hits, key=abs)
    return magnitude, path(magnitude)
