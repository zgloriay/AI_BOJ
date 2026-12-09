"""Course-based two-period IS–LM with partially sticky prices.

The investment, Euler and clearing conditions follow ECON 9503 / Kurlat.
Price-setting extends Kurlat 14.7 (which uses exogenous investment) to
endogenous investment K and government demand G. Parameters are calibrated
for an internally consistent DEMONSTRATION baseline, not observed Japan values.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class Parameters:
    beta: float = 0.9975
    mu: float = 0.65             # Assumed sticky-share proxy; not identical to Calvo parameter
    eta: float = 7.0
    a1: float = 1.4
    a2: float = 1.0
    lam: float = 1.0
    chi: float = 1.0
    money: float = 1.0
    g: float = 0.07
    pi_e: float = 0.02
    p_sticky: float = 1.0
    nx: float = 0.0             # External demand, in baseline GDP units
    cost_wedge: float = 0.0     # Proportional change to real marginal cost
    financing: float = 0.0      # Quarterly financing wedge relative to baseline


@dataclass(frozen=True)
class Equilibrium:
    y: float
    i: float
    p: float
    k: float
    c1: float
    c2: float
    labor: float
    r: float
    effective_r: float


def investment(i, p: Parameters):
    gross_r = 1.0 + i - p.pi_e + p.financing
    if gross_r <= 0:
        raise ValueError('1 + real interest rate must be positive')
    return p.a2 ** 2 / (16.0 * gross_r ** 2)


def consumption2(k, p):
    return p.a2 * np.sqrt(k) / 2.0


def is_interest(y, p):
    if y <= p.g + p.nx or p.beta <= 0 or p.a2 <= 0:
        return np.nan
    return p.pi_e - p.financing - 1.0 + np.sqrt(p.a2**2 * (2.0 + p.beta) / (16.0 * p.beta * (y - p.g - p.nx)))


def price_level(y, i, p):
    k = investment(i, p)
    c1 = y - k - p.g - p.nx
    labor = y / p.a1
    if not (0 < labor < 1 and c1 > 0 and 0 < p.mu < 1 and p.eta > 1 and p.chi > 0):
        return np.nan
    mc = (1 + p.cost_wedge) * p.chi * c1 / (p.a1 - y)
    denominator = 1.0 - (1.0 - p.mu) * p.eta / (p.eta - 1.0) * mc
    if denominator <= 0:
        return np.nan
    return p.mu * p.p_sticky / denominator


def lm_interest(y, price, p):
    return p.lam * price * y / p.money - 1.0


def residual(y, p):
    i = is_interest(y, p)
    if not np.isfinite(i):
        return np.nan
    try:
        price = price_level(y, i, p)
    except (ValueError, OverflowError, ZeroDivisionError):
        return np.nan
    if not np.isfinite(price):
        return np.nan
    return i - lm_interest(y, price, p)


def solve(p, reference_y=None):
    if not (p.a1 > 0 and p.a2 > 0 and p.money > 0 and p.lam > 0 and
            p.beta > 0 and p.g >= 0 and 0 < p.mu < 1 and p.eta > 1
            and p.cost_wedge > -1 and p.p_sticky > 0 and p.chi > 0):
        raise ValueError('Invalid structural or policy inputs')
    low = max(p.g + p.nx + 1e-7, 1e-6)
    high = p.a1 * (1.0 - 1e-6)
    if low >= high:
        raise ValueError('Government spending exceeds available production')
    grid = np.linspace(low, high, 1100)
    values = np.array([residual(float(y), p) for y in grid])
    roots = []
    for j in range(len(grid)-1):
        a, b = values[j], values[j+1]
        if np.isfinite(a) and np.isfinite(b) and a * b < 0:
            try:
                roots.append(brentq(lambda y: residual(y,p), grid[j], grid[j+1], xtol=1e-12))
            except ValueError:
                pass
    if not roots:
        raise ValueError('No economically feasible equilibrium found for this scenario. Reduce the shock size.')
    target = reference_y if reference_y is not None else 0.5*p.a1
    y = min(roots, key=lambda v: abs(v-target))
    return equilibrium_at(y, float(is_interest(y, p)), p)


def equilibrium_at(y, i, p):
    k = float(investment(i, p))
    c1 = y - k - p.g - p.nx
    c2 = float(consumption2(k, p))
    price = float(price_level(y, i, p))
    if not (np.isfinite(price) and price > 0 and i > -1 and c1 > 0 and c2 > 0):
        raise ValueError("No feasible equilibrium for these inputs")
    r = i - p.pi_e
    return Equilibrium(y, i, price, k, c1, c2, y/p.a1, r, r + p.financing)


def solve_rate_target(p, i):
    """Fix the overnight rate; solve the goods block and accommodate money."""
    gross = 1 + i - p.pi_e + p.financing
    if gross <= 0 or i <= -1:
        raise ValueError("Infeasible overnight target or financing cost")
    k = investment(i, p)
    y = p.g + p.nx + k * (2 + p.beta) / p.beta
    eq = equilibrium_at(y, i, p)
    return replace(p, money=p.lam * eq.p * eq.y / (1 + i)), eq


def make_demo_baseline():
    """Produce an exactly consistent demonstrator; replace with Member 4 calibration."""
    base = Parameters()
    y0 = 0.70
    i0 = 0.005
    p0 = 1.0
    a2 = np.sqrt(16.0 * base.beta * (y0-base.g) * (1+i0-base.pi_e)**2 / (2+base.beta))
    k0 = a2**2 / (16.0*(1+i0-base.pi_e)**2)
    c10 = y0-k0-base.g
    chi = ((base.eta-1)/base.eta) * (base.a1-y0) / c10
    lam = base.money*(1+i0)/(p0*y0)
    return replace(base, a2=float(a2),chi=float(chi),lam=float(lam),p_sticky=p0)


def apply_shocks(b, shocks):
    """Four level % changes, one inflation expectations pp change, one beta level.

    Beta is NOT a percentage: shocks['beta'] is the new discount factor itself
    (e.g. 0.9975 is the baseline). If omitted, beta stays at its baseline value.
    All other proportional shocks must preserve positive levels.
    """
    mult=lambda key: 1.0 + shocks.get(key, 0.0)/100.0
    return replace(b,
        a1=b.a1*mult('a1'), a2=b.a2*mult('a2'),
        money=b.money*mult('money'), g=b.g*mult('g'),
        beta=shocks.get('beta', b.beta), pi_e=b.pi_e+shocks.get('pi_e',0.0)/100.0)


def baseline_checks(p, eq):
    u1=1/eq.c1
    u2=1/eq.c2
    k_opt=p.a2/(4*np.sqrt(eq.k))-(1+eq.effective_r)
    euler=u1-p.beta*(1+eq.effective_r)*u2
    goods=eq.y-eq.c1-eq.k-p.g-p.nx
    money=p.money/eq.p-p.lam*eq.y/(1+eq.i)
    price = eq.p - price_level(eq.y, eq.i, p)
    production = eq.y - p.a1 * eq.labor
    return dict(investment=k_opt, euler=euler, goods=goods, money=money,
                price=price, production=production)
