"""Smoke test for the structural IS–LM solver."""
import numpy as np
from model import make_demo_baseline, solve, baseline_checks, apply_shocks

p=make_demo_baseline()
b=solve(p)
assert np.isclose(b.y,0.7,atol=1e-8)
assert np.isclose(b.i,0.005,atol=1e-8)
assert np.isclose(b.p,1.0,atol=1e-8)
assert max(abs(v) for v in baseline_checks(p,b).values()) < 1e-8
for key,magnitude in [('a1',5),('a2',5),('money',5),('g',5),('pi_e',.25),('beta',0.95)]:
    s=solve(apply_shocks(p,{key:magnitude}),reference_y=b.y)
    assert np.isfinite([s.y,s.i,s.p,s.c1,s.c2,s.k,s.labor]).all()
    assert 0<s.labor<1 and s.c1>0 and s.k>0
print('Structural IS–LM solver checks passed.')
