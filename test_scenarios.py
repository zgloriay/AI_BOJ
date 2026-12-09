import unittest
from dataclasses import replace
from datetime import date

from historical_events import (EVENTS, actual_policy, event_shocks, historical_baseline,
                               no_change_policy, observed, period_baseline)
from config import get_reference
from historical_events import historical_events
from model import solve
from scenario_engine import Path, annual_pct, metric, quarter_add, simulate, solve_target


class Scenarios(unittest.TestCase):
    def setUp(self):
        self.b = period_baseline()
        self.start = date(2026,4,1)

    def run_path(self, shocks=(), policies=(), horizon=4):
        return simulate(self.b, self.start, horizon, shocks, policies)

    def test_reference_windows(self):
        historical, future = (get_reference(k) for k in ("historical", "future"))
        self.assertEqual((len(historical.quarters), historical.quarters[0], historical.quarters[-1]),
                         (68, date(2000,1,1), date(2016,10,1)))
        self.assertEqual((len(future.quarters), future.quarters[0], future.quarters[-1]),
                         (10, date(2024,1,1), date(2026,4,1)))
        self.assertNotAlmostEqual(solve(historical.params).i,solve(future.params).i)
        self.assertEqual(historical_events(),EVENTS[:2])

    def test_zero_shock_reproduces_base(self):
        eq = solve(self.b.params)
        for r in self.run_path():
            self.assertAlmostEqual(r.eq.y,eq.y,9)
            self.assertAlmostEqual(r.eq.p,eq.p,9)
            self.assertAlmostEqual(r.inflation,0,9)
            self.assertLess(r.residual,1e-8)

    def test_shock_persistence_and_anticipation(self):
        temporary = self.run_path((Path("a2",5,self.start),))
        permanent = self.run_path((Path("a2",5,self.start,shape="Permanent"),))
        self.assertAlmostEqual(temporary[0].eq.y,permanent[0].eq.y)
        self.assertNotAlmostEqual(temporary[-1].eq.y,permanent[-1].eq.y)
        path = Path("a2",5,date(2026,5,1),announcement=self.start)
        self.assertEqual(path.value(self.start),5.)
        custom = Path("nx",0,self.start,shape="Custom",custom=(-2.,-1.))
        self.assertEqual(custom.value(quarter_add(self.start,1)),-1.)
        self.assertIsNone(custom.value(quarter_add(self.start,2)))

    def test_policy_closures(self):
        peg=(Path("overnight",-25,self.start),)
        response=self.run_path((Path("a2",5,self.start),),peg)
        self.assertAlmostEqual(annual_pct(response[0].eq.i),annual_pct(solve(self.b.params).i)-.25,8)
        self.assertIsNone(response[0].base_change)
        self.assertNotAlmostEqual(response[0].params.money,self.b.params.money)
        with self.assertRaisesRegex(ValueError,"endogenous|accommodates"):
            self.run_path(policies=peg+(Path("omo",5,self.start),))
        qe=self.run_path(policies=(Path("qe",8,self.start),))
        self.assertAlmostEqual(qe[0].holdings,8)
        self.assertAlmostEqual(qe[1].holdings,7.2)
        self.assertLess(qe[0].long_annual,self.b.long_annual)
        ycc=self.run_path(policies=(Path("ycc",self.b.long_annual-.05,self.start),))
        self.assertAlmostEqual(ycc[0].long_annual,self.b.long_annual-.05,6)
        self.assertGreater(ycc[0].qe_flow,0)
        with self.assertRaisesRegex(ValueError,"determines its own"):
            self.run_path(policies=(Path("qe",8,self.start),Path("ycc",.5,self.start)))

    def test_target_solves_only_selected_lever(self):
        base=self.run_path()
        lever=Path("fiscal",0,self.start,4)
        goal=metric(self.run_path(policies=(replace(lever,size=6),))[-1],base[-1],"output")
        size, result=solve_target(self.b,self.start,4,(),(),lever,(-20,20),"output",goal,3,base)
        self.assertAlmostEqual(size,6,5)
        self.assertAlmostEqual(result[-1].fiscal_pct,6,5)
        self.assertAlmostEqual(result[-1].holdings,0)

    def test_replay_uses_pre_event_baselines_and_real_timing(self):
        for event in EVENTS:
            with self.subTest(event=event.name):
                b=historical_baseline(event)
                plain=simulate(b,event.start,event.horizon,event_shocks(event),no_change_policy(event))
                actual=simulate(b,event.start,event.horizon,event_shocks(event),actual_policy(event))
                self.assertEqual(len(list(observed(event))),len(actual))
                self.assertAlmostEqual(solve(b.params).y,1.)
                self.assertNotAlmostEqual(actual[-1].eq.y,plain[-1].eq.y)
                self.assertLess(max(x.residual for x in (*plain,*actual)),1e-8)
        self.assertIsNone(actual_policy(EVENTS[0])[0].value(date(2008,7,1)))
        self.assertGreater(actual_policy(EVENTS[1])[0].value(date(2014,10,1)),0)
        self.assertLess(actual_policy(EVENTS[1])[0].value(date(2014,10,1)),7.5)


if __name__ == "__main__":
    unittest.main()
