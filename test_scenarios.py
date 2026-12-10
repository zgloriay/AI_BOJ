import unittest
from dataclasses import replace
from datetime import date

from historical_events import (EVENTS, actual_policy, event_shocks, historical_baseline,
                               observed, period_baseline)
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
        custom = Path("a1",0,self.start,shape="Custom",custom=(-2.,-1.))
        self.assertEqual(custom.value(quarter_add(self.start,1)),-1.)
        self.assertIsNone(custom.value(quarter_add(self.start,2)))

    def test_policy_closures(self):
        peg=(Path("overnight",-25,self.start),)
        response=self.run_path((Path("a2",5,self.start),),peg)
        self.assertAlmostEqual(annual_pct(response[0].eq.i),annual_pct(solve(self.b.params).i)-.25,8)
        self.assertNotAlmostEqual(response[0].params.money,self.b.params.money)
        with self.assertRaisesRegex(ValueError,"either a fixed overnight rate or a money supply change"):
            self.run_path(policies=peg+(Path("money",5,self.start),))
        money=self.run_path(policies=(Path("money",8,self.start),))
        self.assertAlmostEqual(money[0].params.money,1.08*self.b.params.money)
        self.assertAlmostEqual(money[1].params.money,self.b.params.money)
        self.assertAlmostEqual(money[1].eq.p,solve(self.b.params).p)
        for quarter in money:
            self.assertEqual(quarter.params.p_sticky,self.b.params.p_sticky)

    def test_target_solves_only_selected_lever(self):
        base=self.run_path()
        lever=Path("fiscal",0,self.start,4)
        goal=metric(self.run_path(policies=(replace(lever,size=6),))[-1],base[-1],"output")
        size, result=solve_target(self.b,self.start,4,(),(),lever,(-20,20),"output",goal,3,base)
        self.assertAlmostEqual(size,6,5)
        self.assertAlmostEqual(result[-1].params.g,self.b.params.g*1.06,8)
        self.assertAlmostEqual(result[-1].params.money,self.b.params.money)

    def test_replay_uses_pre_event_baselines_and_real_timing(self):
        for event in EVENTS:
            with self.subTest(event=event.name):
                b=historical_baseline(event)
                plain=simulate(b,event.start,event.horizon,event_shocks(event))
                actual=simulate(b,event.start,event.horizon,event_shocks(event),actual_policy(event))
                self.assertEqual(len(list(observed(event))),len(actual))
                self.assertAlmostEqual(solve(b.params).y,1.)
                if event == EVENTS[0]:
                    self.assertNotAlmostEqual(actual[-1].eq.y,plain[-1].eq.y)
                else:
                    self.assertEqual(actual,plain)
                self.assertLess(max(x.residual for x in (*plain,*actual)),1e-8)
        self.assertIsNone(actual_policy(EVENTS[0])[0].value(date(2008,7,1)))
        self.assertEqual(actual_policy(EVENTS[1]),())

    def test_historical_target_rejects_expired_output_policy(self):
        event = EVENTS[0]
        baseline = historical_baseline(event)
        reference = simulate(baseline, event.start, event.horizon)
        with self.assertRaisesRegex(ValueError, "policy is inactive"):
            solve_target(baseline, event.start, event.horizon, event_shocks(event), (),
                         Path("money", 0, event.start, 4), (-20, 20),
                         "output", 0, 5, reference)

    def test_expired_policy_can_match_inflation_through_previous_price(self):
        event = EVENTS[0]
        baseline = historical_baseline(event)
        shocks = event_shocks(event)
        reference = simulate(baseline, event.start, event.horizon)
        shock_only = simulate(baseline, event.start, event.horizon, shocks)
        lever = Path("money", 0, quarter_add(event.start, 1), 4)
        size, result = solve_target(baseline, event.start, event.horizon, shocks, (),
                                    lever, (-20, 20), "inflation", 0, 5, reference)
        self.assertAlmostEqual(size, 0.2416, 3)
        self.assertAlmostEqual(result[5].inflation, 0, 6)
        self.assertAlmostEqual(result[5].eq.y, shock_only[5].eq.y, 9)
        self.assertNotAlmostEqual(result[4].eq.p, shock_only[4].eq.p, 6)

    def test_historical_target_reports_sampled_range_when_bounds_insufficient(self):
        event = EVENTS[0]
        baseline = historical_baseline(event)
        reference = simulate(baseline, event.start, event.horizon)
        with self.assertRaisesRegex(ValueError, "Sampled feasible values.*range from"):
            solve_target(baseline, event.start, event.horizon, event_shocks(event), (),
                         Path("overnight", 0, event.start, 4), (-100, 100),
                         "output", 0, 3, reference)


if __name__ == "__main__":
    unittest.main()
