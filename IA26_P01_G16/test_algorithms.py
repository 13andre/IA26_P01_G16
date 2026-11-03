"""
test_algorithms.py - tests of algorithms.py on the tiny dataset.
Run from the project folder:  python -m unittest test_algorithms -v
"""
import math
import os
import unittest
from pathlib import Path

from model import Problem
from algorithms import (heuristic_1, heuristic_2, best_first_search, hill_climbing, solve_csp,
                        is_dead_end)

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).parent / "data_tiny"))
DAY_12_OCT = [8, 9]                      # two requests that can only be served in one order


class TestHeuristics(unittest.TestCase):
    def setUp(self):
        self.p = Problem.from_csv(DATA_DIR)

    def test_h2_dominates_h1_and_both_are_admissible(self):
        for ids in self.p.requests_by_day().values():
            sub = self.p.subproblem(ids)
            s0 = sub.initial_state()
            h1, h2 = heuristic_1(sub, s0), heuristic_2(sub, s0)
            best = best_first_search(sub, heuristic_2, "astar").cost
            self.assertLessEqual(h1, h2 + 1e-9)
            self.assertLessEqual(h2, best + 1e-9)

    def test_heuristic_is_zero_at_the_goal(self):
        sub = self.p.subproblem(DAY_12_OCT, vehicle_ids=[1])
        st = sub.initial_state()
        self.assertGreater(heuristic_2(sub, st), 0)
        for action in [(1, "P", 9), (1, "P", 8), (1, "D", 8), (1, "D", 9)]:
            st = sub.result(st, action)
        self.assertTrue(sub.is_goal(st))
        self.assertEqual(heuristic_1(sub, st), 0)
        self.assertEqual(heuristic_2(sub, st), 0)

    def test_dead_end_detection(self):
        sub = self.p.subproblem(DAY_12_OCT, vehicle_ids=[1])
        s = sub.initial_state()
        self.assertFalse(is_dead_end(sub, s))
        s = sub.result(sub.result(s, (1, "P", 9)), (1, "P", 8))
        dead = sub.result(s, (1, "D", 9))                  # D8 can no longer be on time
        self.assertTrue(is_dead_end(sub, dead))


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.p = Problem.from_csv(DATA_DIR)

    def test_astar_finds_the_known_optimum_and_both_heuristics_agree(self):
        sub = self.p.subproblem(DAY_12_OCT)
        r1 = best_first_search(sub, heuristic_1, "astar")
        r2 = best_first_search(sub, heuristic_2, "astar")
        self.assertAlmostEqual(r1.cost, 195.0, places=1)    # hand-written route of test_model.py
        self.assertAlmostEqual(r2.cost, r1.cost)
        self.assertLessEqual(r2.expanded, r1.expanded)      # h2 is at least as informed
        self.assertTrue(sub.is_feasible(r2.solution))

    def test_astar_is_never_worse_than_greedy(self):
        for ids in self.p.requests_by_day().values():
            sub = self.p.subproblem(ids)
            g = best_first_search(sub, heuristic_2, "greedy")
            a = best_first_search(sub, heuristic_2, "astar")
            self.assertTrue(sub.is_feasible(g.solution) and sub.is_feasible(a.solution))
            self.assertLessEqual(a.cost, g.cost + 1e-6)

    def test_greedy_solves_the_whole_instance(self):
        r = best_first_search(self.p, heuristic_2, "greedy")
        self.assertTrue(r.completed)
        self.assertTrue(self.p.is_feasible(r.solution))
        self.assertAlmostEqual(r.cost, self.p.cost(r.solution))

    def test_limit_stops_the_search(self):
        r = best_first_search(self.p, heuristic_2, "astar", max_expanded=50)
        self.assertFalse(r.completed)
        self.assertIsNone(r.solution)


class TestLocalSearch(unittest.TestCase):
    def test_hill_climbing_improves_and_stays_feasible(self):
        p = Problem.from_csv(DATA_DIR)
        g = best_first_search(p, heuristic_2, "greedy")
        hc = hill_climbing(p, g.solution, seed=0)
        self.assertTrue(p.is_feasible(hc.solution))
        self.assertLess(hc.cost, g.cost)
        self.assertAlmostEqual(hc.history[0], g.cost, places=3)
        self.assertTrue(all(b < a for a, b in zip(hc.history, hc.history[1:])))   # strictly decreasing
        self.assertAlmostEqual(hc.history[-1], hc.cost, places=3)


class TestCSP(unittest.TestCase):
    def setUp(self):
        self.p = Problem.from_csv(DATA_DIR)

    def test_csp_solution_is_valid_for_the_model(self):
        r = solve_csp(self.p, step=5)
        self.assertIsNotNone(r.solution)
        ev = self.p.evaluate_solution(r.solution)
        self.assertTrue(ev.feasible, [v for e in ev.routes.values() for v in e.violations])
        self.assertTrue(math.isfinite(ev.total_km))

    def test_csp_assignment_respects_every_window(self):
        r = solve_csp(self.p, step=5)
        for (kind, rid), (veh, t) in r.assignment.items():
            req = self.p.requests[rid]
            lo, hi = (req.pickup_open, req.pickup_close) if kind == "P" else (req.drop_open, req.drop_close)
            self.assertTrue(lo - 1e-9 <= t <= hi + 1e-9)

    def test_too_coarse_grid_has_no_solution(self):
        self.assertIsNone(solve_csp(self.p, step=60).solution)

    def test_csp_on_a_single_infeasible_vehicle_subproblem(self):
        # one vehicle cannot do the two incompatible requests of 12/10 in the wrong order, but can in the right one
        sub = self.p.subproblem([8, 9], vehicle_ids=[1])
        r = solve_csp(sub, step=1)
        self.assertIsNotNone(r.solution)
        self.assertTrue(sub.is_feasible(r.solution))


if __name__ == "__main__":
    unittest.main()
