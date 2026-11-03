"""
test_model.py - tests of model.py with hand-written routes (tiny dataset).

Run from the project folder (where data_tiny/ is):
    python -m unittest test_model -v
Set DATA_DIR to test another dataset folder (some numbers below are specific to the tiny one).

Request ids used below (order_item_id, tiny dataset):
    8 : Alface, producer 4 (loc 4) -> delivery loc 10, 0.9 kg,  pickup 12/10 12:45-18:45, delivery 12/10 13:45-14:45
    9 : Cenoura, producer 3 (loc 3) -> delivery loc 8, 4.2 kg,  pickup 12/10 09:00-13:00, delivery 12/10 14:00-18:00
    6 : Couve, producer 4 (loc 4) -> delivery loc 10, 24.6 kg
Vehicle 1 and 2 are based at location 6 (collection center).
"""
import dataclasses
import math
import os
import unittest
from pathlib import Path

from model import Problem, PICKUP, DELIVERY

DATA_DIR = Path(os.environ.get("DATA_DIR", Path(__file__).parent / "data_tiny"))


class TestLoading(unittest.TestCase):
    def setUp(self):
        self.p = Problem.from_csv(DATA_DIR)

    def test_counts_and_weights(self):
        self.assertEqual(len(self.p.requests), 23)
        self.assertEqual(self.p.vehicle_ids, [1, 2])
        self.assertAlmostEqual(sum(r.weight_kg for r in self.p.requests.values()), 248.96, places=2)

    def test_request_8(self):
        r = self.p.requests[8]
        self.assertEqual((r.pickup_loc, r.drop_loc), (4, 10))
        self.assertAlmostEqual(r.weight_kg, 0.9)                  # 3.0 units x 0.3 kg
        self.assertEqual(self.p.to_datetime(r.pickup_open).strftime("%d/%m %H:%M"), "12/10 12:45")
        self.assertEqual(self.p.to_datetime(r.drop_close).strftime("%d/%m %H:%M"), "12/10 14:45")

    def test_distance_matrix_is_symmetric(self):
        self.assertAlmostEqual(self.p.dist[3, 4], self.p.dist[4, 3])
        self.assertEqual(self.p.dist[1, 5], 0.0)                  # producers 1 and 5 share the same place

    def test_straight_line_reproduces_matrix(self):
        self.assertAlmostEqual(self.p.straight_line_km(6, 4), self.p.dist[6, 4], places=1)


class TestHandWrittenRoutes(unittest.TestCase):
    def setUp(self):
        self.p = Problem.from_csv(DATA_DIR)

    # ---- feasible routes ----
    def test_single_request_is_feasible_and_distance_adds_up(self):
        ev = self.p.evaluate_route(1, [(PICKUP, 8), (DELIVERY, 8)])
        self.assertTrue(ev.feasible, ev.violations)
        expected = self.p.dist[6, 4] + self.p.dist[4, 10] + self.p.dist[10, 6]   # depot -> P -> D -> depot
        self.assertAlmostEqual(ev.distance_km, expected)
        self.assertEqual(ev.wait_min, 0)                          # the vehicle leaves the depot just in time

    def test_delivery_waits_for_window_to_open(self):
        # the driver reaches loc 10 at 13:56; the window opens at 13:45, so no waiting is needed there,
        # but in request 9 the window opens at 14:00 and the vehicle arrives earlier
        ev = self.p.evaluate_route(1, [(PICKUP, 9), (DELIVERY, 9)])
        self.assertTrue(ev.feasible, ev.violations)
        d9 = ev.schedule[1]
        self.assertGreaterEqual(d9.start, self.p.requests[9].drop_open)

    def test_two_requests_interleaved_in_the_right_order(self):
        route = [(PICKUP, 9), (PICKUP, 8), (DELIVERY, 8), (DELIVERY, 9)]
        ev = self.p.evaluate_route(1, route)
        self.assertTrue(ev.feasible, ev.violations)
        self.assertAlmostEqual(ev.schedule[1].load_after, 0.9 + 4.2)   # both on board after P8
        self.assertGreater(ev.wait_min, 0)                        # waits at producer 4 until 12:45

    # ---- infeasible routes (one violated constraint each) ----
    def test_delivery_before_pickup(self):
        ev = self.p.evaluate_route(1, [(DELIVERY, 8), (PICKUP, 8)])
        self.assertFalse(ev.feasible)
        self.assertIn("order", ev.kinds())

    def test_request_never_delivered(self):
        ev = self.p.evaluate_route(1, [(PICKUP, 8)])
        self.assertIn("unfinished", ev.kinds())

    def test_late_delivery(self):
        # delivering 9 before 8 makes the vehicle reach loc 10 at 14:50, five minutes after the window closes
        ev = self.p.evaluate_route(1, [(PICKUP, 9), (PICKUP, 8), (DELIVERY, 9), (DELIVERY, 8)])
        self.assertEqual(ev.kinds(), {"late"})
        self.assertEqual(ev.violations[0].index, 3)

    def test_late_pickup(self):
        # after picking up 8 and driving to producer 3, request 9's pickup window (until 13:00) has closed
        ev = self.p.evaluate_route(1, [(PICKUP, 8), (PICKUP, 9), (DELIVERY, 8), (DELIVERY, 9)])
        self.assertIn("late", ev.kinds())
        self.assertEqual(ev.violations[0].index, 1)

    def test_capacity_exceeded(self):
        p = Problem.from_csv(DATA_DIR)
        p.vehicles[1] = dataclasses.replace(p.vehicles[1], capacity_kg=10.0)   # request 6 weighs 24.6 kg
        ev = p.evaluate_route(1, [(PICKUP, 6), (DELIVERY, 6)])
        self.assertEqual(ev.kinds(), {"capacity"})

    def test_early_arrival_when_waiting_is_not_allowed(self):
        p = Problem.from_csv(DATA_DIR, allow_waiting=False)
        ev = p.evaluate_route(1, [(PICKUP, 9), (PICKUP, 8), (DELIVERY, 8), (DELIVERY, 9)])
        self.assertIn("early", ev.kinds())

    def test_duplicate_and_unknown_stops(self):
        ev = self.p.evaluate_route(1, [(PICKUP, 8), (PICKUP, 8), (DELIVERY, 8)])
        self.assertIn("duplicate", ev.kinds())
        ev = self.p.evaluate_route(1, [(PICKUP, 999)])
        self.assertIn("unknown", ev.kinds())

    def test_vehicle_speed_option_changes_time_not_distance(self):
        fast = Problem.from_csv(DATA_DIR, use_vehicle_speed=True)
        a = self.p.evaluate_route(1, [(PICKUP, 8), (DELIVERY, 8)])
        b = fast.evaluate_route(1, [(PICKUP, 8), (DELIVERY, 8)])
        self.assertAlmostEqual(a.distance_km, b.distance_km)
        self.assertLess(b.end_time - b.schedule[0].start, a.end_time - a.schedule[0].start)


class TestSolutions(unittest.TestCase):
    def setUp(self):
        self.p = Problem.from_csv(DATA_DIR)

    def test_incomplete_solution_is_not_feasible(self):
        sol = {1: [(PICKUP, 8), (DELIVERY, 8)], 2: []}
        ev = self.p.evaluate_solution(sol)
        self.assertFalse(ev.feasible)
        self.assertEqual(len(ev.unserved), 22)
        self.assertEqual(self.p.cost(sol), math.inf)

    def test_request_served_by_two_vehicles(self):
        sub = self.p.subproblem([8])
        sol = {1: [(PICKUP, 8), (DELIVERY, 8)], 2: [(PICKUP, 8), (DELIVERY, 8)]}
        self.assertEqual(sub.evaluate_solution(sol).duplicated, [8])

    def test_complete_solution_on_a_subproblem(self):
        sub = self.p.subproblem([8, 9])
        sol = {1: [(PICKUP, 9), (PICKUP, 8), (DELIVERY, 8), (DELIVERY, 9)], 2: []}
        ev = sub.evaluate_solution(sol)
        self.assertTrue(ev.feasible)
        self.assertAlmostEqual(sub.cost(sol), ev.routes[1].distance_km)   # idle vehicle costs 0

    def test_whole_instance_sequential_baseline_is_infeasible(self):
        # serving each request alone, by delivery deadline, is NOT enough: the model must plan the interleaving
        order = sorted(self.p.requests.values(), key=lambda r: r.drop_close)
        route = [s for r in order for s in ((PICKUP, r.id), (DELIVERY, r.id))]
        ev = self.p.evaluate_solution({1: route, 2: []})
        self.assertFalse(ev.feasible)
        self.assertEqual(ev.unserved, [])


class TestSearchInterface(unittest.TestCase):
    def setUp(self):
        self.p = Problem.from_csv(DATA_DIR)

    def test_initial_actions_are_pickups_only(self):
        s0 = self.p.initial_state()
        acts = self.p.actions(s0)
        self.assertTrue(all(kind == PICKUP for _, kind, _ in acts))
        self.assertEqual(len(acts), 46)                           # 23 requests x 2 vehicles
        self.assertEqual(s0.g, 0)

    def test_following_a_hand_route_through_result(self):
        sub = self.p.subproblem([8, 9], vehicle_ids=[1])
        s = sub.initial_state()
        for action in [(1, PICKUP, 9), (1, PICKUP, 8), (1, DELIVERY, 8)]:
            s = sub.result(s, action)
            self.assertFalse(sub.is_goal(s))
        s = sub.result(s, (1, DELIVERY, 9))
        self.assertTrue(sub.is_goal(s))
        hand = [(PICKUP, 9), (PICKUP, 8), (DELIVERY, 8), (DELIVERY, 9)]
        self.assertEqual(sub.to_solution(s), {1: hand})
        self.assertAlmostEqual(sub.goal_cost(s), sub.evaluate_route(1, hand).distance_km)

    def test_infeasible_moves_are_pruned_and_dead_ends_exist(self):
        sub = self.p.subproblem([8, 9], vehicle_ids=[1])
        s = sub.result(sub.result(sub.initial_state(), (1, PICKUP, 9)), (1, PICKUP, 8))
        self.assertEqual(sorted(sub.actions(s)), [(1, DELIVERY, 8), (1, DELIVERY, 9)])
        # D9 is fine on its own, but afterwards D8 would reach loc 10 at 14:50 (window closes 14:45):
        # the successor function only prunes the immediate move, so this is a DEAD END (no actions, not a goal)
        dead = sub.result(s, (1, DELIVERY, 9))
        self.assertEqual(sub.actions(dead), [])
        self.assertFalse(sub.is_goal(dead))
        # picking up 8 and then trying to pick up 9 is pruned immediately (9's pickup window closed at 13:00)
        s2 = sub.result(sub.initial_state(), (1, PICKUP, 8))
        self.assertNotIn((1, PICKUP, 9), sub.actions(s2))
        with self.assertRaises(ValueError):
            sub.result(s2, (1, PICKUP, 9))

    def test_states_are_hashable_and_order_of_independent_moves_does_not_matter(self):
        # two vehicles doing independent things reach the same state in either order (matters for a closed set)
        sub = self.p.subproblem([8, 9])
        s0 = sub.initial_state()
        a = sub.result(sub.result(s0, (1, PICKUP, 9)), (2, PICKUP, 8))
        b = sub.result(sub.result(s0, (2, PICKUP, 8)), (1, PICKUP, 9))
        self.assertEqual(a, b)
        self.assertEqual(hash(a), hash(b))
        self.assertEqual(len({s0, a, b}), 2)


if __name__ == "__main__":
    unittest.main()
