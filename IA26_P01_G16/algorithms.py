"""
algorithms.py - the three techniques used by the routing agent (IA26_P01_G16).

  * heuristic_1 / heuristic_2   admissible heuristics over a State
  * best_first_search           Greedy (f = h) and A* (f = g + h) on the model's search interface
  * hill_climbing               local search over complete solutions (relocate-request neighborhood)
  * solve_csp                   backtracking CSP (MRV + degree, forward checking) for the time windows

All of them use model.Problem (cost, feasibility, successors).
"""
from __future__ import annotations

import heapq
import itertools
import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from model import PICKUP, DELIVERY, EPS, Problem, Solution, State, Stop


# =========================================================================== #
# 1. Heuristics (lower bounds on the km still to be driven)
# =========================================================================== #
def _request_lower_bounds(problem: Problem, state: State, with_return: bool) -> List[float]:
    """For every undelivered request, a lower bound on the distance the vehicle that serves it
    still has to drive because of that request alone."""
    bounds = []
    for rid, r in problem.requests.items():
        if rid in state.delivered:
            continue
        best = math.inf
        for idx, vid in enumerate(problem.vehicle_ids):
            vs, veh = state.vehicles[idx], problem.vehicles[vid]
            if rid in state.picked:
                if rid not in vs.onboard:          # it is on another vehicle
                    continue
                d = problem.dist[vs.loc, r.drop_loc]
            else:
                d = problem.dist[vs.loc, r.pickup_loc] + problem.dist[r.pickup_loc, r.drop_loc]
            if with_return and problem.return_to_depot:
                d += problem.dist[r.drop_loc, veh.depot_loc]
            best = min(best, d)
        bounds.append(best)
    return bounds


def heuristic_1(problem: Problem, state: State) -> float:
    """h1 = the most expensive remaining request: the vehicle that serves it must at least drive
    (current position -> pickup -> delivery). Admissible: total km >= km of that vehicle."""
    b = _request_lower_bounds(problem, state, with_return=False)
    return max(b) if b else 0.0


def heuristic_2(problem: Problem, state: State) -> float:
    """h2 = h1 plus the trip back to the collection center after the last delivery.
    Admissible because the matrix distances satisfy the triangle inequality (straight line x 1.3),
    and it dominates h1 (h2 >= h1), so A* with h2 never expands more nodes than with h1."""
    b = _request_lower_bounds(problem, state, with_return=True)
    return max(b) if b else 0.0



def is_dead_end(problem: Problem, state: State) -> bool:
    """True if some undelivered request can no longer be served by ANY vehicle, even travelling
    directly to it and ignoring every other request. Such a state can never reach a goal, so it can be
    pruned without losing optimality (it only uses lower bounds on the arrival times)."""
    for rid, r in problem.requests.items():
        if rid in state.delivered:
            continue
        ok = False
        for idx, vid in enumerate(problem.vehicle_ids):
            vs, veh = state.vehicles[idx], problem.vehicles[vid]
            if rid in state.picked:
                if rid not in vs.onboard:
                    continue
                t = max(vs.time + problem.travel(vs.loc, r.drop_loc, veh)[1], r.drop_open)
                ok = t <= r.drop_close + EPS
            else:
                t = max(vs.time + problem.travel(vs.loc, r.pickup_loc, veh)[1], r.pickup_open)
                if t <= r.pickup_close + EPS:
                    t = max(t + problem.travel(r.pickup_loc, r.drop_loc, veh)[1], r.drop_open)
                    ok = t <= r.drop_close + EPS
            if ok:
                break
        if not ok:
            return True
    return False

# =========================================================================== #
# 2. Informed search: Greedy and A*
# =========================================================================== #
@dataclass
class SearchResult:
    name: str
    solution: Optional[Solution]
    cost: float                 # km, including the return to the collection center
    expanded: int               # nodes expanded
    generated: int              # nodes generated
    seconds: float
    completed: bool             # False if the node/time limit stopped the search

    def summary(self) -> str:
        c = f"{self.cost:.1f} km" if self.solution else "no solution"
        return f"{self.name}: {c} | expanded {self.expanded} | generated {self.generated} | {self.seconds:.2f} s" + \
               ("" if self.completed else " | STOPPED by limit")


def best_first_search(problem: Problem, h: Callable[[Problem, State], float], mode: str = "astar",
                      max_expanded: int = 200_000, time_limit: float = 120.0, name: str = "",
                      prune_dead_ends: bool = True) -> SearchResult:
    """Best-first graph search.
       mode="greedy": priority = h(n)          (ties: more requests delivered, then smaller g)
       mode="astar" : priority = g(n) + h(n)   (ties: more requests delivered)
    The cost of a goal state includes the way back to the depot, so a goal is first pushed again
    as a 'final' node with that exact cost; A* is optimal when that final node is popped."""
    t0 = time.time()
    start = problem.initial_state()
    tie = itertools.count()
    heap: list = []

    def key(state: State, g: float) -> tuple:
        hv = h(problem, state)
        return (hv, -len(state.delivered), g) if mode == "greedy" else (g + hv, -len(state.delivered))

    heapq.heappush(heap, (key(start, 0.0), next(tie), start, False))
    best_g: Dict[State, float] = {start: 0.0}
    expanded, generated = 0, 1
    label = name or f"{mode} ({h.__name__})"

    while heap:
        if expanded >= max_expanded or time.time() - t0 > time_limit:
            return SearchResult(label, None, math.inf, expanded, generated, time.time() - t0, False)
        _, _, state, final = heapq.heappop(heap)
        if final:
            return SearchResult(label, problem.to_solution(state), problem.goal_cost(state),
                                expanded, generated, time.time() - t0, True)
        if best_g.get(state, math.inf) < state.g - EPS:
            continue                                   # stale entry
        if problem.is_goal(state):
            if mode == "greedy":
                return SearchResult(label, problem.to_solution(state), problem.goal_cost(state),
                                    expanded, generated, time.time() - t0, True)
            heapq.heappush(heap, ((problem.goal_cost(state), 0), next(tie), state, True))
            continue
        expanded += 1
        for _action, nxt, _step in problem.successors(state):
            g = nxt.g
            if prune_dead_ends and is_dead_end(problem, nxt):
                continue
            if g < best_g.get(nxt, math.inf) - EPS:
                best_g[nxt] = g
                generated += 1
                heapq.heappush(heap, (key(nxt, g), next(tie), nxt, False))
    return SearchResult(label, None, math.inf, expanded, generated, time.time() - t0, True)


# =========================================================================== #
# 3. Local search: Hill-Climbing with a "relocate request" neighborhood
# =========================================================================== #
def _without(route: List[Stop], rid: int) -> List[Stop]:
    return [s for s in route if s[1] != rid]


def neighbors_of_request(problem: Problem, solution: Solution, rid: int):
    """All solutions obtained by removing request `rid` from its route and re-inserting its pickup
    and delivery (pickup first) at any positions of any vehicle's route. This covers reordering inside
    one route and moving a request to the other vehicle. Yields (new_solution, delta_km)."""
    home = next(v for v in problem.vehicle_ids if any(s[1] == rid for s in solution[v]))
    base = {v: problem.evaluate_route(v, solution[v]).distance_km for v in problem.vehicle_ids}
    for v in problem.vehicle_ids:
        route = _without(solution[v], rid) if v == home else solution[v]
        n = len(route)
        old = base[v] if v != home else problem.evaluate_route(v, route).distance_km
        for i in range(n + 1):
            for j in range(i, n + 1):
                cand = route[:i] + [(PICKUP, rid)] + route[i:j] + [(DELIVERY, rid)] + route[j:]
                ev = problem.evaluate_route(v, cand)
                if not ev.feasible:
                    continue
                if v == home:
                    delta = ev.distance_km - base[home]
                else:
                    delta = (ev.distance_km - base[v]) + (problem.evaluate_route(home, _without(solution[home], rid)).distance_km - base[home])
                new = dict(solution)
                new[v] = cand
                if v != home:
                    new[home] = _without(solution[home], rid)
                yield new, delta


@dataclass
class LocalSearchResult:
    solution: Solution
    cost: float
    history: List[float]        # total km after each accepted move (index 0 = initial solution)
    iterations: int
    evaluated: int              # neighbors examined
    seconds: float


def hill_climbing(problem: Problem, initial: Solution, seed: int = 42, max_iter: int = 1000,
                  time_limit: float = 300.0) -> LocalSearchResult:
    """Steepest-descent per request: requests are visited in random order; for each one the best
    relocation is applied if it lowers the total distance. Stops at a local minimum (a full pass
    over all requests without improvement)."""
    t0 = time.time()
    rng = random.Random(seed)
    sol = {v: list(initial.get(v, [])) for v in problem.vehicle_ids}
    cost = problem.cost(sol)
    assert math.isfinite(cost), "the initial solution must be feasible"
    history, evaluated, it = [cost], 0, 0
    improved = True
    while improved and it < max_iter and time.time() - t0 < time_limit:
        improved = False
        order = list(problem.requests)
        rng.shuffle(order)
        for rid in order:
            best_delta, best_sol = -1e-6, None
            for new, delta in neighbors_of_request(problem, sol, rid):
                evaluated += 1
                if delta < best_delta:
                    best_delta, best_sol = delta, new
            if best_sol is not None:
                sol, cost, it = best_sol, cost + best_delta, it + 1
                history.append(cost)
                improved = True
    return LocalSearchResult(sol, problem.cost(sol), history, it, evaluated, time.time() - t0)


# =========================================================================== #
# 4. CSP: vehicle + service time for every stop (pickup / delivery)
# =========================================================================== #
@dataclass
class CSPResult:
    solution: Optional[Solution]
    assignment: Optional[Dict[Tuple[str, int], Tuple[int, int]]]    # stop -> (vehicle, minute)
    backtracks: int
    assignments: int            # variable assignments tried
    seconds: float
    completed: bool


def build_csp(problem: Problem, step: int = 5):
    """Variables: every stop ("P"/"D", request).  Domain of a stop: (vehicle, minute) pairs on a grid of
    `step` minutes inside the stop's time window, after removing values that cannot be reached
    from the collection center (unary constraints).
    Binary constraints:
      * a request's pickup and delivery use the same vehicle and  t_D >= t_P + travel(P, D);
      * two stops on the same vehicle cannot overlap: t_b >= t_a + travel(a, b)  or  t_a >= t_b + travel(b, a).
    Capacity: a request heavier than a vehicle is removed from its domain (the simultaneous load of
    several requests is verified afterwards with model.evaluate_solution)."""
    variables = [(k, r) for r in sorted(problem.requests) for k in (PICKUP, DELIVERY)]
    veh = problem.vehicles
    loc, win = {}, {}
    for k, rid in variables:
        r = problem.requests[rid]
        loc[(k, rid)] = r.pickup_loc if k == PICKUP else r.drop_loc
        win[(k, rid)] = (r.pickup_open, r.pickup_close) if k == PICKUP else (r.drop_open, r.drop_close)

    def travel(v: int, a: int, b: int) -> float:
        return problem.travel(a, b, veh[v])[1]

    domains = {}
    for x in variables:
        lo, hi = win[x]
        vals = []
        for v in problem.vehicle_ids:
            if problem.requests[x[1]].weight_kg > veh[v].capacity_kg + EPS:
                continue
            earliest = travel(v, veh[v].depot_loc, loc[x])           # leave the depot at minute 0
            t = max(lo, earliest)
            t = math.ceil(t / step) * step
            while t <= hi + EPS:
                vals.append((v, int(t)))
                t += step
        domains[x] = vals

    def compatible(a, va, b, vb) -> bool:
        (v1, t1), (v2, t2) = va, vb
        if a[1] == b[1]:                                              # same request: P then D
            p, d = (va, vb) if a[0] == PICKUP else (vb, va)
            return p[0] == d[0] and d[1] >= p[1] + travel(p[0], loc[(PICKUP, a[1])], loc[(DELIVERY, a[1])]) - EPS
        if v1 != v2:
            return True
        return t2 >= t1 + travel(v1, loc[a], loc[b]) - EPS or t1 >= t2 + travel(v1, loc[b], loc[a]) - EPS

    return variables, domains, compatible, loc


def solve_csp(problem: Problem, step: int = 5, max_backtracks: int = 100_000, time_limit: float = 120.0) -> CSPResult:
    """Backtracking search with
      * MRV (smallest domain first), ties broken by degree (most unassigned neighbors) -> variable ordering
      * forward checking: after each assignment the domains of all neighbors are filtered
      * value ordering for the soft constraints: earliest time first (less waiting) and, on ties,
        the vehicle with fewer stops (balanced work)
    A backtrack is counted every time a branch is abandoned (domain wipe-out or no value works)."""
    t0 = time.time()
    variables, domains, compatible, loc = build_csp(problem, step)
    dom = {x: list(domains[x]) for x in variables}
    assigned: Dict[tuple, tuple] = {}
    stops_on = {v: 0 for v in problem.vehicle_ids}
    stats = {"backtracks": 0, "assignments": 0, "stop": False}

    if any(not d for d in dom.values()):
        return CSPResult(None, None, 0, 0, time.time() - t0, True)

    def select() -> tuple:
        free = [x for x in variables if x not in assigned]
        return min(free, key=lambda x: (len(dom[x]), -sum(1 for y in free if y != x)))

    def order_values(x):
        return sorted(dom[x], key=lambda val: (val[1], stops_on[val[0]]))

    def search() -> bool:
        if len(assigned) == len(variables):
            return True
        x = select()
        for val in order_values(x):
            if stats["backtracks"] >= max_backtracks or time.time() - t0 > time_limit:
                stats["stop"] = True
                return False
            stats["assignments"] += 1
            pruned, ok = [], True
            for y in variables:                                       # forward checking
                if y in assigned or y == x:
                    continue
                keep = [vy for vy in dom[y] if compatible(x, val, y, vy)]
                if len(keep) != len(dom[y]):
                    pruned.append((y, dom[y]))
                    dom[y] = keep
                if not keep:
                    ok = False
                    break
            if ok:
                assigned[x] = val
                stops_on[val[0]] += 1
                if search():
                    return True
                stops_on[val[0]] -= 1
                del assigned[x]
                if stats["stop"]:
                    for y, old in pruned:
                        dom[y] = old
                    return False
            for y, old in pruned:
                dom[y] = old
            stats["backtracks"] += 1
        return False

    found = search()
    elapsed = time.time() - t0
    if not found:
        return CSPResult(None, None, stats["backtracks"], stats["assignments"], elapsed, not stats["stop"])
    solution = {v: [] for v in problem.vehicle_ids}
    for (k, rid), (v, t) in sorted(assigned.items(), key=lambda kv: (kv[1][1], kv[0][0] == DELIVERY, kv[0][1])):
        solution[v].append((k, rid))
    return CSPResult(solution, dict(assigned), stats["backtracks"], stats["assignments"], elapsed, True)
