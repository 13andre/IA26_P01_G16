"""
model.py - Problem model for the "Local food" pickup-and-delivery routing agent
(IA26_P01_G16).

Everything the three algorithms (informed search, local search, CSP) share lives here:

  * Request        one order item: pick up at a producer, deliver at a customer location
  * Vehicle        a vehicle based at a collection center
  * Problem        loads an instance from the CSVs, knows the distances/times, and offers
                     - a cost function and a route/solution feasibility checker
                     - a search interface (initial_state / actions / result / is_goal)
  * State          immutable search state (hashable), used by Greedy / A*

Modeling decisions (see section 3.4 of the notebook)
----------------------------------------------------
1. A request is an ORDER ITEM (each item has its own pickup and delivery window).
2. Time is a single continuous timeline in minutes since `t0` (the earliest pickup window).
   A vehicle may wait at a stop until its window opens (`allow_waiting=True`); arriving
   after a window closes is infeasible (hard constraint).
3. Travel time comes from the distance matrix (45 km/h). With `use_vehicle_speed=True`
   it is recomputed from each vehicle's own average speed.
4. A vehicle starts at its collection center and (by default) returns to it at the end
   (`return_to_depot=True`). The collection center is not a stop where goods are unloaded.
5. Cost = total distance (km) travelled by all vehicles. Time only matters as a constraint.
6. Capacity: the load on board (sum of weights of picked-up, not yet delivered requests)
   can never exceed the vehicle capacity.

Routes and solutions
--------------------
A Stop is a tuple ("P", request_id) for a pickup or ("D", request_id) for a delivery.
A route is a list of Stops; a Solution is a dict {vehicle_id: route}.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, FrozenSet, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

PICKUP, DELIVERY = "P", "D"
Stop = Tuple[str, int]
Solution = Dict[int, List[Stop]]
Action = Tuple[int, str, int]          # (vehicle_id, "P" | "D", request_id)

EPS = 1e-9                              # tolerance for float comparisons
ROUTE_FACTOR = 1.3                      # matrix distance = straight line x 1.3


# --------------------------------------------------------------------------- #
# Basic entities
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Request:
    """One order item. Times are minutes since Problem.t0."""
    id: int                 # order_item_id
    order_id: int
    product: str
    producer_id: int
    pickup_loc: int         # location_id of the producer
    drop_loc: int           # location_id of the delivery location
    weight_kg: float
    pickup_open: float      # availability_start
    pickup_close: float     # availability_end
    drop_open: float        # delivery_start
    drop_close: float       # delivery_end


@dataclass(frozen=True)
class Vehicle:
    id: int
    plate: str
    depot_loc: int          # location_id of its collection center
    capacity_kg: float
    speed_kmh: float
    refrigerated: bool


# --------------------------------------------------------------------------- #
# Result of evaluating a route / a solution
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Violation:
    kind: str       # "late" | "early" | "capacity" | "order" | "duplicate" | "unknown" | "unfinished"
    index: int      # position of the stop in the route (-1 = whole route)
    detail: str


@dataclass(frozen=True)
class ScheduledStop:
    stop: Stop
    loc: int
    arrival: float          # minutes since t0
    start: float            # service start (arrival, or window opening if it had to wait)
    load_after: float       # kg on board after this stop


@dataclass
class RouteEval:
    feasible: bool
    distance_km: float
    end_time: float
    wait_min: float
    schedule: List[ScheduledStop]
    violations: List[Violation]

    def kinds(self) -> set:
        return {v.kind for v in self.violations}


@dataclass
class SolutionEval:
    feasible: bool                  # all routes feasible AND every request served exactly once
    total_km: float
    routes: Dict[int, RouteEval]
    unserved: List[int]             # requests with no pickup+delivery in any route
    duplicated: List[int]           # requests served in more than one route


# --------------------------------------------------------------------------- #
# Search state (immutable and hashable, usable in closed sets)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VehicleState:
    loc: int
    time: float
    onboard: FrozenSet[int]                              # request ids picked up, not yet delivered
    load: float = field(default=0.0, compare=False)
    km: float = field(default=0.0, compare=False)        # distance travelled so far
    route: Tuple[Stop, ...] = field(default=(), compare=False)


@dataclass(frozen=True)
class State:
    vehicles: Tuple[VehicleState, ...]       # same order as Problem.vehicle_ids
    picked: FrozenSet[int]                   # all requests already picked up (by any vehicle)
    delivered: FrozenSet[int]

    @property
    def g(self) -> float:
        """Distance travelled so far by all vehicles (does not include the return to the depot)."""
        return sum(v.km for v in self.vehicles)


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


# --------------------------------------------------------------------------- #
# Problem
# --------------------------------------------------------------------------- #
class Problem:
    def __init__(self, requests: List[Request], vehicles: List[Vehicle],
                 dist: np.ndarray, dur: np.ndarray, coords: Dict[int, Tuple[float, float]],
                 t0: datetime, *, use_vehicle_speed: bool = False, return_to_depot: bool = True,
                 service_min: float = 0.0, allow_waiting: bool = True):
        self.requests: Dict[int, Request] = {r.id: r for r in requests}
        self.vehicles: Dict[int, Vehicle] = {v.id: v for v in vehicles}
        self.vehicle_ids: List[int] = sorted(self.vehicles)
        self.dist, self.dur, self.coords, self.t0 = dist, dur, coords, t0   # dist/dur indexed by location_id
        self.use_vehicle_speed = use_vehicle_speed
        self.return_to_depot = return_to_depot
        self.service_min = service_min
        self.allow_waiting = allow_waiting

    # ------------------------------ loading ------------------------------ #
    @classmethod
    def from_csv(cls, data_dir, **options) -> "Problem":
        """Build an instance from a folder with the dataset CSVs (tiny or large)."""
        d = Path(data_dir)
        rd = lambda name: pd.read_csv(d / f"{name}.csv")
        locations, dm = rd("locations"), rd("distance_matrix")
        vehicles, centers = rd("vehicles"), rd("collection_centers")
        products, orders, items = rd("products"), rd("orders"), rd("order_items")
        for c in ["availability_start", "availability_end", "delivery_start", "delivery_end"]:
            items[c] = pd.to_datetime(items[c])

        loc_id = {(r.location_type, int(r.ref_id)): int(r.location_id) for r in locations.itertuples()}
        n = int(locations.location_id.max()) + 1
        dist, dur = np.zeros((n, n)), np.zeros((n, n))
        dist[dm.origin_location_id, dm.destination_location_id] = dm.distance_km
        dur[dm.origin_location_id, dm.destination_location_id] = dm.duration_min
        coords = {int(r.location_id): (float(r.latitude), float(r.longitude)) for r in locations.itertuples()}

        t0 = items.availability_start.min().to_pydatetime()
        minutes = lambda ts: (ts.to_pydatetime() - t0).total_seconds() / 60.0

        w = (items.merge(products[["product_id", "name", "producer_id", "unit_weight_kg"]], on="product_id")
                  .merge(orders[["order_id", "delivery_location_id"]], on="order_id"))
        requests = [Request(
            id=int(r.order_item_id), order_id=int(r.order_id), product=str(r.name),
            producer_id=int(r.producer_id),
            pickup_loc=loc_id[("producer", int(r.producer_id))],
            drop_loc=loc_id[("delivery_location", int(r.delivery_location_id))],
            weight_kg=float(r.quantity * r.unit_weight_kg),
            pickup_open=minutes(r.availability_start), pickup_close=minutes(r.availability_end),
            drop_open=minutes(r.delivery_start), drop_close=minutes(r.delivery_end))
            for r in w.itertuples()]
        vehicle_list = [Vehicle(
            id=int(r.vehicle_id), plate=str(r.plate),
            depot_loc=loc_id[("collection_center", int(r.center_id))],
            capacity_kg=float(r.capacity_kg), speed_kmh=float(r.avg_speed_kmh),
            refrigerated=bool(r.refrigerated)) for r in vehicles.itertuples()]
        return cls(sorted(requests, key=lambda r: r.id), vehicle_list, dist, dur, coords, t0, **options)

    def subproblem(self, request_ids=None, vehicle_ids=None) -> "Problem":
        """Same instance restricted to some requests / vehicles (e.g. one day, one vehicle).
        Useful because exact search over all requests is far too large."""
        p = copy.copy(self)
        if request_ids is not None:
            p.requests = {i: self.requests[i] for i in request_ids}
        if vehicle_ids is not None:
            p.vehicles = {i: self.vehicles[i] for i in vehicle_ids}
            p.vehicle_ids = sorted(p.vehicles)
        return p

    # ------------------------------ helpers ------------------------------ #
    def to_datetime(self, minutes: float) -> datetime:
        return self.t0 + timedelta(minutes=minutes)

    def day_of(self, request: Request) -> str:
        """Day (YYYY-MM-DD) in which the delivery window closes."""
        return self.to_datetime(request.drop_close).strftime("%Y-%m-%d")

    def requests_by_day(self) -> Dict[str, List[int]]:
        days: Dict[str, List[int]] = {}
        for r in self.requests.values():
            days.setdefault(self.day_of(r), []).append(r.id)
        return dict(sorted(days.items()))

    def travel(self, a: int, b: int, vehicle: Vehicle) -> Tuple[float, float]:
        """(distance_km, minutes) for a vehicle going from location a to location b."""
        if a == b:
            return 0.0, 0.0
        km = float(self.dist[a, b])
        minutes = km / vehicle.speed_kmh * 60.0 if self.use_vehicle_speed else float(self.dur[a, b])
        return km, minutes

    def straight_line_km(self, a: int, b: int) -> float:
        """Haversine x 1.3: reproduces a matrix leg (basis for the A* heuristics)."""
        if a == b:
            return 0.0
        (la1, lo1), (la2, lo2) = self.coords[a], self.coords[b]
        return haversine_km(la1, lo1, la2, lo2) * ROUTE_FACTOR

    @staticmethod
    def _target(r: Request, kind: str) -> Tuple[int, float, float]:
        """(location, window_open, window_close) of a pickup or delivery."""
        if kind == PICKUP:
            return r.pickup_loc, r.pickup_open, r.pickup_close
        return r.drop_loc, r.drop_open, r.drop_close

    def _leg(self, vehicle: Vehicle, loc: int, t: float, target: int, w_open: float, w_close: float,
             first: bool = False):
        """Drive from `loc` (leaving at time t) to `target`, honoring the window.
        Returns (km, arrival, start_of_service, problem) with problem in {None, "early", "late"}.
        On the FIRST leg the vehicle simply leaves the depot later if needed (the depot has no
        time window), so it never waits or arrives early at its first stop."""
        km, minutes = self.travel(loc, target, vehicle)
        arrival = t + minutes
        if first:
            arrival = max(arrival, w_open)
        start, problem = arrival, None
        if arrival < w_open - EPS:
            if self.allow_waiting:
                start = w_open
            else:
                problem = "early"
        if start > w_close + EPS:
            problem = "late"
        return km, arrival, start, problem

    # ------------------------------ feasibility & cost ------------------------------ #
    def evaluate_route(self, vehicle_id: int, stops: List[Stop], start_time: float = 0.0) -> RouteEval:
        """Simulate one vehicle along `stops` and report distance, schedule and every violated constraint.
        Checks: windows, pickup before delivery, capacity, no duplicates, nothing left on board."""
        v = self.vehicles[vehicle_id]
        loc, t, km, wait = v.depot_loc, start_time, 0.0, 0.0
        onboard, ever_picked = set(), set()
        departed = False                      # has the vehicle left the depot yet?
        schedule: List[ScheduledStop] = []
        viol: List[Violation] = []

        for i, (kind, rid) in enumerate(stops):
            if rid not in self.requests or kind not in (PICKUP, DELIVERY):
                viol.append(Violation("unknown", i, f"invalid stop {(kind, rid)}"))
                continue
            r = self.requests[rid]
            if kind == PICKUP and rid in ever_picked:
                viol.append(Violation("duplicate", i, f"request {rid} picked up twice"))
                continue
            if kind == DELIVERY and rid not in onboard:
                why = "already delivered" if rid in ever_picked else "not picked up yet"
                viol.append(Violation("order", i, f"delivery of request {rid}: {why}"))
                continue

            target, w_open, w_close = self._target(r, kind)
            d, arrival, start, problem = self._leg(v, loc, t, target, w_open, w_close, first=not departed)
            departed = True
            if problem == "early":
                viol.append(Violation("early", i, f"{kind}{rid}: arrives {arrival:.0f} before window opens at {w_open:.0f}"))
            elif problem == "late":
                viol.append(Violation("late", i, f"{kind}{rid}: service at {start:.0f} after window closes at {w_close:.0f}"))
            km += d
            wait += max(0.0, start - arrival)

            if kind == PICKUP:
                onboard.add(rid); ever_picked.add(rid)
            else:
                onboard.discard(rid)
            load = sum(self.requests[x].weight_kg for x in onboard)
            if load > v.capacity_kg + EPS:
                viol.append(Violation("capacity", i, f"load {load:.1f} kg exceeds {v.capacity_kg:.1f} kg"))

            schedule.append(ScheduledStop((kind, rid), target, arrival, start, load))
            loc, t = target, start + self.service_min

        if onboard:
            viol.append(Violation("unfinished", -1, f"never delivered: {sorted(onboard)}"))
        if stops and self.return_to_depot:
            d, minutes = self.travel(loc, v.depot_loc, v)
            km, t = km + d, t + minutes
        return RouteEval(not viol, km, t, wait, schedule, viol)

    def evaluate_solution(self, solution: Solution) -> SolutionEval:
        """Evaluate all routes and check that each request is served exactly once."""
        routes = {vid: self.evaluate_route(vid, solution.get(vid, [])) for vid in self.vehicle_ids}
        count: Dict[int, int] = {}
        for vid in self.vehicle_ids:
            for kind, rid in solution.get(vid, []):
                if kind == DELIVERY:
                    count[rid] = count.get(rid, 0) + 1
        unserved = sorted(set(self.requests) - set(count))
        duplicated = sorted(r for r, c in count.items() if c > 1)
        feasible = all(e.feasible for e in routes.values()) and not unserved and not duplicated
        return SolutionEval(feasible, sum(e.distance_km for e in routes.values()), routes, unserved, duplicated)

    def is_feasible(self, solution: Solution) -> bool:
        return self.evaluate_solution(solution).feasible

    def cost(self, solution: Solution) -> float:
        """Total distance (km) of a complete, feasible solution; infinity otherwise."""
        ev = self.evaluate_solution(solution)
        return ev.total_km if ev.feasible else math.inf

    # ------------------------------ search interface ------------------------------ #
    def initial_state(self) -> State:
        vs = tuple(VehicleState(loc=self.vehicles[v].depot_loc, time=0.0, onboard=frozenset())
                   for v in self.vehicle_ids)
        return State(vs, frozenset(), frozenset())

    def is_goal(self, state: State) -> bool:
        return len(state.delivered) == len(self.requests)

    def _move(self, vehicle: Vehicle, vs: VehicleState, kind: str, rid: int) -> Optional[VehicleState]:
        """Vehicle state after doing (kind, rid), or None if that breaks a constraint."""
        r = self.requests[rid]
        target, w_open, w_close = self._target(r, kind)
        onboard = vs.onboard | {rid} if kind == PICKUP else vs.onboard - {rid}
        load = sum(self.requests[x].weight_kg for x in onboard)
        if kind == PICKUP and load > vehicle.capacity_kg + EPS:
            return None
        km, _, start, problem = self._leg(vehicle, vs.loc, vs.time, target, w_open, w_close, first=not vs.route)
        if problem:
            return None
        return VehicleState(target, start + self.service_min, onboard, load, vs.km + km, vs.route + ((kind, rid),))

    def successors(self, state: State) -> Iterator[Tuple[Action, State, float]]:
        """All feasible (action, next_state, step_cost_km). Infeasible moves are pruned here."""
        todo = sorted(set(self.requests) - state.picked)
        for idx, vid in enumerate(self.vehicle_ids):
            veh, vs = self.vehicles[vid], state.vehicles[idx]
            candidates = [(PICKUP, rid) for rid in todo] + [(DELIVERY, rid) for rid in sorted(vs.onboard)]
            for kind, rid in candidates:
                nv = self._move(veh, vs, kind, rid)
                if nv is None:
                    continue
                vehicles = state.vehicles[:idx] + (nv,) + state.vehicles[idx + 1:]
                picked = state.picked | {rid} if kind == PICKUP else state.picked
                delivered = state.delivered | {rid} if kind == DELIVERY else state.delivered
                yield (vid, kind, rid), State(vehicles, picked, delivered), nv.km - vs.km

    def actions(self, state: State) -> List[Action]:
        return [a for a, _, _ in self.successors(state)]

    def result(self, state: State, action: Action) -> State:
        for a, nxt, _ in self.successors(state):
            if a == action:
                return nxt
        raise ValueError(f"action {action} is not feasible in this state")

    def goal_cost(self, state: State) -> float:
        """Distance of a goal state INCLUDING the return of each used vehicle to its depot."""
        total = state.g
        if self.return_to_depot:
            for idx, vid in enumerate(self.vehicle_ids):
                vs = state.vehicles[idx]
                if vs.route:
                    total += self.travel(vs.loc, self.vehicles[vid].depot_loc, self.vehicles[vid])[0]
        return total

    def to_solution(self, state: State) -> Solution:
        return {vid: list(state.vehicles[i].route) for i, vid in enumerate(self.vehicle_ids)}

    # ------------------------------ display ------------------------------ #
    def show_route(self, vehicle_id: int, stops: List[Stop]) -> None:
        """Print the timetable of a route (handy in the notebook and when writing tests)."""
        ev = self.evaluate_route(vehicle_id, stops)
        fmt = lambda m: self.to_datetime(m).strftime("%d/%m %H:%M")
        print(f"Vehicle {vehicle_id}: {ev.distance_km:.1f} km, waiting {ev.wait_min:.0f} min, "
              f"{'FEASIBLE' if ev.feasible else 'INFEASIBLE'}")
        for s in ev.schedule:
            r = self.requests[s.stop[1]]
            _, w_open, w_close = self._target(r, s.stop[0])
            print(f"  {s.stop[0]}{s.stop[1]:<3} loc {s.loc:<3} arrive {fmt(s.arrival)}  start {fmt(s.start)}  "
                  f"window [{fmt(w_open)} - {fmt(w_close)}]  load {s.load_after:.1f} kg")
        for x in ev.violations:
            print(f"  ! {x.kind}: {x.detail}")
