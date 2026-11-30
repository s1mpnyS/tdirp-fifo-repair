"""FIFO iterated local search for two vehicles, with joint repair as a stuck operator.

Arm ``ils`` is baseline B. Its local search alternates two neighbourhoods
until neither improves:

* routing moves inside one period with quantities fixed: relocate (within or
  between vehicles), swap, 2-opt* tail exchange between the two vehicles and
  intra-route 2-opt reversal. Moves must keep every vehicle load and return
  cutoff feasible; they are accepted on exact completion-time decrease.
  Afterwards the quantities are reoptimized for the new routes.
* visit moves with quantities reoptimized by the min-cost-flow LP: remove a
  customer-period visit, add one, or shift a visit to another period. The
  inserted customer goes to the completion-cheapest position of the chosen
  vehicle (lowest index on ties). A global holding lower bound prunes
  candidates that cannot improve; the remaining ones are solved in order.

A descent that ends without an improving move in either neighbourhood is a
certified local optimum of B. Perturbation applies random visit shifts and
vehicle relocations, then a new descent starts.

The other arms differ from B only at certified local optima, where an
operator chain runs on a block of up to three customers from each route of a
random anchor period (``OPERATORS``): ``ils_joint_greedy`` and
``ils_joint_exact`` call the conditional FIFO repair (cap 6 s);
``ils_c`` calls control C, regret reinsertion with LP recourse, stopped at
its first verified improvement or 1 s; ``ils_c_joint_greedy`` calls C and,
only when C does not improve, joint greedy on the same state and block. An
improvement is followed by a new descent and another chain. All operator
time counts against the same wall-clock budget, and nothing found after the
deadline is kept. Costs are compared exactly as integers scaled by the
holding-rate denominator.
"""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import random
import sys
from time import perf_counter
import warnings

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
for directory in (str(HERE), str(CODE)):
    if directory not in sys.path:
        sys.path.insert(0, directory)

import highspy
import numpy as np
from scipy.optimize import linprog

from fleet_repair import inventory_model, repair, scientific_instance
from fleet_verify import verify_fleet

warnings.filterwarnings("ignore", message="Unrecognized options detected")

# Operators tried in order on the same state and block at every certified local
# optimum of B, each with its own cap; the chain stops at the first improvement.
OPERATORS = {
    "ils": (),
    "ils_joint_greedy": (("joint_greedy", 6.0),),
    "ils_joint_exact": (("joint_exact", 6.0),),
    "ils_c": (("C", 1.0),),
    "ils_c_joint_greedy": (("C", 1.0), ("joint_greedy", 6.0)),
}
ARMS = tuple(OPERATORS)
REPAIR_SECONDS = 6.0
MIN_REPAIR_SECONDS = 0.25
BLOCK_PER_ROUTE = 3
STRENGTH_MIN, STRENGTH_MAX = 2, 8
RESTART_AFTER = 10
INF = math.inf
CACHE_LIMIT = 20_000
LP_OPTIONS = {"threads": 1, "primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8}


class Timeout(Exception):
    """The wall-clock budget ended inside a neighbourhood scan."""


class Clock:
    """O(1) form of the verifier's literal active-ramp FIFO arrival transform.

    For departure t in bin m the verifier returns the minimum of t + raw[m]
    and r * step + raw[r] over later bins r whose travel time drops at r. The
    suffix minimum of the second term is tabulated per arc and bin.
    """

    def __init__(self, physical):
        nodes, bins, step = physical["nodes"], physical["M"], physical["step"]
        self.bins, self.step, self.deadline = bins, step, physical["deadline"]
        self.service = [0, *physical["service"]]
        self.raw, self.ramp = [], []
        for u in range(nodes):
            raw_row, ramp_row = [], []
            for v in range(nodes):
                raw = physical["travel"][u * nodes + v]
                ramp, best = [INF] * bins, INF
                for m in range(bins - 1, -1, -1):
                    ramp[m] = best
                    if m and raw[m - 1] > raw[m]:
                        best = min(best, m * step + raw[m])
                raw_row.append(list(raw))
                ramp_row.append(ramp)
            self.raw.append(raw_row)
            self.ramp.append(ramp_row)

    def arrive(self, u, v, t):
        if u == v:
            return t
        m = t // self.step
        if m >= self.bins:
            return INF
        direct = t + self.raw[u][v][m]
        ramp = self.ramp[u][v][m]
        return direct if direct < ramp else ramp

    def tail(self, t, last, sequence):
        """Return time after serving ``sequence`` from ``last`` at ``t``, or INF."""
        if t == INF:
            return INF
        arrive, service = self.arrive, self.service
        for k in sequence:
            node = k + 1
            t = arrive(last, node, t)
            if t == INF:
                return INF
            t += service[node]
            last = node
        if last:
            t = arrive(last, 0, t)
        return t if t <= self.deadline else INF

    def prefixes(self, route):
        times, lasts, t, last = [0], [0], 0, 0
        for k in route:
            node = k + 1
            if t != INF:
                t = self.arrive(last, node, t) + self.service[node]
            last = node
            times.append(t)
            lasts.append(last)
        return times, lasts

    def completion(self, route):
        return self.tail(0, 0, route)


class FlowLP:
    """Persistent copy of ``inventory_model`` over every vehicle-customer-period.

    Visit membership enters only through the delivery upper bounds: a
    delivery outside the vehicle's route is bounded by zero, which gives the
    same feasible set and optimum as omitting the variable. Re-solves change
    those bounds and warm-start the dual simplex.
    """

    def __init__(self, physical, capacities):
        n, H, V = physical["n"], physical["H"], len(capacities)
        self.n, self.H, self.V = n, H, V
        self.maximum = [float(u) for u in physical["maximum"]]
        x = lambda p, v, k: (p * V + v) * n + k
        depot = lambda p: H * V * n + p
        stock = lambda p, k: H * V * n + H + p * n + k
        columns = H * V * n + H + H * n
        cost = np.zeros(columns)
        lower = np.zeros(columns)
        upper = np.full(columns, highspy.kHighsInf)
        upper[:H * V * n] = 0.
        holding = physical["holding"]
        for p in range(H):
            cost[depot(p)] = float(holding[0])
            for k in range(n):
                cost[stock(p, k)] = float(holding[k + 1])
                lower[stock(p, k)] = float(physical["minimum"][k])
        rows, row_lower, row_upper = [], [], []

        def row(entries, lo, hi):
            rows.append(entries)
            row_lower.append(lo)
            row_upper.append(hi)

        inf = highspy.kHighsInf
        for p in range(H):
            for v in range(V):
                row({x(p, v, k): 1. for k in range(n)}, -inf, float(capacities[v]))
            supply = {depot(p): 1., **{x(p, v, k): 1. for v in range(V) for k in range(n)}}
            if p:
                supply[depot(p - 1)] = -1.
            rhs = float(physical["production"][p] + (physical["supplier_initial"] if not p else 0))
            row(supply, rhs, rhs)
            for k in range(n):
                initial = float(physical["initial"][k]) if not p else 0.
                delivered = {x(p, v, k): 1. for v in range(V)}
                balance = {stock(p, k): 1., **{x(p, v, k): -1. for v in range(V)}}
                if p:
                    delivered[stock(p - 1, k)] = 1.
                    balance[stock(p - 1, k)] = -1.
                row(delivered, -inf, float(physical["maximum"][k]) - initial)
                rhs = initial - float(physical["demand"][p][k])
                row(balance, rhs, rhs)
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("solver", "simplex")
        h.setOptionValue("primal_feasibility_tolerance", 1e-8)
        h.setOptionValue("dual_feasibility_tolerance", 1e-8)
        h.addCols(columns, cost, lower, upper, 0, np.zeros(columns, dtype=np.int32),
                  np.zeros(0, dtype=np.int32), np.zeros(0))
        starts, indices, values = [], [], []
        for entries in rows:
            starts.append(len(indices))
            for column, value in entries.items():
                indices.append(column)
                values.append(value)
        h.addRows(len(rows), np.array(row_lower), np.array(row_upper), len(indices),
                  np.array(starts, dtype=np.int32), np.array(indices, dtype=np.int32), np.array(values))
        self.h = h
        self.upper = [0.] * (H * V * n)

    def solve(self, allowed):
        """Return float deliveries q[p][k] or None when the fixed memberships are infeasible."""
        n, V = self.n, self.V
        changed, bounds = [], []
        for p, period in enumerate(allowed):
            for v, members in enumerate(period):
                base = (p * V + v) * n
                for k in range(n):
                    target = self.maximum[k] if k in members else 0.
                    if self.upper[base + k] != target:
                        self.upper[base + k] = target
                        changed.append(base + k)
                        bounds.append(target)
        if changed:
            self.h.changeColsBounds(len(changed), np.array(changed, dtype=np.int32),
                                    np.zeros(len(changed)), np.array(bounds))
        for attempt in range(2):
            self.h.run()
            status = self.h.getModelStatus()
            if status == highspy.HighsModelStatus.kOptimal:
                values = self.h.getSolution().col_value
                return [[sum(values[(p * V + v) * n + k] for v in range(V)) for k in range(n)]
                        for p in range(self.H)]
            if status in (highspy.HighsModelStatus.kInfeasible,
                          highspy.HighsModelStatus.kUnboundedOrInfeasible):
                return None
            self.h.clearSolver()
        raise ValueError(f"Quantity LP ended with status {status}")


class Plan:
    __slots__ = ("routes", "q", "completion", "holding")

    def __init__(self, routes, q, completion, holding):
        self.routes, self.q, self.completion, self.holding = routes, q, completion, holding

    def copy(self):
        return Plan([[list(r) for r in period] for period in self.routes], [list(x) for x in self.q],
                    [list(c) for c in self.completion], self.holding)


class Problem:
    def __init__(self, physical, capacities):
        self.physical, self.capacities = physical, tuple(capacities)
        self.V, self.n, self.H = len(self.capacities), physical["n"], physical["H"]
        self.clock = Clock(physical)
        self.instance = scientific_instance(physical, "fleet_ils")
        rates = physical["holding"]
        self.scale = math.lcm(*(Fraction(r).denominator for r in rates))
        self.rate = [int(Fraction(r) * self.scale) for r in rates]
        self.cache = {}
        self.last_change = 0.  # perf_counter time of the latest change to the plan being searched
        self.stats = {"lp_solves": 0, "lp_cache_hits": 0, "lp_seconds": 0.,
                      "reference_fallbacks": 0, "late_improvements_ignored": 0}
        self.flow = FlowLP(physical, self.capacities)
        self.floor = None

    def stamp_change(self, deadline, *, improving=True):
        """Reject late changes before they can overwrite an on-time plan."""
        stamp = perf_counter()
        if stamp > deadline:
            self.stats["late_improvements_ignored"] += improving
            raise Timeout
        self.last_change = stamp

    # ---------- costs and quantities ----------
    def cost(self, plan):
        return self.scale * sum(map(sum, plan.completion)) + plan.holding

    def exact(self, scaled):
        return Fraction(scaled, self.scale)

    def holding_of(self, q):
        ph, rate = self.physical, self.rate
        stock, supplier, total = list(ph["initial"]), ph["supplier_initial"], 0
        for p in range(self.H):
            delivered, demand = q[p], ph["demand"][p]
            supplier += ph["production"][p] - sum(delivered)
            total += rate[0] * supplier
            for k in range(self.n):
                stock[k] += delivered[k] - demand[k]
                total += rate[k + 1] * stock[k]
        return total

    def quantities(self, allowed, deadline, key=None):
        """Optimal integral deliveries and scaled holding for fixed memberships, or None."""
        if key is None:
            key = tuple(tuple(tuple(sorted(r)) for r in period) for period in allowed)
        if key in self.cache:
            self.stats["lp_cache_hits"] += 1
            return self.cache[key]
        if perf_counter() >= deadline:
            raise Timeout
        started = perf_counter()
        raw = self.flow.solve(allowed)
        self.stats["lp_solves"] += 1
        value = None
        if raw is not None:
            q = [[int(round(x)) for x in period] for period in raw]
            if any(abs(x - y) > 1e-6 for a, b in zip(raw, q) for x, y in zip(a, b)):
                q = self._reference_quantities(allowed)
                self.stats["reference_fallbacks"] += 1
            value = (q, self.holding_of(q))
        self.stats["lp_seconds"] += perf_counter() - started
        if len(self.cache) >= CACHE_LIMIT:
            self.cache.clear()
        self.cache[key] = value
        return value

    def _reference_quantities(self, allowed):
        """The original scipy model, used when the warm-started basis is not integral."""
        lp, variables = inventory_model(self.instance, self.capacities, allowed)
        result = linprog(lp.c, A_eq=lp.sparse(lp.eq), b_eq=lp.eb, A_ub=lp.sparse(lp.ub), b_ub=lp.ubrhs,
                         bounds=lp.bounds, method="highs-ds", options=LP_OPTIONS)
        if result.status != 0:
            raise ValueError("Reference quantity LP disagrees with the persistent model")
        q = [[0] * self.n for _ in range(self.H)]
        for p, period in enumerate(variables):
            for route in period:
                for k, var in route.items():
                    q[p][k] = int(round(result.x[var]))
        return q

    def holding_floor(self, deadline):
        if self.floor is None:
            everyone = set(range(self.n))
            relaxed = self.quantities([[everyone] * self.V for _ in range(self.H)], deadline)
            self.floor = relaxed[1] if relaxed else 0
        return self.floor

    # ---------- conversion ----------
    def plan_from(self, verified):
        """Adopt a verifier-checked state; the fast clock must match the verifier."""
        routes = [[list(r) for r in period] for period in verified["routes"]]
        completion = [[self.clock.completion(r) for r in period] for period in routes]
        if completion != verified["return_times"]:
            raise ValueError("Fast FIFO clock differs from the verifier")
        q = [list(x) for x in verified["quantities"]]
        return Plan(routes, q, completion, self.holding_of(q))

    def state(self, plan):
        return {"routes": [[list(r) for r in period] for period in plan.routes],
                "quantities": [list(x) for x in plan.q]}

    def verify(self, plan):
        checked = verify_fleet(self.physical, self.state(plan), self.capacities)
        if Fraction(checked["exact_feasible_objective"]) != self.exact(self.cost(plan)):
            raise ValueError("Internal cost differs from the verifier")
        return checked


# ---------- routing neighbourhood (one period, fixed quantities) ----------

def _routing_move(prob, plan, p, rng, deadline):
    """Apply the first improving routing move in period p; return True if one was applied."""
    clock, caps = prob.clock, prob.capacities
    routes, comp, q = plan.routes[p], plan.completion[p], plan.q[p]
    V = len(routes)
    loads = [sum(q[k] for k in r) for r in routes]
    pre = [clock.prefixes(r) for r in routes]
    tail = clock.tail
    if perf_counter() >= deadline:
        raise Timeout

    def apply(changes):
        prob.stamp_change(deadline)
        for v, (r, c) in changes.items():
            routes[v], comp[v] = r, c
        return True

    # Relocate.
    slots = [(a, i) for a in range(V) for i in range(len(routes[a]))]
    rng.shuffle(slots)
    for a, i in slots:
        A = routes[a]
        k = A[i]
        times_a, lasts_a = pre[a]
        removed = A[:i] + A[i + 1:]
        for b in range(V):
            if b == a:
                for j in range(len(removed) + 1):
                    if j == i:
                        continue
                    new = removed[:j] + [k] + removed[j:]
                    m = min(i, j)
                    c = tail(times_a[m], lasts_a[m], new[m:])
                    if c < comp[a]:
                        return apply({a: (new, c)})
                continue
            if loads[b] + q[k] > caps[b]:
                continue
            c_a = tail(times_a[i], lasts_a[i], A[i + 1:])
            if c_a == INF:
                continue
            B = routes[b]
            times_b, lasts_b = pre[b]
            base = comp[a] + comp[b] - c_a
            for j in range(len(B) + 1):
                c_b = tail(times_b[j], lasts_b[j], [k] + B[j:])
                if c_b < base:
                    return apply({a: (removed, c_a), b: (B[:j] + [k] + B[j:], c_b)})
        if perf_counter() >= deadline:
            raise Timeout

    # Swap.
    rng.shuffle(slots)
    for a, i in slots:
        A = routes[a]
        times_a, lasts_a = pre[a]
        for b in range(a, V):
            B = routes[b]
            times_b, lasts_b = pre[b]
            for j in range(i + 1 if b == a else 0, len(B)):
                k1, k2 = A[i], B[j]
                if b == a:
                    new = list(A)
                    new[i], new[j] = k2, k1
                    c = tail(times_a[i], lasts_a[i], new[i:])
                    if c < comp[a]:
                        return apply({a: (new, c)})
                    continue
                if loads[a] - q[k1] + q[k2] > caps[a] or loads[b] - q[k2] + q[k1] > caps[b]:
                    continue
                c_a = tail(times_a[i], lasts_a[i], [k2] + A[i + 1:])
                if c_a == INF:
                    continue
                c_b = tail(times_b[j], lasts_b[j], [k1] + B[j + 1:])
                if c_a + c_b < comp[a] + comp[b]:
                    return apply({a: (A[:i] + [k2] + A[i + 1:], c_a),
                                  b: (B[:j] + [k1] + B[j + 1:], c_b)})
        if perf_counter() >= deadline:
            raise Timeout

    # 2-opt* tail exchange between the two vehicles.
    if V == 2:
        A, B = routes
        (times_a, lasts_a), (times_b, lasts_b) = pre
        prefix_a = [0]
        for k in A:
            prefix_a.append(prefix_a[-1] + q[k])
        prefix_b = [0]
        for k in B:
            prefix_b.append(prefix_b[-1] + q[k])
        cuts = [(i, j) for i in range(len(A) + 1) for j in range(len(B) + 1)
                if (i, j) not in ((0, 0), (len(A), len(B)))]
        rng.shuffle(cuts)
        for count, (i, j) in enumerate(cuts):
            load_a = prefix_a[i] + loads[1] - prefix_b[j]
            load_b = prefix_b[j] + loads[0] - prefix_a[i]
            if load_a > caps[0] or load_b > caps[1]:
                continue
            c_a = tail(times_a[i], lasts_a[i], B[j:])
            if c_a == INF:
                continue
            c_b = tail(times_b[j], lasts_b[j], A[i:])
            if c_a + c_b < comp[0] + comp[1]:
                return apply({0: (A[:i] + B[j:], c_a), 1: (B[:j] + A[i:], c_b)})
            if count % 256 == 0 and perf_counter() >= deadline:
                raise Timeout

    # Intra-route 2-opt reversal.
    for a in rng.sample(range(V), V):
        A = routes[a]
        times_a, lasts_a = pre[a]
        for i in range(len(A) - 1):
            for j in range(i + 1, len(A)):
                segment = A[i:j + 1][::-1] + A[j + 1:]
                c = tail(times_a[i], lasts_a[i], segment)
                if c < comp[a]:
                    return apply({a: (A[:i] + segment, c)})
        if perf_counter() >= deadline:
            raise Timeout
    return False


def routing_descent(prob, plan, rng, deadline, stats):
    improved = False
    for p in rng.sample(range(prob.H), prob.H):
        while _routing_move(prob, plan, p, rng, deadline):
            stats["routing_moves"] += 1
            improved = True
    return improved


def requantify(prob, plan, deadline):
    found = prob.quantities([[set(r) for r in period] for period in plan.routes], deadline)
    if found is None:
        raise ValueError("Quantity LP infeasible for a feasible plan")
    q, holding = found
    if holding < plan.holding:
        prob.stamp_change(deadline)
        plan.q, plan.holding = q, holding
        return True
    return False


# ---------- visit neighbourhood (quantities reoptimized) ----------

def _best_insertion(clock, route, times, lasts, k):
    best, position = INF, None
    for j in range(len(route) + 1):
        c = clock.tail(times[j], lasts[j], [k] + route[j:])
        if c < best:
            best, position = c, j
    return best, position


def visit_move(prob, plan, deadline, stats):
    """Apply the first improving remove/add/shift visit move; return True if one was applied."""
    clock, H, V, n, D = prob.clock, prob.H, prob.V, prob.n, prob.scale
    floor = prob.holding_floor(deadline)
    removal, insertion = {}, {}
    for p in range(H):
        visited = {k for r in plan.routes[p] for k in r}
        for v, route in enumerate(plan.routes[p]):
            times, lasts = clock.prefixes(route)
            for i, k in enumerate(route):
                c = clock.tail(times[i], lasts[i], route[i + 1:])
                if c != INF:
                    removal[k, p] = (v, i, c - plan.completion[p][v], c)
            for k in range(n):
                if k not in visited:
                    c, j = _best_insertion(clock, route, times, lasts, k)
                    if c != INF:
                        insertion[k, p, v] = (j, c - plan.completion[p][v], c)
        if perf_counter() >= deadline:
            raise Timeout
    current = [[set(r) for r in period] for period in plan.routes]
    bounds = {}

    def customer_floor(k):
        """Holding bound for every move of k: k may be served by any vehicle-period."""
        if k not in bounds:
            relaxed = [[members | {k} for members in period] for period in current]
            found = prob.quantities(relaxed, deadline)
            bounds[k] = found[1] if found else INF
        return bounds[k]

    slack = floor - plan.holding
    candidates = []
    for (k, p), (v, i, delta, c) in removal.items():
        candidates.append((D * delta, 0, k, p, -1, -1))
    for (k, p, v), (j, delta, c) in insertion.items():
        options = [(delta, -1)] + [(removal[k, p0][2] + delta, p0) for p0 in range(H) if (k, p0) in removal]
        for total, p0 in options:
            if D * total + slack >= 0:
                continue
            bound = D * total + customer_floor(k) - plan.holding
            if bound < 0:
                candidates.append((bound, 1 if p0 < 0 else 2, k, p0, p, v))
    candidates.sort()
    stats["visit_candidates"] += len(candidates)
    for bound, kind, k, p_from, p_to, v_to in candidates:
        if bound >= 0:
            break
        routes = [[list(r) for r in period] for period in plan.routes]
        comp = [list(c) for c in plan.completion]
        routing = 0
        if p_from >= 0:
            v, i, delta, c = removal[k, p_from]
            del routes[p_from][v][i]
            comp[p_from][v] = c
            routing += delta
        if p_to >= 0:
            j, delta, c = insertion[k, p_to, v_to]
            routes[p_to][v_to].insert(j, k)
            comp[p_to][v_to] = c
            routing += delta
        found = prob.quantities([[set(r) for r in period] for period in routes], deadline)
        stats["visit_evaluations"] += 1
        if found is None:
            continue
        q, holding = found
        if D * routing + holding - plan.holding < 0:
            prob.stamp_change(deadline)
            plan.routes, plan.completion, plan.q, plan.holding = routes, comp, q, holding
            stats["visit_moves"] += 1
            return True
    return False


def descend(prob, plan, rng, deadline, stats):
    """Run B's local search; return True on a certified local optimum, False on timeout."""
    try:
        while True:
            routing_descent(prob, plan, rng, deadline, stats)
            if requantify(prob, plan, deadline):
                stats["requantify_gains"] += 1
                continue
            if visit_move(prob, plan, deadline, stats):
                continue
            if perf_counter() > deadline:
                raise Timeout
            stats["local_optima"] += 1
            return True
    except Timeout:
        stats["descents_timed_out"] += 1
        return False


# ---------- perturbation and blocks ----------

def perturb(prob, plan, rng, strength, deadline, stats):
    clock = prob.clock
    for _ in range(20):
        trial = plan.copy()
        for _ in range(strength):
            periods = [p for p in range(prob.H) if any(trial.routes[p])]
            if not periods:
                break
            p = rng.choice(periods)
            sources = [(v, i) for v, r in enumerate(trial.routes[p]) for i in range(len(r))]
            v, i = rng.choice(sources)
            k = trial.routes[p][v][i]
            if rng.random() < 0.5:
                targets = [t for t in range(prob.H) if t != p
                           and all(k not in r for r in trial.routes[t])]
                if not targets:
                    continue
                target, vehicle = rng.choice(targets), rng.randrange(prob.V)
            elif prob.V > 1:
                target, vehicle = p, rng.choice([w for w in range(prob.V) if w != v])
            else:
                continue
            del trial.routes[p][v][i]
            route = trial.routes[target][vehicle]
            times, lasts = clock.prefixes(route)
            c, j = _best_insertion(clock, route, times, lasts, k)
            route.insert(len(route) if j is None else j, k)
        trial.completion = [[clock.completion(r) for r in period] for period in trial.routes]
        if any(c == INF for period in trial.completion for c in period):
            stats["perturbation_rejects"] += 1
            continue
        found = prob.quantities([[set(r) for r in period] for period in trial.routes], deadline)
        if found is None:
            stats["perturbation_rejects"] += 1
            continue
        prob.stamp_change(deadline, improving=False)
        trial.q, trial.holding = found
        return trial
    return None


def draw_block(plan, rng):
    periods = [p for p, period in enumerate(plan.routes) if any(period)]
    anchor = rng.choice(periods)
    block = []
    for route in plan.routes[anchor]:
        block += rng.sample(route, k=min(BLOCK_PER_ROUTE, len(route)))
    return anchor, sorted(block)


# ---------- driver ----------

def _new_stats():
    keys = ("iterations", "local_optima", "descents_timed_out", "routing_moves", "requantify_gains",
            "visit_moves", "visit_candidates", "visit_evaluations", "perturbation_rejects",
            "perturbation_failures", "accepted", "restarts")
    return dict.fromkeys(keys, 0)


def solve(physical, start, capacities, seconds, *, arm="ils", seed=0, log_inputs=True):
    """Run one arm from a verified start under one wall-clock budget."""
    started = perf_counter()
    if arm not in ARMS or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("A supported arm and positive finite budget are required")
    deadline = started + seconds
    operators = OPERATORS[arm]
    prob = Problem(physical, capacities)
    plan = prob.plan_from(verify_fleet(physical, start, prob.capacities))
    start_cost = prob.cost(plan)
    rng, block_rng, c_rng = random.Random(seed), random.Random(seed + 7_919), random.Random(seed + 104_729)
    stats, repairs, trace = _new_stats(), [], []

    def now():
        return perf_counter() - started

    best = {"plan": plan.copy(), "cost": start_cost, "certified": False}
    trace.append([0., str(prob.exact(start_cost))])

    def consider(candidate, certified=False):
        """Keep the best plan and whether that exact plan ended a converged descent of B.

        A plan whose latest change happened after the deadline is not kept.
        """
        cost = prob.cost(candidate)
        if prob.last_change > deadline:
            return cost
        if cost < best["cost"]:
            best.update(plan=candidate.copy(), cost=cost, certified=certified)
            moment = prob.last_change - started if prob.last_change >= started else now()
            trace.append([moment, str(prob.exact(cost))])
        elif (certified and cost == best["cost"] and candidate.routes == best["plan"].routes
              and candidate.q == best["plan"].q):
            best["certified"] = True
        return cost

    def call(operator, cap, state, block):
        budget = min(cap, deadline - perf_counter())
        if operator == "C":
            from fleet_reinsertion import reinsertion

            result = reinsertion(physical, state, prob.capacities, block, budget,
                                 seed=c_rng.randrange(2 ** 31), first_improvement=True, prob=prob)
            fields = {"status": "improved" if result["improved"] else "no_improvement",
                      "eligible": result["improved"], "certified": False, "timed_out": not result["improved"],
                      "attempts": result["attempts"], "infeasible_constructions": result["infeasible_constructions"]}
        else:
            result = repair(physical, state, prob.capacities, block, budget, arm=operator)
            fields = {"status": result["status"], "eligible": result["eligible_candidate"],
                      "certified": result["conditional_optimum"], "timed_out": result["timed_out"]}
        return result, budget, fields

    def improve(candidate):
        """Descend, then try the operator chain at every certified local optimum while it improves."""
        converged = descend(prob, candidate, rng, deadline, stats)
        consider(candidate, converged)
        while converged and operators and deadline - perf_counter() >= MIN_REPAIR_SECONDS:
            anchor, block = draw_block(candidate, block_rng)
            if not block:
                break
            before = prob.cost(candidate)
            state = prob.state(candidate)
            improved = None
            for position, (operator, cap) in enumerate(operators):
                if deadline - perf_counter() < MIN_REPAIR_SECONDS:
                    break
                result, budget, fields = call(operator, cap, state, block)
                returned = perf_counter()
                accepted = result["improved"] and returned <= deadline
                if returned > deadline:
                    prob.stats["late_improvements_ignored"] += result["improved"]
                    fields.update(status="outer_deadline", eligible=False, certified=False, timed_out=True)
                before_exact = str(prob.exact(before))
                record = {"t": returned - started, "operator": operator, "chain_position": position,
                          "fallback": position > 0, "anchor": anchor, "block": block, "seconds": budget,
                          "improved": accepted, **fields, "wall_seconds": result["wall_seconds"],
                          "cost_before": before_exact,
                          "cost_after": result["retained"]["exact_feasible_objective"] if accepted else before_exact}
                if log_inputs:
                    record["input"] = state
                repairs.append(record)
                if accepted:
                    improved = result
                    break
            if improved is None:
                break
            prob.last_change = returned
            candidate = prob.plan_from(improved["retained"])
            consider(candidate)
            converged = descend(prob, candidate, rng, deadline, stats)
            consider(candidate, converged)
        return candidate, converged

    incumbent, converged = improve(plan)
    incumbent_cost = prob.cost(incumbent)
    strength, failures = STRENGTH_MIN, 0
    while perf_counter() < deadline:
        stats["iterations"] += 1
        try:
            trial = perturb(prob, incumbent, rng, strength, deadline, stats)
        except Timeout:
            break
        if trial is None:
            stats["perturbation_failures"] += 1
            strength = STRENGTH_MIN
            continue
        trial, converged = improve(trial)
        cost = prob.cost(trial)
        if cost < incumbent_cost:
            incumbent, incumbent_cost = trial, cost
            strength, failures = STRENGTH_MIN, 0
            stats["accepted"] += 1
        else:
            failures += 1
            strength = min(STRENGTH_MAX, strength + 1)
            if failures >= RESTART_AFTER:
                incumbent, incumbent_cost, failures = trial, cost, 0
                stats["restarts"] += 1
    wall = now()
    checked = prob.verify(best["plan"])
    stats.update(prob.stats)
    return {
        "arm": arm, "seed": seed, "seconds": seconds, "wall_seconds": wall,
        "start_cost": str(prob.exact(start_cost)), "best_cost": checked["exact_feasible_objective"],
        "best_is_certified_local_optimum": best["certified"],
        "best": {"routes": checked["routes"], "quantities": checked["quantities"]},
        "trace": trace, "stats": stats, "repairs": repairs,
    }


def certify(physical, state, capacities, seconds, *, seed=0):
    """Descend B from a state without repair until a certified local optimum or timeout."""
    started = perf_counter()
    prob = Problem(physical, capacities)
    plan = prob.plan_from(verify_fleet(physical, state, prob.capacities))
    before = prob.cost(plan)
    stats = _new_stats()
    converged = descend(prob, plan, random.Random(seed), started + seconds, stats)
    checked = prob.verify(plan)
    return {"converged": converged, "changed": prob.cost(plan) != before,
            "cost_before": str(prob.exact(before)), "cost_after": checked["exact_feasible_objective"],
            "wall_seconds": perf_counter() - started, "stats": {**stats, **prob.stats},
            "state": {"routes": checked["routes"], "quantities": checked["quantities"]}}
