"""Control C: regret reinsertion with LP recourse on the block released to joint repair.

All visits of the block customers are removed in every period; the outside
customers keep their routes and relative order, as in the joint repair
neighbourhood. Each block customer is then given a complete delivery schedule:
for every period either no visit or a visit by one vehicle (3^H schedules,
the old schedule included). A schedule is scored by

* the FIFO cheapest-insertion completion delta of each visit on the current
  routes (block customers already reinserted included);
* the customer's own holding under just-in-time deliveries for its visit
  periods (deliver what is needed until the next visit, capped by the maximum
  level), net of the supplier stock it draws down; schedules that violate the
  customer's own minimum level are excluded;
* soft penalties for estimated vehicle overload and supplier shortfall, using
  the current deliveries of outside customers and the just-in-time deliveries
  of block customers already reinserted. The final LP may move outside
  deliveries, so these are penalties, not rules.

Regret-2 chooses the next customer: the gap between its two best schedules,
ties broken by the lower best score and then the customer index. The chosen
schedule's visits are inserted at their cheapest FIFO positions. After all
block customers are placed, the same quantity LP as B reoptimizes every
delivery, and only a candidate accepted by the verifier and inside the
declared neighbourhood can replace the incumbent. The first construction is
deterministic; later ones cycle through a fixed schedule of penalty multipliers
(x1, x10, x100) and seeded uniform noise levels (0, 0.25, 0.5, 1.0 times the
median insertion delta), until the time budget ends or, optionally, at the
first improvement.
"""
from __future__ import annotations

from fractions import Fraction
import math
import random
from time import perf_counter

from fleet_ils import INF, Plan, Problem, Timeout, _best_insertion
from fleet_verify import verify_fleet, verify_neighbourhood

# Attempt schedule: the first construction is deterministic with penalty x1;
# later attempts cycle through penalty multipliers and noise levels.
PENALTY_MULTIPLIERS = (1, 10, 100)
NOISE_LEVELS = (0.0, 0.25, 0.5, 1.0)


def attempt_setting(attempt):
    """Penalty multiplier and relative noise of attempt 0, 1, 2, ... (fixed in advance)."""
    if attempt == 0:
        return 1, 0.0
    index = attempt - 1
    return (PENALTY_MULTIPLIERS[index % len(PENALTY_MULTIPLIERS)],
            NOISE_LEVELS[(index // len(PENALTY_MULTIPLIERS)) % len(NOISE_LEVELS)])


def own_schedules(prob, k):
    """Scaled net holding and JIT deliveries for every visit-period mask, or None if infeasible."""
    ph, H = prob.physical, prob.H
    initial, top, low = ph["initial"][k], ph["maximum"][k], ph["minimum"][k]
    demand = [ph["demand"][p][k] for p in range(H)]
    rate, supplier_rate = prob.rate[k + 1], prob.rate[0]
    table = []
    for mask in range(1 << H):
        stock, cost, cumulative, q, feasible = initial, 0, 0, [0] * H, True
        for p in range(H):
            if mask >> p & 1:
                following = next((t for t in range(p + 1, H) if mask >> t & 1), H)
                need = sum(demand[p:following]) + low - stock
                q[p] = min(max(0, need), top - stock)
                stock += q[p]
                cumulative += q[p]
            stock -= demand[p]
            if stock < low:
                feasible = False
                break
            cost += rate * stock - supplier_rate * cumulative
        table.append((cost, q) if feasible else None)
    return table


class Reinsertion:
    def __init__(self, prob, base, block):
        self.prob, self.base, self.block = prob, base, sorted(block)
        self.own = {k: own_schedules(prob, k) for k in self.block}
        delivered = sum(map(sum, base.q))
        self.penalty = prob.scale * max(1, round(sum(map(sum, base.completion)) / max(1, delivered)))
        released = set(self.block)
        self.outside = [[[k for k in r if k not in released] for r in period] for period in base.routes]
        H, ph = prob.H, prob.physical
        self.outside_load = [[sum(base.q[p][k] for k in r) for r in period]
                             for p, period in enumerate(self.outside)]
        self.supply = []
        stock = ph["supplier_initial"]
        for p in range(H):
            stock += ph["production"][p] - sum(base.q[p][k] for k in range(prob.n) if k not in released)
            self.supply.append(stock)

    def construct(self, rng=None, multiplier=1, noise=0.0):
        """Return reinserted routes, or None when some customer has no admissible schedule."""
        prob, clock, H, V, D = self.prob, self.prob.clock, self.prob.H, self.prob.V, self.prob.scale
        penalty = self.penalty * multiplier
        routes = [[list(r) for r in period] for period in self.outside]
        load = [list(x) for x in self.outside_load]
        supply = list(self.supply)
        remaining = list(self.block)
        noise_scale = None
        while remaining:
            insertion = {}
            for p in range(H):
                for v in range(V):
                    route = routes[p][v]
                    times, lasts = clock.prefixes(route)
                    base = clock.tail(0, 0, route)
                    for k in remaining:
                        c, j = _best_insertion(clock, route, times, lasts, k)
                        insertion[k, p, v] = (D * (c - base), j) if c != INF else (INF, None)
            if noise and noise_scale is None:
                finite = sorted(abs(c) for c, j in insertion.values() if c != INF)
                noise_scale = noise * (finite[len(finite) // 2] if finite else D)
            choice = []
            for k in remaining:
                best, second = (INF, None), INF
                for mask, entry in enumerate(self.own[k]):
                    if entry is None:
                        continue
                    holding, q = entry
                    score, gap, vehicles, shortfall = holding, INF, [], 0
                    for p in range(H):
                        if not mask >> p & 1:
                            vehicles.append(None)
                            continue
                        options = []
                        for v in range(V):
                            c = insertion[k, p, v][0]
                            if c == INF:
                                continue
                            over = max(0, load[p][v] + q[p] - prob.capacities[v])
                            options.append((c + penalty * over, v))
                        if not options:
                            score = INF
                            break
                        options.sort()
                        score += options[0][0]
                        vehicles.append(options[0][1])
                        if len(options) > 1:
                            gap = min(gap, options[1][0] - options[0][0])
                    if score == INF:
                        continue
                    running = 0
                    for p in range(H):
                        running += q[p]
                        shortfall += max(0, running - supply[p])
                    score += penalty * shortfall
                    if noise:
                        score += noise_scale * rng.uniform(-1., 1.)
                    for value in (score, score + gap):
                        if value < best[0]:
                            best, second = (value, (mask, vehicles, q)), min(second, best[0])
                        elif value < second:
                            second = value
                if best[1] is None:
                    return None
                choice.append((-(second - best[0]), best[0], k, best[1]))
            choice.sort(key=lambda item: item[:3])
            _, _, k, (mask, vehicles, q) = choice[0]
            for p in range(H):
                v = vehicles[p]
                if v is None:
                    continue
                routes[p][v].insert(insertion[k, p, v][1], k)
                load[p][v] += q[p]
            supply = [s - sum(q[:p + 1]) for p, s in enumerate(supply)]
            remaining.remove(k)
        return routes

    def evaluate(self, routes, deadline):
        prob = self.prob
        completion = [[prob.clock.completion(r) for r in period] for period in routes]
        if any(c == INF for period in completion for c in period):
            return None
        found = prob.quantities([[set(r) for r in period] for period in routes], deadline)
        if found is None:
            return None
        q, holding = found
        return Plan(routes, q, completion, holding)


def reinsertion(physical, state, capacities, block, seconds=6.0, *, seed=0, first_improvement=False,
                prob=None):
    """Run control C within one wall-clock budget; mirror the fields of ``repair``."""
    started = perf_counter()
    deadline = started + seconds
    capacities = tuple(capacities)
    if prob is None:
        prob = Problem(physical, capacities)
    setup = perf_counter() - started
    retained = verify_fleet(physical, state, capacities)
    base = prob.plan_from(retained)
    incumbent = prob.cost(base)
    method = Reinsertion(prob, base, block)
    rng = random.Random(seed)
    answer = {"control": "regret_reinsertion_lp", "block": sorted(block), "setup_seconds": setup,
              "retained": retained, "improved": False, "attempts": 0, "infeasible_constructions": 0,
              "first": None, "first_improvement_seconds": None, "trace": []}
    best = incumbent
    attempt = 0
    try:
        while perf_counter() < deadline:
            multiplier, noise = attempt_setting(attempt)
            routes = method.construct(rng, multiplier, noise)
            attempt += 1
            plan = method.evaluate(routes, deadline) if routes is not None else None
            now = perf_counter() - started
            cost = prob.cost(plan) if plan is not None else None
            if attempt == 1:
                answer["first"] = {"seconds": now, "feasible": plan is not None,
                                   "cost": str(prob.exact(cost)) if cost is not None else None}
            if plan is None:
                answer["infeasible_constructions"] += 1
                continue
            if cost < best:
                candidate = verify_fleet(physical, prob.state(plan), capacities)
                if Fraction(candidate["exact_feasible_objective"]) != prob.exact(cost):
                    raise ValueError("Reinsertion cost differs from the verifier")
                if not verify_neighbourhood(retained, candidate, block):
                    raise ValueError("Reinsertion left the declared neighbourhood")
                now = perf_counter() - started
                if now > seconds:
                    break
                best = cost
                answer.update(retained=candidate, improved=True)
                answer["trace"].append([now, candidate["exact_feasible_objective"]])
                if answer["first_improvement_seconds"] is None:
                    answer["first_improvement_seconds"] = now
                    if first_improvement:
                        break
    except Timeout:
        pass
    answer["attempts"] = attempt
    answer["wall_seconds"] = perf_counter() - started
    return answer


def best_at(answer, start_cost, t):
    """Verified best cost of a reinsertion answer at elapsed time t."""
    value = Fraction(start_cost)
    for moment, cost in answer["trace"]:
        if moment <= t:
            value = Fraction(cost)
    return value
