"""Independent oracles for the FIFO ILS baseline and its repair arms."""

from fractions import Fraction
import random
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from fleet_ils import ARMS, Clock, Problem, certify, solve
from fleet_repair import recover_quantities, scientific_instance
from fleet_verify import verify_fleet
from test_fleet_repair import completion, fixture
from validate_v10_reference import arrival


CAPACITIES = (5, 5)
LOCATIONS = [3, -4, 2, -1, 5, -3, 1]
DEMAND = [[1, 1, 0, 1, 1, 0, 1], [1, 0, 1, 1, 0, 1, 1], [0, 1, 1, 1, 1, 1, 0]]


def instance():
    return fixture(LOCATIONS, DEMAND, CAPACITIES, time_dependent=True)


def start_state(physical):
    """Deliver exactly each period's demand with an alternating vehicle split."""
    routes = []
    for demand in DEMAND:
        active = [k for k, d in enumerate(demand) if d]
        routes.append([active[0::2], active[1::2]])
    return {"routes": routes, "quantities": [list(d) for d in DEMAND]}


def cost_or_none(physical, state):
    try:
        return Fraction(verify_fleet(physical, state, CAPACITIES)["exact_feasible_objective"])
    except ValueError:
        return None


def routing_neighbours(routes):
    """Relocate, swap, 2-opt* and 2-opt neighbours of one period, built by list operations."""
    V = len(routes)
    for a in range(V):
        for i, k in enumerate(routes[a]):
            rest = routes[a][:i] + routes[a][i + 1:]
            for b in range(V):
                target = rest if b == a else routes[b]
                for j in range(len(target) + 1):
                    new = [list(r) for r in routes]
                    new[a] = list(rest)
                    new[b] = target[:j] + [k] + target[j:]
                    yield new
    for a in range(V):
        for b in range(a, V):
            for i in range(len(routes[a])):
                for j in range(len(routes[b])):
                    if a == b and j <= i:
                        continue
                    new = [list(r) for r in routes]
                    new[a][i], new[b][j] = routes[b][j], routes[a][i]
                    yield new
    if V == 2:
        A, B = routes
        for i in range(len(A) + 1):
            for j in range(len(B) + 1):
                yield [A[:i] + B[j:], B[:j] + A[i:]]
    for a in range(V):
        A = routes[a]
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                new = [list(r) for r in routes]
                new[a] = A[:i] + A[i:j + 1][::-1] + A[j + 1:]
                yield new


def cheapest_insertion(physical, route, k):
    best = None
    for j in range(len(route) + 1):
        value = completion(physical, route[:j] + [k] + route[j:])
        if value is not None and (best is None or value < best[0]):
            best = (value, j)
    return None if best is None else route[:best[1]] + [k] + route[best[1]:]


def visit_neighbours(physical, routes):
    H, n = len(routes), physical["n"]
    for k in range(n):
        visits = [p for p in range(H) if any(k in r for r in routes[p])]
        free = [p for p in range(H) if p not in visits]
        sources = [None] + visits
        for source in sources:
            base = [[list(r) for r in period] for period in routes]
            if source is not None:
                for r in base[source]:
                    if k in r:
                        r.remove(k)
                yield [[list(r) for r in period] for period in base]
            for p in free:
                for v in range(len(CAPACITIES)):
                    inserted = cheapest_insertion(physical, base[p][v], k)
                    if inserted is None:
                        continue
                    new = [[list(r) for r in period] for period in base]
                    new[p][v] = inserted
                    yield new


class FleetIlsTest(unittest.TestCase):
    def test_clock_should_match_the_literal_verifier_transform(self):
        physical = instance()
        clock = Clock(physical)
        horizon = physical["M"] * physical["step"]
        for u in range(physical["nodes"]):
            for v in range(physical["nodes"]):
                for t in range(horizon):
                    self.assertEqual(clock.arrive(u, v, t), arrival(physical, u, v, t), (u, v, t))

    def test_persistent_quantity_model_should_match_the_reference_model(self):
        physical = instance()
        problem = Problem(physical, CAPACITIES)
        rng = random.Random(5)
        for _ in range(200):
            allowed = [[set(rng.sample(range(physical["n"]), rng.randrange(0, 5))) for _ in CAPACITIES]
                       for _ in range(physical["H"])]
            for period in allowed:
                period[1] -= period[0]
            found = problem.quantities(allowed, float("inf"))
            reference, status = recover_quantities(scientific_instance(physical, "x"), CAPACITIES, allowed,
                                                   float("inf"))
            if reference is None:
                self.assertIsNone(found)
                continue
            self.assertIsNotNone(found)
            self.assertEqual(found[1], problem.holding_of([[int(round(x)) for x in q] for q in reference]))

    def test_certified_local_optimum_should_have_no_improving_neighbour(self):
        physical = instance()
        result = certify(physical, start_state(physical), CAPACITIES, 60.)
        self.assertTrue(result["converged"])
        state = result["state"]
        best = Fraction(result["cost_after"])
        self.assertLess(best, cost_or_none(physical, start_state(physical)))
        inv = scientific_instance(physical, "x")
        checked = 0
        for p, period in enumerate(state["routes"]):
            for neighbour in routing_neighbours(period):
                routes = [list(map(list, x)) for x in state["routes"]]
                routes[p] = neighbour
                value = cost_or_none(physical, {"routes": routes, "quantities": state["quantities"]})
                checked += 1
                if value is not None:
                    self.assertGreaterEqual(value, best, ("routing", p, neighbour))
        quantities, status = recover_quantities(inv, CAPACITIES, state["routes"], float("inf"))
        self.assertEqual(cost_or_none(physical, {"routes": state["routes"], "quantities": quantities}), best)
        for routes in visit_neighbours(physical, state["routes"]):
            quantities, status = recover_quantities(inv, CAPACITIES, routes, float("inf"))
            checked += 1
            if quantities is not None:
                value = cost_or_none(physical, {"routes": routes, "quantities": quantities})
                if value is not None:
                    self.assertGreaterEqual(value, best, ("visit", routes))
        self.assertGreater(checked, 100)

    def test_certificate_flag_should_describe_the_reported_best_plan(self):
        physical = instance()
        for budget in (0.05, 0.2, 0.5, 1.0):
            for seed in range(4):
                with self.subTest(budget=budget, seed=seed):
                    result = solve(physical, start_state(physical), CAPACITIES, budget, arm="ils", seed=seed)
                    again = certify(physical, result["best"], CAPACITIES, 60., seed=seed)
                    if result["best_is_certified_local_optimum"]:
                        self.assertTrue(again["converged"])
                        self.assertFalse(again["changed"])

    def test_fallback_should_follow_a_failed_control_on_the_same_state_and_block(self):
        physical = instance()
        result = solve(physical, start_state(physical), CAPACITIES, 2.0, arm="ils_c_joint_greedy", seed=1)
        calls = result["repairs"]
        self.assertTrue(calls)
        for i, call in enumerate(calls):
            if call["operator"] == "joint_greedy":
                previous = calls[i - 1]
                self.assertTrue(call["fallback"])
                self.assertEqual(previous["operator"], "C")
                self.assertFalse(previous["improved"])
                self.assertEqual((previous["block"], previous["input"]), (call["block"], call["input"]))
            else:
                self.assertEqual(call["operator"], "C")
                self.assertLessEqual(call["seconds"], 1.0)

    def test_every_arm_should_return_a_verified_plan_within_budget(self):
        physical = instance()
        for arm in ARMS:
            with self.subTest(arm=arm):
                result = solve(physical, start_state(physical), CAPACITIES, 1.5, arm=arm, seed=3)
                self.assertLessEqual(result["wall_seconds"], 1.5 + 0.5)
                self.assertEqual(cost_or_none(physical, result["best"]), Fraction(result["best_cost"]))
                self.assertLessEqual(Fraction(result["best_cost"]), Fraction(result["start_cost"]))
                costs = [Fraction(cost) for _, cost in result["trace"]]
                self.assertEqual(costs, sorted(costs, reverse=True))
                self.assertTrue(all(moment <= 1.5 for moment, _ in result["trace"]))
                if result["best_is_certified_local_optimum"]:
                    again = certify(physical, result["best"], CAPACITIES, 60.)
                    self.assertTrue(again["converged"])
                    self.assertFalse(again["changed"])
                if arm == "ils":
                    self.assertEqual(result["repairs"], [])
                else:
                    self.assertTrue(result["repairs"])
                    for call in result["repairs"]:
                        self.assertEqual(cost_or_none(physical, call["input"]), Fraction(call["cost_before"]))
                        self.assertLessEqual(Fraction(call["cost_after"]), Fraction(call["cost_before"]))


if __name__ == "__main__":
    unittest.main()
