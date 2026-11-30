"""Tiny exact oracles for conditional FIFO fleet repair."""

from fractions import Fraction
from functools import cache
from itertools import permutations, product
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE))

from fleet_repair import repair
from validate_v10_reference import parse_instance


def fixture(locations, demand, capacities, *, time_dependent=False):
    """Construct a tiny integral instance through the original file format."""
    n, horizon = len(locations), len(demand)
    bins, step = (5, 8) if time_dependent else (1, 40)
    supply = sum(map(sum, demand))
    rows = [
        f"{n + 1} {horizon} {sum(capacities)} {bins} {step} {bins * step}",
        " ".join(["0", str(supply), *(["0"] * horizon), "0"]),
    ]
    for customer in range(n):
        yearly = [demand[p][customer] for p in range(horizon)]
        fields = [customer + 1, 0, sum(yearly), 0, *yearly, "0.25", 0]
        rows.append(" ".join(map(str, fields)))
    for origin, x in enumerate((0, *locations)):
        for target, y in enumerate((0, *locations)):
            base = abs(x - y)
            raw = [base] * bins
            if time_dependent and origin != target:
                raw[0] += 5
                raw[2] += 3
            rows.append(" ".join(map(str, raw)))
    return parse_instance("\n".join(rows).encode())


def completion(physical, order):
    """Evaluate all future departure boundaries directly on each tiny arc."""
    if not order:
        return 0
    nodes = (0, *(i + 1 for i in order), 0)
    time = 0
    for origin, target in zip(nodes, nodes[1:]):
        bucket = time // physical["step"]
        if bucket >= physical["M"]:
            return None
        raw = physical["travel"][origin * physical["nodes"] + target]
        arrivals = [time + raw[bucket]]
        arrivals.extend(b * physical["step"] + raw[b] for b in range(bucket + 1, len(raw)))
        time = min(arrivals) + (physical["service"][target - 1] if target else 0)
    return time if time <= physical["deadline"] else None


def enumerate_period(physical, start, capacities, block, period, arm):
    incumbent = start["routes"][period]
    incumbent_vehicle = {c: v for v, route in enumerate(incumbent) for c in route}
    outside = [tuple(c for c in route if c not in block) for route in incumbent]
    fixed_vehicle = {}
    for day in start["routes"]:
        for vehicle, route in enumerate(day):
            for customer in route:
                fixed_vehicle.setdefault(customer, vehicle)
    fixed_vehicle.update(incumbent_vehicle)

    @cache
    def best_order_cost(chain, inserted):
        feasible = []
        for route in permutations(chain + inserted):
            if tuple(c for c in route if c not in block) != chain:
                continue
            result = completion(physical, route)
            if result is not None:
                feasible.append(result)
        return min(feasible, default=None)

    for choices in product(range(-1, len(capacities)), repeat=len(block)):
        assignments = dict(zip(block, choices))
        moves = []
        if arm == "fixed_exact":
            if any(v >= 0 and v != fixed_vehicle.get(c, 0) for c, v in assignments.items()):
                continue
        elif arm == "swap_exact":
            if any((v >= 0) != (c in incumbent_vehicle) for c, v in assignments.items()):
                continue
            moves = [(incumbent_vehicle[c], v) for c, v in assignments.items()
                     if v >= 0 and v != incumbent_vehicle[c]]
            if len(moves) > 2 or (len(moves) == 2 and moves[0] != moves[1][::-1]):
                continue
        costs = []
        for v, chain in enumerate(outside):
            items = tuple(c for c in block if assignments[c] == v)
            costs.append(best_order_cost(chain, items))
        if None not in costs:
            full_assignment = [assignments.get(c, incumbent_vehicle.get(c, -1))
                               for c in range(physical["n"])]
            yield full_assignment, sum(costs), bool(moves)


def exhaustive_cost(physical, start, capacities, block, arm="joint_exact"):
    """Enumerate route permutations, vehicle assignments and integer shelf replenishments."""
    options = [list(enumerate_period(physical, start, capacities, block, p, arm))
               for p in range(physical["H"])]

    @cache
    def best_suffix(period, stocks, depot, used_transfer):
        if period == physical["H"]:
            return Fraction(0)
        best = None
        available = depot + physical["production"][period]
        demand = physical["demand"][period]
        for assignment, routing, transfer in options[period]:
            if used_transfer and transfer:
                continue
            quantity_ranges = []
            for c, vehicle in enumerate(assignment):
                lower = max(0, demand[c] + physical["minimum"][c] - stocks[c])
                upper = physical["maximum"][c] - stocks[c] if vehicle >= 0 else 0
                quantity_ranges.append(range(lower, upper + 1))
            for quantities in product(*quantity_ranges):
                if sum(quantities) > available:
                    continue
                loads = [sum(q for q, v in zip(quantities, assignment) if v == k)
                         for k in range(len(capacities))]
                if any(load > cap for load, cap in zip(loads, capacities)):
                    continue
                end_stocks = tuple(s + q - d for s, q, d in zip(stocks, quantities, demand))
                end_depot = available - sum(quantities)
                suffix = best_suffix(period + 1, end_stocks, end_depot, used_transfer or transfer)
                if suffix is None:
                    continue
                holding = sum(h * s for h, s in zip(physical["holding"], (end_depot, *end_stocks)))
                value = routing + holding + suffix
                if best is None or value < best:
                    best = value
        return best

    return best_suffix(0, tuple(physical["initial"]), physical["supplier_initial"], False)


def run_repair(physical, start, capacities, block, **options):
    return repair(physical, start, capacities, block, **options)


def retained_cost(result):
    return Fraction(result["retained"]["exact_feasible_objective"])


class FleetRepairTest(unittest.TestCase):
    def assert_optimal_repair(self, physical, start, capacities, block, arm="joint_exact"):
        expected = exhaustive_cost(physical, start, capacities, block, arm)
        result = run_repair(physical, start, capacities, block, arm=arm)
        self.assertTrue(result["eligible_candidate"], result["status"])
        self.assertTrue(result["conditional_optimum"], result["status"])
        self.assertEqual(retained_cost(result), expected)
        return result

    def test_should_exchange_two_customers_when_both_vehicles_are_full(self):
        capacities, block = (2, 2), [1, 3]
        physical = fixture([1, -2, -1, 2], [[1] * 4], capacities)
        start = {"routes": [[[0, 1], [2, 3]]], "quantities": [[1] * 4]}

        fixed = self.assert_optimal_repair(physical, start, capacities, block, "fixed_exact")
        self.assertEqual(retained_cost(fixed), 12)
        for arm in ("swap_exact", "joint_exact"):
            with self.subTest(arm=arm):
                result = self.assert_optimal_repair(physical, start, capacities, block, arm)
                self.assertEqual(retained_cost(result), 8)
                self.assertEqual([set(r) for r in result["retained"]["routes"][0]], [{0, 3}, {2, 1}])

    def test_should_coordinate_visit_period_vehicle_and_quantity_under_fifo(self):
        capacities, block = (3, 3), [1]
        physical = fixture([-2, 3, 2], [[1] * 3] * 2, capacities, time_dependent=True)
        start = {"routes": [[[0, 1], [2]], [[0, 1], [2]]], "quantities": [[1] * 3] * 2}

        joint = self.assert_optimal_repair(physical, start, capacities, block)
        retained = joint["retained"]
        self.assertIn(1, retained["routes"][0][1])
        self.assertTrue(all(1 not in route for route in retained["routes"][1]))
        self.assertEqual([q[1] for q in retained["quantities"]], [2, 0])

        fixed = self.assert_optimal_repair(physical, start, capacities, block, "fixed_exact")
        single_swap = self.assert_optimal_repair(physical, start, capacities, block, "swap_exact")
        self.assertLess(retained_cost(joint), retained_cost(fixed))
        self.assertLess(retained_cost(joint), retained_cost(single_swap))

    def test_should_match_exhaustive_repair_when_only_one_vehicle_is_available(self):
        capacities, block = (4,), [0, 1]
        physical = fixture([1, 2], [[1, 1], [1, 1]], capacities)
        start = {"routes": [[[0, 1]], [[0, 1]]], "quantities": [[1, 1], [1, 1]]}

        result = self.assert_optimal_repair(physical, start, capacities, block)
        self.assertEqual(retained_cost(result), Fraction(9, 2))
        self.assertEqual(result["retained"]["quantities"], [[2, 2], [0, 0]])

    def test_should_respect_each_vehicle_capacity_and_scope_greedy_evidence(self):
        capacities, block = (3, 1), [1, 3]
        physical = fixture([1, -2, 3, 2], [[1] * 4], capacities)
        start = {"routes": [[[0, 1, 2], [3]]], "quantities": [[1] * 4]}

        exact = self.assert_optimal_repair(physical, start, capacities, block)
        greedy = run_repair(physical, start, capacities, block, arm="joint_greedy")
        self.assertTrue(greedy["eligible_candidate"], greedy["status"])
        self.assertFalse(greedy["conditional_optimum"])
        self.assertLessEqual(retained_cost(exact), retained_cost(greedy))
        self.assertEqual([len(route) for route in exact["retained"]["routes"][0]], [3, 1])

    def test_should_reject_infeasible_incumbents(self):
        capacities = (2, 2)
        physical = fixture([1, -2, -1, 2], [[1] * 4], capacities)
        for routes in ([[0, 1, 3], [2]], [[0, 1], [1, 2, 3]]):
            with self.subTest(routes=routes), self.assertRaises(ValueError):
                run_repair(physical, {"routes": [routes], "quantities": [[1] * 4]}, capacities, [1, 3])

    def test_should_keep_verified_incumbent_when_budget_expires(self):
        capacities = (2, 2)
        physical = fixture([1, -2, -1, 2], [[1] * 4], capacities)
        start = {"routes": [[[0, 1], [2, 3]]], "quantities": [[1] * 4]}
        result = run_repair(physical, start, capacities, [1, 3], seconds=1e-12)

        self.assertFalse(result["conditional_optimum"])
        self.assertFalse(result["eligible_candidate"])
        self.assertEqual(result["retained"]["routes"], start["routes"])
        self.assertEqual(retained_cost(result), 12)


if __name__ == "__main__":
    unittest.main()
