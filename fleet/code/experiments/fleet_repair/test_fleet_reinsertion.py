"""Oracles for control C (regret reinsertion with LP recourse)."""

from fractions import Fraction
from itertools import product
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

from fleet_ils import Problem
from fleet_reinsertion import attempt_setting, own_schedules, reinsertion
from fleet_verify import verify_fleet, verify_neighbourhood
from test_fleet_ils import CAPACITIES, instance, start_state


def brute_own(physical, rates, k, mask):
    """Least net holding over all integral deliveries on the visit periods of mask."""
    H = physical["H"]
    top, low = physical["maximum"][k], physical["minimum"][k]
    visits = [p for p in range(H) if mask >> p & 1]
    best = None
    for amounts in product(range(top + 1), repeat=len(visits)):
        q = [0] * H
        for p, a in zip(visits, amounts):
            q[p] = a
        stock, cost, cumulative, ok = physical["initial"][k], 0, 0, True
        for p in range(H):
            if stock + q[p] > top:
                ok = False
                break
            stock += q[p] - physical["demand"][p][k]
            cumulative += q[p]
            if stock < low:
                ok = False
                break
            cost += rates[k + 1] * stock - rates[0] * cumulative
        if ok and (best is None or cost < best):
            best = cost
    return best


class ReinsertionTest(unittest.TestCase):
    def test_own_schedule_should_match_brute_force_net_holding(self):
        physical = instance()
        prob = Problem(physical, CAPACITIES)
        for k in range(physical["n"]):
            table = own_schedules(prob, k)
            for mask in range(1 << physical["H"]):
                expected = brute_own(physical, prob.rate, k, mask)
                entry = table[mask]
                with self.subTest(k=k, mask=mask):
                    self.assertEqual(None if entry is None else entry[0], expected)

    def test_attempt_schedule_should_be_fixed(self):
        self.assertEqual(attempt_setting(0), (1, 0.0))
        self.assertEqual([attempt_setting(a) for a in (1, 2, 3, 4)], [(1, 0.0), (10, 0.0), (100, 0.0), (1, 0.25)])

    def test_reinsertion_should_return_verified_neighbour_within_budget(self):
        physical = instance()
        start = verify_fleet(physical, start_state(physical), CAPACITIES)
        for block in ([0, 1, 3], [2, 4, 5, 6], [0, 6]):
            with self.subTest(block=block):
                result = reinsertion(physical, start, CAPACITIES, block, 1.0, seed=3)
                self.assertLessEqual(result["wall_seconds"], 1.0 + 0.3)
                retained = verify_fleet(physical, result["retained"], CAPACITIES)
                self.assertTrue(verify_neighbourhood(start, retained, block))
                self.assertLessEqual(Fraction(retained["exact_feasible_objective"]),
                                     Fraction(start["exact_feasible_objective"]))
                self.assertGreater(result["attempts"], 1)


if __name__ == "__main__":
    unittest.main()
