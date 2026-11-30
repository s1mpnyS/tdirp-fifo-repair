"""Conditional FIFO repair with independent vehicle clocks and shared stocks."""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

CODE = Path(__file__).resolve().parents[2]
for directory in (CODE, CODE / "research_artifacts" / "tdirp_v17"):
    sys.path.insert(0, str(directory))

from tdirp_v11.profiles import DECODERS, FifoNetwork, ProfileInterrupted, build_profiles, customers
from model_probe import Instance
from root_lp_probe import LP
from schedule_repair import MILP_OPTIONS
from valued_repair import OBJECTIVE_MATCH_TOLERANCE, eligible_masks

from fleet_verify import fixed_vehicles, verify_fleet, verify_neighbourhood


ARMS = ("fixed_exact", "swap_exact", "joint_exact", "joint_greedy")


def scientific_instance(physical, name):
    """Build the original decoder's input from the independently parsed bytes."""
    n, H, M = physical["n"], physical["H"], physical["M"]
    return Instance(
        name, n, H, physical["Q"], M, physical["step"], physical["deadline"],
        physical["supplier_initial"], np.array(physical["production"]),
        float(physical["holding"][0]), np.array(physical["initial"]),
        np.array(physical["maximum"]), np.array(physical["minimum"]),
        np.array(physical["demand"]), np.array(physical["holding"][1:], dtype=float),
        np.array(physical["service"]),
        np.asarray(physical["travel"], dtype=np.float64).reshape(n + 1, n + 1, M),
    )


def inventory_model(i, capacities, allowed):
    """Shared inventory balances with independent per-vehicle supply capacities."""
    lp = LP()
    quantities = [
        [{k: lp.var(hi=float(i.maximum[k])) for k in sorted(route)} for route in period]
        for period in allowed
    ]
    depot = [lp.var(c=float(i.supplier_holding)) for _ in range(i.horizon)]
    stocks = [
        [lp.var(c=float(i.holding[k]), lo=float(i.minimum[k])) for k in range(i.n)]
        for _ in range(i.horizon)
    ]
    for p, period in enumerate(quantities):
        by_customer = [[] for _ in range(i.n)]
        supplier = {depot[p]: 1.}
        for v, route in enumerate(period):
            lp.leq(dict.fromkeys(route.values(), 1.), capacities[v])
            for k, q in route.items():
                by_customer[k].append(q)
                supplier[q] = 1.
        if p:
            supplier[depot[p - 1]] = -1.
        lp.equality(supplier, float(i.production[p] + (i.supplier_initial if not p else 0)))
        for k, stock in enumerate(stocks[p]):
            delivered = dict.fromkeys(by_customer[k], 1.)
            balance = {stock: 1., **dict.fromkeys(by_customer[k], -1.)}
            initial = float(i.initial[k]) if not p else 0.
            if p:
                delivered[stocks[p - 1][k]] = 1.
                balance[stocks[p - 1][k]] = -1.
            lp.leq(delivered, float(i.maximum[k]) - initial)
            lp.equality(balance, initial - float(i.demand[p, k]))
    return lp, quantities


def build_master(i, capacities, routes, block, tables, arm):
    """The profile choice is per vehicle; visit exclusivity is shared."""
    block_set = set(block)
    allowed = [[set(route) | block_set for route in period] for period in routes]
    lp, quantities = inventory_model(i, capacities, allowed)
    shifts, columns, binary = [], [], []
    fixed = fixed_vehicles(routes, block) if arm == "fixed_exact" else None
    for p, period in enumerate(routes):
        period_columns, visits = [], []
        for v, route in enumerate(period):
            table = tables[p][v]
            cols = {mask: lp.var(c=float(table["values"][mask]))
                    for mask in eligible_masks(table, i.deadline)}
            if not cols:
                raise ValueError("No profile for an incumbent vehicle-period")
            lp.equality(dict.fromkeys(cols.values(), 1.), 1.)
            period_columns.append(cols)
            indicators = {}
            for j, k in enumerate(block):
                upper = float(fixed is None or fixed[p][k] == v)
                y = lp.var(hi=upper)
                binary.append(y)
                indicators[k] = y
                row = {col: 1. for mask, col in cols.items() if mask & (1 << j)}
                row[y] = -1.
                lp.equality(row, 0.)
                lp.leq({quantities[p][v][k]: 1., y: -float(i.maximum[k])}, 0.)
            visits.append(indicators)

        for k in block:
            row = {indicators[k]: 1. for indicators in visits}
            if arm == "swap_exact":
                lp.equality(row, float(any(k in route for route in period)))
            else:
                lp.leq(row, 1.)
        if arm == "swap_exact" and len(capacities) == 2:
            active = lp.var(hi=1.)
            binary.append(active)
            shifts.append(active)
            for v, route in enumerate(period):
                moved = {visits[1 - v][k]: 1. for k in route if k in block_set}
                moved[active] = -1.
                lp.leq(moved, 0.)
        columns.append(period_columns)
    if shifts:
        lp.leq(dict.fromkeys(shifts, 1.), 1.)
    integer = np.zeros(len(lp.c), dtype=np.uint8)
    integer[binary] = 1
    return lp, integer, columns


def bounds(lp):
    lower, upper = zip(*lp.bounds)
    return Bounds(lower, [np.inf if ub is None else ub for ub in upper])


def recover_quantities(i, capacities, routes, deadline):
    """Solve the integral network-flow recourse for fixed vehicle assignments."""
    lp, quantities = inventory_model(i, capacities, routes)
    equalities, inequalities = lp.sparse(lp.eq), lp.sparse(lp.ub)
    seconds = deadline - perf_counter()
    if seconds <= 0:
        return None, 1
    result = linprog(
        lp.c, A_eq=equalities, b_eq=lp.eb, A_ub=inequalities, b_ub=lp.ubrhs,
        bounds=lp.bounds, method="highs-ds",
        options={"time_limit": seconds, "threads": 1, "primal_feasibility_tolerance": 1e-8,
                 "dual_feasibility_tolerance": 1e-8},
    )
    if result.status != 0:
        return None, int(result.status)
    recovered = [[0.] * i.n for _ in routes]
    for p, period in enumerate(quantities):
        for route in period:
            for k, q in route.items():
                recovered[p][k] = float(result.x[q])
    return recovered, 0


def repair(physical, state, capacities, block, seconds=6.0, *, arm="joint_exact"):
    """Verify the retained result and scope all numerical certificates to this call.

    The solver and verifier use the same parsed physical input. The full
    operation, including verification, shares one wall-clock budget.
    """
    started = perf_counter()
    if arm not in ARMS or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("A supported arm and positive finite budget are required")
    block = customers(block, physical["n"], "block")
    if len(block) > 10:
        raise ValueError("Block size exceeds 10")
    deadline = started + seconds
    capacities = tuple(capacities)
    retained = verify_fleet(physical, state, capacities)
    routes = retained["routes"]
    incumbent_cost = Fraction(retained["exact_feasible_objective"])
    decoder = DECODERS[2] if arm == "joint_greedy" else DECODERS[0]
    answer = {
        "arm": arm, "decoder": decoder, "block": block, "candidate": None, "retained": retained,
        "improved": False, "conditional_optimum": False, "eligible_candidate": False,
        "solver_status": None, "profile_counts": None, "recourse_status": None,
        "phase_seconds": {"input_verification": perf_counter() - started},
    }

    def finish(status, candidate=None, certified=False):
        end = perf_counter()
        late = end >= deadline or status.endswith("_deadline")
        internal_limit = answer["recourse_status"] == 1 or (
            answer["solver_status"] == 1 and "time limit" in answer["solver_message"].lower()
        )
        answer.update(status=status if not late else "deadline", reason=status,
                      wall_seconds=end - started, timed_out=late or internal_limit)
        if candidate is not None and not late:
            better = Fraction(candidate["exact_feasible_objective"]) < incumbent_cost
            answer.update(candidate=candidate, eligible_candidate=True, conditional_optimum=bool(certified),
                          retained=candidate if better else retained, improved=better)
        return answer

    if perf_counter() >= deadline:
        return finish("input_verification_deadline")
    phase = perf_counter()
    instance = scientific_instance(physical, "fleet")
    net = FifoNetwork(instance)
    block_set = set(block)
    try:
        tables = [[build_profiles(instance, [k for k in route if k not in block_set],
                                  block, decoder, net, route, deadline=deadline)
                   for route in period] for period in routes]
    except ProfileInterrupted:
        answer["phase_seconds"]["profiles"] = perf_counter() - phase
        return finish("profile_deadline")
    answer["phase_seconds"]["profiles"] = perf_counter() - phase

    phase = perf_counter()
    lp, integer, columns = build_master(instance, capacities, routes, block, tables, arm)
    constraints = [
        LinearConstraint(lp.sparse(lp.eq), lp.eb, lp.eb),
        LinearConstraint(lp.sparse(lp.ub), -np.inf, lp.ubrhs),
    ]
    variable_bounds = bounds(lp)
    answer["phase_seconds"]["master_build"] = perf_counter() - phase
    answer["profile_counts"] = [[len(cols) for cols in period] for period in columns]
    phase = perf_counter()
    if phase >= deadline:
        return finish("master_build_deadline")
    result = milp(lp.c, integrality=integer, bounds=variable_bounds, constraints=constraints,
                  options={"time_limit": deadline - phase, **MILP_OPTIONS})
    answer["phase_seconds"]["master_solve"] = perf_counter() - phase
    answer["solver_status"] = int(result.status)
    answer["solver_message"] = str(result.message)
    if perf_counter() >= deadline:
        return finish("master_solve_deadline")
    if result.x is None:
        return finish("master_no_candidate")

    phase = perf_counter()
    chosen_routes = []
    for p, period in enumerate(columns):
        chosen_period = []
        for v, cols in enumerate(period):
            mask = max(cols, key=lambda m: result.x[cols[m]])
            if abs(result.x[cols[mask]] - 1.) > 1e-6:
                return finish("fractional_profile_choice")
            chosen_period.append(tables[p][v]["routes"][mask])
        chosen_routes.append(chosen_period)
    if perf_counter() >= deadline:
        return finish("route_recovery_deadline")
    quantities, recourse_status = recover_quantities(instance, capacities, chosen_routes, deadline)
    answer["phase_seconds"]["recourse"] = perf_counter() - phase
    answer["recourse_status"] = recourse_status
    if perf_counter() >= deadline:
        return finish("recourse_deadline")
    if quantities is None:
        return finish("recourse_no_candidate")

    phase = perf_counter()
    try:
        candidate = verify_fleet(physical, {"routes": chosen_routes, "quantities": quantities}, capacities)
        if not verify_neighbourhood(retained, candidate, block,
                                    fixed_assignment=arm == "fixed_exact",
                                    single_exchange=arm == "swap_exact"):
            raise ValueError("Candidate is outside the declared neighbourhood")
    except ValueError as error:
        answer["verification_error"] = str(error)
        answer["phase_seconds"]["candidate_verification"] = perf_counter() - phase
        return finish("candidate_rejected")
    answer["phase_seconds"]["candidate_verification"] = perf_counter() - phase
    cost = Fraction(candidate["exact_feasible_objective"])
    objective = result.fun
    match = (objective is not None and math.isfinite(objective)
             and abs(float(cost) - objective) <= OBJECTIVE_MATCH_TOLERANCE)
    answer["solver_objective"] = float(objective) if objective is not None and math.isfinite(objective) else None
    certified = decoder == DECODERS[0] and result.status == 0 and cost <= incumbent_cost and match
    return finish("verified_candidate", candidate, certified)
