"""Literal feasibility and cost checks for fleet repair, independent of the solver."""

from fractions import Fraction

from validate_v10_reference import arrival, close, finite, require


def verify_fleet(physical, state, capacities):
    """Replay all routes from time zero and check shared inventory exactly."""
    require(len(capacities) in (1, 2)
            and all(type(capacity) is int and capacity > 0 for capacity in capacities),
            "Expected one or two positive integral vehicle capacities")
    routes, deliveries = state["routes"], state["quantities"]
    horizon, n = physical["H"], physical["n"]
    require(isinstance(routes, list) and isinstance(deliveries, list)
            and len(routes) == len(deliveries) == horizon, "Incomplete fleet horizon")
    stock = list(physical["initial"])
    supplier = physical["supplier_initial"]
    holding, completion = Fraction(0), 0
    all_returns, recovered = [], []
    for p, (period_routes, period_deliveries) in enumerate(zip(routes, deliveries)):
        require(isinstance(period_routes, list) and len(period_routes) == len(capacities),
                "Wrong fleet width")
        require(isinstance(period_deliveries, list) and len(period_deliveries) == n,
                "Wrong quantity width")
        require(all(finite(q) and abs(q - round(q)) <= 1e-6 for q in period_deliveries),
                "Nonintegral or nonfinite delivery")
        quantities = [int(round(q)) for q in period_deliveries]
        require(all(q >= 0 for q in quantities), "Negative delivery")
        served, returns = set(), []
        for route, capacity in zip(period_routes, capacities):
            require(isinstance(route, list)
                    and all(type(k) is int and 0 <= k < n for k in route)
                    and len(set(route)) == len(route), "Invalid elementary route")
            require(served.isdisjoint(route), "Customer visited by multiple vehicles in one period")
            served.update(route)
            require(sum(quantities[k] for k in route) <= capacity, "Vehicle capacity exceeded")
            now, previous = 0, 0
            for customer in route:
                now = arrival(physical, previous, customer + 1, now) + physical["service"][customer]
                previous = customer + 1
            returned = arrival(physical, previous, 0, now) if route else 0
            require(returned <= physical["deadline"], "Return cutoff violation")
            returns.append(returned)
        require(all(not q or k in served for k, q in enumerate(quantities)),
                "Delivery without a visit")
        stocked = [s + q for s, q in zip(stock, quantities)]
        require(all(s <= u for s, u in zip(stocked, physical["maximum"])),
                "Maximum-level pre-demand storage violation")
        stock = [s - d for s, d in zip(stocked, physical["demand"][p])]
        supplier += physical["production"][p] - sum(quantities)
        require(supplier >= 0 and all(s >= lo for s, lo in zip(stock, physical["minimum"])),
                "Supplier or customer inventory violation")
        holding += physical["holding"][0] * supplier
        holding += sum(h * s for h, s in zip(physical["holding"][1:], stock))
        completion += sum(returns)
        all_returns.append(returns)
        recovered.append(quantities)
    cost = completion + holding
    for field in ("objective", "objective_decimal"):
        if field in state:
            require(close(state[field], float(cost)), "Literal objective differs: " + field)
    if "exact_feasible_objective" in state:
        require(Fraction(state["exact_feasible_objective"]) == cost, "Exact physical cost differs")
    return {"checked": True, "routes": routes, "quantities": recovered,
            "return_times": all_returns, "holding_cost": str(holding),
            "exact_feasible_objective": str(cost), "objective_decimal": float(cost)}


def fixed_vehicles(routes, block):
    """Freeze existing visits to their vehicle and assign unvisited periods consistently."""
    block = set(block)
    earliest = {}
    observed = []
    for period in routes:
        current = {k: v for v, route in enumerate(period) for k in route if k in block}
        for k, v in current.items():
            earliest.setdefault(k, v)
        observed.append(current)
    return [{k: current.get(k, earliest.get(k, 0)) for k in sorted(block)}
            for current in observed]


def verify_neighbourhood(start, candidate, block, *, fixed_assignment=False,
                         single_exchange=False):
    """Check route membership and order in two physically verified fleet states."""
    block = set(block)
    left, right = start["routes"], candidate["routes"]
    if len(left) != len(right) or any(len(a) != len(b) for a, b in zip(left, right)):
        return False
    for first, second in zip(left, right):
        for before, after in zip(first, second):
            if [k for k in before if k not in block] != [k for k in after if k not in block]:
                return False
    if fixed_assignment:
        allowed = fixed_vehicles(left, block)
        if any(allowed[p][k] != v for p, period in enumerate(right)
               for v, route in enumerate(period) for k in route if k in block):
            return False
    if single_exchange:
        exchange_periods = 0
        for first, second in zip(left, right):
            before = {k: v for v, route in enumerate(first) for k in route}
            after = {k: v for v, route in enumerate(second) for k in route}
            if before.keys() != after.keys():
                return False
            movements = [sum(after[k] != v for k in route) for v, route in enumerate(first)]
            if any(m > 1 for m in movements):
                return False
            exchange_periods += any(movements)
        return exchange_periods <= 1
    return True
