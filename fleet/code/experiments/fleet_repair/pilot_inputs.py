"""Deterministic two-vehicle pilot families and their feasible starting plans."""
from fractions import Fraction
from itertools import product
import random

from research_artifacts.tdirp_v17.data.generate_synthetic_stress import (
    DEFAULT_CONFIG,
    arrival_raw,
    ceil_fraction,
    draw_family,
    load_config,
    restrict_travel,
    serialize_variant,
)


# The additional half-fraction balances each pair of factors across 12 families.
CUSTOMER_COUNTS = (30, 50)
HORIZONS = (3, 6)
BIN_COUNTS = (30, 120)
DESIGN = tuple(product(CUSTOMER_COUNTS, HORIZONS, BIN_COUNTS)) + tuple(
    (n, horizon, BIN_COUNTS[n_index ^ horizon_index])
    for n_index, n in enumerate(CUSTOMER_COUNTS)
    for horizon_index, horizon in enumerate(HORIZONS)
)
FIRST_FAMILY_SEED = 20270101
BLOCK_DRAW_OFFSET = 1_000_000
REGIMES = (("tight", Fraction(102, 100)), ("moderate", Fraction(125, 100)))


def _nearest_route(customers, coordinates):
    remaining = set(customers)
    route = []
    x, y = coordinates[0]
    while remaining:
        selected = min(remaining, key=lambda i: (
            (coordinates[i + 1][0] - x) ** 2 + (coordinates[i + 1][1] - y) ** 2, i,
        ))
        route.append(selected)
        remaining.remove(selected)
        x, y = coordinates[selected + 1]
    return route


def _starting_plan(family, horizon):
    customers = family["customers"]
    n = len(customers)
    coordinates = family["coordinates_integer_grid"]
    rng = random.Random(family["seed"])
    group = set(rng.sample(range(n), k=n // 2))
    axis = rng.randrange(2)
    spatial_order = sorted(range(n), key=lambda i: (
        coordinates[i + 1][axis], coordinates[i + 1][1 - axis], i,
    ))
    stock = [customer["initial"] for customer in customers]
    routes, quantities = [], []
    for p in range(horizon):
        demand = [customer["demand"][p] for customer in customers]
        # Alternate advance deliveries across the two customer groups so visit
        # membership changes with inventory, while maximum stock stays feasible.
        target = [
            customer["demand"][p + 1] if p + 1 < horizon and ((i in group) == (p % 2 == 0)) else 0
            for i, customer in enumerate(customers)
        ]
        delivered = [max(0, d + t - s) for d, t, s in zip(demand, target, stock, strict=True)]
        stock = [s + q - d for s, q, d in zip(stock, delivered, demand, strict=True)]
        visited = [i for i in spatial_order if delivered[i]]
        if len(visited) < 2:
            raise ValueError("The planned sweep needs at least two active customers in each period")
        total = sum(delivered)
        prefix = 0
        cut, imbalance = 0, total + 1
        for index, customer in enumerate(visited[:-1], start=1):
            prefix += delivered[customer]
            candidate = abs(2 * prefix - total)
            if candidate < imbalance:
                cut, imbalance = index, candidate
        routes.append([
            _nearest_route(visited[:cut], coordinates),
            _nearest_route(visited[cut:], coordinates),
        ])
        quantities.append(delivered)
    return {"routes": routes, "quantities": quantities}


def _peak_return(routes, travel, nodes, step, service):
    returns = []
    for pair in routes:
        for route in pair:
            now, previous = Fraction(0), 0
            for customer in route:
                node = customer + 1
                now = arrival_raw(travel[previous * nodes + node], step, now) + service
                previous = node
            returns.append(arrival_raw(travel[previous * nodes], step, now) if route else 0)
    return max(returns)


def generate_cases():
    """Yield paired capacity variants of each latent family without evaluating repairs."""
    config = load_config(DEFAULT_CONFIG)
    for offset, (n, horizon, bins) in enumerate(DESIGN):
        seed = FIRST_FAMILY_SEED + offset
        family = draw_family(config, seed, n_override=n)
        travel = restrict_travel(family, n, bins)
        state = _starting_plan(family, horizon)
        peak_load = max(sum(q[i] for i in route)
                        for pair, q in zip(state["routes"], state["quantities"], strict=True)
                        for route in pair)
        peak_return = _peak_return(state["routes"], travel, n + 1, config["traffic_day_seconds"] // bins,
                                   config["customer_service_seconds"])
        return_limit = ceil_fraction(Fraction(115, 100) * peak_return)
        if return_limit >= config["traffic_day_seconds"]:
            raise ValueError(f"Family {seed} exceeds the FIFO traffic day")
        payload = serialize_variant(config, family, n, horizon, bins, return_limit, travel)
        header, separator, body = payload.partition(b"\n")
        rng = random.Random(seed + BLOCK_DRAW_OFFSET)
        anchor = rng.randrange(horizon)
        block = sorted(i for route in state["routes"][anchor] for i in rng.sample(route, k=3))

        for regime, factor in REGIMES:
            capacity = ceil_fraction(factor * peak_load)
            fields = header.split()
            fields[2] = str(capacity).encode("ascii")
            yield {
                "id": f"fleet_{seed}_n{n}_H{horizon}_M{bins}_{regime}",
                "family": seed,
                "regime": regime,
                "instance_bytes": b" ".join(fields) + separator + body,
                "capacities": [capacity, capacity],
                "state": state,
                "block": block,
            }
