"""New H = 6 families for the confirmation run: the pilot generator with unused seeds.

Families are drawn from seed 20280101 upward (the pilot used 20270101-20270112
and the V17 stress set 20261201-20261210). Each accepted seed fills the next
design cell, cycling over n in {30, 50} and traffic bins in {30, 120}; the
capacity regime alternates so that each regime covers half of the families
and every cell gets both regimes. The starting plan, return cutoff and
capacity rule are exactly those of the pilot. A seed whose starting plan or
cutoff fails the pilot's checks is skipped and recorded; nothing else is
rejected.
"""
from fractions import Fraction
from itertools import product

from pilot_inputs import REGIMES, _peak_return, _starting_plan
from research_artifacts.tdirp_v17.data.generate_synthetic_stress import (
    DEFAULT_CONFIG,
    ceil_fraction,
    draw_family,
    load_config,
    restrict_travel,
    serialize_variant,
)

FIRST_FAMILY_SEED = 20280101
CELLS = tuple(product((30, 50), (30, 120)))


def regime_of(index):
    """Alternating regime that balances both regimes overall and inside every cell."""
    return REGIMES[(index + index // len(CELLS)) % len(REGIMES)]


def generate_confirmation_cases(families=12, horizon=6, first_seed=FIRST_FAMILY_SEED, skipped=None):
    config = load_config(DEFAULT_CONFIG)
    seed, produced = first_seed, 0
    while produced < families:
        n, bins = CELLS[produced % len(CELLS)]
        regime, factor = regime_of(produced)
        try:
            family = draw_family(config, seed, n_override=n)
            travel = restrict_travel(family, n, bins)
            state = _starting_plan(family, horizon)
            peak_return = _peak_return(state["routes"], travel, n + 1, config["traffic_day_seconds"] // bins,
                                       config["customer_service_seconds"])
            return_limit = ceil_fraction(Fraction(115, 100) * peak_return)
            if return_limit >= config["traffic_day_seconds"]:
                raise ValueError(f"Family {seed} exceeds the FIFO traffic day")
        except ValueError as error:
            if skipped is not None:
                skipped.append({"seed": seed, "reason": str(error)})
            seed += 1
            continue
        peak_load = max(sum(q[i] for i in route)
                        for pair, q in zip(state["routes"], state["quantities"], strict=True)
                        for route in pair)
        payload = serialize_variant(config, family, n, horizon, bins, return_limit, travel)
        header, separator, body = payload.partition(b"\n")
        capacity = ceil_fraction(factor * peak_load)
        fields = header.split()
        fields[2] = str(capacity).encode("ascii")
        yield {
            "id": f"confirm_{seed}_n{n}_H{horizon}_M{bins}_{regime}",
            "family": seed,
            "regime": regime,
            "instance_bytes": b" ".join(fields) + separator + body,
            "capacities": [capacity, capacity],
            "state": state,
        }
        produced += 1
        seed += 1
