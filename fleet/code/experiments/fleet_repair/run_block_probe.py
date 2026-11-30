"""Step 1: control C against joint greedy on the same B endpoints and blocks (H = 6).

Inputs come from a finished matched ILS folder (``ils-exp-v2``): the state is
B's reported best in ``results/`` and the blocks are the fixed per-period
blocks of ``diagnose/``. For every block both methods get the same budget and
run on the same CPU, in alternating order. Reported per block:

* joint greedy: verified cost and wall time of its single call;
* C: first deterministic construction (feasibility, cost, time), its verified
  best at the moment greedy returned on that block, its best at the budget,
  the time of its first verified improvement, attempts and infeasible builds;
* for every block that greedy improves, a decomposition of the greedy plan Y
  against the incumbent X, all scored with the same quantity LP:
  order-only (X's route memberships, Y's order for shared visits, X-only
  visits reinserted cheapest-first in customer order), assignment-only (Y's
  memberships, X's relative order for shared visits, Y-only visits inserted
  the same way), and Y with the outside customers' deliveries held at X.

    python -u code/experiments/fleet_repair/run_block_probe.py run --source ils-exp-v2 --output block-probe --shard 0/2 --cpu 0
    python -u code/experiments/fleet_repair/run_block_probe.py summarize --source ils-exp-v2 --output block-probe
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import random
from statistics import mean, median
import sys
import warnings

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for directory in (str(HERE), str(REPO / "code")):
    if directory not in sys.path:
        sys.path.insert(0, directory)

from run_fleet_pilot import configure_threads, write_json
from run_ils_experiment import exclusive, parse_shard, physical_of

SECONDS = 6.0


def blocks_of(source):
    plan = json.loads((source / "plan.json").read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in plan["cases"]}
    items = []
    for path in sorted((source / "diagnose").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if cases[row["case"]]["horizon"] == 6:
            items.append(row)
    return plan, cases, items


def _cheapest_into(prob, route, customers):
    from fleet_ils import INF, _best_insertion

    for k in sorted(customers):
        times, lasts = prob.clock.prefixes(route)
        c, j = _best_insertion(prob.clock, route, times, lasts, k)
        if c == INF:
            return None
        route.insert(j, k)
    return route


def _score(prob, routes):
    from fleet_ils import INF

    completion = [[prob.clock.completion(r) for r in period] for period in routes]
    if any(c == INF for period in completion for c in period):
        return None
    found = prob.quantities([[set(r) for r in period] for period in routes], float("inf"))
    if found is None:
        return None
    return str(prob.exact(prob.scale * sum(map(sum, completion)) + found[1]))


def _fixed_outside(prob, x, y_routes, block):
    """Y's routes with outside deliveries fixed at X; block deliveries reoptimized."""
    from scipy.optimize import linprog
    from fleet_ils import INF, LP_OPTIONS
    from fleet_repair import inventory_model

    completion = [[prob.clock.completion(r) for r in period] for period in y_routes]
    if any(c == INF for period in completion for c in period):
        return None
    lp, variables = inventory_model(prob.instance, prob.capacities, [[set(r) for r in p] for p in y_routes])
    released = set(block)
    for p, period in enumerate(variables):
        for route in period:
            for k, var in route.items():
                if k not in released:
                    lp.bounds[var] = (float(x.q[p][k]), float(x.q[p][k]))
    result = linprog(lp.c, A_eq=lp.sparse(lp.eq), b_eq=lp.eb, A_ub=lp.sparse(lp.ub), b_ub=lp.ubrhs,
                     bounds=lp.bounds, method="highs-ds", options=LP_OPTIONS)
    if result.status != 0:
        return None
    q = [[0] * prob.n for _ in range(prob.H)]
    for p, period in enumerate(variables):
        for route in period:
            for k, var in route.items():
                q[p][k] = int(round(result.x[var]))
    return str(prob.exact(prob.scale * sum(map(sum, completion)) + prob.holding_of(q)))


def decompose(prob, x, y_state, block):
    y = [[list(r) for r in period] for period in y_state["routes"]]
    order_only, assignment_only = [], []
    for xp, yp in zip(x.routes, y):
        order_period, assignment_period = [], []
        for xr, yr in zip(xp, yp):
            xs, ys = set(xr), set(yr)
            order_period.append(_cheapest_into(prob, [k for k in yr if k in xs], xs - ys))
            assignment_period.append(_cheapest_into(prob, [k for k in xr if k in ys], ys - xs))
        order_only.append(order_period)
        assignment_only.append(assignment_period)
    out = {}
    for name, routes in (("order_only", order_only), ("assignment_only", assignment_only)):
        out[name] = None if any(r is None for period in routes for r in period) else _score(prob, routes)
    out["full"] = _score(prob, y)
    out["outside_quantities_fixed"] = _fixed_outside(prob, x, y, block)
    return out


def run(source, output, shard, cpu):
    configure_threads(cpu)
    warnings.filterwarnings("ignore")
    from fleet_ils import Problem
    from fleet_reinsertion import best_at, reinsertion
    from fleet_repair import repair
    from fleet_verify import verify_fleet

    plan, cases, items = blocks_of(source)
    out = output / "blocks"
    out.mkdir(parents=True, exist_ok=True)
    import hashlib
    import platform
    from importlib.metadata import version
    sources = ("fleet_reinsertion.py", "run_block_probe.py", "fleet_repair.py", "fleet_ils.py", "fleet_verify.py")
    runtime = {"shard": list(shard), "cpu": cpu, "platform": platform.platform(), "python": platform.python_version(),
               "scipy": version("scipy"), "numpy": version("numpy"), "highspy": version("highspy"),
               "source_plan_sha256": hashlib.sha256((source / "plan.json").read_bytes()).hexdigest(),
               "sources_sha256": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in sources},
               "seconds": SECONDS}
    (output / "runtime").mkdir(parents=True, exist_ok=True)
    write_json(output / "runtime" / f"run-{shard[0]}-of-{shard[1]}.json", runtime)
    with exclusive(output / "runtime" / f"run-{shard[0]}-of-{shard[1]}.lock"):
        for index, row in enumerate(items):
            if index % shard[1] != shard[0]:
                continue
            path = out / f"{row['case']}__s{row['seed']}.json"
            if path.exists():
                continue
            case = cases[row["case"]]
            physical = physical_of(source, case)
            result = json.loads((source / "results" / f"{row['case']}__ils__s{row['seed']}.json").read_text())
            state, start = result["best"], result["best_cost"]
            prob = Problem(physical, case["capacities"])
            x = prob.plan_from(verify_fleet(physical, state, tuple(case["capacities"])))
            records = []
            # Balanced seeded order inside the endpoint, independent of the anchor period.
            orders = [offset < (len(row["blocks"]) + 1) // 2 for offset in range(len(row["blocks"]))]
            random.Random(f"{row['case']}|{row['seed']}").shuffle(orders)
            for offset, block in enumerate(row["blocks"]):
                c_first = orders[offset]
                runs = {}
                for method in (("C", "G") if c_first else ("G", "C")):
                    if method == "G":
                        runs["G"] = repair(physical, state, case["capacities"], block["block"], SECONDS,
                                           arm="joint_greedy")
                    else:
                        runs["C"] = reinsertion(physical, state, case["capacities"], block["block"], SECONDS,
                                                seed=row["seed"] + 101 * block["anchor"], prob=prob)
                g, c = runs["G"], runs["C"]
                record = {
                    "anchor": block["anchor"], "block": block["block"], "order": "CG" if c_first else "GC",
                    "start_cost": start, "joint_exact_diagnose_cost": block["joint_exact"]["cost"],
                    "greedy": {"cost": g["retained"]["exact_feasible_objective"], "improved": g["improved"],
                               "wall_seconds": g["wall_seconds"], "status": g["status"]},
                    "C": {"first": c["first"], "attempts": c["attempts"],
                          "infeasible_constructions": c["infeasible_constructions"],
                          "first_improvement_seconds": c["first_improvement_seconds"],
                          "best_at_greedy_time": str(best_at(c, start, g["wall_seconds"])),
                          "best_at_budget": c["retained"]["exact_feasible_objective"],
                          "improved": c["improved"], "wall_seconds": c["wall_seconds"],
                          "setup_seconds": c["setup_seconds"], "trace": c["trace"]},
                }
                if g["improved"]:
                    record["decomposition"] = decompose(prob, x, g["retained"], block["block"])
                records.append(record)
            write_json(path, {"case": row["case"], "seed": row["seed"], "family": case["family"],
                              "regime": case["regime"], "seconds": SECONDS, "blocks": records})
            print(json.dumps({"done": path.stem, "blocks": len(records),
                              "greedy_improves": sum(r["greedy"]["improved"] for r in records),
                              "C_improves": sum(r["C"]["improved"] for r in records)}), flush=True)


def summarize(source, output):
    plan, cases, items = blocks_of(source)
    rows = [json.loads(p.read_text()) for p in sorted((output / "blocks").glob("*.json"))]
    blocks = [(row, b) for row in rows for b in row["blocks"]]
    pp = lambda ref, value: float(100 * (Fraction(ref) - Fraction(value)) / Fraction(ref))

    def contest(get_c, get_g):
        counts = Counter()
        for row, b in blocks:
            c, g = Fraction(get_c(b)), Fraction(get_g(b))
            counts["C_better" if c < g else "greedy_better" if c > g else "tie"] += 1
        return dict(counts)

    first = [b for _, b in blocks]
    def first_cost(b):
        """Cost kept after C's first construction: the incumbent unless that construction improves it."""
        built = b["C"]["first"]
        if built and built["feasible"] and Fraction(built["cost"]) < Fraction(b["start_cost"]):
            return built["cost"]
        return b["start_cost"]
    summary = {
        "blocks": len(blocks), "endpoints": len(rows), "planned_endpoints": len(items),
        "greedy_improves": sum(b["greedy"]["improved"] for b in first),
        "C_improves_by_budget": sum(b["C"]["improved"] for b in first),
        "C_first_construction_feasible": sum(bool(b["C"]["first"] and b["C"]["first"]["feasible"]) for b in first),
        "C_first_construction_improves": sum(Fraction(first_cost(b)) < Fraction(b["start_cost"]) for b in first),
        "contest_first_C_vs_greedy": contest(first_cost, lambda b: b["greedy"]["cost"]),
        "contest_C_at_greedy_time_vs_greedy": contest(lambda b: b["C"]["best_at_greedy_time"],
                                                      lambda b: b["greedy"]["cost"]),
        "contest_C_at_budget_vs_greedy": contest(lambda b: b["C"]["best_at_budget"], lambda b: b["greedy"]["cost"]),
        "median_greedy_seconds": median(b["greedy"]["wall_seconds"] for b in first),
        "median_C_first_seconds": median(b["C"]["first"]["seconds"] for b in first if b["C"]["first"]),
        "median_C_first_improvement_seconds": median(
            [b["C"]["first_improvement_seconds"] for b in first if b["C"]["first_improvement_seconds"] is not None]
            or [None]),
        "mean_gain_pp": {
            "greedy": mean(pp(b["start_cost"], b["greedy"]["cost"]) for b in first),
            "C_first": mean(pp(b["start_cost"], first_cost(b)) for b in first),
            "C_at_greedy_time": mean(pp(b["start_cost"], b["C"]["best_at_greedy_time"]) for b in first),
            "C_at_budget": mean(pp(b["start_cost"], b["C"]["best_at_budget"]) for b in first),
        },
    }
    improving = [b for b in first if b["greedy"]["improved"]]
    if improving:
        summary["on_greedy_improving_blocks"] = {
            "blocks": len(improving),
            "C_matches_or_beats_greedy_at_budget": sum(
                Fraction(b["C"]["best_at_budget"]) <= Fraction(b["greedy"]["cost"]) for b in improving),
            "C_improves_at_budget": sum(b["C"]["improved"] for b in improving),
            "share_of_greedy_gain_recovered_by_C_at_budget": float(
                sum(Fraction(b["start_cost"]) - Fraction(b["C"]["best_at_budget"]) for b in improving)
                / sum(Fraction(b["start_cost"]) - Fraction(b["greedy"]["cost"]) for b in improving)),
        }
        parts = {}
        for name in ("order_only", "assignment_only", "outside_quantities_fixed"):
            values = [b["decomposition"][name] for b in improving]
            feasible = [(b, v) for b, v in zip(improving, values) if v is not None]
            gain = sum(Fraction(b["start_cost"]) - Fraction(v) for b, v in feasible)
            full = sum(Fraction(b["start_cost"]) - Fraction(b["greedy"]["cost"]) for b, v in feasible)
            parts[name] = {"infeasible": len(values) - len(feasible),
                           "improves_incumbent": sum(Fraction(v) < Fraction(b["start_cost"]) for b, v in feasible),
                           "reaches_full_greedy": sum(Fraction(v) <= Fraction(b["greedy"]["cost"]) for b, v in feasible),
                           "share_of_full_gain_on_feasible": float(gain / full) if full else None}
        summary["decomposition"] = parts
    order = defaultdict(list)
    for b in first:
        order[b["order"]].append(b["greedy"]["wall_seconds"])
    summary["median_greedy_seconds_by_order"] = {k: median(v) for k, v in order.items()}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="operation", required=True)
    for name in ("run", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--source", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if name == "run":
            p.add_argument("--shard", type=parse_shard, default=(0, 1))
            p.add_argument("--cpu", type=int)
    args = cli.parse_args()
    if args.operation == "run":
        run(args.source, args.output, args.shard, args.cpu)
    else:
        summarize(args.source, args.output)


if __name__ == "__main__":
    main()
