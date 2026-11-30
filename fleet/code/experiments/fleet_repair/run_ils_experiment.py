"""Matched end-to-end comparison: FIFO ILS (B) against B + joint greedy and B + joint exact.

Operations, all resumable and shardable over independent single-thread
processes (``--shard i/N`` with one ``--cpu`` per process on Linux):

    prepare    freeze the 24 pilot configurations, seeds, arms and task order
    run        execute every (configuration, arm, seed) task under one budget
    replay     rerun both decoders on logged repair inputs, outside the budget
    diagnose   certify B's final solution and try joint repair on fixed blocks
    summarize  paired comparisons, anytime gaps, repair and decoder statistics
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from itertools import permutations
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import mean, median
import sys
import warnings

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for directory in (str(HERE), str(REPO / "code")):
    if directory not in sys.path:
        sys.path.insert(0, directory)

from run_fleet_pilot import SOURCES as PILOT_SOURCES, configure_threads, sha, write_json


DESIGN = "two_vehicle_FIFO_ILS_matched_v3"
DEFAULT_ARMS = ("ils", "ils_c", "ils_joint_greedy", "ils_c_joint_greedy")
SOURCES = PILOT_SOURCES + (
    "code/experiments/fleet_repair/fleet_ils.py",
    "code/experiments/fleet_repair/fleet_reinsertion.py",
    "code/experiments/fleet_repair/confirm_inputs.py",
    "code/experiments/fleet_repair/run_ils_experiment.py",
    "code/experiments/fleet_repair/requirements-ils.txt",
)
ORDER_SEED = 20271130
SEED_BASE = 20271200
DIAGNOSE_SEED = 20271300
CHECKPOINTS = (5, 10, 20, 30, 60, 90, 120)
# (challenger, reference); the first one present in a plan is the primary endpoint.
COMPARISONS = (("ils_c_joint_greedy", "ils_c"), ("ils_c", "ils"), ("ils_joint_greedy", "ils"),
               ("ils_c_joint_greedy", "ils_joint_greedy"), ("ils_joint_greedy", "ils_c"),
               ("ils_c_joint_greedy", "ils"), ("ils_joint_exact", "ils"),
               ("ils_joint_exact", "ils_joint_greedy"))


def flat_tasks(plan):
    """Every (configuration, arm, seed) task, in the frozen pair and arm order."""
    return [{"case": pair["case"], "arm": arm, "seed": pair["seed"]}
            for pair in plan["pairs"] for arm in pair["arms"]]


def task_name(task):
    return f"{task['case']}__{task['arm']}__s{task['seed']}"


def parse_shard(text):
    index, count = map(int, text.split("/"))
    if not 0 <= index < count:
        raise ValueError("--shard expects i/N with 0 <= i < N")
    return index, count


@contextmanager
def exclusive(path):
    """Refuse a second process on the same shard."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lease:
        try:
            if os.name == "nt":
                import msvcrt
                lease.seek(0)
                msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Shard is already running: {path}") from error
        yield


# ---------------------------------------------------------------- prepare

COHORTS = ("pilot", "confirm-h6")


def prepare(folder, seconds, seeds, arms, cohort="pilot", families=12):
    from fleet_verify import verify_fleet
    from validate_v10_reference import parse_instance

    from fleet_ils import ARMS as KNOWN

    if not math.isfinite(seconds) or seconds <= 0 or seeds <= 0:
        raise ValueError("The budget and the seed count must be positive")
    if len(set(arms)) != len(arms) or any(arm not in KNOWN for arm in arms):
        raise ValueError(f"Arms must be distinct members of {KNOWN}")
    if cohort not in COHORTS:
        raise ValueError(f"Cohort must be one of {COHORTS}")
    skipped = []
    if cohort == "pilot":
        from pilot_inputs import generate_cases

        generated_cases = generate_cases()
    else:
        from confirm_inputs import generate_confirmation_cases

        generated_cases = generate_confirmation_cases(families, skipped=skipped)
    orders = tuple(permutations(arms))
    folder.mkdir(parents=True, exist_ok=False)
    inputs = folder / "inputs"
    inputs.mkdir()
    cases = []
    for generated in generated_cases:
        payload = generated.pop("instance_bytes")
        generated.pop("block", None)
        physical = parse_instance(payload)
        start = verify_fleet(physical, generated["state"], generated["capacities"])
        path = inputs / (generated["id"] + ".txt")
        path.write_bytes(payload)
        cases.append({**generated, "state": {"routes": start["routes"], "quantities": start["quantities"]},
                      "start_cost": start["exact_feasible_objective"], "sha256": sha(path),
                      "n": physical["n"], "horizon": physical["H"], "bins": physical["M"]})
        print(json.dumps({"prepared": generated["id"], "start_cost": start["exact_feasible_objective"]}),
              flush=True)
    # Every arm of a matched pair runs on one worker, on one CPU.
    # Arm orders rotate over configurations and seeds.
    pairs = [{"case": case["id"], "seed": SEED_BASE + s,
              "arms": list(orders[(c + s) % len(orders)])}
             for s in range(seeds) for c, case in enumerate(cases)]
    random.Random(ORDER_SEED).shuffle(pairs)
    write_json(folder / "plan.json", {
        "design": DESIGN, "sources_sha256": {path: sha(REPO / path) for path in SOURCES},
        "seconds": seconds, "seeds": seeds, "arms": list(arms), "order_seed": ORDER_SEED,
        "cohort": cohort, "skipped_family_seeds": skipped,
        "primary_endpoint": next((f"{a} vs {b}: family-equal mean gain, Wilcoxon over families, H = 6"
                                  for a, b in COMPARISONS if a in arms and b in arms), None),
        "cases": cases, "pairs": pairs,
    })
    print(f"Froze {len(cases)} configurations and {len(pairs)} matched pairs ({len(arms) * len(pairs)} runs) "
          f"in {folder / 'plan.json'}", flush=True)


# ---------------------------------------------------------------- shared run setup

def load_plan(folder):
    plan_path = folder / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan["design"] != DESIGN:
        raise ValueError("Unexpected plan design")
    if plan["sources_sha256"] != {path: sha(REPO / path) for path in SOURCES}:
        raise ValueError("Experiment source differs from the prepared plan")
    return plan, sha(plan_path)


def start_runtime(folder, operation, shard, cpu, plan_sha):
    selected = configure_threads(cpu)
    import highspy  # noqa: F401  (version recorded below)
    from importlib.metadata import version
    import numpy
    import scipy
    from threadpoolctl import threadpool_info

    if any(pool["num_threads"] != 1 for pool in threadpool_info()):
        raise ValueError("A loaded numerical library has more than one thread")
    runtime = {"operation": operation, "shard": list(shard), "plan_sha256": plan_sha,
               "platform": platform.platform(), "host": platform.node(), "python": platform.python_version(),
               "numpy": numpy.__version__, "scipy": scipy.__version__, "highspy": version("highspy"),
               "cpu_affinity": selected, "threads": 1}
    path = folder / "runtime" / f"{operation}-{shard[0]}-of-{shard[1]}.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != runtime:
            raise ValueError("Resume requires the same host, environment, CPU, shard and plan")
    else:
        write_json(path, runtime)
    warnings.filterwarnings("ignore", message="Unrecognized options detected")
    return runtime


def physical_of(folder, case):
    from validate_v10_reference import parse_instance

    path = folder / "inputs" / (case["id"] + ".txt")
    if sha(path) != case["sha256"]:
        raise ValueError(f"Frozen input changed: {case['id']}")
    return parse_instance(path.read_bytes())


def mine(items, shard):
    return [item for index, item in enumerate(items) if index % shard[1] == shard[0]]


# ---------------------------------------------------------------- run

def run(folder, shard, cpu):
    plan, plan_sha = load_plan(folder)
    with exclusive(folder / "runtime" / f"run-{shard[0]}-of-{shard[1]}.lock"):
        runtime = start_runtime(folder, "run", shard, cpu, plan_sha)
        from fleet_ils import solve

        cases = {case["id"]: case for case in plan["cases"]}
        out = folder / "results"
        out.mkdir(exist_ok=True)
        selected = [(pair, position, {"case": pair["case"], "arm": arm, "seed": pair["seed"]})
                    for pair in mine(plan["pairs"], shard) for position, arm in enumerate(pair["arms"])]
        for done, (pair, position, task) in enumerate(selected, start=1):
            path = out / (task_name(task) + ".json")
            case = cases[task["case"]]
            identity = {"case": case["id"], "family": case["family"], "regime": case["regime"],
                        "arm": task["arm"], "seed": task["seed"], "arm_order": pair["arms"],
                        "arm_position": position, "input_sha256": case["sha256"],
                        "plan_sha256": plan_sha}
            if path.exists():
                row = json.loads(path.read_text(encoding="utf-8"))
                if any(row[key] != value for key, value in identity.items()):
                    raise ValueError(f"Result differs from its plan: {path.name}")
            else:
                physical = physical_of(folder, case)
                result = solve(physical, case["state"], case["capacities"], plan["seconds"],
                               arm=task["arm"], seed=task["seed"])
                row = {**identity, "host": runtime["host"], "cpu": runtime["cpu_affinity"],
                       "shard": list(shard), **result}
                write_json(path, row)
            print(json.dumps({"task": path.stem, "completed": done, "planned": len(selected),
                              "start": row["start_cost"], "best": row["best_cost"],
                              "repairs": len(row["repairs"])}), flush=True)


# ---------------------------------------------------------------- replay

def replay(folder, shard, cpu, max_calls, seconds):
    plan, plan_sha = load_plan(folder)
    with exclusive(folder / "runtime" / f"replay-{shard[0]}-of-{shard[1]}.lock"):
        start_runtime(folder, "replay", shard, cpu, plan_sha)
        from fleet_repair import repair

        cases = {case["id"]: case for case in plan["cases"]}
        out = folder / "replay"
        out.mkdir(exist_ok=True)
        from fleet_ils import OPERATORS

        joint = {arm for arm, chain in OPERATORS.items() if any(op.startswith("joint") for op, cap in chain)}
        tasks = [task for task in flat_tasks(plan) if task["arm"] in joint]
        for task in mine(tasks, shard):
            source = folder / "results" / (task_name(task) + ".json")
            path = out / source.name
            if path.exists() or not source.exists():
                continue
            row = json.loads(source.read_text(encoding="utf-8"))
            case = cases[task["case"]]
            physical = physical_of(folder, case)
            calls = [call for call in row["repairs"] if call.get("operator", "joint").startswith("joint")]
            logged = len(calls)
            if len(calls) > max_calls:
                calls = [calls[round(j * (len(calls) - 1) / (max_calls - 1))] for j in range(max_calls)]
            pairs = []
            order_rng = random.Random(f"{task_name(task)}|replay")
            for call in calls:
                order = ["joint_exact", "joint_greedy"]
                order_rng.shuffle(order)
                outcome = {"t": call["t"], "anchor": call["anchor"], "block": call["block"],
                           "cost_before": call["cost_before"], "order": order}
                for arm in order:
                    result = repair(physical, call["input"], case["capacities"], call["block"], seconds, arm=arm)
                    outcome[arm] = {"cost": result["retained"]["exact_feasible_objective"],
                                    "improved": result["improved"], "certified": result["conditional_optimum"],
                                    "status": result["status"], "timed_out": result["timed_out"],
                                    "wall_seconds": result["wall_seconds"]}
                pairs.append(outcome)
            write_json(path, {"case": case["id"], "family": case["family"], "regime": case["regime"],
                              "source_arm": task["arm"], "seed": task["seed"], "seconds": seconds,
                              "logged_calls": logged, "pairs": pairs})
            print(json.dumps({"replayed": path.stem, "pairs": len(pairs)}), flush=True)


# ---------------------------------------------------------------- diagnose

def diagnose(folder, shard, cpu, cap, seconds):
    plan, plan_sha = load_plan(folder)
    with exclusive(folder / "runtime" / f"diagnose-{shard[0]}-of-{shard[1]}.lock"):
        start_runtime(folder, "diagnose", shard, cpu, plan_sha)
        from fleet_ils import BLOCK_PER_ROUTE, certify
        from fleet_repair import repair

        cases = {case["id"]: case for case in plan["cases"]}
        out = folder / "diagnose"
        out.mkdir(exist_ok=True)
        tasks = [task for task in flat_tasks(plan) if task["arm"] == "ils"]
        for task in mine(tasks, shard):
            source = folder / "results" / (task_name(task) + ".json")
            path = out / source.name
            if path.exists() or not source.exists():
                continue
            row = json.loads(source.read_text(encoding="utf-8"))
            case = cases[task["case"]]
            physical = physical_of(folder, case)
            certified = certify(physical, row["best"], case["capacities"], cap, seed=task["seed"])
            state = certified["state"]
            blocks = []
            for anchor, period in enumerate(state["routes"]):
                if not any(period):
                    continue
                rng = random.Random(DIAGNOSE_SEED + anchor)
                block = sorted(k for route in period for k in rng.sample(route, k=min(BLOCK_PER_ROUTE, len(route))))
                entry = {"anchor": anchor, "block": block}
                for arm in ("joint_exact", "joint_greedy"):
                    result = repair(physical, state, case["capacities"], block, seconds, arm=arm)
                    entry[arm] = {"cost": result["retained"]["exact_feasible_objective"],
                                  "improved": result["improved"], "certified": result["conditional_optimum"],
                                  "status": result["status"], "wall_seconds": result["wall_seconds"]}
                blocks.append(entry)
            certified.pop("state")
            write_json(path, {"case": case["id"], "family": case["family"], "regime": case["regime"],
                              "seed": task["seed"], "b_best_cost": row["best_cost"],
                              "b_best_was_certified": row["best_is_certified_local_optimum"],
                              "certification": certified, "seconds": seconds, "blocks": blocks})
            print(json.dumps({"diagnosed": path.stem, "converged": certified["converged"],
                              "exact_improves": sum(b["joint_exact"]["improved"] for b in blocks)}), flush=True)


# ---------------------------------------------------------------- summarize

def _pp(reference, value):
    return float(100 * (reference - value) / reference)


def _wilcoxon(values):
    from scipy.stats import wilcoxon

    if len(values) < 5 or all(v == 0 for v in values):
        return None
    return float(wilcoxon(values).pvalue)


def _compare(rows, cases, arms):
    """Paired gains of challenger over reference; the family is the independent unit."""
    out = {}
    for challenger, reference in COMPARISONS:
        if challenger not in arms or reference not in arms:
            continue
        counts, by_family = Counter(), defaultdict(list)
        for (case, seed), costs in rows.items():
            gain = _pp(costs[reference], costs[challenger])
            counts["win" if gain > 0 else "loss" if gain < 0 else "tie"] += 1
            by_family[cases[case]["family"]].append(gain)
        family = {f: mean(v) for f, v in by_family.items()}
        out[f"{challenger}_vs_{reference}"] = {
            "runs": sum(counts.values()), **{k: counts[k] for k in ("win", "tie", "loss")},
            "families": len(family), "families_better": sum(v > 0 for v in family.values()),
            "families_worse": sum(v < 0 for v in family.values()),
            "family_equal_mean_gain_pp": float(mean(family.values())) if family else None,
            "median_family_gain_pp": float(median(family.values())) if family else None,
            "wilcoxon_p_families": _wilcoxon(list(family.values())),
            "family_mean_gain_pp": {str(f): v for f, v in sorted(family.items())},
        }
    return out


def _best_at(trace, t):
    value = None
    for moment, cost in trace:
        if moment > t:
            break
        value = Fraction(cost)
    return value


def summarize(folder):
    plan = json.loads((folder / "plan.json").read_text(encoding="utf-8"))
    arms = tuple(plan["arms"])
    cases = {case["id"]: case for case in plan["cases"]}
    results = {}
    for path in sorted((folder / "results").glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        results[row["case"], row["seed"], row["arm"]] = row
    complete = {}
    for pair in plan["pairs"]:
        key = (pair["case"], pair["seed"])
        if all(key + (arm,) in results for arm in arms):
            complete[key] = {arm: Fraction(results[key + (arm,)]["best_cost"]) for arm in arms}
    primary = next((f"{a}_vs_{b}" for a, b in COMPARISONS if a in arms and b in arms), None)
    summary = {"design": DESIGN, "arms": list(arms), "seconds": plan["seconds"],
               "primary_endpoint": None if primary is None else f"{primary}, family level, H = 6",
               "planned_runs": len(arms) * len(plan["pairs"]), "finished_runs": len(results),
               "complete_matched_pairs": len(complete),
               "matched_pairs_on_one_host_and_cpu": sum(
                   len({(results[key + (arm,)]["host"], results[key + (arm,)]["cpu"]) for arm in arms}) == 1
                   for key in complete),
               "late_improvements_ignored": sum(r["stats"].get("late_improvements_ignored", 0)
                                                for r in results.values()),
               "max_wall_seconds": max((r["wall_seconds"] for r in results.values()), default=None)}
    summary["by_horizon"] = {
        str(h): _compare({k: v for k, v in complete.items() if cases[k[0]]["horizon"] == h}, cases, arms)
        for h in sorted({case["horizon"] for case in plan["cases"]}, reverse=True)}
    summary["pooled"] = _compare(complete, cases, arms)

    best_known = {}
    for (case, seed, arm), row in results.items():
        cost = Fraction(row["best_cost"])
        best_known[case] = min(cost, best_known.get(case, cost))
    per_arm = {}
    for arm in arms:
        rows = [row for (case, seed, a), row in results.items() if a == arm]
        if not rows:
            continue
        calls = [call for row in rows for call in row["repairs"]]
        operators = {}
        for operator in sorted({call.get("operator", "joint") for call in calls}):
            mine_calls = [c for c in calls if c.get("operator", "joint") == operator]
            operators[operator] = {
                "calls": len(mine_calls), "improving": sum(c["improved"] for c in mine_calls),
                "fallback_calls": sum(c.get("fallback", False) for c in mine_calls),
                "fallback_improving": sum(c.get("fallback", False) and c["improved"] for c in mine_calls),
                "certified": sum(c["certified"] for c in mine_calls),
                "median_seconds": median(c["wall_seconds"] for c in mine_calls),
                "mean_budget_share": mean(sum(c["wall_seconds"] for c in r["repairs"]
                                              if c.get("operator", "joint") == operator) / r["seconds"]
                                          for r in rows)}
        anytime = {}
        for h in sorted({cases[r["case"]]["horizon"] for r in rows}, reverse=True):
            anytime[str(h)] = {}
            for t in CHECKPOINTS:
                if t > plan["seconds"]:
                    continue
                gaps = defaultdict(list)
                for row in rows:
                    if cases[row["case"]]["horizon"] == h:
                        gaps[cases[row["case"]]["family"]].append(
                            -_pp(best_known[row["case"]], _best_at(row["trace"], t)))
                anytime[str(h)][str(t)] = float(mean(mean(v) for v in gaps.values()))
        per_arm[arm] = {
            "runs": len(rows),
            "best_certified_local_optimum": sum(r["best_is_certified_local_optimum"] for r in rows),
            "median_iterations": median(r["stats"]["iterations"] for r in rows),
            "median_local_optima": median(r["stats"]["local_optima"] for r in rows),
            "anytime_gap_to_best_known_pp_by_horizon": anytime,
            "operators": operators,
        }
    summary["arms_detail"] = per_arm

    pairs = [pair for path in sorted((folder / "replay").glob("*.json"))
             for pair in json.loads(path.read_text(encoding="utf-8"))["pairs"]] if (folder / "replay").exists() else []
    if pairs:
        exact = [Fraction(p["joint_exact"]["cost"]) for p in pairs]
        greedy = [Fraction(p["joint_greedy"]["cost"]) for p in pairs]
        summary["replay"] = {
            "pairs": len(pairs),
            "exact_better": sum(e < g for e, g in zip(exact, greedy)),
            "tie": sum(e == g for e, g in zip(exact, greedy)),
            "greedy_better": sum(e > g for e, g in zip(exact, greedy)),
            "exact_certified": sum(p["joint_exact"]["certified"] for p in pairs),
            "exact_faster": sum(p["joint_exact"]["wall_seconds"] < p["joint_greedy"]["wall_seconds"] for p in pairs),
            "exact_faster_when_run_first": sum(p["joint_exact"]["wall_seconds"] < p["joint_greedy"]["wall_seconds"]
                                               for p in pairs if p.get("order", ["joint_exact"])[0] == "joint_exact"),
            "exact_run_first": sum(p.get("order", ["joint_exact"])[0] == "joint_exact" for p in pairs),
        }

    diagnosed = [json.loads(path.read_text(encoding="utf-8"))
                 for path in sorted((folder / "diagnose").glob("*.json"))] if (folder / "diagnose").exists() else []
    if diagnosed:
        summary["diagnose"] = {}
        for h in sorted({cases[d["case"]]["horizon"] for d in diagnosed}, reverse=True):
            group = [d for d in diagnosed if cases[d["case"]]["horizon"] == h]
            converged = [d for d in group if d["certification"]["converged"]]
            summary["diagnose"][str(h)] = {
                "b_finals": len(group), "certified_local_optima": len(converged),
                "changed_by_certification": sum(d["certification"]["changed"] for d in group),
                **{f"{arm}_escapes": sum(any(b[arm]["improved"] for b in d["blocks"]) for d in converged)
                   for arm in ("joint_exact", "joint_greedy")}}
    write_json(folder / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = cli.add_subparsers(dest="operation", required=True)
    commands = {name: sub.add_parser(name) for name in ("prepare", "run", "replay", "diagnose", "summarize")}
    for parser in commands.values():
        parser.add_argument("--output", type=Path, required=True)
    commands["prepare"].add_argument("--seconds", type=float, default=120.)
    commands["prepare"].add_argument("--seeds", type=int, default=5)
    commands["prepare"].add_argument("--arms", default=",".join(DEFAULT_ARMS))
    commands["prepare"].add_argument("--cohort", choices=COHORTS, default="pilot")
    commands["prepare"].add_argument("--families", type=int, default=12)
    for name in ("run", "replay", "diagnose"):
        commands[name].add_argument("--shard", type=parse_shard, default=(0, 1))
        commands[name].add_argument("--cpu", type=int)
    commands["replay"].add_argument("--max-calls", type=int, default=10)
    commands["replay"].add_argument("--seconds", type=float, default=6.)
    commands["diagnose"].add_argument("--cap", type=float, default=600.)
    commands["diagnose"].add_argument("--seconds", type=float, default=6.)
    args = cli.parse_args()
    if args.operation == "prepare":
        prepare(args.output, args.seconds, args.seeds, tuple(args.arms.split(",")), args.cohort, args.families)
    elif args.operation == "run":
        run(args.output, args.shard, args.cpu)
    elif args.operation == "replay":
        replay(args.output, args.shard, args.cpu, max(2, args.max_calls), args.seconds)
    elif args.operation == "diagnose":
        diagnose(args.output, args.shard, args.cpu, args.cap, args.seconds)
    else:
        summarize(args.output)


if __name__ == "__main__":
    main()
