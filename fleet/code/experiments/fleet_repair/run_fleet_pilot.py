"""Generate a frozen fleet pilot and run its four matched repairs on a server."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from fractions import Fraction
import hashlib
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
CODE = REPO / "code"
sys.path.insert(0, str(CODE))

from fleet_verify import verify_fleet
from validate_v10_reference import parse_instance


DESIGN = "two_vehicle_FIFO_pilot"
ORDER_SEED = 20270113
SOURCES = (
    "code/experiments/fleet_repair/fleet_repair.py",
    "code/experiments/fleet_repair/fleet_verify.py",
    "code/experiments/fleet_repair/pilot_inputs.py",
    "code/experiments/fleet_repair/run_fleet_pilot.py",
    "code/validate_v10_reference.py",
    "code/tdirp_v11/profiles.py",
    "code/tdirp_v11/repair.py",
    "code/research_artifacts/tdirp_newalgo/schedule_repair.py",
    "code/research_artifacts/tdirp_math_audit/fifo_probe.py",
    "code/research_artifacts/tdirp_math_audit/math_checks.py",
    "code/research_artifacts/tdirp_math_audit/model_probe.py",
    "code/research_artifacts/tdirp_math_audit/root_lp_probe.py",
    "code/research_artifacts/tdirp_v17/valued_repair.py",
    "code/research_artifacts/tdirp_v17/data/generate_synthetic_stress.py",
    "code/research_artifacts/tdirp_v17/data/synthetic_stress_v1.json",
    "code/research_artifacts/tdirp_v17/requirements.txt",
    "code/requirements.txt",
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_hashes():
    return {path: sha(REPO / path) for path in SOURCES}


def write_json(path, value):
    """Leave a complete file or an old complete checkpoint on interruption."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(folder, seconds):
    from pilot_inputs import DESIGN as FACTORS, FIRST_FAMILY_SEED, generate_cases

    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("The repair budget must be positive and finite")
    family_order = list(range(FIRST_FAMILY_SEED, FIRST_FAMILY_SEED + len(FACTORS)))
    random.Random(ORDER_SEED).shuffle(family_order)
    orders = {family: [(position + index) % 4 for position in (0, 1, 3, 2)]
              for index, family in enumerate(family_order)}
    folder.mkdir(parents=True, exist_ok=False)
    inputs = folder / "inputs"
    inputs.mkdir()
    cases = []
    for generated in generate_cases():
        payload = generated.pop("instance_bytes")
        physical = parse_instance(payload)
        start = verify_fleet(physical, generated["state"], generated["capacities"])
        path = inputs / (generated["id"] + ".txt")
        path.write_bytes(payload)
        loads = [[sum(quantities[k] for k in route) for route in period]
                 for period, quantities in zip(start["routes"], start["quantities"], strict=True)]
        record = {**generated, "state": start, "sha256": sha(path), "n": physical["n"],
                  "horizon": physical["H"], "bins": physical["M"],
                  "return_limit": physical["deadline"], "start_loads": loads,
                  "arm_order_indices": orders[generated["family"]]}
        cases.append(record)
        print(json.dumps({"prepared": generated["id"], "verified_cost": start["exact_feasible_objective"]}),
              flush=True)
    if len(cases) != 2 * len(family_order):
        raise ValueError("Incomplete pilot design")
    pairs = defaultdict(list)
    for case in cases:
        pairs[case["family"]].append(case)
    for family_cases in pairs.values():
        a, b = family_cases
        if a["state"] != b["state"] or a["block"] != b["block"]:
            raise ValueError("Capacity variants must use the same start and block")
    write_json(folder / "plan.json", {
        "design": DESIGN, "sources_sha256": source_hashes(), "seconds_per_repair": seconds,
        "order_seed": ORDER_SEED, "cases": cases,
    })
    print(f"Verified and froze {len(cases)} cases in {folder / 'plan.json'}", flush=True)


def configure_threads(cpu):
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    if hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
        cpu = min(allowed) if cpu is None else cpu
        if cpu not in allowed:
            raise ValueError(f"Requested CPU {cpu} is outside the allowed affinity mask")
        os.sched_setaffinity(0, {cpu})
    elif cpu is not None:
        raise ValueError("--cpu requires Linux affinity support")
    return cpu


def ownership(plan):
    return [{k: v for v, route in enumerate(period) for k in route} for period in plan["routes"]]


def changes(start, retained):
    vehicle_moves, changed_visits = 0, 0
    for previous, current in zip(ownership(start), ownership(retained), strict=True):
        vehicle_moves += sum(previous[k] != current[k] for k in previous.keys() & current.keys())
        changed_visits += len(previous.keys() ^ current.keys())
    return {"vehicle_changes_at_shared_visits": vehicle_moves,
            "added_or_removed_customer_period_visits": changed_visits}


def summarize(rows, arms):
    by_arm = {}
    for arm in arms:
        outcomes = [row["arms"][arm] for row in rows]
        by_arm[arm] = {
            "verified_improvements": sum(r["improved"] for r in outcomes),
            "eligible_candidates": sum(r["eligible_candidate"] for r in outcomes),
            "conditional_certificates": sum(r["conditional_optimum"] for r in outcomes),
            "timeouts": sum(r["timed_out"] for r in outcomes),
            "statuses": dict(Counter(r["status"] for r in outcomes)),
            "median_seconds": median(r["wall_seconds"] for r in outcomes),
            "with_vehicle_changes": sum(r["changes"]["vehicle_changes_at_shared_visits"] > 0 for r in outcomes),
            "with_visit_changes": sum(r["changes"]["added_or_removed_customer_period_visits"] > 0 for r in outcomes),
        }
    comparisons = {}
    for challenger in ("fixed_exact", "swap_exact", "joint_greedy"):
        counts, gaps, by_family = Counter(), [], defaultdict(list)
        for row in rows:
            start = Fraction(row["start_cost"])
            exact, other = (Fraction(row["arms"][arm]["retained"]["exact_feasible_objective"])
                            for arm in ("joint_exact", challenger))
            delta = other - exact
            counts["win" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
            if start:
                gap = 100 * delta / start
                gaps.append(gap)
                by_family[row["family"]].append(gap)
        comparisons[f"joint_exact_vs_{challenger}"] = {
            **{key: counts[key] for key in ("win", "tie", "loss")},
            "family_equal_mean_advantage_pp": float(mean(mean(gaps) for gaps in by_family.values())) if gaps else None,
            "median_case_advantage_pp": float(median(gaps)) if gaps else None,
            "nonzero_start_cases": len(gaps),
        }
    return {"cases": len(rows), "families": len({r["family"] for r in rows}),
            "arms": by_arm, "comparisons": comparisons}


@contextmanager
def exclusive_run(folder):
    """Prevent two processes from replacing the same comparison checkpoint."""
    with (folder / "runtime.lock").open("a+b") as lease:
        try:
            if os.name == "nt":
                import msvcrt
                lease.seek(0)
                msvcrt.locking(lease.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Pilot output is already in use: {folder}") from error
        yield


def execute(folder, cpu):
    selected_cpu = configure_threads(cpu)
    import numpy
    import scipy
    from threadpoolctl import threadpool_info
    from fleet_repair import ARMS, repair

    plan_path = folder / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if plan["design"] != DESIGN or plan["sources_sha256"] != source_hashes():
        raise ValueError("Pilot source differs from the prepared plan")
    if any(pool["num_threads"] != 1 for pool in threadpool_info()):
        raise ValueError("A loaded numerical library has more than one thread")
    seconds = plan["seconds_per_repair"]
    runtime = {"plan_sha256": sha(plan_path), "platform": platform.platform(),
               "host": platform.node(), "python": platform.python_version(), "numpy": numpy.__version__,
               "scipy": scipy.__version__, "cpu_affinity": selected_cpu, "threads": 1,
               "arms": list(ARMS), "seconds_per_repair": seconds}
    runtime_path = folder / "runtime.json"
    if runtime_path.exists():
        if json.loads(runtime_path.read_text(encoding="utf-8")) != runtime:
            raise ValueError("Resume requires the same host, Python environment, CPU and plan")
    else:
        write_json(runtime_path, runtime)
    result_dir = folder / "results"
    result_dir.mkdir(exist_ok=True)
    rows = []
    # SciPy forwards the frozen HiGHS-specific options and emits these two warnings.
    warnings.filterwarnings("ignore", message="Unrecognized options detected", module="fleet_repair")
    for case in plan["cases"]:
        cid = case["id"]
        input_path = folder / "inputs" / (cid + ".txt")
        if sha(input_path) != case["sha256"]:
            raise ValueError(f"Frozen input changed: {cid}")
        path = result_dir / (cid + ".json")
        order = [ARMS[index] for index in case["arm_order_indices"]]
        start_cost = case["state"]["exact_feasible_objective"]
        identity = {"id": cid, "family": case["family"], "regime": case["regime"],
                    "input_sha256": case["sha256"], "start_cost": start_cost, "block": case["block"],
                    "arm_order": order, "plan_sha256": runtime["plan_sha256"]}
        if path.exists():
            row = json.loads(path.read_text(encoding="utf-8"))
            if any(row[key] != value for key, value in identity.items()) or set(row["arms"]) != set(ARMS):
                raise ValueError(f"Result checkpoint differs from its plan: {cid}")
        else:
            physical = parse_instance(input_path.read_bytes())
            outcomes = {}
            for arm in order:
                record = repair(physical, case["state"], case["capacities"], case["block"],
                                seconds, arm=arm)
                record["changes"] = changes(case["state"], record["retained"])
                outcomes[arm] = record
            row = {**identity, "arms": outcomes}
            write_json(path, row)
        exact = row["arms"]["joint_exact"]
        exact_cost = Fraction(exact["retained"]["exact_feasible_objective"])
        if exact["conditional_optimum"] and any(
            Fraction(arm["retained"]["exact_feasible_objective"]) < exact_cost
            for arm in row["arms"].values()
        ):
            raise ValueError(f"A verified control beats a certified joint optimum: {cid}")
        rows.append(row)
        print(json.dumps({"case": cid, "completed": len(rows), "planned": len(plan["cases"]),
                          "costs": {arm: result["retained"]["exact_feasible_objective"]
                                    for arm, result in row["arms"].items()}}), flush=True)
    summary = summarize(rows, ARMS)
    summary["by_capacity_regime"] = {regime: summarize([row for row in rows if row["regime"] == regime], ARMS)
                                     for regime in dict.fromkeys(row["regime"] for row in rows)}
    write_json(folder / "summary.json", summary)
    print(folder / "summary.json", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="operation", required=True)
    freeze, run = sub.add_parser("prepare"), sub.add_parser("run")
    for parser in (freeze, run):
        parser.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--seconds", type=float, default=6.)
    run.add_argument("--cpu", type=int)
    args = cli.parse_args()
    if args.operation == "prepare":
        prepare(args.output, args.seconds)
    else:
        with exclusive_run(args.output):
            execute(args.output, args.cpu)


if __name__ == "__main__":
    main()
