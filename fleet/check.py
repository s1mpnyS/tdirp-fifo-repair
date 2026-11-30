"""Verify the retained fleet plans and reconstruct the reported comparisons."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
RUNNER = "code/experiments/fleet_repair/run_ils_experiment.py"
sys.path.insert(0, str((ROOT / RUNNER).parent))

from run_ils_experiment import physical_of, summarize
from fleet_verify import verify_fleet


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_runs(folder, cohort, expected_runs):
    plan = read_json(folder / "plan.json")
    plan_hash = sha256((folder / "plan.json").read_bytes()).hexdigest()
    for name, expected_hash in plan["sources_sha256"].items():
        source = ROOT / ("data/ablation-runner.py" if cohort == "ablation" and name == RUNNER else name)
        require(sha256(source.read_bytes()).hexdigest() == expected_hash, f"Source changed: {source}")
    cases = {case["id"]: case for case in plan["cases"]}
    instances = {name: physical_of(folder, case) for name, case in cases.items()}
    starts = {
        name: Fraction(verify_fleet(instances[name], case["state"], case["capacities"])["exact_feasible_objective"])
        for name, case in cases.items()
    }
    rows = [read_json(path) for path in sorted((folder / "results").glob("*.json"))]
    by_key = {(row["case"], row["seed"], row["arm"]): row for row in rows}
    planned = {(pair["case"], pair["seed"], arm) for pair in plan["pairs"] for arm in pair["arms"]}
    require(len(rows) == expected_runs and by_key.keys() == planned, f"Incomplete cohort: {cohort}")
    for pair in plan["pairs"]:
        name, seed, arms = pair["case"], pair["seed"], pair["arms"]
        case = cases[name]
        matched = [by_key[name, seed, arm] for arm in arms]
        for position, row in enumerate(matched):
            require(row["plan_sha256"] == plan_hash and row["input_sha256"] == case["sha256"], f"Input mismatch: {name}")
            require(row["arm_order"] == arms and row["arm_position"] == position, f"Arm order mismatch: {name}")
            require(Fraction(row["start_cost"]) == starts[name], f"Initial cost mismatch: {name}")
            observed = Fraction(row["best_cost"])
            checked = verify_fleet(instances[name], row["best"], case["capacities"])
            require(observed == Fraction(checked["exact_feasible_objective"]), f"Final cost mismatch: {name}")
            trace = row["trace"]
            require(all(0 <= stamp <= plan["seconds"] for stamp, _ in trace), f"Trace exceeds budget: {name}")
            require(Fraction(trace[-1][1]) == observed, f"Final trace cost mismatch: {name}")
        require(len({(row["host"], row["cpu"]) for row in matched}) == 1, f"Unmatched CPU: {name}")

    reference = read_json(folder / "summary.json")
    with redirect_stdout(io.StringIO()):
        summarize(folder)
    result = read_json(folder / "summary.json")
    require(result == reference, f"Summary differs from archived results: {cohort}")
    return result


def check_block_probe(folder):
    trials = [read_json(path) for path in sorted((folder / "blocks").glob("*.json"))]
    require(len(trials) == 60, "Expected 60 block-probe endpoints")
    require(all(Counter(b["order"] for b in t["blocks"]) == {"CG": 3, "GC": 3}
                for t in trials), "Block-probe order imbalance")
    blocks = [b for trial in trials for b in trial["blocks"]]
    improving = [b for b in blocks if b["greedy"]["improved"]]

    def reduction(block, cost):
        return Fraction(block["start_cost"]) - Fraction(cost)

    total_gain = sum(reduction(b, b["greedy"]["cost"]) for b in improving)
    share = {
        key: float(sum(reduction(b, b["C"][key]) for b in improving) / total_gain)
        for key in ("best_at_greedy_time", "best_at_budget")
    }
    reference = read_json(folder / "summary.json")
    c_improves = sum(b["C"]["improved"] for b in blocks)
    require((len(blocks), len(improving), c_improves) ==
            (reference["blocks"], reference["greedy_improves"], reference["C_improves_by_budget"]),
            "Block-probe counts differ from the archive")
    require(share["best_at_budget"] == reference["on_greedy_improving_blocks"]
            ["share_of_greedy_gain_recovered_by_C_at_budget"], "Block-probe aggregate differs from the archive")
    decomposition = {}
    for metric in ("order_only", "assignment_only", "outside_quantities_fixed"):
        values = [(b, b["decomposition"][metric]) for b in improving if b["decomposition"][metric] is not None]
        decomposition[metric] = {
            "infeasible": len(improving) - len(values),
            "share_of_greedy_gain_on_feasible": float(sum(reduction(b, cost) for b, cost in values)
                                                    / sum(reduction(b, b["greedy"]["cost"]) for b, _ in values)),
        }
        require(decomposition[metric]["infeasible"] == reference["decomposition"][metric]["infeasible"]
                and decomposition[metric]["share_of_greedy_gain_on_feasible"] ==
                reference["decomposition"][metric]["share_of_full_gain_on_feasible"],
                f"Block-probe decomposition differs for {metric}")
    return {
        "endpoints": len(trials),
        "blocks": len(blocks),
        "greedy_improves": len(improving),
        "C_improves": c_improves,
        "C_better_than_greedy": sum(Fraction(b["C"]["best_at_budget"]) < Fraction(b["greedy"]["cost"]) for b in blocks),
        "share_of_greedy_gain_recovered_by_C": share,
        "decomposition": decomposition,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directory for the reconstructed JSON tables")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="tdirp-fleet-") as name:
        base = Path(name)
        with ZipFile(ROOT / "data/study-records.zip") as archive:
            archive.extractall(base)
        result = {
            "ablation": check_runs(base / "ablation", "ablation", 480),
            "confirmation": check_runs(base / "confirmation", "confirmation", 48),
            "block-probe": check_block_probe(base / "block-probe-h6"),
        }
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, table in result.items():
            (args.output / f"{name}.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    confirmation = result["confirmation"]["by_horizon"]["6"]["ils_joint_greedy_vs_ils_c"]
    print("Verified 528 final plans and reconstructed the fleet comparisons.")
    print(f"Six-period confirmation: {confirmation['family_equal_mean_gain_pp']:.3f}% mean cost reduction, "
          f"{confirmation['families_better']}/{confirmation['families']} families better, "
          f"paired Wilcoxon p={confirmation['wilcoxon_p_families']:.5f}.")
    print("Reconstructed 360 fixed-block comparisons.")


if __name__ == "__main__":
    main()
