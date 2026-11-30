# Two-vehicle experiments

This directory contains the FIFO iterated local search, coordinated block
repair, and regret reinsertion control used in the fleet study.

## Verify the reported results

Use Python 3.12 or 3.13. From this directory:

    python -m pip install -r code/experiments/fleet_repair/requirements-ils.txt
    python check.py --output tables

The verifier checks the frozen source and input hashes, recomputes the
feasibility and exact cost of all 528 final plans, and reconstructs the
ablation and confirmation results, decoder replay statistics, and the
360 fixed-block comparisons. Each output is a JSON table. To run the
algorithm tests:

    python -B -m unittest discover -s code/experiments/fleet_repair -p "test_fleet_*.py"

## Run a fresh confirmation study

On Linux, from this directory:

    PREPARE_ARGS="--cohort confirm-h6 --families 12 --seeds 2 --arms ils_joint_greedy,ils_c" \
      bash code/experiments/fleet_repair/run_ils_server.sh fresh-confirmation 1

The last argument is the worker count. For concurrent timing comparisons,
set CPU_LIST to the allowed cores of the same type, one worker per physical
core. The runner uses 120 seconds per arm, and different hardware can
produce different endpoints under this time budget.

For a fresh four-arm ablation, use a separate copy of this directory, replace
code/experiments/fleet_repair/run_ils_experiment.py with data/ablation-runner.py,
then invoke run_ils_server.sh with a new output directory and its default
preparation options. The archived ablation and confirmation plans contain
the original seeds, starting plans, and source hashes.

## Retained study records

data/study-records.zip contains 36 synthetic input files, the two frozen
plans and their results, final solution plans, timing traces, replay and
diagnosis records, and the per-block outcomes used for the fixed-state
comparison. Run and environment records use a common label for the study
server. The per-call states used for the decoder replay, original worker
logs, and earlier baseline runs used to select the fixed-state panel are
retained separately. The fixed-state runner uses the earlier baseline
endpoints as input. Additional material is available from the
corresponding author listed in the repository README.
