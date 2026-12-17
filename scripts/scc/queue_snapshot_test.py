"""Queue the test evals (PPL, passkey, RULER) for an early snapshot of finished sweeps.

For each sweep's selected run, takes the snapshot with the highest validation passkey at 16k
(`val_history.jsonl`; ties: the earlier step), so every seed follows the same rule, and writes a
new sweep `<name>_snap_s<step>` that has only the test stages. Nothing is trained.
Run on an SCC login node, from the checkout that owns the sweeps:

    source scripts/scc/env.sh
    uv run python scripts/scc/queue_snapshot_test.py outputs/sweeps/d1214_pos_only_s{1,2} --dry-run
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from posext.pipeline import _write_json, load_plan, qsub_commands, ruler_test_ready, run_qsub

STAGES = ("test", "ruler", "ruler_merge")


def best_snapshot(run_dir: Path) -> tuple[int, float]:
    """(step, validation passkey at 16k) of the snapshot that keeps passkey best."""
    rows = [json.loads(line) for line in (run_dir / "val_history.jsonl").read_text().splitlines() if line]
    row = max(rows, key=lambda r: (r["passkey@16384"], -r["step"]))
    return int(row["step"]), float(row["passkey@16384"])


def snapshot_plan(sweep_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """(plan, selection) of the test-only sweep for this sweep's best snapshot."""
    source = load_plan(sweep_dir)
    best = json.loads((sweep_dir / "selection.json").read_text())["best"]
    step, passkey = best_snapshot(Path(best["run_dir"]))
    snapshot = f"{best['run_dir']}/snapshots/step_{step}"
    if not (Path(snapshot) / "positional.safetensors").is_file():
        raise SystemExit(f"no positional.safetensors in {snapshot}")
    name = f"{source['name']}_snap_s{step}"
    variant = {"index": 1, "name": f"{best['name']}__step{step}", "overrides": best["overrides"],
               "run_dir": snapshot, "trainable": False, "model_args": ["--run", snapshot]}
    plan = copy.deepcopy(source)
    plan.update(name=name, sweep_dir=f"outputs/sweeps/{name}", results_dir=f"results/sweeps/{name}",
                variants=[variant], jobs={}, note=f"test evals of {snapshot}; no training")
    selection = {"sweep": name, "metric": "snapshot_val_passkey", "best": variant,
                 "note": f"highest validation passkey@16k of the run ({passkey:.2f}, step {step})"}
    return plan, selection


def add_queue_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--no-ruler", action="store_true", help="test PPL and passkey only (one job per sweep)")
    p.add_argument("--gpu-memory", default=None, help="default: the pipeline's")
    p.add_argument("--dry-run", action="store_true")


def queue_test_stages(plan: dict[str, Any], selection: dict[str, Any], args: argparse.Namespace) -> None:
    """Write the test-only sweep and submit its stages (`args`: see `add_queue_args`)."""
    job_args = argparse.Namespace(train_hours=None, test_hours=4.0, ruler_hours=12.0, max_concurrent=None,
                                  gpu_memory=args.gpu_memory, gpu_type=None, ruler_tasks=None, ruler_lengths=None)
    if args.no_ruler:
        plan["eval"]["ruler"] = False
    elif not args.dry_run and not ruler_test_ready(plan["eval"]["ruler_tasks"], plan["eval"]["ruler_lengths"]):
        raise SystemExit("RULER test data not found: run `source scripts/scc/env.sh` first (POSEXT_DATA_CACHE)")
    out = Path(plan["sweep_dir"])
    print(f"{plan['name']}: {selection['note']}")
    cmds = {s: c for s, c in qsub_commands(plan, job_args, prepare_ruler=False).items() if s in STAGES}
    for cmd in cmds.values():
        if "{select}" in cmd:  # nothing to wait for: the selection is written below
            i = cmd.index("{select}")
            del cmd[i - 1:i + 1]
    if args.dry_run:
        for stage, cmd in cmds.items():
            print(f"# {stage}\n{' '.join(cmd)}")
        return
    if (out / "plan.json").exists():
        raise SystemExit(f"{out} already exists: not queued again")
    (out / "logs").mkdir(parents=True)
    _write_json(out / "selection.json", selection)
    _write_json(out / "plan.json", plan)
    try:
        for stage, cmd in cmds.items():
            plan["jobs"][stage] = run_qsub([c.format(**plan["jobs"]) if c.startswith("{") else c for c in cmd])
            print(f"submitted {stage:12s} job {plan['jobs'][stage]}")
    finally:
        plan["submitted"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _write_json(out / "plan.json", plan)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sweep_dirs", nargs="+", type=Path)
    add_queue_args(p)
    args = p.parse_args()
    for sweep_dir in args.sweep_dirs:
        queue_test_stages(*snapshot_plan(sweep_dir), args)


if __name__ == "__main__":
    main()
