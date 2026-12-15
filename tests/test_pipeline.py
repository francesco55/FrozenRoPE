"""CPU tests for the SCC sweep pipeline (posext.pipeline): plan, selection, job chaining, stages."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pytest
import torch
import yaml

from posext import pipeline as pl
from posext.config import config_from_dict, load_config

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs" / "rq1" / "learned_freq_temp_head.yaml"


def _submit_args(*argv: str):
    return pl.parse_args(["submit", str(BASE), *argv])


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake repo root (cwd) with the files submit checks for; RULER root present, no test data."""
    (tmp_path / "posext").mkdir()
    (tmp_path / "posext" / "pipeline.py").write_text("")
    (tmp_path / "scripts" / "scc").mkdir(parents=True)
    (tmp_path / "scripts" / "scc" / "sweep_stage.qsub").write_text("")
    (tmp_path / "RULER" / "scripts").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("POSEXT_RULER_ROOT", str(tmp_path / "RULER"))
    monkeypatch.setenv("POSEXT_DATA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("POSEXT_ROOT", str(tmp_path))
    return tmp_path


def test_parse_value_and_sweep() -> None:
    assert pl.parse_value("1e-3") == pytest.approx(1e-3)  # YAML 1.1 would keep this a string
    assert pl.parse_value("500") == 500 and isinstance(pl.parse_value("500"), int)
    assert pl.parse_value("true") is True
    assert pl.parse_value("adascale") == "adascale"
    assert pl.parse_sweep("train.lr=1e-3, 3e-2") == ("train.lr", ["1e-3", "3e-2"])
    for bad in ("train.lr", "train.lr=", "=1,2", "train.lr=1,1"):
        with pytest.raises(ValueError):
            pl.parse_sweep(bad)


def test_expand_grid_names_and_configs(tmp_path: Path) -> None:
    base = yaml.safe_load(BASE.read_text())
    axes = [("train.lr", ["1e-2", "3e-2"]), ("pos.temp.form", ["adascale", "constant"]), ("train.steps", ["200"])]
    variants, raws = pl.expand_variants(base, axes, tmp_path / "sw")
    assert [v.index for v in variants] == [1, 2, 3, 4]
    assert variants[0].name == "rq1_learned_freq_temp_head__lr1e-2_formadascale"
    assert variants[3].name == "rq1_learned_freq_temp_head__lr3e-2_formconstant"
    for v, raw in zip(variants, raws):
        path = Path(v.config)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(raw))
        cfg = load_config(path)
        assert cfg.name == v.name and cfg.output_dir == v.run_dir
        assert cfg.train.steps == 200  # single-value axis: override, not in the name
        assert cfg.train.lr == v.overrides["train.lr"]
        assert cfg.pos["temp"]["form"] == v.overrides["pos.temp.form"]
        assert cfg.pos["temp"]["length_source"] == "tokens"  # untouched base keys survive
        assert cfg.wandb.run_name == v.name
    assert base["train"]["lr"] == 1.0e-3  # base not mutated


def test_expand_rejects_bad_sweeps(tmp_path: Path) -> None:
    base = yaml.safe_load(BASE.read_text())
    with pytest.raises(ValueError, match="Unknown"):
        pl.expand_variants(base, [("train.lrr", ["1", "2"])], tmp_path)
    with pytest.raises(ValueError):
        pl.expand_variants(base, [("pos.granularity", ["head", "pixel"])], tmp_path)
    with pytest.raises(ValueError, match="set by the pipeline"):
        pl.expand_variants(base, [("output_dir", ["a", "b"])], tmp_path)


BASELINES = sorted((ROOT / "configs" / "rq1").glob("[!_]*.yaml"))


@pytest.mark.parametrize("path", [p for p in BASELINES if yaml.safe_load(p.read_text())["pos"]["mode"] in pl.TRAINING_FREE_MODES], ids=lambda p: p.name)
def test_baseline_configs_become_eval_flags(path: Path, tmp_path: Path) -> None:
    """Every shipped training-free config maps onto eval CLI flags with identical settings."""
    from posext.eval.common import pos_from_args
    from posext.eval.passkey import parse_args as passkey_args
    from posext.eval.ppl import parse_args as ppl_args
    from posext.models.positional import PosConfig

    base = yaml.safe_load(path.read_text())
    (v,), _ = pl.expand_variants(base, [], tmp_path)
    assert not v.trainable and "--run" not in v.model_args
    want = PosConfig.from_dict(base["pos"]).to_dict()
    from posext.eval.ruler import parse_args as ruler_args

    parsers = (ppl_args, passkey_args, lambda a: ruler_args(["run", *a, "--split", "test"]))
    for parse in parsers:  # every eval CLI accepts the flags and rebuilds the same pos
        ns = parse(v.model_args)
        assert PosConfig.from_dict(pos_from_args(ns)).to_dict() == want


def test_eval_model_args_values_and_rejection() -> None:
    args = pl.eval_model_args({"mode": "yarn", "yarn": {"factor": 4, "beta_fast": 64, "beta_slow": 2,
                                                        "attention_factor": 1.2}}, "m")
    assert args == ["--model", "m", "--pos-mode", "yarn", "--factor", "4.0", "--beta-fast", "64.0",
                    "--beta-slow", "2.0", "--attention-factor", "1.2"]
    assert pl.eval_model_args({"mode": "pi", "pi_factor": 6}, "m")[-2:] == ["--factor", "6.0"]
    assert pl.eval_model_args({"mode": "none"}, "m") == ["--model", "m", "--pos-mode", "none"]
    with pytest.raises(ValueError, match="not expressible"):  # eval CLIs have no --truncate flag
        pl.eval_model_args({"mode": "yarn", "yarn": {"truncate": False}}, "m")
    with pytest.raises(ValueError, match="not expressible"):
        pl.eval_model_args({"mode": "pi", "native_len": 2048}, "m")


def test_submit_default_metric_is_passkey(repo: Path) -> None:
    plan = pl.submit(_submit_args("--name", "metric_default", "--no-ruler", "--dry-run"), qsub=lambda c: "1")
    assert plan["selection"]["metric"] == "passkey"


def test_rank_variants_metrics() -> None:
    rows = [
        {"index": 1, "nll": 3.00, "passkey_accuracy": 0.50},
        {"index": 2, "nll": 2.90, "passkey_accuracy": 0.40},  # best PPL
        {"index": 3, "nll": 2.95, "passkey_accuracy": 0.90},  # best passkey, best combined
    ]
    assert [r["index"] for r in pl.rank_variants(rows, "ppl")] == [2, 3, 1]
    assert [r["index"] for r in pl.rank_variants(rows, "passkey")] == [3, 1, 2]
    # Equal weights recover the YaRN-grid formula; default (0.25/0.75) still picks the passkey leader.
    combined = pl.rank_variants(rows, "combined", nll_weight=0.5, passkey_weight=0.5)
    assert combined[0]["index"] == 3
    assert pl.rank_variants(rows, "combined")[0]["index"] == 3
    from posext.baselines.yarn_grid import combined_score

    nlls, accs = [r["nll"] for r in rows], [r["passkey_accuracy"] for r in rows]
    mean = lambda xs: sum(xs) / len(xs)
    std = lambda xs: (sum((x - mean(xs)) ** 2 for x in xs) / len(xs)) ** 0.5
    for r in combined:
        ref = combined_score(r["nll"], r["passkey_accuracy"], mean(nlls), std(nlls), mean(accs), std(accs))
        assert r["score"] == pytest.approx(ref)
    # One candidate: z-scores are 0, still selected.
    assert pl.rank_variants(rows[:1], "combined")[0]["score"] == 0.0


def test_submit_chains_jobs_and_is_idempotent(repo: Path) -> None:
    calls: list[list[str]] = []

    def fake_qsub(cmd: list[str]) -> str:
        calls.append(cmd)
        return str(100 + len(calls))

    args = _submit_args("--sweep", "train.lr=1e-2,3e-2", "--name", "t1", "--gpu-type", "A100", "--max-concurrent", "1")
    plan = pl.submit(args, qsub=fake_qsub)
    stages = [c[c.index("-N") + 1] for c in calls]
    assert stages == ["sw-train-t1", "sw-rulerprep-t1", "sw-select-t1", "sw-test-t1", "sw-ruler-t1",
                      "sw-rulermerge-t1"]
    train, prep, select, test, ruler, merge = calls
    assert train[train.index("-t") + 1] == "1-2" and train[train.index("-tc") + 1] == "1"
    assert "gpu_type=A100" in train and "gpus=1" in train and "gpu_memory=40G" in train
    assert "STAGE=variant" in train[train.index("-v") + 1]
    assert "-hold_jid" not in train and "-hold_jid" not in prep
    assert prep[-1].endswith("ruler_prepare.qsub") and "SPLIT=test" in prep[prep.index("-v") + 1]
    assert select[select.index("-hold_jid") + 1] == "101" and "gpus=1" not in select
    assert test[test.index("-hold_jid") + 1] == "103"
    assert ruler[ruler.index("-hold_jid") + 1] == "103,102"
    assert ruler[ruler.index("-t") + 1] == "1-3"  # one task per length
    assert merge[merge.index("-hold_jid") + 1] == "105" and "gpus=1" not in merge
    assert all(f"POSEXT_ROOT={repo}" in c[c.index("-v") + 1] for c in calls)

    saved = pl.load_plan(repo / plan["sweep_dir"])
    assert saved["jobs"] == {"train": "101", "ruler_prepare": "102", "select": "103", "test": "104", "ruler": "105",
                             "ruler_merge": "106"}
    assert len(list((repo / plan["sweep_dir"] / "configs").glob("*.yaml"))) == 2
    assert (repo / plan["sweep_dir"] / "logs").is_dir()

    # Same command again: allowed (resubmission). Different plan, same name: refused.
    pl.submit(args, qsub=fake_qsub)
    with pytest.raises(SystemExit, match="different plan"):
        pl.submit(_submit_args("--sweep", "train.lr=1e-1,3e-2", "--name", "t1"), qsub=fake_qsub)


def test_submit_skips_prepare_when_ruler_data_ready(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pl, "ruler_test_ready", lambda tasks, lengths: True)
    calls: list[list[str]] = []
    pl.submit(_submit_args("--sweep", "train.lr=1e-2", "--name", "t2"), qsub=lambda c: calls.append(c) or str(len(calls)))
    names = [c[c.index("-N") + 1] for c in calls]
    assert names == ["sw-train-t2", "sw-select-t2", "sw-test-t2", "sw-ruler-t2", "sw-rulermerge-t2"]
    assert calls[3][calls[3].index("-hold_jid") + 1] == "2"


def test_submit_no_ruler_and_dry_run(repo: Path) -> None:
    def no_qsub(cmd: list[str]) -> str:
        raise AssertionError("dry run must not submit")

    plan = pl.submit(_submit_args("--sweep", "train.lr=1e-2,3e-2", "--name", "t3", "--dry-run"), qsub=no_qsub)
    assert not (repo / plan["sweep_dir"]).exists()
    calls: list[list[str]] = []
    pl.submit(_submit_args("--name", "t4", "--no-ruler"), qsub=lambda c: calls.append(c) or str(len(calls)))
    assert [c[c.index("-N") + 1] for c in calls] == ["sw-train-t4", "sw-select-t4", "sw-test-t4"]


def test_ruler_test_ready(repo: Path) -> None:
    from posext.eval.ruler import data_file, default_data_root
    from posext.models.build import DEFAULT_MODEL

    assert not pl.ruler_test_ready("niah_single_1", "4096")
    path = data_file(default_data_root(DEFAULT_MODEL), 4096, "niah_single_1", "test")
    path.parent.mkdir(parents=True)
    path.write_text("")
    meta = {"seed": 42, "split": "test", "num_samples": 500}
    path.with_suffix(".meta.json").write_text(json.dumps(meta))
    assert pl.ruler_test_ready("niah_single_1", "4096")
    path.with_suffix(".meta.json").write_text(json.dumps({**meta, "num_samples": 20}))
    assert not pl.ruler_test_ready("niah_single_1", "4096")


def _fake_val(run_dir: Path, nll: float, acc: float) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    lengths = {str(L): {"nll": nll, "ppl": 2.718281828 ** nll} for L in (4096, 8192, 16384)}
    (run_dir / "val_ppl.json").write_text(json.dumps({"lengths": lengths}))
    (run_dir / "val_passkey.json").write_text(json.dumps({"accuracy": acc, "by_length": {"16384": acc}}))


def test_stages_end_to_end_with_fake_commands(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = pl.submit(_submit_args("--sweep", "train.lr=1e-2,3e-2,1e-1", "--name", "t5"), qsub=lambda c: "1")
    sweep_dir = Path(plan["sweep_dir"])
    v1, v2, v3 = (Path(v["run_dir"]) for v in plan["variants"])

    ran: list[list[str]] = []

    def fake_run(cmd: list[str]) -> None:
        ran.append(cmd)
        module = cmd[2]
        if module == "posext.train":
            out = Path(load_config(cmd[cmd.index("--config") + 1]).output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "train_summary.json").write_text("{}")
        else:
            out = Path(cmd[cmd.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            fake = {
                "posext.eval.ppl": {"lengths": {"16384": {"nll": 3.0, "ppl": 20.1}}},
                "posext.eval.passkey": {"accuracy": 0.9, "by_length": {"16384": 0.8}},
                "posext.eval.ruler": {"avg": 50.0, "avg_by_length": {"16384": 40.0}, "complete": True},
            }[module]
            out.write_text(json.dumps(fake))

    pl.stage_variant(sweep_dir, 1, run=fake_run)
    assert [c[2] for c in ran] == ["posext.train", "posext.eval.ppl", "posext.eval.passkey"]
    assert "--resume" in ran[0]
    assert ran[1][ran[1].index("--split") + 1] == "validation"
    assert ran[2][ran[2].index("--seed") + 1] == "0"
    ran.clear()
    pl.stage_variant(sweep_dir, 1, run=fake_run)  # everything done: nothing re-runs
    assert ran == []

    # Variant 3 never finished; 2 is best on both metrics.
    _fake_val(v1, 3.0, 0.5)
    _fake_val(v2, 2.9, 0.9)
    shutil.rmtree(v3, ignore_errors=True)
    sel = pl.stage_select(sweep_dir)
    assert sel["best"]["name"] == plan["variants"][1]["name"]
    assert sel["missing"] == [plan["variants"][2]["name"]]

    pl.stage_test(sweep_dir, run=fake_run)
    for i in (1, 2, 3):
        pl.stage_ruler(sweep_dir, i, run=fake_run)
    test_ppl, test_pk, ruler, _, ruler16 = ran
    assert [c[c.index("--lengths") + 1] for c in ran[2:]] == ["4096", "8192", "16384"]
    assert len({c[c.index("--pred-dir") + 1] for c in ran[2:]}) == 1  # one shared prediction dir
    assert ruler16[ruler16.index("--out") + 1].endswith("result_16384.json")
    assert "--max-samples" not in ruler
    assert test_ppl[test_ppl.index("--run") + 1] == str(v2)
    assert test_ppl[test_ppl.index("--split") + 1] == "test"
    assert test_pk[test_pk.index("--seed") + 1] == "1"
    assert ruler[3] == "run" and ruler[ruler.index("--split") + 1] == "test"
    ran.clear()
    pl.stage_test(sweep_dir, run=fake_run)
    for i in (1, 2, 3):
        pl.stage_ruler(sweep_dir, i, run=fake_run)
    assert ran == []
    assert "cells with results: 16384, 4096, 8192" in pl.status(sweep_dir)

    import posext.eval.ruler as ruler_mod

    def fake_score(pred_dir, *, tasks, lengths):
        assert list(lengths) == [4096, 8192, 16384] and len(tasks) == 8
        return {"avg": 50.0, "avg_by_length": {"16384": 40.0}, "complete": True}

    monkeypatch.setattr(ruler_mod, "score_ruler", fake_score)
    merged = pl.stage_ruler_merge(sweep_dir)
    assert merged["tag"] == sel["best"]["name"] and merged["source"] == ["--run", str(v2)]
    text = pl.status(sweep_dir)
    assert "<- selected" in text and "PPL@16384=20.100" in text and "avg=50.0" in text
    Path(pl.test_paths(plan, sel["best"]["name"])["ppl"]).write_text("{}")  # odd file: no crash
    assert "unexpected format" in pl.status(sweep_dir)


def test_select_fails_when_nothing_finished(repo: Path) -> None:
    plan = pl.submit(_submit_args("--name", "t6"), qsub=lambda c: "1")
    with pytest.raises(SystemExit, match="nothing to select"):
        pl.stage_select(Path(plan["sweep_dir"]))
    assert "Not selected yet" in pl.status(Path(plan["sweep_dir"]))


def test_variant_stage_stops_if_training_unfinished(repo: Path) -> None:
    plan = pl.submit(_submit_args("--name", "t7"), qsub=lambda c: "1")
    with pytest.raises(RuntimeError, match="did not finish"):
        pl.stage_variant(Path(plan["sweep_dir"]), 1, run=lambda cmd: None)


def test_hms() -> None:
    assert pl.hms(6) == "6:00:00"
    assert pl.hms(0.5) == "0:30:00"
    assert pl.hms(24.25) == "24:15:00"


def test_ruler_lists_survive_qsub_v(repo: Path) -> None:
    """Regression (SCC dry run): qsub -v splits on commas, so prepare gets a:b lists."""
    args = _submit_args("--name", "t10", "--ruler-tasks", "niah_single_1,niah_single_2",
                        "--ruler-lengths", "4096,8192", "--dry-run")
    cmds = pl.qsub_commands(pl.build_plan(args)[0], args, prepare_ruler=True)
    env = cmds["ruler_prepare"][cmds["ruler_prepare"].index("-v") + 1]
    assert "TASKS=niah_single_1:niah_single_2" in env and "LENGTHS=4096:8192" in env
    assert env.count(",") == env.count("=") - 1  # commas only between variables
    script = (ROOT / "scripts" / "scc" / "ruler_prepare.qsub").read_text()
    assert '"${TASKS//:/,}"' in script and '"${LENGTHS//:/,}"' in script


def test_ruler_smoke_options_reach_the_ruler_command(repo: Path) -> None:
    args = _submit_args("--name", "t8", "--ruler-tasks", "niah_single_1", "--ruler-lengths", "4096",
                        "--ruler-max-samples", "5")
    calls: list[list[str]] = []
    plan = pl.submit(args, qsub=lambda c: calls.append(c) or str(len(calls)))
    prep_env = calls[1][calls[1].index("-v") + 1]
    assert "TASKS=niah_single_1" in prep_env and "LENGTHS=4096" in prep_env
    sweep_dir = Path(plan["sweep_dir"])
    _fake_val(Path(plan["variants"][0]["run_dir"]), 3.0, 0.5)
    pl.stage_select(sweep_dir)
    ran: list[list[str]] = []
    pl.stage_ruler(sweep_dir, 1, run=ran.append)
    (cmd,) = ran
    assert cmd[cmd.index("--tasks") + 1] == "niah_single_1"
    assert cmd[cmd.index("--lengths") + 1] == "4096"
    assert cmd[cmd.index("--max-samples") + 1] == "5"


def test_baseline_pipeline_skips_training(repo: Path) -> None:
    """A training-free config runs the same stages, with --pos-mode flags instead of --run."""
    args = pl.parse_args(["submit", str(ROOT / "configs" / "rq1" / "yarn_tuned.yaml"), "--name", "t9"])
    calls: list[list[str]] = []
    plan = pl.submit(args, qsub=lambda c: calls.append(c) or str(len(calls)))
    train = calls[0]
    assert train[train.index("-N") + 1] == "sw-train-t9"  # same chain: val evals still run
    assert train[train.index("-l") + 1] == "h_rt=1:00:00"  # nothing to train: short default
    sweep_dir = Path(plan["sweep_dir"])
    ran: list[list[str]] = []

    def fake_run(cmd: list[str]) -> None:
        ran.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("{}")

    pl.stage_variant(sweep_dir, 1, run=fake_run)
    assert [c[2] for c in ran] == ["posext.eval.ppl", "posext.eval.passkey"]  # no posext.train
    for cmd in ran:
        assert "--run" not in cmd
        assert cmd[cmd.index("--pos-mode") + 1] == "yarn"
        assert cmd[cmd.index("--attention-factor") + 1] == "1.2"
    run_dir = Path(plan["variants"][0]["run_dir"])
    _fake_val(run_dir, 3.0, 0.9)
    best = pl.stage_select(sweep_dir)["best"]
    ran.clear()
    pl.stage_test(sweep_dir, run=fake_run)
    pl.stage_ruler(sweep_dir, 3, run=fake_run)
    assert all(c[c.index("--beta-fast") + 1] == "64.0" for c in ran)
    assert ran[-1][3] == "run" and ran[-1][ran[-1].index("--lengths") + 1] == "16384"
    assert best["model_args"] == plan["variants"][0]["model_args"]


def test_old_plans_without_model_args_still_work() -> None:
    assert pl.model_args({"run_dir": "outputs/x"}) == ["--run", "outputs/x"]


def test_combined_tie_goes_to_lower_nll() -> None:
    """Regression (SCC smoke run): two candidates that each win one metric tie exactly under
    equal weights; float noise used to pick the higher-NLL one. Passkey-heavy defaults break
    the tie toward retrieval instead."""
    rows = [
        {"index": 1, "nll": 5.9947, "passkey_accuracy": 0.333},
        {"index": 2, "nll": 5.8091, "passkey_accuracy": 0.133},
    ]
    ranked = pl.rank_variants(rows, "combined", nll_weight=0.5, passkey_weight=0.5)
    assert ranked[0]["score"] == ranked[1]["score"] == 0.0
    assert ranked[0]["index"] == 2
    assert pl.rank_variants(rows, "combined")[0]["index"] == 1  # default: passkey-weighted


def test_status_no_ruler(repo: Path) -> None:
    plan = pl.submit(_submit_args("--name", "t11", "--no-ruler"), qsub=lambda c: "1")
    sweep_dir = Path(plan["sweep_dir"])
    _fake_val(Path(plan["variants"][0]["run_dir"]), 3.0, 0.5)
    pl.stage_select(sweep_dir)
    assert "not run (--no-ruler)" in pl.status(sweep_dir)


# ---- retest: more test passkey prompts for each sweep's selected model ------------------


def _selected_sweep(name: str) -> Path:
    plan = pl.submit(_submit_args("--name", name, "--no-ruler"), qsub=lambda c: str(500 + len(name)))
    sweep_dir = Path(plan["sweep_dir"])
    _fake_val(Path(plan["variants"][0]["run_dir"]), 3.0, 0.5)
    pl.stage_select(sweep_dir)
    return sweep_dir


def test_retest_submits_holds_and_skips(repo: Path) -> None:
    done = _selected_sweep("r_done")  # selected; select job finished
    pending = Path(pl.submit(_submit_args("--name", "r_pending", "--no-ruler"), qsub=lambda c: "777")["sweep_dir"])
    failed = Path(pl.submit(_submit_args("--name", "r_failed", "--no-ruler"), qsub=lambda c: "888")["sweep_dir"])
    calls: list[list[str]] = []
    args = pl.parse_args(["retest", str(done), str(pending), str(failed), "--passkey-n-per-cell", "50"])
    out = pl.retest(args, qsub=lambda c: calls.append(c) or str(900 + len(calls)), queued=lambda j: j == "777")
    assert out == {"r_done": "901", "r_pending": "902"}  # r_failed: no selection, select job gone
    first, second = calls
    assert "-hold_jid" not in first
    assert second[second.index("-hold_jid") + 1] == "777"  # waits for the still-queued select job
    for c in calls:
        env = c[c.index("-v") + 1]
        assert "STAGE=retest" in env and "PASSKEY_N=50" in env and "gpus=1" in c and "h_rt=2:00:00" in c
        assert "PASSKEY_PROMPT=v2" in env  # standard prompt by default
        assert c[c.index("-N") + 1].startswith("sw-retestv2n50-")
    assert pl.load_plan(pending)["jobs"]  # plan.json untouched (same-plan resubmission still works)
    assert "retest" not in json.dumps(pl.load_plan(done))


def test_retest_dry_run_and_already_done(repo: Path) -> None:
    sweep = _selected_sweep("r_dry")
    args = pl.parse_args(["retest", str(sweep), "--passkey-n-per-cell", "50", "--dry-run"])

    def no_qsub(cmd: list[str]) -> str:
        raise AssertionError("dry run must not submit")

    assert pl.retest(args, qsub=no_qsub, queued=lambda j: False) == {}
    plan = pl.load_plan(sweep)
    best = json.loads((sweep / "selection.json").read_text())["best"]["name"]
    out = pl.retest_path(plan, best, 50, "v2")
    assert out.name == f"test_passkey_v2_n50_{best}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"accuracy": 0.8, "n": 750, "by_length": {"16384": 0.6}}))
    args = pl.parse_args(["retest", str(sweep), "--passkey-n-per-cell", "50"])
    assert pl.retest(args, qsub=no_qsub, queued=lambda j: False) == {}  # v2 result exists: skipped
    assert "passkey v2_n50: acc=0.800  (n=750)" in pl.status(sweep)
    # An existing v1 (original prompt) result does not block a v2 re-test, and keeps its old name.
    v1 = pl.retest_path(plan, best, 20)
    assert v1.name == f"test_passkey_n20_{best}.json"
    v1.write_text(json.dumps({"accuracy": 0.5, "n": 300, "by_length": {"16384": 0.1}}))
    calls: list[list[str]] = []
    args = pl.parse_args(["retest", str(sweep), "--passkey-n-per-cell", "20"])
    assert pl.retest(args, qsub=lambda c: calls.append(c) or "1", queued=lambda j: False) == {"r_dry": "1"}
    assert "passkey n20: acc=0.500  (n=300)" in pl.status(sweep)


def test_stage_retest_command(repo: Path) -> None:
    sweep = _selected_sweep("r_stage")
    ran: list[list[str]] = []

    def fake_run(cmd: list[str]) -> None:
        ran.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)  # as posext.eval.passkey does
        out.write_text("{}")

    pl.stage_retest(sweep, 50, "v2", run=fake_run)
    (cmd,) = ran
    plan = pl.load_plan(sweep)
    assert cmd[2] == "posext.eval.passkey" and cmd[cmd.index("--seed") + 1] == "1"
    assert cmd[cmd.index("--n-per-cell") + 1] == "50" and "--run" in cmd
    assert cmd[cmd.index("--prompt") + 1] == "v2"
    assert cmd[cmd.index("--out") + 1].endswith(f"test_passkey_v2_n50_{plan['variants'][0]['name']}.json")
    pl.stage_retest(sweep, 50, "v2", run=fake_run)  # already done: nothing re-runs
    assert len(ran) == 1
    pl.stage_retest(sweep, 50, "v1", run=fake_run)  # v1 is a different result file
    assert ran[-1][ran[-1].index("--prompt") + 1] == "v1"
    assert ran[-1][ran[-1].index("--out") + 1].endswith(f"test_passkey_n50_{plan['variants'][0]['name']}.json")


def test_stage_script_and_wrapper_know_retest() -> None:
    stage = (ROOT / "scripts" / "scc" / "sweep_stage.qsub").read_text()
    assert 'retest_stage "$SWEEP_DIR" --n "${PASSKEY_N:?' in stage
    assert '--prompt "${PASSKEY_PROMPT:-v1}"' in stage
    wrapper = (ROOT / "scripts" / "scc" / "pipeline.sh").read_text()
    assert 'if [[ "${1:-}" == retest ]]' in wrapper


# ---- shortctx: MMLU etc. for each sweep's selected model ------------------------------------


def test_shortctx_queues_downloads_and_skips(repo: Path) -> None:
    done = _selected_sweep("s_done")
    todo = _selected_sweep("s_todo")
    pending = Path(pl.submit(_submit_args("--name", "s_pending", "--no-ruler"), qsub=lambda c: "777")["sweep_dir"])
    plan = pl.load_plan(done)
    best = json.loads((done / "selection.json").read_text())["best"]["name"]
    out = pl.shortctx_path(plan, best)
    assert out.name == f"test_shortctx_{best}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"limit": None, "headline_metric": "acc_norm", "tasks": {
        t: {"num_fewshot": s, "acc_norm": 0.5, "acc": 0.4, "n": 1}
        for t, s in [("mmlu_continuation", 5), ("hellaswag", 0), ("arc_easy", 0), ("piqa", 0)]}}))
    calls: list[list[str]] = []
    fetched: list[str] = []
    args = pl.parse_args(["shortctx", str(done), str(todo), str(pending)])
    got = pl.shortctx(args, qsub=lambda c: calls.append(c) or str(900 + len(calls)),
                      queued=lambda j: j == "777", download=fetched.append)
    assert got == {"s_todo": "901", "s_pending": "902"}  # s_done has every task
    assert fetched == ["mmlu_continuation:5+hellaswag:0+arc_easy:0+piqa:0"]  # once, before queueing
    for c in calls:
        env = c[c.index("-v") + 1]
        assert "STAGE=shortctx" in env and "SHORTCTX_TASKS=mmlu_continuation:5+hellaswag:0" in env
        assert "gpus=1" in c and "h_rt=3:00:00" in c and c[c.index("-N") + 1].startswith("sw-shortctx-")
    assert calls[1][calls[1].index("-hold_jid") + 1] == "777"
    assert "shortctx acc_norm: mmlu_continuation=0.500" in pl.status(done)
    # Asking for a task the result lacks queues it again; a smoke (limit) result never counts.
    calls.clear()
    args = pl.parse_args(["shortctx", str(done), "--tasks", "mmlu_continuation:5,winogrande:5", "--no-download"])
    assert pl.shortctx(args, qsub=lambda c: calls.append(c) or "1", queued=lambda j: False,
                       download=lambda t: pytest.fail("--no-download")) == {"s_done": "1"}
    assert not pl._shortctx_done(out, "mmlu_continuation:5+winogrande:5")
    out.write_text(json.dumps({**json.loads(out.read_text()), "limit": 2}))
    assert not pl._shortctx_done(out, "piqa:0")


def test_shortctx_dry_run_submits_and_fetches_nothing(repo: Path) -> None:
    sweep = _selected_sweep("s_dry")
    args = pl.parse_args(["shortctx", str(sweep), "--dry-run"])
    assert pl.shortctx(args, qsub=lambda c: pytest.fail("dry run"), queued=lambda j: False,
                       download=lambda t: pytest.fail("dry run")) == {}


def test_stage_shortctx_command(repo: Path) -> None:
    sweep = _selected_sweep("s_stage")
    ran: list[list[str]] = []

    def fake_run(cmd: list[str]) -> None:
        ran.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"limit": None, "tasks": {"mmlu_continuation": {"num_fewshot": 5}}}))

    pl.stage_shortctx(sweep, "mmlu_continuation:5", run=fake_run)
    (cmd,) = ran
    plan = pl.load_plan(sweep)
    assert cmd[2] == "posext.eval.shortctx" and "--run" in cmd and cmd[cmd.index("--device") + 1] == "cuda"
    assert cmd[cmd.index("--out") + 1].endswith(f"test_shortctx_{plan['variants'][0]['name']}.json")
    pl.stage_shortctx(sweep, "mmlu_continuation:5", run=fake_run)  # already done
    assert len(ran) == 1
    pl.stage_shortctx(sweep, "mmlu_continuation:5+piqa:0", run=fake_run)  # piqa missing: runs, commas restored
    assert ran[-1][ran[-1].index("--tasks") + 1] == "mmlu_continuation:5,piqa:0"


def test_shortctx_from_another_checkout(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sweeps of the shared checkout queued from your own: plan paths are relative to the sweep's root."""
    sweep = _selected_sweep("s_other").resolve()
    other = tmp_path / "mine"
    (other / "scripts" / "scc").mkdir(parents=True)
    (other / "scripts" / "scc" / "sweep_stage.qsub").write_text("")
    monkeypatch.chdir(other)
    monkeypatch.setattr(pl, "STAGE_SCRIPT", Path("scripts/scc/sweep_stage.qsub"))
    assert pl.sweep_root(sweep, pl.load_plan(sweep)) == repo.resolve()
    calls: list[list[str]] = []
    args = pl.parse_args(["shortctx", str(sweep), "--no-download"])
    assert pl.shortctx(args, qsub=lambda c: calls.append(c) or "5", queued=lambda j: False) == {"s_other": "5"}
    (cmd,) = calls
    assert cmd[cmd.index("-o") + 1] == f"{sweep}/logs/" and f"SWEEP_DIR={sweep}," in cmd[cmd.index("-v") + 1]
    ran: list[list[str]] = []
    pl.stage_shortctx(Path(str(sweep)), "piqa:0", run=ran.append)
    (run,) = ran
    plan = pl.load_plan(sweep)
    assert run[run.index("--run") + 1] == str(repo.resolve() / plan["variants"][0]["run_dir"])
    assert run[run.index("--out") + 1] == str(pl.shortctx_path(plan, plan["variants"][0]["name"], repo.resolve()))
    assert str(repo.resolve()) in run[run.index("--out") + 1]
    with pytest.raises(SystemExit, match="does not end in"):
        pl.sweep_root(other, plan)


def test_stage_script_and_wrapper_know_shortctx() -> None:
    stage = (ROOT / "scripts" / "scc" / "sweep_stage.qsub").read_text()
    assert 'shortctx_stage "$SWEEP_DIR" --tasks "${SHORTCTX_TASKS:?' in stage
    assert "HF_DATASETS_OFFLINE" in stage
    wrapper = (ROOT / "scripts" / "scc" / "pipeline.sh").read_text()
    assert 'elif [[ "${1:-}" == shortctx ]]' in wrapper


# ---- selection on passkey at the longest length -------------------------------------------


def test_select_ranks_on_passkey_at_longest_length(repo: Path) -> None:
    """New plans rank on passkey at 16k; plans without `passkey_length` keep the all-length accuracy."""
    plan = pl.submit(_submit_args("--sweep", "train.lr=1e-2,3e-2", "--name", "t16", "--metric", "passkey",
                                  "--no-ruler"), qsub=lambda c: "1")
    assert plan["selection"]["passkey_length"] == 16384
    sweep_dir = Path(plan["sweep_dir"])
    v1, v2 = (Path(v["run_dir"]) for v in plan["variants"])
    _fake_val(v1, 2.0, 0.9)
    _fake_val(v2, 2.0, 0.5)
    # v1 wins on all lengths (saturated 4k/8k), v2 wins at 16k.
    (v1 / "val_passkey.json").write_text(json.dumps({"accuracy": 0.9, "by_length": {"4096": 1.0, "16384": 0.1}}))
    (v2 / "val_passkey.json").write_text(json.dumps({"accuracy": 0.5, "by_length": {"4096": 0.2, "16384": 0.8}}))
    sel = pl.stage_select(sweep_dir)
    assert sel["best"]["run_dir"] == str(v2) and sel["passkey_length"] == 16384
    assert sel["best"]["passkey_select"] == 0.8
    assert "0.800" in pl.status(sweep_dir)  # passkey@16384 column

    old = json.loads((sweep_dir / "plan.json").read_text())
    del old["selection"]["passkey_length"]
    (sweep_dir / "plan.json").write_text(json.dumps(old))
    assert pl.stage_select(sweep_dir)["best"]["run_dir"] == str(v1)


def test_select_fails_without_passkey_at_selection_length(repo: Path) -> None:
    plan = pl.submit(_submit_args("--name", "t17", "--no-ruler"), qsub=lambda c: "1")
    run_dir = Path(plan["variants"][0]["run_dir"])
    _fake_val(run_dir, 2.0, 0.5)
    (run_dir / "val_passkey.json").write_text(json.dumps({"accuracy": 0.5, "by_length": {"4096": 0.5}}))
    with pytest.raises(SystemExit, match="no passkey at length 16384"):
        pl.stage_select(Path(plan["sweep_dir"]))


def test_combined_score_uses_passkey_at_longest_length() -> None:
    """With equal NLL, the combined z-score follows passkey@16k, not the all-length average."""
    rows = [
        {"name": "a", "index": 1, "nll": 2.0, "passkey_accuracy": 0.9, "passkey_select": 0.1},
        {"name": "b", "index": 2, "nll": 2.0, "passkey_accuracy": 0.5, "passkey_select": 0.8},
    ]
    assert [r["name"] for r in pl.rank_variants(rows, "combined")] == ["b", "a"]
    old = [{k: v for k, v in r.items() if k != "passkey_select"} for r in rows]
    assert [r["name"] for r in pl.rank_variants(old, "combined")] == ["a", "b"]


def test_pose_sweep_from_readme_is_one_epoch(repo: Path) -> None:
    """The README's RQ2 (PoSE) sweep: 2,000 4k chunks over 2,000 steps, validation every 250."""
    plan = pl.submit(_submit_args(
        "--sweep", "data.regime=pose", "--sweep", "data.seq_len=4096", "--sweep", "train.steps=2000",
        "--sweep", "data.max_sequences=2000", "--sweep", "val.every=250", "--name", "pose1", "--no-ruler",
    ), qsub=lambda c: "1")
    (v,) = plan["variants"]
    cfg = load_config(Path(v["config"]))
    assert cfg.data.regime == "pose" and cfg.data.seq_len == 4096 and cfg.data.target_len == 16384
    assert cfg.data.max_sequences == cfg.train.steps * cfg.train.batch_size == 2000
    assert cfg.val.every == 250 and cfg.val.enabled


def test_ruler_batching_budget_and_task_split(repo: Path) -> None:
    """Optional RULER settings: stored in the plan only when set (old plans stay identical),
    forwarded to `ruler run`; --ruler-split-tasks makes one array task per length x task."""
    plain = pl.submit(_submit_args("--name", "t7"), qsub=lambda c: "1")
    assert not {"ruler_max_batch_tokens", "ruler_max_new_tokens", "ruler_split_tasks"} & set(plain["eval"])
    assert pl.ruler_cells(plain) == [(n, list(pl.ruler_tasks(plain))) for n in (4096, 8192, 16384)]

    calls: list[list[str]] = []
    plan = pl.submit(_submit_args("--name", "t8", "--ruler-split-tasks", "--ruler-max-batch-tokens", "131072",
                                  "--ruler-max-new-tokens", "64"),
                     qsub=lambda c: calls.append(c) or str(len(calls)))
    ruler_job = next(c for c in calls if "STAGE=ruler," in c[c.index("-v") + 1] or
                     c[c.index("-v") + 1].endswith("STAGE=ruler"))
    assert ruler_job[ruler_job.index("-t") + 1] == "1-24"  # 3 lengths x 8 NIAH tasks
    cells = pl.ruler_cells(plan)
    assert len(cells) == 24 and cells[0] == (4096, ["niah_single_1"]) and cells[-1][0] == 16384

    sweep_dir = Path(plan["sweep_dir"])
    (sweep_dir / "selection.json").write_text(json.dumps({"best": {"name": "v", "model_args": ["--pos-mode", "none"]}}))
    ran: list[list[str]] = []
    pl.stage_ruler(sweep_dir, 24, run=ran.append)
    cmd = ran[0]
    assert cmd[cmd.index("--lengths") + 1] == "16384" and cmd[cmd.index("--tasks") + 1] == "niah_multiquery"
    assert cmd[cmd.index("--max-batch-tokens") + 1] == "131072"
    assert cmd[cmd.index("--max-new-tokens") + 1] == "64"
    assert cmd[cmd.index("--out") + 1].endswith("result_16384_niah_multiquery.json")


def test_ruler_validation_plan_and_jobs(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--metric ruler implies --ruler-val: validation data is prepared first if missing (train waits),
    the variant jobs get 2 extra hours; plans without it stay as before (no new keys)."""
    plain = pl.submit(_submit_args("--name", "rv0"), qsub=lambda c: "1")
    assert "ruler_val" not in plain["eval"] and "ruler_length" not in plain["selection"]

    calls: list[list[str]] = []
    plan = pl.submit(_submit_args("--name", "rv1", "--metric", "ruler", "--sweep", "train.lr=1e-2,3e-2"),
                     qsub=lambda c: calls.append(c) or str(100 + len(calls)))
    assert plan["eval"]["ruler_val"] is True and plan["selection"]["ruler_length"] == 16384
    names = [c[c.index("-N") + 1] for c in calls]
    assert names[:2] == ["sw-rulervalprep-rv1", "sw-train-rv1"]
    prep, train = calls[0], calls[1]
    assert "SPLIT=validation" in prep[prep.index("-v") + 1]
    assert train[train.index("-hold_jid") + 1] == "101"
    assert "h_rt=8:00:00" in train

    # Validation data present: no prepare job, train starts at once; --ruler-val alone works too.
    monkeypatch.setattr(pl, "ruler_data_ready", lambda tasks, lengths, split: True)
    monkeypatch.setattr(pl, "ruler_test_ready", lambda tasks, lengths: True)
    calls.clear()
    plan = pl.submit(_submit_args("--name", "rv2", "--ruler-val", "--ruler-lengths", "4096,8192"),
                     qsub=lambda c: calls.append(c) or str(100 + len(calls)))
    assert plan["selection"]["metric"] == "passkey" and plan["selection"]["ruler_length"] == 8192
    assert calls[0][calls[0].index("-N") + 1] == "sw-train-rv2" and "-hold_jid" not in calls[0]


def test_ruler_data_ready_per_split(repo: Path) -> None:
    from posext.eval.ruler import data_file, default_data_root
    from posext.models.build import DEFAULT_MODEL

    path = data_file(default_data_root(DEFAULT_MODEL), 4096, "niah_single_1", "validation")
    path.parent.mkdir(parents=True)
    path.write_text("")
    path.with_suffix(".meta.json").write_text(json.dumps({"seed": 1234, "split": "validation", "num_samples": 100}))
    assert pl.ruler_data_ready("niah_single_1", "4096", "validation")
    assert not pl.ruler_data_ready("niah_single_1", "4096", "test")
    assert not pl.ruler_test_ready("niah_single_1", "4096")


def _fake_val_ruler(run_dir: Path, at16k: float, complete: bool = True) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    res = {"avg": at16k + 10, "avg_by_length": {"4096": at16k + 20, "8192": at16k + 10, "16384": at16k},
           "complete": complete}
    (run_dir / "val_ruler.json").write_text(json.dumps(res))


def test_variant_stage_runs_ruler_validation(repo: Path) -> None:
    plan = pl.submit(_submit_args("--name", "rv3", "--metric", "ruler", "--ruler-max-batch-tokens", "65536"),
                     qsub=lambda c: "1")
    sweep_dir = Path(plan["sweep_dir"])
    run_dir = Path(plan["variants"][0]["run_dir"])
    _fake_val(run_dir, 3.0, 0.5)
    (run_dir / "train_summary.json").write_text("{}")
    ran: list[list[str]] = []
    pl.stage_variant(sweep_dir, 1, run=ran.append)
    (cmd,) = ran
    assert cmd[2:4] == ["posext.eval.ruler", "run"] and cmd[cmd.index("--split") + 1] == "validation"
    assert cmd[cmd.index("--lengths") + 1] == "4096,8192,16384" and len(cmd[cmd.index("--tasks") + 1].split(",")) == 8
    assert cmd[cmd.index("--pred-dir") + 1] == str(run_dir / "ruler_val")
    assert cmd[cmd.index("--out") + 1] == str(run_dir / "val_ruler.json")
    assert cmd[cmd.index("--max-batch-tokens") + 1] == "65536"
    assert cmd[cmd.index("--run") + 1] == str(run_dir)

    _fake_val_ruler(run_dir, 30.0, complete=False)  # wall time hit mid-RULER: run again (resumes)
    ran.clear()
    pl.stage_variant(sweep_dir, 1, run=ran.append)
    assert len(ran) == 1
    _fake_val_ruler(run_dir, 30.0)
    ran.clear()
    pl.stage_variant(sweep_dir, 1, run=ran.append)
    assert ran == []


def test_select_on_ruler_validation(repo: Path) -> None:
    """Rank on val RULER @16k; a variant with partial RULER is missing; other metrics keep working
    and still record the RULER numbers."""
    plan = pl.submit(_submit_args("--name", "rv4", "--metric", "ruler", "--sweep", "train.lr=1e-2,3e-2,1e-1"),
                     qsub=lambda c: "1")
    sweep_dir = Path(plan["sweep_dir"])
    v1, v2, v3 = (Path(v["run_dir"]) for v in plan["variants"])
    _fake_val(v1, 2.8, 0.9)  # best NLL and passkey ...
    _fake_val_ruler(v1, 20.0)
    _fake_val(v2, 3.0, 0.5)  # ... but best RULER@16k
    _fake_val_ruler(v2, 45.0)
    _fake_val(v3, 3.1, 0.4)
    _fake_val_ruler(v3, 90.0, complete=False)
    sel = pl.stage_select(sweep_dir)
    assert sel["metric"] == "ruler" and sel["ruler_length"] == 16384
    assert sel["best"]["name"] == plan["variants"][1]["name"] and sel["best"]["score"] == 45.0
    assert sel["best"]["ruler_by_length"]["4096"] == 65.0
    assert sel["missing"] == [plan["variants"][2]["name"]]
    text = pl.status(sweep_dir)
    assert "RULER@16384" in text and "45.00" in text and "90.00*" in text

    plan = pl.submit(_submit_args("--name", "rv5", "--ruler-val", "--metric", "passkey", "--sweep",
                                  "train.lr=1e-2,3e-2"), qsub=lambda c: "1")
    a, b = (Path(v["run_dir"]) for v in plan["variants"])
    _fake_val(a, 2.8, 0.9)
    _fake_val(b, 3.0, 0.5)
    _fake_val_ruler(b, 45.0)  # a has no RULER yet: still ranked on passkey
    sel = pl.stage_select(Path(plan["sweep_dir"]))
    assert sel["best"]["name"] == plan["variants"][0]["name"] and sel["missing"] == []
    assert sel["ranking"][1]["ruler_select"] == 45.0 and "ruler_select" not in sel["ranking"][0]


def test_rank_variants_ruler_ties_go_to_lower_nll() -> None:
    rows = [{"index": 1, "nll": 3.0, "ruler_select": 50.0}, {"index": 2, "nll": 2.9, "ruler_select": 50.0},
            {"index": 3, "nll": 2.0, "ruler_select": 10.0}]
    assert [r["index"] for r in pl.rank_variants(rows, "ruler")] == [2, 1, 3]


def test_test_ppl_count_separate_from_validation(repo: Path) -> None:
    plan = pl.submit(_submit_args("--name", "pp1", "--test-ppl-max-sequences", "500"), qsub=lambda c: "1")
    val, test = pl._ppl_args(plan, "validation"), pl._ppl_args(plan, "test")
    assert val[val.index("--max-sequences") + 1] == "50" and test[test.index("--max-sequences") + 1] == "500"
    plain = pl.submit(_submit_args("--name", "pp2"), qsub=lambda c: "1")
    assert "test_ppl_max_sequences" not in plain["eval"]
    test = pl._ppl_args(plain, "test")
    assert test[test.index("--max-sequences") + 1] == "50"


def test_gpu_resources_unpinned_by_default() -> None:
    """Default request: any Ampere+ GPU with >= 40 GB, no type; FFT raises the memory floor."""
    default = pl.gpu_resources(argparse.Namespace(gpu_type=None, gpu_memory=None))
    assert "gpu_c=8.0" in default and "gpu_memory=40G" in default
    assert not any(r.startswith("gpu_type=") for r in default)
    fft = pl.gpu_resources(argparse.Namespace(gpu_type=None, gpu_memory="48G"))
    assert "gpu_memory=48G" in fft and "gpu_memory=40G" not in fft
    pinned = pl.gpu_resources(argparse.Namespace(gpu_type="L40S", gpu_memory="48G"))
    assert "gpu_type=L40S" in pinned


RQ3 = {  # config -> (trainable params at OLMo-2 size, steps, darope length, prior length, logit scale at init)
    "darope_4L": (524_544, 500, 16384, None, 1.0),
    "darope_temp_4L": (524_544 + 512, 500, 16384, None, 1.44),
    "darope_temp_native": (524_544 + 512, 500, None, None, 1.44),
    "darope_init": (524_544, 0, None, None, 1.0),
    "darope_pi": (524_544, 500, 4096, 16384, 1.0),
    "darope_temp_pi": (524_544 + 512, 500, 4096, 16384, 1.44),
    "darope_pi_init": (524_544, 0, 4096, 16384, 1.0),
    "darope_temp_yarn": (524_544 + 512, 500, 4096, 16384, 1.44),
}


@pytest.mark.parametrize("name", list(RQ3))
def test_rq3_darope_configs(tmp_path: Path, name: str) -> None:
    """RQ3 configs expand in the pipeline (lr sweep) and build the intended DaRoPE variant."""
    from posext.models.positional import PosConfig, PositionalEncoding

    n_params, steps, length, prior_length, scale = RQ3[name]
    base = yaml.safe_load((ROOT / "configs" / "rq3" / f"{name}.yaml").read_text())
    variants, _ = pl.expand_variants(base, [("train.lr", ["3e-4", "1e-3", "3e-3"])], tmp_path / "sw")
    assert len(variants) == 3 and all(v.trainable for v in variants)
    cfg = config_from_dict(base)
    assert cfg.train.steps == steps and cfg.data.max_sequences == 500 and cfg.data.seq_len == 16384
    pos = PosConfig.from_dict(cfg.pos)
    assert pos.darope.length == length and pos.darope.prior_length == prior_length
    assert pos.darope.fast_bands == ("yarn" if name == "darope_temp_yarn" else "stock")
    if name == "darope_temp_yarn":  # starts at exactly the tuned-YaRN baseline's settings
        tuned = yaml.safe_load((ROOT / "configs" / "rq1" / "yarn_tuned.yaml").read_text())
        assert pos.yarn == PosConfig.from_dict(tuned["pos"]).yarn
    pe = PositionalEncoding(pos, n_layers=16, n_heads=16, n_kv_heads=16, head_dim=128, hidden_size=2048,
                            rope_base=500_000.0, native_len=4096)
    assert sum(p.numel() for p in pe.parameters()) == n_params
    if pos.has_temp:
        assert torch.allclose(1 / pe.tau, torch.full_like(pe.tau, scale)) and (pe.gamma == 0).all()
