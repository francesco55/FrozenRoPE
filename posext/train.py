"""Train only positional parameters on a frozen OLMo-2 (RQ1/RQ2 entry point).

    uv run python -m posext.train --config configs/rq1/learned_freq_head.yaml
    uv run python -m posext.train --config configs/rq1/learned_freq_head.yaml --no-wandb
    uv run python -m posext.train --config configs/smoke.yaml --device cpu  # local smoke
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer

from posext.config import ExperimentConfig, load_config
from posext.data import Collator, load_pg19_chunks
from posext.eval.passkey import PasskeyPrompt, evaluate_passkey, generate_passkey_prompts
from posext.eval.ppl import perplexity_on_chunks
from posext.loss import chunked_lm_cross_entropy
from posext.models import (
    enable_gradient_checkpointing,
    load_backbone,
    load_model,
    log_parameter_counts,
    save_backbone,
    save_positional,
    set_trainable,
)
from posext.models.build import is_positional

logger = logging.getLogger("posext.train")

CHECKPOINT_NAME = "train_state.pt"
VAL_HISTORY = "val_history.jsonl"  # one JSON record per validation round
SNAPSHOT_DIR = "snapshots"  # snapshots/step_<k>/ = positional params at validation round k
PASSKEY_NEW_TOKENS = 16  # as posext.eval.passkey's default
DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def set_seed(seed: int) -> None:
    """Seed Python, numpy (if present), and torch."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(requested: str | None) -> torch.device:
    """Resolve --device; default CUDA > MPS > CPU."""
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_loader(cfg: ExperimentConfig) -> DataLoader:
    """PG-19 chunks + collator for the configured regime."""
    data = cfg.data
    chunks = load_pg19_chunks(
        data.split,
        data.seq_len,
        max_sequences=data.max_sequences,
        max_chunks_per_book=data.max_chunks_per_book,
        seed=cfg.train.seed,
    )
    if chunks.numel() == 0:
        raise RuntimeError(f"No PG-19 chunks for {data.split} seq_len={data.seq_len}")
    collator = Collator(data.regime, data.target_len, n_chunks=data.n_chunks, seed=cfg.train.seed)
    return DataLoader(
        TensorDataset(chunks),
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=data.num_workers,
        collate_fn=lambda rows: collator(torch.stack([r[0] for r in rows])),
        drop_last=False,
    )


@dataclass
class ValidationData:
    """Fixed validation inputs, built once so every round scores the same chunks and prompts."""

    ppl_chunks: dict[int, torch.Tensor] = field(default_factory=dict)
    passkey_prompts: list[PasskeyPrompt] = field(default_factory=list)
    tokenizer: Any = None


def build_validation(cfg: ExperimentConfig) -> ValidationData | None:
    """PG-19 validation chunks + validation passkey prompts for in-training validation (None if off)."""
    val = cfg.val
    if not val.enabled:
        return None
    data = ValidationData()
    for length in val.ppl_lengths:
        # Same call as posext.eval.ppl.evaluate_ppl, so these are the first chunks of the pipeline's val_ppl.
        chunks = load_pg19_chunks("validation", length, max_sequences=val.ppl_max_sequences, seed=val.ppl_seed)
        if chunks.numel() == 0:
            raise RuntimeError(f"No PG-19 validation chunks for length {length}")
        data.ppl_chunks[length] = chunks
    if val.passkey_lengths and val.passkey_n_per_cell > 0:
        data.tokenizer = AutoTokenizer.from_pretrained(cfg.model)
        data.passkey_prompts = generate_passkey_prompts(
            data.tokenizer,
            lengths=tuple(val.passkey_lengths),
            depths=tuple(val.passkey_depths),
            n_per_cell=val.passkey_n_per_cell,
            seed=val.passkey_seed,
            prompt_version=val.passkey_prompt,
            answer_room=PASSKEY_NEW_TOKENS,
        )
    return data


def run_validation(model, data: ValidationData, cfg: ExperimentConfig, step: int) -> dict[str, Any]:
    """One validation round; returns a flat record. Leaves the model's train/eval mode and RNG as found.

    The eval helpers switch the model to eval mode (which also turns gradient checkpointing off,
    so generation can use the KV cache) and DataLoader iterators draw from the global RNG; both
    are restored so training continues exactly as it would without validation.
    """
    was_training = model.training
    device = next(model.parameters()).device
    t0 = time.time()
    record: dict[str, Any] = {"step": step}
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        try:
            for length, chunks in data.ppl_chunks.items():
                stats = perplexity_on_chunks(
                    model, chunks, chunk_size=cfg.train.logit_chunk_size, target_len=length
                )
                record[f"nll@{length}"] = stats["nll"]
                record[f"ppl@{length}"] = stats["ppl"]
            if data.passkey_prompts:
                pk = evaluate_passkey(
                    model,
                    data.tokenizer,
                    data.passkey_prompts,
                    max_new_tokens=PASSKEY_NEW_TOKENS,
                    prompt_version=cfg.val.passkey_prompt,
                )
                record["passkey"] = pk["accuracy"]
                record.update({f"passkey@{k}": v for k, v in pk["by_length"].items()})
        finally:
            model.train(was_training)
    record["seconds"] = time.time() - t0
    return record


def read_val_history(out_dir: Path) -> list[dict[str, Any]]:
    """Records in val_history.jsonl (empty if none)."""
    path = Path(out_dir) / VAL_HISTORY
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def reset_val_history(out_dir: Path, keep_through_step: int | None) -> list[dict[str, Any]]:
    """Start the history for this run: on resume keep rounds up to the checkpoint step, else none.

    Rounds after the checkpoint step (job killed between a validation round and the next save)
    are dropped: they will be recomputed from the resumed parameters.
    """
    kept = [] if keep_through_step is None else [
        r for r in read_val_history(out_dir) if r["step"] <= keep_through_step
    ]
    (Path(out_dir) / VAL_HISTORY).write_text("".join(json.dumps(r) + "\n" for r in kept))
    return kept


def _format_val(record: dict[str, Any]) -> str:
    """`key=value` pairs for the log line (posext.plot_training parses `val step k/N ...`)."""
    return "  ".join(f"{k}={v:.4f}" for k, v in record.items() if k not in ("step", "seconds"))


def _param_groups(
    model: torch.nn.Module,
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Split trainable params into frequency scales, temperature, and backbone (backbone=full only)."""
    freq, temp, backbone = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not is_positional(name):
            backbone.append(param)
            continue
        # Temperature tensors in positional.py: log_tau (constant), tau + gamma (adascale).
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("log_tau", "tau", "gamma"):
            temp.append(param)
        else:
            freq.append(param)
    return freq, temp, backbone


def build_optimizer(model: torch.nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    """AdamW, no weight decay by default: positional params at `lr`, backbone (if trained) at `backbone_lr`."""
    freq, temp, backbone = _param_groups(model)
    groups: list[dict[str, Any]] = []
    if freq or temp:
        groups.append({"params": freq + temp, "lr": cfg.train.lr, "weight_decay": cfg.train.weight_decay})
    if backbone:
        groups.append(
            {"params": backbone, "lr": cfg.train.backbone_lr, "weight_decay": cfg.train.backbone_weight_decay}
        )
    if not groups:
        raise RuntimeError(
            f"Mode {cfg.pos.get('mode')!r} has no trainable positional parameters; "
            "baselines (none/pi/yarn) should be evaluated, not trained."
        )
    return torch.optim.AdamW(groups, betas=cfg.train.betas)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: ExperimentConfig) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup over `warmup_steps` (all groups), then constant. warmup_steps=0: constant lr."""
    warmup = cfg.train.warmup_steps
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min(1.0, (i + 1) / warmup) if warmup > 0 else 1.0
    )


def clip_gradients(model: torch.nn.Module, cfg: ExperimentConfig) -> float:
    """Clip grads; optional separate norms for frequency vs temperature; backbone clipped by grad_clip."""
    freq, temp, backbone = _param_groups(model)
    total_norm = 0.0
    if cfg.train.clip_freq is not None and freq:
        total_norm = max(total_norm, float(torch.nn.utils.clip_grad_norm_(freq, cfg.train.clip_freq)))
    if cfg.train.clip_temp is not None and temp:
        total_norm = max(total_norm, float(torch.nn.utils.clip_grad_norm_(temp, cfg.train.clip_temp)))
    if cfg.train.clip_freq is None and cfg.train.clip_temp is None and (freq or temp):
        total_norm = float(torch.nn.utils.clip_grad_norm_(freq + temp, cfg.train.grad_clip))
    if backbone:
        total_norm = max(total_norm, float(torch.nn.utils.clip_grad_norm_(backbone, cfg.train.grad_clip)))
    return total_norm


def autocast_context(cfg: ExperimentConfig, device: torch.device):
    """backbone=full keeps float32 master weights and computes in `cfg.dtype` via autocast.

    Updates at lr ~1e-5 are far below bf16's resolution, so bf16 weights would mostly not change.
    Frozen runs load the backbone directly in `cfg.dtype` and need no autocast.
    """
    if cfg.train.backbone == "full" and cfg.dtype != "float32":
        return torch.autocast(device_type=device.type, dtype=DTYPES[cfg.dtype])
    return nullcontext()


def forward_loss(model, batch: dict[str, torch.Tensor], chunk_size: int) -> torch.Tensor:
    """Backbone forward + chunked CE (avoids a full (B,S,V) logit tensor)."""
    device = next(model.parameters()).device
    batch = {k: v.to(device) for k, v in batch.items()}
    outputs = model.model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        position_ids=batch["position_ids"],
        use_cache=False,
    )
    return chunked_lm_cross_entropy(
        model.lm_head,
        outputs.last_hidden_state,
        batch["labels"],
        chunk_size=chunk_size,
    )


def save_train_checkpoint(
    out_dir: Path,
    model,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: ExperimentConfig,
    counts: dict[str, Any],
    validation: dict[str, Any] | None = None,
    scheduler: torch.optim.lr_scheduler.LambdaLR | None = None,
) -> None:
    """Save positional weights (+ backbone if trained) + optimizer/step for resume (+ latest validation)."""
    extra: dict[str, Any] = {
        "experiment": cfg.to_dict(),
        "parameter_counts": counts,
        "step": step,
        "backbone": cfg.train.backbone,
    }
    if validation is not None:
        extra["validation"] = validation
    if cfg.train.backbone == "full":
        save_backbone(model, out_dir)  # before the metadata, so a run that says `full` has its weights
    save_positional(model, out_dir, extra=extra)
    state = {"step": step, "optimizer": optimizer.state_dict(), "seed": cfg.train.seed}
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    torch.save(state, out_dir / CHECKPOINT_NAME)


def maybe_init_wandb(cfg: ExperimentConfig, disabled: bool) -> Any:
    """Start a W&B run unless disabled via flag or config.

    Never blocks the job on a missing API key (common on SCC compute nodes).
    """
    if disabled or not cfg.wandb.enabled:
        return None
    try:
        import wandb
    except ImportError:
        logger.warning("wandb not installed; continuing without it")
        return None
    try:
        return wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.run_name or cfg.name,
            config=cfg.to_dict(),
        )
    except Exception as exc:  # noqa: BLE001 — login/network failures must not kill training
        logger.warning("wandb.init failed (%s); continuing without wandb", exc)
        return None


def train(cfg: ExperimentConfig, *, device: torch.device, no_wandb: bool = False, resume: bool = False) -> Path:
    """Run positional-only training; returns the output directory."""
    set_seed(cfg.train.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(
        # Keep the resolved config next to the run for reproducibility.
        __import__("yaml").safe_dump(cfg.to_dict(), sort_keys=False)
    )

    full = cfg.train.backbone == "full"
    # backbone=full: float32 master weights, compute in cfg.dtype under autocast (autocast_context).
    dtype = torch.float32 if full else DTYPES[cfg.dtype]
    amp = autocast_context(cfg, device)
    model = load_model(
        cfg.model,
        pos=cfg.pos,
        dtype=dtype,
        attn_implementation=cfg.attn_implementation,
        device=device,
    )
    set_trainable(model, cfg.train.backbone)
    enable_gradient_checkpointing(model)
    model.train()
    counts = log_parameter_counts(model)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    start_step = 0
    if resume and (out_dir / CHECKPOINT_NAME).exists():
        state = torch.load(out_dir / CHECKPOINT_NAME, map_location="cpu")
        from posext.models import load_positional

        load_positional(model, out_dir)
        if full:
            load_backbone(model, out_dir)
        optimizer.load_state_dict(state["optimizer"])
        if "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        start_step = int(state["step"])
        logger.info("Resumed from step %d", start_step)

    loader = build_loader(cfg)
    data_iter = iter(loader)
    epochs = cfg.train.steps * cfg.train.batch_size / len(loader.dataset)
    logger.info("%d training chunks, %d steps x batch %d = %.2f epochs",
                len(loader.dataset), cfg.train.steps, cfg.train.batch_size, epochs)
    val_data = build_validation(cfg)
    history = reset_val_history(out_dir, start_step if start_step > 0 else None) if val_data else []
    wb = maybe_init_wandb(cfg, no_wandb)

    def validate(step: int) -> dict[str, Any]:
        with amp:
            record = run_validation(model, val_data, cfg, step)
        history.append(record)
        with (out_dir / VAL_HISTORY).open("a") as f:
            f.write(json.dumps(record) + "\n")
        logger.info("val step %d/%d  %s  %.1fs", step, cfg.train.steps, _format_val(record), record["seconds"])
        if cfg.val.snapshots:
            save_positional(model, out_dir / SNAPSHOT_DIR / f"step_{step}",
                            extra={"experiment": cfg.to_dict(), "step": step, "validation": record})
        if wb is not None:
            wb.log({f"val/{k}": v for k, v in record.items() if k != "step"}, step=step)
        return record

    logger.info(
        "Training %s for %d steps on %s (regime=%s, seq_len=%d, target_len=%d)",
        cfg.name,
        cfg.train.steps,
        device,
        cfg.data.regime,
        cfg.data.seq_len,
        cfg.data.target_len,
    )

    t0 = time.time()
    if val_data is not None and cfg.val.at_start and start_step == 0:
        validate(0)
    running = 0.0
    train_seconds = 0.0  # optimizer steps only (no validation, saving or loading): the RQ4 cost metric
    for step in range(start_step + 1, cfg.train.steps + 1):
        t_step = time.time()
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        optimizer.zero_grad(set_to_none=True)
        with amp:
            loss = forward_loss(model, batch, cfg.train.logit_chunk_size)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        grad_norm = clip_gradients(model, cfg)
        optimizer.step()
        scheduler.step()

        running += float(loss.item())  # .item() waits for the GPU, so t_step covers the whole step
        train_seconds += time.time() - t_step
        if step % cfg.train.log_every == 0 or step == 1:
            avg = running / min(step - start_step, cfg.train.log_every)
            running = 0.0
            ppl = math.exp(min(avg, 20.0))
            logger.info(
                "step %d/%d  loss=%.4f  ppl?%.2f  grad_norm=%.3f  %.1fs",
                step,
                cfg.train.steps,
                avg,
                ppl,
                grad_norm,
                time.time() - t0,
            )
            if wb is not None:
                wb.log({"train/loss": avg, "train/ppl": ppl, "train/grad_norm": grad_norm}, step=step)

        record = None
        if val_data is not None and (step % cfg.val.every == 0 or step == cfg.train.steps):
            record = validate(step)
        if step % cfg.train.save_every == 0 or step == cfg.train.steps:
            save_train_checkpoint(out_dir, model, optimizer, step, cfg, counts, validation=record, scheduler=scheduler)
            logger.info("Saved checkpoint at step %d -> %s", step, out_dir)

    results = {
        "name": cfg.name,
        "seed": cfg.train.seed,
        "steps": cfg.train.steps,
        "parameter_counts": counts,
        "epochs": epochs,
        "output_dir": str(out_dir),
        "seconds": time.time() - t0,
        "backbone": cfg.train.backbone,
        # Training cost for the RQ4 comparison: optimizer steps only (validation is in
        # validation.seconds; checkpoint saves and model loading are excluded). Steps of this job only.
        "train_seconds": train_seconds,
        "seconds_per_step": train_seconds / max(cfg.train.steps - start_step, 1),
        # Peak GPU memory of this process (None on CPU/MPS), to check headroom on 40-48 GB cards.
        "peak_gpu_memory_gb": (
            round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None
        ),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    if val_data is not None:
        results["validation"] = {
            "rounds": len(history),
            "seconds": sum(r["seconds"] for r in history),
            "last": history[-1] if history else None,
        }
    (out_dir / "train_summary.json").write_text(json.dumps(results, indent=2))
    if wb is not None:
        wb.summary.update(results)
        wb.finish()
    return out_dir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """CLI for `python -m posext.train`."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Experiment YAML")
    p.add_argument("--device", type=str, default=None, help="cuda | mps | cpu (default: auto)")
    p.add_argument("--no-wandb", action="store_true", help="Disable Weights & Biases")
    p.add_argument("--resume", action="store_true", help="Resume from output_dir/train_state.pt")
    p.add_argument("--output-dir", type=Path, default=None, help="Override config output_dir")
    p.add_argument("--steps", type=int, default=None, help="Override train.steps (smoke tests)")
    p.add_argument("--max-sequences", type=int, default=None, help="Override data.max_sequences")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Load config, apply CLI overrides, train."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.output_dir is not None:
        cfg.output_dir = str(args.output_dir)
    if args.steps is not None:
        cfg.train.steps = args.steps
    if args.max_sequences is not None:
        cfg.data.max_sequences = args.max_sequences
    device = pick_device(args.device)
    train(cfg, device=device, no_wandb=args.no_wandb, resume=args.resume)


if __name__ == "__main__":
    main()
