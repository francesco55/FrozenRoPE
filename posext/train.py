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
import statistics
import time
from contextlib import AbstractContextManager, nullcontext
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
from posext.longlora import is_embed_norm, load_longlora, prepare_longlora, save_longlora
from posext.loss import chunked_lm_cross_entropy
from posext.models import (
    enable_gradient_checkpointing,
    freeze_backbone,
    load_model,
    log_parameter_counts,
    save_positional,
)
from posext.models.build import is_lora, is_positional, load_full
from posext.rq4 import apply_lora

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
) -> tuple[
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
    list[torch.nn.Parameter],
]:
    """Split trainable params into freq / temperature / LoRA / backbone (per-group clip/LR)."""
    freq, temp, lora, backbone = [], [], [], []
    has_adapters = any(is_lora(n) for n, _ in model.named_parameters())
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # LongLoRA: trainable embedding / norms (frozen unless longlora.train_embed_norm) share
        # the adapter group.
        if is_lora(name) or (has_adapters and is_embed_norm(name)):
            lora.append(param)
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
    return freq, temp, lora, backbone


def build_optimizer(model: torch.nn.Module, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    """AdamW on trainable params (positional ± LoRA ± backbone), no weight decay by default."""
    freq, temp, lora, backbone = _param_groups(model)
    positional = freq + temp
    if not positional and not lora and not backbone:
        raise RuntimeError(
            f"Mode {cfg.pos.get('mode')!r} has no trainable parameters; "
            "baselines (none/pi/yarn) should be evaluated, not trained "
            "(enable lora: / train.full_ft: for RQ4, or use a learned pos mode)."
        )
    groups: list[dict[str, Any]] = []
    if positional:
        groups.append({"params": positional, "lr": cfg.train.lr})
    if lora:
        groups.append({"params": lora, "lr": cfg.lora.lr if cfg.lora.lr is not None else cfg.train.lr})
    if backbone:
        lr_bb = cfg.train.lr_backbone if cfg.train.lr_backbone is not None else cfg.train.lr
        groups.append({"params": backbone, "lr": lr_bb})
    return torch.optim.AdamW(
        groups,
        betas=cfg.train.betas,
        weight_decay=cfg.train.weight_decay,
    )


def clip_gradients(model: torch.nn.Module, cfg: ExperimentConfig) -> float:
    """Clip grads; optional separate norms for frequency / temperature / LoRA / backbone."""
    freq, temp, lora, backbone = _param_groups(model)
    total_norm = 0.0
    per_group = any(
        x is not None
        for x in (cfg.train.clip_freq, cfg.train.clip_temp, cfg.train.clip_lora, cfg.train.clip_backbone)
    )
    if per_group:
        if cfg.train.clip_freq is not None and freq:
            total_norm = max(total_norm, float(torch.nn.utils.clip_grad_norm_(freq, cfg.train.clip_freq)))
        if cfg.train.clip_temp is not None and temp:
            total_norm = max(total_norm, float(torch.nn.utils.clip_grad_norm_(temp, cfg.train.clip_temp)))
        clip_lora = cfg.train.clip_lora if cfg.train.clip_lora is not None else cfg.lora.clip
        if clip_lora is not None and lora:
            total_norm = max(total_norm, float(torch.nn.utils.clip_grad_norm_(lora, clip_lora)))
        if cfg.train.clip_backbone is not None and backbone:
            total_norm = max(
                total_norm, float(torch.nn.utils.clip_grad_norm_(backbone, cfg.train.clip_backbone))
            )
        leftover = []
        if cfg.train.clip_freq is None:
            leftover.extend(freq)
        if cfg.train.clip_temp is None:
            leftover.extend(temp)
        if clip_lora is None:
            leftover.extend(lora)
        if cfg.train.clip_backbone is None:
            leftover.extend(backbone)
        if leftover and cfg.train.grad_clip is not None:
            total_norm = max(total_norm, float(torch.nn.utils.clip_grad_norm_(leftover, cfg.train.grad_clip)))
    else:
        params = [p for p in model.parameters() if p.requires_grad]
        total_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.train.grad_clip))
    return total_norm


def master_dtype(cfg: ExperimentConfig) -> torch.dtype:
    """Dtype the weights are loaded and updated in.

    `train.full_ft` keeps float32 master weights: AdamW steps of ~lr are rounded away on bf16
    weights with |w| > lr * 2^8 (at lr 3e-5 only ~20% of linear weights ever moved in the first
    FFT runs). Other runs load in `cfg.dtype`: posext stays fp32, but LoRA adapters take the model's dtype, so
    the report's LoRA runs trained bf16 adapters (their small weights lose far less of each step).
    Fix ported from feat/rq4-full-ft.
    """
    return torch.float32 if cfg.train.full_ft else DTYPES[cfg.dtype]


def autocast_context(cfg: ExperimentConfig, device: torch.device) -> AbstractContextManager:
    """Compute in `cfg.dtype` under autocast when the weights are fp32 masters (full_ft), else no-op."""
    if master_dtype(cfg) != DTYPES[cfg.dtype]:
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
    train_seconds: float | None = None,
) -> None:
    """Save positional weights + optimizer/step for resume (+ the latest validation round, if any).

    `train_seconds` (optimizer-step time so far, all resumes) is kept so the cost survives a resume.
    LoRA / full_ft flags in `extra` tell `save_positional` to also write adapters or full weights.
    """
    extra: dict[str, Any] = {
        "experiment": cfg.to_dict(),
        "parameter_counts": counts,
        "step": step,
        "lora": cfg.to_dict()["lora"],
        "full_ft": cfg.train.full_ft,
        "master_dtype": str(master_dtype(cfg)).removeprefix("torch."),
    }
    if validation is not None:
        extra["validation"] = validation
    save_positional(model, out_dir, extra=extra)
    save_longlora(model, out_dir, cfg.longlora)  # no-op unless longlora: is set
    state: dict[str, Any] = {"step": step, "optimizer": optimizer.state_dict(), "seed": cfg.train.seed}
    if train_seconds is not None:
        state["train_seconds"] = train_seconds
    torch.save(state, out_dir / CHECKPOINT_NAME)


WARMUP_STEPS_UNTIMED = 5  # first steps of a process (allocator, kernel autotuning) left out of s/step


def cost_summary(
    cfg: ExperimentConfig,
    counts: dict[str, Any],
    *,
    step_times: list[float],
    train_seconds: float | None,
    start_step: int,
    gpu_name: str | None,
) -> dict[str, Any]:
    """Training cost, for the efficiency table and the scaling figure.

    - `train_seconds` / `gpu_hours`: optimizer-step time over every resume, validation rounds and
      model loading excluded. Steps redone after a resume count once (work lost to a killed job
      is not counted). None if the run resumed from a checkpoint written before this field existed.
    - `steady_s_per_step`: median step time of this process after its first steps; compare across
      runs only on the same `gpu_name` (step time differs ~1.5x across SCC GPU types).
    - `tokens_seen`: training tokens over all steps (sequence length x batch x steps; under PoSE
      the sequences are short and only positions reach the target length).
    """
    timed = step_times[WARMUP_STEPS_UNTIMED:] if len(step_times) > 2 * WARMUP_STEPS_UNTIMED else step_times
    tokens_per_step = cfg.train.batch_size * cfg.data.seq_len
    return {
        "mode": cfg.pos.get("mode", "none"),
        "trainable_parameters": counts.get("trainable"),
        "regime": cfg.data.regime,
        "seq_len": cfg.data.seq_len,
        "target_len": cfg.data.target_len,
        "batch_size": cfg.train.batch_size,
        "steps": cfg.train.steps,
        "tokens_per_step": tokens_per_step,
        "tokens_seen": tokens_per_step * cfg.train.steps,
        "train_seconds": None if train_seconds is None else round(train_seconds, 2),
        "gpu_hours": None if train_seconds is None else round(train_seconds / 3600, 4),
        "steady_s_per_step": round(statistics.median(timed), 4) if timed else None,
        "steps_timed": len(timed),
        "resumed_from_step": start_step,
        "gpu_name": gpu_name,
    }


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

    model = load_model(
        cfg.model,
        pos=cfg.pos,
        dtype=master_dtype(cfg),
        attn_implementation=cfg.attn_implementation,
        device=device,
    )
    apply_lora(model, cfg.lora)
    freeze_backbone(model, train_lora=cfg.lora.enabled, full_ft=cfg.train.full_ft)
    prepare_longlora(model, cfg.longlora)  # no-op unless longlora: is set
    enable_gradient_checkpointing(model)
    model.train()
    counts = log_parameter_counts(model)
    optimizer = build_optimizer(model, cfg)
    amp = autocast_context(cfg, device)
    if cfg.train.full_ft:
        logger.info("full_ft: %s master weights, compute in %s", master_dtype(cfg), cfg.dtype)

    start_step = 0
    train_seconds: float | None = 0.0
    if resume and (out_dir / CHECKPOINT_NAME).exists():
        state = torch.load(out_dir / CHECKPOINT_NAME, map_location="cpu")
        from posext.models import load_positional
        from posext.rq4 import load_lora_weights

        load_positional(model, out_dir)
        if cfg.train.full_ft and (out_dir / "full.safetensors").is_file():
            load_full(model, out_dir)
        # Adapters were injected above; reload their tensors if a previous run saved them.
        if cfg.lora.enabled and (out_dir / "lora.safetensors").is_file():
            load_lora_weights(model, out_dir)
        load_longlora(model, out_dir)  # no-op unless the run trained LongLoRA embedding / norms
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        train_seconds = state.get("train_seconds")  # None: checkpoint from before cost logging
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
            save_positional(
                model,
                out_dir / SNAPSHOT_DIR / f"step_{step}",
                extra={
                    "experiment": cfg.to_dict(),
                    "step": step,
                    "validation": record,
                    "lora": cfg.to_dict()["lora"],
                    "full_ft": cfg.train.full_ft,
                },
            )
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
    step_times: list[float] = []
    for step in range(start_step + 1, cfg.train.steps + 1):
        t_step = time.perf_counter()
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

        running += float(loss.item())  # synchronizes with the GPU, so the step time below is real
        step_times.append(time.perf_counter() - t_step)
        if train_seconds is not None:
            train_seconds += step_times[-1]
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
            save_train_checkpoint(out_dir, model, optimizer, step, cfg, counts, validation=record,
                                  train_seconds=train_seconds)
            logger.info("Saved checkpoint at step %d -> %s", step, out_dir)

    if cfg.train.steps == 0:  # baseline at initialization (e.g. DaRoPE untrained): save it as is
        save_train_checkpoint(out_dir, model, optimizer, 0, cfg, counts, train_seconds=train_seconds)
        logger.info("train.steps=0: saved the initial positional parameters -> %s", out_dir)

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    results = {
        "name": cfg.name,
        "seed": cfg.train.seed,
        "steps": cfg.train.steps,
        "parameter_counts": counts,
        "epochs": epochs,
        "output_dir": str(out_dir),
        "seconds": time.time() - t0,
        # Peak GPU memory of this process (None on CPU/MPS), to check headroom on 40-48 GB cards.
        "peak_gpu_memory_gb": (
            round(torch.cuda.max_memory_allocated(device) / 2**30, 2) if device.type == "cuda" else None
        ),
        "gpu_name": gpu_name,
        "master_dtype": str(master_dtype(cfg)).removeprefix("torch."),
        "cost": cost_summary(cfg, counts, step_times=step_times, train_seconds=train_seconds,
                             start_step=start_step, gpu_name=gpu_name),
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
