# Results

`paper/` holds the results behind the final report, and nothing else. [`paper/TABLES.md`](paper/TABLES.md) shows every result table
recomputed from these files; `paper/summary.csv` has one row per run.

```bash
uv run python scripts/analysis/paper_results.py                            # rebuild TABLES.md and summary.csv
uv run --with matplotlib python report/final/figures/make_figs.py          # rebuild the report's figures
```

| Folder | Runs | Used in |
|---|---|---|
| `main/` | base model, tuned YaRN, AdaRoPE, DaRoPE, LoRA Q/K, LoRA, full fine-tuning (`fft`); 3 seeds per trained method | Tables 2, 4 and the per-task, error, passkey-depth and short-context tables; all figures |
| `controls/` | AdaRoPE with only its frequencies or only its temperature trained | "Which parameters matter" (5.1) |
| `reset_layers_8_13/` | AdaRoPE with the frequencies of layers 8-13 reset to YaRN's, no retraining | Passkey (5.2), Appendix A |
| `early_stop/` | AdaRoPE after 100 of 500 steps | Appendix A |
| `ablations/` | sharing, temperature and starting point, **preliminary protocol: not comparable to `main/`** | Appendix B |
| `darope_variants/` | DaRoPE versions that do not extend the context | Appendix C |
| `longlora/` | LongLoRA, one seed | 5.1 |

Files in a run folder (only those the report uses):

| File | Content |
|---|---|
| `ruler.json` | RULER test accuracy per task and length (500 prompts each) |
| `ppl.json` | PG-19 test perplexity at 4k / 8k / 16k |
| `passkey.json` | passkey test accuracy, with every answer |
| `ruler_by_depth.json` | RULER accuracy by needle position, and kinds of wrong answers |
| `short_context.json` | MMLU, HellaSwag, ARC-Easy, PIQA (the report uses `acc_norm`; two seeds per method) |
| `config.yaml` | exact training configuration |
| `selection*.json` | validation scores of every learning rate tried |
| `val_history.jsonl`, `train_summary.json` | validation during training; training time and parameter count |

`paper/sources.csv` gives the original of every file. Paths are relative to `/projectnb/cs599b1/projects/FrozenRoPE/` on the BU SCC,
which also holds everything that is not here: trained weights, RULER predictions, logs, the per-head attention data
(`nnandini/head_attention/`), and the early and PoSE results that used to be in this folder (`results_archive/`).
