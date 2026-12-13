# Local LLMs Playing Termo

Evaluation of local Qwen2.5 3B/7B models (via [Ollama](https://ollama.com)) playing
Termo, the Portuguese Wordle, across **1,000 games** and three prompting modes —
compared against simple non-LLM baselines on the same targets.

**Coursework:** Natural Language Processing, Universidade da Beira Interior (UBI), December 2026.

## Key results

| Approach | Win rate |
|---|---:|
| Entropy baseline (no LLM) | **98%** |
| Top-frequency baseline (no LLM) | **97%** |
| Random-consistent baseline (no LLM) | 95% |
| Hybrid: code filters candidates, Qwen2.5 **7B** chooses | **95%** (95% CI 89–98) |
| Hybrid: code filters candidates, Qwen2.5 **3B** chooses | 63% (95% CI 53–72) |
| Pure LLM prompting (raw history / structured state) | **0–1%** |

**Honest conclusion:** the hybrid approach performs well in absolute terms, but it
does **not** beat simple non-LLM baselines — the entropy solver wins more often,
and even picking the most frequent consistent word does. The LLM adds little on
top of candidate filtering. Pure-LLM play fails almost completely: small local
models cannot reliably track letter constraints from the game history alone.

No fine-tuning was performed. `transformers` is used only as a tokenizer, for
the tokenization analysis. Models run locally through Ollama at temperature 0.

## Prompting modes

- **M0 — raw history:** the model sees the guess/feedback history and must
  produce the next guess by itself.
- **M1 — structured state:** the model additionally receives an explicit state
  summary (known/excluded letters, positions).
- **M2 — hybrid:** code filters the dictionary to candidates consistent with
  all feedback so far; the model only chooses among a shortlist.

Main run: 2 models × 3 modes × 100 targets (600 games), plus a fixed-opener
condition (400 games). Full per-condition numbers, including invalid-guess and
constraint-violation rates, latency and token counts, are in
[`results/summary.csv`](results/summary.csv). Error taxonomies and tokenization
tables are in `results/` as CSV.

## Repository structure

```
src/termo/     game engine, LLM client, players (M0/M1/M2), solvers/baselines,
               metrics, tokenization analysis, wordlists
tests/         52 test functions (58 cases with parametrization)
configs/       experiment configs (YAML): main, fixed-opener, pilots
scripts/       run experiments, baselines, error analysis, figures, benchmarks
data/processed/ allowed guesses, targets, display map (accents)
results/       summary tables (CSV), pilot/opener logs (JSONL)
```

The two largest raw logs (`main_v2.jsonl`, `opener_v2.jsonl`, ~4 MB each) are
not included in this public copy; every number above is reproducible from
`results/summary.csv` and the configs.

## Reproduce

Requirements: Python 3.10+ and a local [Ollama](https://ollama.com) install.

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b

# tests (no Ollama needed)
pytest

# baselines (no LLM)
python scripts/run_baselines.py

# main experiment (resumes from the JSONL log if interrupted)
python scripts/run_experiment.py --config configs/main_v2.yaml
```

## Notes

- Win rates are reported with Wilson confidence intervals in `summary.csv`.
- The hybrid's 95% is a high absolute number with a wide interval; the
  comparison that matters is against the 98% entropy baseline on the same
  100 targets.
- Code and comments are partly in Portuguese, as written during the course.
