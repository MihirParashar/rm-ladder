# Does Scaling Reward Models Concentrate Preferences?

Code and data for the AAAI-27 AI Alignment Track paper "Does Scaling Reward Models
Concentrate Preferences? Controlled Evidence from Released Reward-Model Ladders"
(`paper.pdf`).

Skywork-Reward-V2 ships two reward-model size ladders (Qwen3 0.6B, 1.7B, 4B, 8B;
Llama 1B, 3B, 8B) trained on the same preference data with the same recipe. We score
every rung on all MultiPref comparisons, and the rungs up to 3B on all PRISM
within-participant pairs, and measure how each rung treats annotator disagreement.

## Contents

- `src/` the pipeline: pair tables (`data.py`), resumable scoring (`score.py`), drivers,
  per-rung metrics (`analysis.py`), paired ladder bootstrap (`ladder_test.py`),
  temperature control (`temperature.py`), tables and inline numbers (`maketable.py`),
  figures.
- `followup/` camera-ready additions: scoring driver for the 4B and 8B rungs
  (`drive_cr.py`; the 4B and 8B PRISM runs did not fit on our machine), fp32 and NF4 precision checks (`drive_precision.py`,
  `score_subset.py`, `analyze_precision.py`), the KL-regularized policy check
  (`policy_check.py`), the beta-binomial reference for balanced panels
  (`oracle_bound.py`), and the camera-ready build (`cr_numbers.py`, `cr_build.py`).
- `results/scores/<model>/` per-item rewards for every rung (the 8B rungs use NF4
  weights, tagged `-nf4`); `results/scores_fp32/`, `results/scores_nf4/` precision
  re-scores of a MultiPref subset.
- `results/*.json`, `followup/*.json` every aggregated number in the paper.
- `data/pairs_*.parquet` derived comparison tables with the prompt and response text
  removed. They are MultiPref (`allenai/multipref`) and PRISM
  (`HannahRoseKirk/prism-alignment`) content under those datasets' licenses;
  `python src/data.py` rebuilds the full tables from the Hugging Face Hub.

## Reproducing

From the shipped scores, without a GPU:

```
python src/analysis.py && python src/ladder_test.py && python src/temperature.py
python src/maketable.py && python src/figures.py
python followup/policy_check.py && python followup/oracle_bound.py
python followup/analyze_precision.py . fp32 nf4
python followup/cr_numbers.py
```

From scratch (one 12 GB GPU, no API keys):

```
python src/data.py          # full pair tables
python src/drive_all.py     # download, score, delete, per model
python followup/drive_cr.py # remaining 4B and 8B scoring
python followup/drive_precision.py
```

## License

MIT for the code (see `LICENSE`). The derived tables follow the licenses of MultiPref
and PRISM.
