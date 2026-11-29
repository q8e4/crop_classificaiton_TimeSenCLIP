# outputs/

Gitignored. Everything here is produced by the scripts and can be regenerated.

```
outputs/
  logs/                    stdout captured from long runs
  metrics_*.json           Europe, per dataset x taxonomy
  sweep_*.json             prompt bank x clamp x temporal grid
  predictions_*.csv        per-point predictions
  kz_pixels_results.json   Kazakhstan zero-shot + the field-mean probe
  final_metrics.json       the four candidate heads, 10 seeds
  robustness*.log          pixel draw, grouping threshold, 61 km holdout
  viz_*.json / viz_*.txt   data behind the visualisation page
  emb500.npy               cached 107,500 x 512 embeddings, 220 MB
```

Which numbers have a surviving log and which do not is tracked in
`docs/HONEST_ASSESSMENT.md` section 6.2 — worth reading before quoting anything
from here.
