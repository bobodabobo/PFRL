# PFRL experiments

Reproduce the numerical experiments in Section 4 and the appendix.

```bash
pip install -r requirements.txt
python -m pfrl_main run --config configs/main.json --output results/main
python -m pfrl_main analyze --run-dir results/main
```

`--output` and `--run-dir` must be subdirectories of `results/`. Use `--resume` to continue an interrupted run.

| Config | Experiment |
|--------|------------|
| `configs/main.json` | Main experiment |
| `configs/scale_heterogeneity.json` | Scale heterogeneity |
| `configs/normalization_lag.json` | Normalization lag |
| `configs/horizon_sensitivity.json` | Horizon sensitivity |
| `configs/shelf_life_sensitivity.json` | Shelf-life sensitivity |
