# Wind turbine health monitoring (Kelmarsh)

Work in progress. The aim is to model the normal behaviour of the six Senvion MM92
turbines at Kelmarsh wind farm from their 10-minute SCADA data (2016 to 2024), flag
turbines that drift away from it, and fit a hierarchical Bayesian power curve across
the six turbines.

## Data

[Kelmarsh wind farm data](https://zenodo.org/records/16807551), released by Cubico
Sustainable Investments under CC-BY-4.0. Notebook 01 downloads it into `data/raw/`
(about 3.7 GB of zipped SCADA, not stored in git).

## Setup

```
uv sync
uv run jupyter lab
```

## Notebooks

1. `01_data_and_signals.ipynb`: download, turbine details, signal mapping.
2. `02_scada_and_events.ipynb`: parse SCADA and event logs, data-quality checks.
3. `03_power_curve_eda.ipynb`: filter curtailment and downtime, power curves with air-density correction.

Results: TODO: fill from run
