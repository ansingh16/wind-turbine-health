# Wind turbine health monitoring (Kelmarsh)

Normal-behaviour monitoring and a hierarchical Bayesian power curve for the six Senvion
MM92 turbines at Kelmarsh wind farm, from their 10-minute SCADA data and event logs
(2016 to 2024).

- **Monitoring.** LightGBM normal-behaviour models for six component temperatures and for
  power, with fleet-relative EWMA alerts. Temperature-above-normal alerts are followed by a
  component stop about twice as often as chance (9% against 5%, p = 0.03), though the logs
  hold only six stops in five years to score against.
- **Bayesian power curve.** A monotone spline with zero-sum turbine shifts and Student-t
  noise, in NumPyro, beats logistic and Richards curves by about 2,240 elpd. On 2020, a
  year it never saw, it matches the IEC binned curve built from 65 times more data (MAE
  44.3 against 44.8 kW) with calibrated 90% intervals.
- **Turbine comparison.** Against its neighbours' wind, no turbine's output changed by more
  than 1.6% in 2020-2024. The changes of up to 5% seen against each turbine's own
  anemometer are measurement changes: anemometer drift on turbines 2 and 4 (own-anemometer
  changes track it with correlation -0.89 over 30 turbine-years) and a 50 degree wind
  direction offset on turbine 6.
- **Data lake.** A DuckDB layer keeps all 323 signals of the raw exports (41.5 GB of CSV)
  as 2.4 GB of Parquet partitioned by turbine and year, rebuilt in about 4 minutes, and
  rebuilds the cleaned tables in SQL. They match the pandas pipeline row for row, with
  0.02% of values one float32 step apart.

The notebooks hold the analysis; `src/turbine_health` holds the same steps as a tested
package.

## Data

[Kelmarsh wind farm data](https://zenodo.org/records/16807551), released by Cubico
Sustainable Investments under CC-BY-4.0. Notebook 01 downloads it into `data/raw/`
(about 3.7 GB of zipped SCADA, not stored in git). Notebook 10 turns the zips into a
Parquet lake in `data/lake/` (also not in git):

```
data/lake/bronze/scada/turbine=1/year=2016/part.parquet   every signal, as exported
data/lake/bronze/events/turbine=1/year=2016/part.parquet  event logs, as exported
data/lake/silver/scada.parquet                            kept signals, cleaned
data/lake/silver/events.parquet                           event logs, parsed
```

```python
from turbine_health import lake

con = lake.connect("data/lake")   # views bronze_scada, bronze_events, silver_scada, silver_events
con.execute('SELECT turbine, year, avg("Blade angle (pitch position) B (°)") '
            "FROM bronze_scada GROUP BY ALL").df()
```

## Setup

```
uv sync
uv run jupyter lab
uv run pytest
```

## Package

`src/turbine_health` holds the steps of notebooks 02 to 07 and 10, with 59 unit tests.
CI runs ruff and pytest on every push.

| Module | Contents |
|---|---|
| `io` | read the SCADA and event-log CSVs, in chunks |
| `cleaning` | blank physically impossible sensor readings |
| `power_curve` | air density, density-normalised wind speed, curtailment and downtime filters, IEC binned power curve |
| `nbm` | LightGBM normal-behaviour models with whole-month folds |
| `monitoring` | daily fleet-relative residuals, EWMA charts, alert episodes |
| `evaluation` | alerts scored against event-log episodes, with a chance baseline |
| `bayes_curve` | the Bayesian power curve: NumPyro model and fit, NumPy prediction from saved draws |
| `lake` | DuckDB Parquet lake: raw exports to bronze, notebook 02's cleaned tables rebuilt in SQL as silver |

```python
from turbine_health import bayes_curve as bc

samples, diagnostics = bc.fit(train)   # columns: time, turbine (1-6), ws_norm, power in kW
pred = bc.predict(samples, new_rows)   # median and 90% interval in kW for each row
```

Fitting 9,000 rows takes under five minutes with four chains on CPU.

## Notebooks

1. `01_data_and_signals.ipynb`: download, turbine details, signal mapping.
2. `02_scada_and_events.ipynb`: parse SCADA and event logs, data-quality checks.
3. `03_power_curve_eda.ipynb`: filter curtailment and downtime, power curves with air-density correction.
4. `04_normal_behaviour_models.ipynb`: one LightGBM model per turbine for six component temperatures and for power, trained on healthy 2018-2019 data.
5. `05_residual_monitoring.ipynb`: daily residuals relative to the fleet, EWMA control charts and alert episodes.
6. `06_alerts_vs_event_logs.ipynb`: alerts scored against component stops in the event logs, compared with chance; three case studies.
7. `07_bayesian_power_curve.ipynb`: hierarchical Bayesian power curve in NumPyro (logistic, Richards and monotone spline), convergence checks, turbine shifts against the fleet.
8. `08_power_curve_checks_and_turbines.ipynb`: posterior predictive checks; turbine shifts by year for 2018-2024 against each turbine's own anemometer and against its neighbours' wind; turbine 6's wind direction offset.
9. `09_holdout_period.ipynb`: the power curve from the package tested on 2020-2024, years it never saw, against the IEC method of bins.
10. `10_duckdb_lake.ipynb`: the raw exports as a DuckDB Parquet lake (bronze and silver), checked value by value against notebook 02's tables; read times; a blade pitch check using signals notebook 02 dropped.

## Results

**Normal-behaviour models** (out-of-fold mean absolute error, 2018-2019, averaged over
six turbines):

| Target | LightGBM | Linear regression |
|---|---|---|
| Gear oil temperature | 1.21 °C | 2.81 °C |
| Main bearing temperature | 1.18 °C | 2.71 °C |
| Rotor bearing temperature | 1.19 °C | 1.26 °C |
| Generator bearing, front / rear | 2.17 / 1.50 °C | 2.80 / 2.01 °C |
| Stator temperature | 2.05 °C | 3.77 °C |
| Power | 36 kW | 133 kW |

**Alerts against the event logs (2020-2024).** The logs hold only six component-stop
episodes in five years, so these numbers carry wide uncertainty. Each score is compared
with the same alerts moved to random times.

| Alerts | Stops caught | By chance | Alerts followed by a stop | By chance |
|---|---|---|---|---|
| Temperature above normal (109) | 4 of 6, median 32 days ahead | 56% | 9% | 5% (p = 0.03) |
| All alerts (237) | 6 of 6 | 75% | 7% | 5% |

Hot-temperature alerts are followed by a component stop about twice as often as chance,
but their recall cannot be told apart from luck with six events. Against the thermal
overload warnings, nothing beats chance.

**Case studies.**

- Turbine 6's gear oil ran warmer than the fleet from 2020 and crossed its limit on
  1 January 2021, eight days after the controller's own gear bearing temperature warning.
- Turbine 4's apparent power gain from 2022 (+5.0% in 2024 against its own anemometer)
  disappears against the neighbours' wind speed (within ±1%): its anemometer changed,
  not the turbine.
- Turbine 4's main bearing reads 2.9 °C lower after a six-week sensor outage in 2023,
  which produces a 530-day alert. The alert rule needs a reset after a sensor or
  component is replaced, and the SCADA does not record when that happens.
- Turbine 6's apparent 6-7% gain against its neighbours in 2023-24 was its wind direction
  signal, which read 50 degrees off from June 2023 to July 2024. With the other turbines'
  direction the gain falls to its 2020-22 level.

**Bayesian power curve** (NumPyro, 1,500 rows per turbine from 2018-2019, checked on
another 1,500 per turbine; bias is the largest mean error in a 1 m/s bin with at least
50 rows):

| Model | LOO elpd | Holdout MAE | Largest bin bias | 90% coverage |
|---|---|---|---|---|
| Logistic, per-turbine midpoint and slope | 18,995 | 50.0 kW | 60 kW | 0.91 |
| Richards, Student-t | 19,050 | 50.0 kW | 65 kW | 0.91 |
| Monotone spline, zero-sum turbine shifts | 21,290 | 42.7 kW | 7 kW | 0.90 |

The S-curves look calibrated overall but are wrong by bin: only 60% of rows at 10-11 m/s
fall inside their 90% intervals. The spline converges (R-hat at most 1.004, at least 895
effective draws, no divergences) once the chains start at the prior median. In 2018-2019
the turbines sit within 0.05 m/s of the fleet curve: turbine 4 needs 0.053 m/s more wind
(about 20 kW less at 8 m/s), turbine 5 0.041 m/s less.

**Comparing the turbines, 2018-2024.** The same model with a shift for every turbine and
year, fitted once against each turbine's own anemometer and once against the median wind
of its running neighbours:

- Against the neighbours' wind, no turbine's output moves more than 1.6% from its 2018-19
  level in any year from 2020 to 2024; 2 of 30 turbine-year intervals exclude zero, no
  more than chance.
- Against their own anemometers, changes reach 4.3%, and they follow the anemometers: the
  gap between the two estimates correlates at -0.89 with how far each anemometer moved
  against its neighbours. Turbines 2 and 4 both changed anemometer readings in 2022.
- The held-out rows are calibrated overall (9.5% outside the 90% intervals), but the
  symmetric Student-t cannot follow the skew below 6 m/s or the cap at rated power.

**Later years, never seen in fitting** (5,000 normal rows per turbine and year; the
binned curve is the IEC 61400-12-1 method of bins per turbine, with 5th-95th percentile
intervals):

| 2020 | Training rows | MAE | 90% coverage | Largest bin bias | Energy error |
|---|---|---|---|---|---|
| Bayesian spline | 9,000 | 44.3 kW | 0.90 | 11 kW | -0.6% |
| Binned curve, all 2018-19 rows | 586,000 | 44.8 kW | 0.93 | 9 kW | -0.2% |
| Binned curve, same rows as the spline | 9,000 | 45.6 kW | 0.91 | 23 kW | -0.4% |

The spline matches the standard method built from 65 times more data and has the lowest
MAE in every year from 2020 to 2024, with coverage between 0.87 and 0.90. The full binned
curve is closer on total energy in 2020-2022. From the same 9,000 rows, the binned curve
runs 9 to 23 kW low above 11 m/s and covers only 70% to 81% of rows there.

## Problems caught and how they were fixed

| # | Problem | How it was caught | Fix | Effect | Notebook |
|---|---|---|---|---|---|
| 1 | The 2023-24 exports pad every timestamp with dozens of empty rows (13 million rows a year) | Reading them whole ran out of memory on a 15 GB machine | Read in chunks and drop rows where every kept signal is empty | Exactly one row per turbine per timestamp, no conflicting duplicates | 02 |
| 2 | A 323.7 °C logger fault value on turbine 4's gearbox and bearing temperatures (11 days, July 2023) and turbine 2's generator bearing | Physical range check: no gear oil reading falls between 70 and 90 °C | Readings above 150 °C set to missing | 6,526 fault readings removed before any model saw them | 02 |
| 3 | The power setpoint is not a curtailment flag: below rated wind it tracks the available wind | A first rule (setpoint below rated) removed 27% of rows in a test on 2016-2018 | Curtailed only when power actually reaches a reduced setpoint | Curtailment falls to 0.6% of rows | 03 |
| 4 | Nacelle temperature as a model input explains faults away, because the components heat the nacelle air | Compared 2023-24 residuals with and without it | Left out | Keeps turbine 1's generator bearing residual at 0.82 °C instead of 0.42 °C | 04 |
| 5 | A rotor bearing rise of about 3 °C on all six turbines (August 2020 to February 2021) would alert on every turbine | Monthly residuals per turbine move together | Subtract the fleet median residual each day | Average yearly offset 3.0 °C to 0.6 °C; rotor bearing alerts 60 to 27 | 05 |
| 6 | "All alerts catch 6 of 6 component stops" sounds perfect | Same alerts moved to random times catch 75% | Every score is reported next to its chance level | Real gain is in precision (about 2x chance), not recall | 06 |
| 7 | Turbine 4 appeared to gain 5% in output by 2024 | Notebook 02 found its anemometers drifting apart from 2022 | Predict power from the median wind speed of the running neighbours, alongside the turbine's own anemometer | Turbine 4 within ±1%. Across all six turbines, own-anemometer changes track anemometer drift (correlation -0.89 over 30 turbine-years); against the neighbours' wind none moves more than 1.6% | 06, 08 |
| 8 | Logistic and Richards power curves looked calibrated (90% coverage 0.91) but only 60% of rows at 10-11 m/s fell inside their intervals | Holdout bias and coverage in each 1 m/s bin | Monotone spline: softmax increments on knots every 0.5 m/s, with zero-sum turbine shifts | Largest bin bias 60-65 kW down to 7 kW; LOO elpd +2,240 (se 73) | 07 |
| 9 | The spline fit took 34 minutes and failed (R-hat 1.53, effective sample size 7): one chain pushed a turbine's wind speeds past the knots, where the curve is flat and the gradient zero | R-hat and effective sample size over four chains | Start every chain at the prior median instead of NumPyro's random default | R-hat at most 1.004, at least 895 effective draws, under five minutes | 07 |
| 10 | Turbine 6 appeared to produce 6-7% more than its neighbours' wind predicts in 2023-24 | The Bayesian fit against the neighbours' wind showed no change for turbine 6, contradicting notebook 06 | Each turbine's wind direction against the circular mean of the other five: turbine 6 read about 50 degrees off from 15 June 2023 to 5 July 2024. Used the other turbines' direction | Gain of 5.9% and 7.0% down to 1.8% and 2.7%, its 2020-22 level | 08 |

## Limits

- One wind farm and one turbine model. Repeating the power curve test on the Penmanshiel
  farm, released in the same format, is the natural next check.
- The event logs hold six component-stop episodes in five years, so the alert scores
  carry wide uncertainty, and recall cannot be told apart from chance.
- The SCADA does not record sensor or component replacements. The anemometer changes and
  turbine 6's direction offset are inferred by comparing turbines, and the alert rules
  have no reset after a replacement.
- The power curve is fitted to rows that notebook 03 filtered, which removed the low tail,
  so the model expects large drops more often than the data show. Its symmetric Student-t
  noise cannot follow the skew below 6 m/s or the cap at rated power; a skewed or censored
  likelihood is the next step there.
- The likelihood treats rows as independent, but residuals are correlated (0.38 at
  10 minutes, 0.22 at 1 hour). The fits use random samples of 500 to 1,500 rows per
  turbine and year, on average 12 to 18 hours apart (0.08 at 6 hours), which limits the
  effect.
- Energy comparisons use rows sampled from normal operation. They measure output at a
  given wind speed, not annual production or availability.
- The neighbours' wind is defined only when at least three neighbours run normally, so
  periods when most of the farm is down drop out of that comparison.
- The lake runs on one machine and is rebuilt whole from the zips, with no incremental
  loading of new exports. Notebooks 03 to 09 still read notebook 02's Parquet files.
