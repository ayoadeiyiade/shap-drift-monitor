# SHAP drift monitor

[![tests](https://github.com/ayoadeiyiade/shap-drift-monitor/actions/workflows/tests.yml/badge.svg)](https://github.com/ayoadeiyiade/shap-drift-monitor/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Label-free monitoring of **what a deployed model leans on**, not just what it
predicts.

Most production monitoring waits for labels to come back, or watches input
distributions one column at a time. Labels can take weeks, and input checks
don't tell you whether the model's reasoning changed. `shapdrift` explains
every incoming batch with SHAP and compares those explanations with a trusted
baseline. When the weight the model puts on its features moves, you hear about
it, with no labels needed.

![Dashboard](docs/dashboard.png)

## What it measures

Every batch is compared with the baseline on four explanation metrics, plus
two context metrics so you can tell *why* an alarm fired:

| Metric | What it catches |
|---|---|
| Attribution shift | Total variation distance between the share of importance each feature holds. 0 = same reasoning, 1 = entirely different features. |
| Max attribution PSI | The largest change in any single feature's SHAP value distribution. |
| Top-k overlap | Share of the baseline's top-k features still in the top k. |
| Rank correlation | Kendall's tau between the baseline and current importance rankings. |
| Max input PSI *(context)* | The largest change in any raw input. |
| Prediction PSI *(context)* | Change in the distribution of predicted scores. |

### Thresholds are calibrated, not guessed

PSI rules of thumb (0.1, 0.25) don't transfer between models, features or
batch sizes, and SHAP values are not inputs. So the monitor sets its own
thresholds. It splits your reference data in two, uses one half as the
baseline, and replays hundreds of windows from the other half through exactly
the comparison a live batch gets. Each threshold is the point that undrifted
data crosses only `alpha` of the time (1% by default). Thresholds are
calibrated per batch size and cached.

In other words, the alarm is validated on data where you know nothing is
wrong before it's trusted on data where something might be.

## Results on the demo

The demo is a gradient boosting classifier on the Wisconsin breast cancer
data. The simulated shift is a recalibration: every "worst ..." measurement is
read a fixed percentage higher, the way a drifting scanner or a new lab method
would read. 60 batches of 50 per row (`shapdrift-demo run --trials 60`):

| Recalibration | Any alarm | Explanation alarm | Input alarm |
|---:|---:|---:|---:|
| none | 0% | 0% | 0% |
| +5% | 0% | 0% | 0% |
| +10% | 33% | 5% | 0% |
| +15% | 72% | 45% | 25% |
| +20% | 98% | 90% | 67% |
| +30% | 100% | 100% | 100% |

On clean data, no alarms fired. From +15% upward, the explanation metrics
catch the shift more often than the per-column input check does: the change
shows up in how the model reasons before any single input looks unusual.

Numbers come from one model on one dataset, so treat them as a demonstration
of behaviour, not a benchmark.

## Quick start

```bash
pip install "git+https://github.com/ayoadeiyiade/shap-drift-monitor"
```

```python
from shapdrift import ExplanationMonitor

# reference data = data you trust the model on, e.g. its validation set
monitor = ExplanationMonitor(model, X_reference, feature_names=feature_names)

report = monitor.check(X_new_batch)      # no labels
print(report.summary())                  # "DRIFT in a batch of 50: attribution_shift, ..."
report.to_dict()                         # metrics, thresholds, top features, per-feature PSI
```

Tree models (scikit-learn, XGBoost, LightGBM, CatBoost) work out of the box
via SHAP's TreeExplainer. For anything else, pass `explain_fn` (a function
from a batch to a SHAP matrix) and optionally `predict_fn`. See
[`examples/quickstart.py`](examples/quickstart.py).

## Run it as a service

```bash
pip install "shapdrift[service] @ git+https://github.com/ayoadeiyiade/shap-drift-monitor"
shapdrift-demo serve          # http://localhost:8000
```

Or with Docker:

```bash
docker build -t shapdrift .
docker run -p 8000:8000 shapdrift
```

The dashboard is at `/`, interactive API docs are at `/docs`. To wrap your own
model, build an `ExplanationMonitor` and pass it to `shapdrift.api.create_app`.

| Endpoint | |
|---|---|
| `POST /api/check` | Send a batch as `rows` (lists in feature order) or `records` (`{feature: value}` objects), with an optional `source` label. Returns the drift report and stores it. |
| `GET /api/history` | Recent reports, oldest first. |
| `GET /api/info` | Features, reference sizes, alpha and top k. |
| `POST /api/demo/simulate` | Demo only: sends a simulated batch with a chosen recalibration size. |

A `render.yaml` is included for a one-click free deploy on Render.

## Limitations

- **Explanation drift is not accuracy loss.** An alarm says the model is now
  reasoning differently on this data. That is a reason to investigate, not
  proof that predictions are wrong. The reverse also holds: a model can get
  worse without its explanations moving.
- **Pure concept drift is invisible without labels.** If the inputs and the
  model's use of them stay the same but the real-world relationship changes,
  no label-free method will see it.
- **Several metrics means several chances to alarm.** Each metric is held to
  `alpha`, so the chance of any alarm on clean data can be up to about six
  times higher. Lower `alpha` if you only want the strongest signals.
- **SHAP cost.** TreeExplainer is fast. Model-agnostic explainers are slow, so
  sample large batches before checking them.

## Development

```bash
pip install -e ".[dev]"
pytest
```

## Background

This grew out of my research on when model explanations can be trusted: how
stable SHAP rankings are across resamples and populations, and whether
explanations warn you when a deployed model starts to fail.

Built by [Ayoade Victor Iyiade](https://ayoadeiyiade.vercel.app). MIT licence.
