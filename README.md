# Server log anomaly detection on HDFS: which detector, and which alert threshold?

![tests](https://github.com/SUBHAM09713/log-anomaly-detection/actions/workflows/tests.yml/badge.svg)

Finds failing storage blocks in 11 million log lines from a 200-node Hadoop cluster ([Loghub HDFS_v1](https://github.com/logpai/loghub)). Five unsupervised detectors are compared with a supervised upper bound. The part most tutorials skip: **how you choose the alert threshold when you have few or no labels**, evaluated on the **last 20% of the log by time** rather than a random sample.

## Data

- 575,061 blocks (each block's log lines become one sequence of event templates E1–E29), 38.5 hours of logs.
- 16,838 blocks (2.9%) were labelled anomalous by Hadoop experts. The labels are only used for evaluation, and by the "small labelled sample" threshold and the random-forest upper bound.
- **Chronological split:** the first 80% of blocks (35.1 hours) for training, the last 20% (3.4 hours, 1.46% anomalous, about 1,680 bad blocks) for testing. The anomaly rate halves between the two periods, which is the kind of change a deployed detector has to live with.

## Results (test = last 3.4 hours)

| Detector | Uses labels? | ROC-AUC | PR-AUC | Best possible F1* |
|---|---|---|---|---|
| Rare events (how rare the block's rarest event was in training) | no | 0.724 | **0.672** | 0.719 |
| PCA residual (Xu et al. 2009) | no | 0.812 | **0.706** | 0.752 |
| Isolation forest | no | **0.994** | 0.653 | **0.816** |
| Autoencoder on event counts | no | 0.983 | 0.484 | 0.556 |
| DeepLog-style LSTM (next-event prediction, trained on normal blocks) | normal blocks only | 0.859 | 0.484 | 0.663 |
| Random forest | yes | 1.000 | 1.000 | 1.000 |

\*F1 at the best threshold chosen with the test labels: an optimistic ceiling, not something you can do in production.

![precision-recall curves](assets/pr_curves.png)

What stands out:

- **ROC-AUC is misleading at a 1.5% anomaly rate.** Isolation forest (0.994) and the autoencoder (0.983) look almost perfect by ROC, yet the simple PCA and rare-event scores have *higher* PR-AUC. With 98.5% normal blocks, a detector can rank nearly every anomaly above most normal blocks (high ROC) and still put enough normal blocks at the very top to flood the alert queue (low precision).
- **With labels, the problem is easy.** The random forest separates anomalies perfectly from event counts alone. HDFS failures leave very distinctive traces, so this dataset says more about the unsupervised setting than about how hard log anomaly detection is in general.
- **My DeepLog-style LSTM, the only detector that reads the order of events, does worse than three of the four count-based ones.** That's well below the near-perfect F1 reported in the DeepLog paper, which used a different split and evaluation. My version is also small: 200,000 training windows, 3 epochs. I'd treat this as "a quick DeepLog doesn't beat simple count-based detectors on a time split", not as a verdict on the method.

### Choosing the alert threshold

Three ways a team could actually set the threshold, each judged on the test period:

![thresholds](assets/thresholds.png)

1. **No labels, flag the top 3% of training scores.** Works reasonably for isolation forest (precision 0.74, recall 0.85) and PCA (0.33 / 0.78), badly for the autoencoder (recall 0.25).
2. **An alert budget: 50 alerts per hour**, the threshold set from the training period's rate. This should give about 170 alerts in 3.4 hours. Instead the detectors produced anywhere from **31 to 426**: the test period has **2.6× more blocks per hour** (33,800 vs 13,100), and the score distributions shifted. A budget set on last week's traffic doesn't hold when the traffic changes.
3. **Tune on a small labelled sample (the last 10% of the training period).** Best recall overall, but **for PCA it fails badly**: the threshold that was best on that sample produced 69,935 alerts on the test period, with precision 0.02. A threshold tuned on one window is only as good as that window is representative.

No single rule wins for every detector. In practice I'd pick isolation forest with the unlabelled top-3% rule here, and monitor the alert rate.

### Does a random split change the picture?

The same detectors on a random 80/20 split, best-possible F1: rare events 0.849 (vs 0.719 chronological), PCA 0.556 (vs 0.752), isolation forest 0.818 (vs 0.816), autoencoder 0.679 (vs 0.556). **The direction isn't consistent**: two detectors look better on a random split, PCA looks worse, isolation forest doesn't move. The honest conclusion is that the split changes the ranking of detectors, so evaluate on the split you will deploy on (by time).

## How it works

- `logad/data.py`: reads Loghub's parsed event traces and labels from the zip, rebuilds each block's event sequence, and finds each block's first timestamp by scanning the raw log once. Cached as a compact `npz` (9 MB).
- `logad/models.py`: the six detectors. PCA and isolation forest use a TF-IDF-style weighting of the 29 event counts, the autoencoder standardised log counts; the LSTM predicts the next event from the previous 10 and scores a block by how many of its events were outside the model's top 9 guesses.
- `logad/run.py`: chronological and random splits, metrics, and the three threshold strategies.
- `logad/plots.py`: the figures.

Two bugs I found and fixed along the way, both with regression tests:
- Newer pandas stores timestamps in microseconds rather than nanoseconds, so the time conversion silently squashed 38 hours into about 2 minutes. Times are now converted to Unix seconds whatever the unit.
- The LSTM gave a score of 0 to every block with 10 or fewer events, and failing blocks are often short. Block starts are now padded so every event is scored (its ROC-AUC on the full test period went from 0.61 to 0.86; the other detectors' numbers didn't change).

## Run it

```bash
pip install -r requirements.txt
python -m logad.run          # downloads HDFS_v1 (187 MB) from the Hugging Face Hub, ~5 min, peaks at 3 GB RAM
SMOKE=1 python -m logad.run  # 30,000 blocks, under a minute
pytest -q
```

## Limitations

- One dataset, one seed. HDFS is the classic benchmark but its anomalies are unusually easy with labels.
- The 3.4-hour test window is short, and much busier than the training period.
- "Last 10% of training" stands in for a labelled sample; a real team would label a random sample of alerts instead, which would behave differently.

## Data and credit

Loghub (Zhu et al., "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics", ISSRE 2023), HDFS_v1 from Xu et al., SOSP 2009. Downloaded from a Hugging Face mirror; not included in this repo.
