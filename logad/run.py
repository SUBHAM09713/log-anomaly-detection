"""All experiments (CPU, ~15 min).

  python -m logad.run
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from . import models as M
from .data import ROOT, chrono_split, count_matrix, load, random_split

SMOKE = os.environ.get("SMOKE") == "1"


def best_f1(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-9)
    i = int(np.nanargmax(f[:-1]))
    return float(f[i]), float(t[i])


def at_threshold(y, s, thr):
    flag = s > thr
    tp = int((flag & (y == 1)).sum())
    return {"alerts": int(flag.sum()), "precision": round(tp / max(flag.sum(), 1), 3),
            "recall": round(tp / max((y == 1).sum(), 1), 3)}


def evaluate(name, y_te, s_te, s_tr, y_tr, val_idx, hours_test, hours_train, budget_per_hour):
    """Headline metrics plus three ways a team could actually pick the alert threshold."""
    out = {"roc_auc": round(float(roc_auc_score(y_te, s_te)), 4),
           "pr_auc": round(float(average_precision_score(y_te, s_te)), 4)}
    f1, _ = best_f1(y_te, s_te)
    out["best_f1_oracle"] = round(f1, 3)          # threshold picked on the test labels: optimistic
    # (a) no labels: assume ~3% of blocks are bad and flag the top 3% of training scores' range
    out["unlabelled_top3pct"] = at_threshold(y_te, s_te, np.quantile(s_tr, 0.97))
    # (b) an alert budget: as many alerts per hour as the on-call team can read
    q = 1 - budget_per_hour * hours_train / len(s_tr)
    out[f"budget_{budget_per_hour}_per_hour"] = at_threshold(y_te, s_te, np.quantile(s_tr, min(max(q, 0), 1)))
    # (c) a small labelled sample: the last 10% of the training period, threshold that maximises F1 there
    _, thr = best_f1(y_tr[val_idx], s_tr[val_idx])
    out["threshold_from_labelled_sample"] = at_threshold(y_te, s_te, thr)
    print(f"{name:20s} ROC {out['roc_auc']:.3f}  PR {out['pr_auc']:.3f}  bestF1 {f1:.3f}  "
          f"labelled-thr P/R {out['threshold_from_labelled_sample']['precision']}/{out['threshold_from_labelled_sample']['recall']}",
          flush=True)
    return out


def run_all(seqs, X, y, t, tr, te, deeplog=True):
    hours_tr = (t[tr].max() - t[tr].min()) / 3600
    hours_te = (t[te].max() - t[te].min()) / 3600
    rank = np.argsort(np.argsort(t[tr], kind="stable"))      # each training block's position in time
    val_idx = np.where(rank >= 0.9 * len(tr))[0]              # the last 10% of the training period
    res, scores = {}, {}
    budget = 50
    detectors = {
        "rare events": lambda: (M.rare_events(X[tr], X[te]), M.rare_events(X[tr], X[tr])),
        "PCA": lambda: (M.pca_spe(X[tr], X[te]), M.pca_spe(X[tr], X[tr])),
        "isolation forest": lambda: (M.isolation_forest(X[tr], X[te]), M.isolation_forest(X[tr], X[tr])),
        "autoencoder": lambda: (M.autoencoder(X[tr], X[te], epochs=2 if SMOKE else 8),
                                M.autoencoder(X[tr], X[tr], epochs=2 if SMOKE else 8)),
    }
    for name, f in detectors.items():
        s_te, s_tr = f()
        res[name] = evaluate(name, y[te], s_te, s_tr, y[tr], val_idx, hours_te, hours_tr, budget)
        scores[name] = s_te
    if deeplog:
        normal_tr = [seqs[i] for i in tr if y[i] == 0]
        dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        dl = lambda S: M.deeplog(normal_tr, S, epochs=1 if SMOKE else 3, device=dev)
        s_te = dl([seqs[i] for i in te])
        s_tr = dl([seqs[i] for i in tr])
        res["DeepLog (LSTM, normal blocks only)"] = evaluate("DeepLog", y[te], s_te, s_tr, y[tr], val_idx, hours_te, hours_tr, budget)
        scores["DeepLog (LSTM, normal blocks only)"] = s_te
    s_te = M.random_forest(X[tr], y[tr], X[te])
    s_tr = M.random_forest(X[tr], y[tr], X[tr])
    res["random forest (supervised)"] = evaluate("random forest", y[te], s_te, s_tr, y[tr], val_idx, hours_te, hours_tr, budget)
    scores["random forest (supervised)"] = s_te
    return res, scores, {"train_hours": round(hours_tr, 1), "test_hours": round(hours_te, 1)}


def main():
    t0 = time.time()
    seqs, y, t = load()
    if SMOKE:
        keep = np.random.default_rng(0).choice(len(y), 30000, replace=False)
        seqs, y, t = [seqs[i] for i in keep], y[keep], t[keep]
    X = count_matrix(seqs)
    out = {"blocks": int(len(y)), "anomalous": int(y.sum()), "anomaly_rate": round(float(y.mean()), 4),
           "events_seen": int((X.sum(0) > 0).sum()), "log_hours": round(float((t.max() - t.min()) / 3600), 1)}
    tr, te = chrono_split(t)
    out["chrono"] = {"train_anomaly_rate": round(float(y[tr].mean()), 4), "test_anomaly_rate": round(float(y[te].mean()), 4)}
    print(out, flush=True)
    res, scores, hours = run_all(seqs, X, y, t, tr, te)
    out["chrono"].update(hours)
    out["chrono"]["results"] = res
    # same detectors, random split: how much does ignoring time flatter them?
    rtr, rte = random_split(len(y))
    rres, _, _ = run_all(seqs, X, y, t, rtr, rte, deeplog=False)
    out["random_split"] = {k: {m: v[m] for m in ("roc_auc", "pr_auc", "best_f1_oracle")} for k, v in rres.items()}
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(ROOT / "results" / "test_scores.npz", y=y[te], t=t[te], **{k.split(" ")[0].lower(): v for k, v in scores.items()})
    from .plots import make_all
    make_all(out, ROOT / "results" / "test_scores.npz", ROOT / "assets")
    print("done in", out["minutes"], "min")


if __name__ == "__main__":
    main()
