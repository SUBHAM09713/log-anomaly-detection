import numpy as np
from sklearn.metrics import roc_auc_score

from logad import models as M
from logad.data import chrono_split, count_matrix, random_split
from logad.run import at_threshold, best_f1


def synthetic(n=1500, seed=0):
    """Normal blocks follow 1→2→3→4 (repeated); anomalies insert a rare event 9 or reverse the order."""
    rng = np.random.default_rng(seed)
    seqs, y = [], []
    for i in range(n):
        base = np.tile([1, 2, 3, 4], rng.integers(3, 6)).astype(np.uint8)
        if rng.random() < 0.05:
            if rng.random() < 0.5:
                base = np.insert(base, rng.integers(1, len(base)), 9)
            else:
                base = base[::-1].copy()
            y.append(1)
        else:
            y.append(0)
        seqs.append(base)
    return seqs, np.array(y)


def test_count_matrix_and_splits():
    seqs, y = synthetic(100)
    X = count_matrix(seqs)
    assert X.shape == (100, 30) and X.sum(1).min() >= 12
    t = np.arange(100)[::-1]
    tr, te = chrono_split(t)
    assert t[tr].min() < t[te].min() or t[tr].max() <= t[te].min()
    assert set(t[tr]).isdisjoint(set(t[te])) and t[te].min() >= t[tr].max()
    a, b = random_split(100)
    assert len(set(a) | set(b)) == 100


def test_rare_events_find_inserted_event():
    seqs, y = synthetic()
    X = count_matrix(seqs)
    assert roc_auc_score(y, M.rare_events(X, X)) > 0.7


def test_pca_scores_blocks_off_the_normal_subspace_higher():
    seqs, y = synthetic()
    X = count_matrix([s for s, lab in zip(seqs, y) if lab == 0])
    odd = X[:5].copy()
    odd[:, 9] = 2                                          # an event never seen in training
    assert M.pca_spe(X, odd).min() > np.quantile(M.pca_spe(X, X), 0.99)


def test_deeplog_catches_order_changes_count_vectors_miss():
    seqs, y = synthetic()
    rev = np.array([s[0] == 4 for s in seqs])               # reversed blocks: same counts, different order
    X = count_matrix(seqs)
    normal = [s for s, lab in zip(seqs, y) if lab == 0]
    s = M.deeplog(normal, seqs, w=3, k=1, epochs=2)
    assert s[rev].mean() > s[y == 0].mean() + 1             # sequence model sees the reversal
    assert np.allclose(X[rev].sum(0) / rev.sum(), X[y == 0].sum(0) / (y == 0).sum(), atol=1.5)  # counts can't


def test_threshold_helpers():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    f1, thr = best_f1(y, s)
    assert f1 == 1.0 and 0.3 <= thr <= 0.8
    r = at_threshold(y, s, 0.5)
    assert r == {"alerts": 2, "precision": 1.0, "recall": 1.0}


def test_unix_seconds_any_unit():
    import pandas as pd
    from logad.data import to_unix_seconds
    ts = pd.to_datetime(pd.Series(["081109 203615", "081110 203615"]), format="%y%m%d %H%M%S")
    for unit in ("ns", "us", "s"):
        t = to_unix_seconds(ts.astype(f"datetime64[{unit}]"))
        assert t[1] - t[0] == 86400


def test_short_blocks_get_scored():
    from logad.models import windows
    X, Y, own = windows([np.array([3, 4], np.uint8)], w=10, with_owner=True)
    assert len(Y) == 2 and list(Y) == [3, 4] and X[0].sum() == 0
