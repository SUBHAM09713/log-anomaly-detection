"""Anomaly detectors. Each returns a score per block: higher = more suspicious.

Unsupervised (no labels used):
  rare_events     how rare the block's rarest event template was in training
  pca             Xu et al. 2009: squared error after projecting onto the main components
  isolation_forest
  autoencoder     MLP trained to reconstruct count vectors; score = reconstruction error

Semi-supervised (needs to know which training blocks are normal):
  deeplog         Du et al. 2017: an LSTM predicts the next event; a block is anomalous if
                  some event wasn't in the model's top-k guesses

Supervised upper bound:
  random_forest   trained on the labels
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier


def tfidf_scale(Xtr, X):
    """log(1 + count) scaled by inverse block frequency, as in the PCA paper."""
    idf = np.log(len(Xtr) / (1 + (Xtr > 0).sum(0)))
    return np.log1p(X) * idf


def rare_events(Xtr, Xte):
    freq = (Xtr > 0).mean(0)                     # share of training blocks containing each event
    w = -np.log(freq + 1e-6)
    return ((Xte > 0) * w).max(1)


def pca_spe(Xtr, Xte, var=0.95):
    A, B = tfidf_scale(Xtr, Xtr), tfidf_scale(Xtr, Xte)
    mu = A.mean(0)
    p = PCA(var, random_state=0).fit(A - mu)
    R = (B - mu) - p.inverse_transform(p.transform(B - mu))
    return (R ** 2).sum(1)


def isolation_forest(Xtr, Xte, seed=0):
    A, B = tfidf_scale(Xtr, Xtr), tfidf_scale(Xtr, Xte)
    m = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=-1).fit(A)
    return -m.score_samples(B)


def autoencoder(Xtr, Xte, epochs=8, seed=0):
    torch.manual_seed(seed)
    A = torch.tensor(np.log1p(Xtr), dtype=torch.float32)
    B = torch.tensor(np.log1p(Xte), dtype=torch.float32)
    mu, sd = A.mean(0), A.std(0) + 1e-3
    A, B = (A - mu) / sd, (B - mu) / sd
    d = A.shape[1]
    net = nn.Sequential(nn.Linear(d, 16), nn.ReLU(), nn.Linear(16, 4), nn.ReLU(), nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, d))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(A), generator=g).split(1024):
            opt.zero_grad()
            nn.functional.mse_loss(net(A[idx]), A[idx]).backward()
            opt.step()
    with torch.no_grad():
        return ((net(B) - B) ** 2).mean(1).numpy()


class NextEvent(nn.Module):
    def __init__(self, n_events=30, hidden=64):
        super().__init__()
        self.emb = nn.Embedding(n_events, 16)
        self.lstm = nn.LSTM(16, hidden, 2, batch_first=True)
        self.out = nn.Linear(hidden, n_events)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        return self.out(h[:, -1])


def windows(seqs, w=10):
    xs, ys = [], []
    for s in seqs:
        s = s.astype(np.int64)
        for i in range(len(s) - w):
            xs.append(s[i:i + w])
            ys.append(s[i + w])
    return np.array(xs), np.array(ys)


def deeplog(train_normal_seqs, test_seqs, w=10, k=9, epochs=3, max_train=200_000, seed=0, device="cpu"):
    """Score = number of events in the block that were not among the model's top-k predictions."""
    torch.manual_seed(seed)
    X, Y = windows(train_normal_seqs, w)
    if len(X) > max_train:
        sel = np.random.default_rng(seed).choice(len(X), max_train, replace=False)
        X, Y = X[sel], Y[sel]
    X, Y = torch.tensor(X), torch.tensor(Y)
    net = NextEvent().to(device)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=g).split(1024):
            opt.zero_grad()
            nn.functional.cross_entropy(net(X[idx].to(device)), Y[idx].to(device)).backward()
            opt.step()
    net.eval()
    # score every test block (sequences shorter than w+1 have nothing to predict: score 0)
    scores = np.zeros(len(test_seqs), np.float32)
    Xt, Yt = [], []
    owner = []
    for b, s in enumerate(test_seqs):
        s = s.astype(np.int64)
        for i in range(len(s) - w):
            Xt.append(s[i:i + w]); Yt.append(s[i + w]); owner.append(b)
    if not Xt:
        return scores
    Xt, Yt, owner = torch.tensor(np.array(Xt)), torch.tensor(np.array(Yt)), np.array(owner)
    miss = np.zeros(len(Xt), np.float32)
    with torch.no_grad():
        for idx in torch.arange(len(Xt)).split(8192):
            top = net(Xt[idx].to(device)).topk(k, 1).indices.cpu()
            miss[idx.numpy()] = (top != Yt[idx, None]).all(1).numpy()
    np.add.at(scores, owner, miss)
    return scores


def random_forest(Xtr, ytr, Xte, seed=0):
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=seed)
    return m.fit(np.log1p(Xtr), ytr).predict_proba(np.log1p(Xte))[:, 1]
