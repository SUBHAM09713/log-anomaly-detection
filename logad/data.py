"""HDFS_v1 from Loghub: 11.2 M log lines from a 200-node Hadoop cluster, grouped into
575,061 blocks; 16,838 blocks (2.9%) were labelled anomalous by Hadoop experts.

We use Loghub's own parse (log line -> event template E1..E29) and rebuild each block's
event sequence in time order, plus the time of its first log line so the data can be split
chronologically.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ZIP_URL = "https://huggingface.co/datasets/YvanCarre/Loghub_dataset/resolve/main/HDFS_v1.zip"


def download():
    z = DATA / "HDFS_v1.zip"
    if not z.exists():
        import urllib.request
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(ZIP_URL, z)
    return z


def to_unix_seconds(ts: pd.Series) -> np.ndarray:
    """Datetimes -> int64 Unix seconds, whatever unit pandas stores them in (pandas 3 may use us, not ns)."""
    return ((ts - pd.Timestamp(0)) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)


def build_cache():
    """→ data/hdfs_blocks.npz: per block its event sequence (flattened + offsets), label, first time."""
    out = DATA / "hdfs_blocks.npz"
    if out.exists():
        return out
    z = zipfile.ZipFile(download())
    names = z.namelist()
    traces = next(n for n in names if n.endswith("Event_traces.csv"))
    labels = next(n for n in names if n.endswith("anomaly_label.csv"))
    tr = pd.read_csv(z.open(traces), usecols=["BlockId", "Features"])
    lab = pd.read_csv(z.open(labels)).set_index("BlockId")["Label"]
    # "[E5,E22,...]" -> bytes 5, 22, ... streamed into one compact array (a list of 11 M
    # Python strings needs several GB, which is more than a 8 GB laptop can spare)
    from array import array
    flat, lengths, ev = array("B"), np.zeros(len(tr), np.int32), re.compile(r"E(\d+)")
    for i, f in enumerate(tr["Features"].to_numpy()):
        codes = [int(e) for e in ev.findall(f)]
        flat.extend(codes)
        lengths[i] = len(codes)
    tr = tr.drop(columns="Features")
    flat = np.frombuffer(flat, dtype=np.uint8)
    # first timestamp of each block: scan the raw log once (lines start "YYMMDD HHMMSS ...")
    first = {}
    logname = next(n for n in names if n.endswith("HDFS.log"))
    rx = re.compile(rb"(blk_-?\d+)")
    with z.open(logname) as f:
        for line in f:
            for b in set(rx.findall(line)):
                if b not in first:
                    first[b] = line[:13]
    ts = pd.to_datetime(pd.Series([first.get(b.encode(), b"") .decode() for b in tr["BlockId"]]),
                        format="%y%m%d %H%M%S", errors="coerce")
    y = (tr["BlockId"].map(lab) == "Anomaly").to_numpy().astype(np.int8)
    np.savez_compressed(out, flat=flat, lengths=lengths.astype(np.int32), y=y,
                        t=to_unix_seconds(ts), block=tr["BlockId"].to_numpy().astype(str))
    return out


def load():
    z = np.load(build_cache(), allow_pickle=False)
    flat, lengths = z["flat"], z["lengths"]          # read once: z["flat"] decompresses a fresh copy on every access
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    seqs = [flat[offsets[i]:offsets[i + 1]] for i in range(len(lengths))]
    return seqs, z["y"], z["t"]


def count_matrix(seqs, n_events=30) -> np.ndarray:
    """Event-count vector per block (the classic 'event count matrix')."""
    X = np.zeros((len(seqs), n_events), np.float32)
    for i, s in enumerate(seqs):
        np.add.at(X[i], s.astype(int), 1)
    return X


def chrono_split(t, frac_train=0.8):
    order = np.argsort(t, kind="stable")
    cut = int(frac_train * len(t))
    return order[:cut], order[cut:]


def random_split(n, frac_train=0.8, seed=0):
    p = np.random.default_rng(seed).permutation(n)
    cut = int(frac_train * n)
    return p[:cut], p[cut:]
