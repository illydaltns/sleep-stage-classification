"""Live inference for the Streamlit demo with the locked Stage 07 model.

Input contract (same as training): EEG Fpz-Cz, 100 Hz, 30 s epochs (3,000 samples),
standardised with the final/wake30 training mean and std, causal context of at most
five consecutive signal-valid epochs of the same night. Future epochs are never used.
"""
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src/training"), str(ROOT / "src/data_processing")]
LABELS = ["W", "N1", "N2", "N3", "REM"]
SIGNAL = ROOT / "data/processed/eeg.npy"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lock():
    return read(ROOT / "configs/stage07_final.json")


@lru_cache(maxsize=1)
def model():
    import train_cnn_lstm_stage06_6 as s6
    from train_cnn_lstm_stage06_5 import sha256

    cfg = lock()
    path = ROOT / cfg["final_checkpoint"]
    if sha256(path) != cfg["final_checkpoint_sha256"]:
        raise RuntimeError("Final checkpoint does not match the Stage 07 lock")
    ck = torch.load(path, weights_only=True, map_location="cpu")
    net, _ = s6.initialize(cfg["final_seed"], ck)
    return net.eval()


@lru_cache(maxsize=1)
def normalization():
    stats = read(ROOT / "configs/stage03_training_statistics.json")
    params = stats["runs"]["final"]["wake30"]
    return float(params["mean"][0]), float(params["std"][0])


@lru_cache(maxsize=1)
def signal():
    return np.load(SIGNAL, mmap_mode="r", allow_pickle=False)


def available():
    return SIGNAL.is_file()


@lru_cache(maxsize=1)
def metadata():
    return pd.read_csv(ROOT / "data/processed/epochs.csv",
                       usecols=["row", "subject", "recording", "epoch_index", "signal_valid", "valid",
                                "label_id", "final_role"])


def night(recording):
    frame = metadata()
    return frame[frame.recording.eq(recording)].sort_values("epoch_index").reset_index(drop=True)


def context_rows(rows, position, length=5):
    """Causal rows ending at `position`: consecutive, signal-valid, same night."""
    out = [int(rows.row[position])]
    for back in range(1, length):
        p = position - back
        if p < 0 or not rows.signal_valid[p] or rows.epoch_index[p] != rows.epoch_index[position] - back:
            break
        out.insert(0, int(rows.row[p]))
    return out


def raw_epoch(row):
    return np.asarray(signal()[row, 0, :], dtype=np.float32)


def predict(rows, position):
    mean, std = normalization()
    ids = context_rows(rows, position)
    x = np.zeros((1, 5, 1, 3000), dtype=np.float32)
    mask = np.zeros((1, 5), dtype=bool)
    for k, row in enumerate(ids, start=5 - len(ids)):
        x[0, k, 0] = (raw_epoch(row) - mean) / std
        mask[0, k] = True
    with torch.inference_mode():
        logits = model()(torch.from_numpy(x), torch.from_numpy(mask))
        probs = torch.softmax(logits, 1)[0].numpy()
    return probs, len(ids)
