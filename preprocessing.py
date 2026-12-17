"""
preprocessing.py
-----------------
Loads the PhysioNet ECGData.mat file (MIT-BIH Arrhythmia, MIT-BIH NSR,
BIDMC CHF — the same source used in the MATLAB
"Classify Time Series Using Wavelet Analysis and Deep Learning" example)
and turns the 162 raw 512-second recordings into a balanced, segmented,
model-ready dataset.

Dataset source (download automatically if not present):
    https://github.com/mathworks/physionet_ECG_data

ECGData.mat structure:
    ECGData.Data   -> (162, 65536) float array, 128 Hz, 512 s / recording
    ECGData.Labels -> (162,) array of 'ARR' / 'CHF' / 'NSR'
    Class counts   -> 96 ARR, 30 CHF, 36 NSR (imbalanced)

Strategy:
    1. Split every 512 s recording into non-overlapping windows
       (default 4096 samples ≈ 32 s at 128 Hz).
    2. Z-score normalize each window independently.
    3. Randomly (but reproducibly) sample an equal number of windows
       per class so the final dataset is class-balanced.
"""

import os
import zipfile
import urllib.request
# pyrefly: ignore [missing-import]
import numpy as np
import scipy.io as sio

DATA_REPO_ZIP_URL = "https://github.com/mathworks/physionet_ECG_data/archive/refs/heads/main.zip"
CLASS_NAMES = ["ARR", "CHF", "NSR"]  # fixed order -> label indices 0,1,2


import shutil


def download_ecg_data(dest_dir="data"):
    """Download + unzip ECGData.mat from the MathWorks/PhysioNet GitHub repo."""
    os.makedirs(dest_dir, exist_ok=True)
    mat_path = os.path.join(dest_dir, "ECGData.mat")
    if os.path.exists(mat_path):
        return mat_path

    nested_found = os.path.join(dest_dir, "physionet_ECG_data-main", "ECGData.mat")
    if os.path.exists(nested_found):
        try:
            shutil.copy2(nested_found, mat_path)
            return mat_path
        except Exception:
            return nested_found

    zip_path = os.path.join(dest_dir, "physionet_ECG_data.zip")
    if not os.path.exists(zip_path):
        print("Downloading ECG dataset repository ...")
        urllib.request.urlretrieve(DATA_REPO_ZIP_URL, zip_path)

    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest_dir)

    # The repo ships the data itself as a nested ECGData.zip
    nested_zip = os.path.join(dest_dir, "physionet_ECG_data-main", "ECGData.zip")
    extract_dir = os.path.join(dest_dir, "physionet_ECG_data-main")
    if os.path.exists(nested_zip):
        with zipfile.ZipFile(nested_zip) as z:
            z.extractall(extract_dir)

    found = os.path.join(extract_dir, "ECGData.mat")
    if os.path.exists(found):
        try:
            shutil.copy2(found, mat_path)
            return mat_path
        except Exception:
            return found
    return mat_path


def load_raw_ecg(mat_path):
    """Return (signals[162,65536], labels[162] as strings)."""
    m = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    ecg = m["ECGData"]
    signals = np.asarray(ecg.Data, dtype=np.float32)
    labels = np.array([str(x).strip() for x in ecg.Labels])
    return signals, labels


def segment_and_balance(signals, labels, segment_len=4096, samples_per_class=300, seed=42):
    """
    Split each recording into non-overlapping windows of length
    `segment_len`, z-score normalize each window, then randomly sample
    `samples_per_class` windows per class (with replacement only if a
    class doesn't have enough distinct windows).

    Returns:
        X: (N, segment_len, 1) float32
        y: (N,) int labels in {0,1,2} matching CLASS_NAMES
    """
    rng = np.random.default_rng(seed)
    n_windows_per_record = signals.shape[1] // segment_len

    segments_by_class = {c: [] for c in CLASS_NAMES}
    for sig, lab in zip(signals, labels):
        for w in range(n_windows_per_record):
            window = sig[w * segment_len:(w + 1) * segment_len]
            mu, sigma = window.mean(), window.std()
            window = (window - mu) / (sigma + 1e-8)
            segments_by_class[lab].append(window)

    X_list, y_list = [], []
    for class_idx, cname in enumerate(CLASS_NAMES):
        pool = np.stack(segments_by_class[cname], axis=0)
        replace = pool.shape[0] < samples_per_class
        idx = rng.choice(pool.shape[0], size=samples_per_class, replace=replace)
        X_list.append(pool[idx])
        y_list.append(np.full(samples_per_class, class_idx, dtype=np.int64))

    X = np.concatenate(X_list, axis=0)[..., np.newaxis]  # (N, segment_len, 1)
    y = np.concatenate(y_list, axis=0)

    # shuffle
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def get_dataset(data_dir="data", segment_len=4096, samples_per_class=300, seed=42):
    mat_path = download_ecg_data(data_dir)
    signals, labels = load_raw_ecg(mat_path)
    X, y = segment_and_balance(signals, labels, segment_len, samples_per_class, seed)
    print(f"Dataset ready: X={X.shape}, y={y.shape}, classes={CLASS_NAMES}, "
          f"counts={[int((y == i).sum()) for i in range(3)]}")
    return X, y


if __name__ == "__main__":
    X, y = get_dataset()
