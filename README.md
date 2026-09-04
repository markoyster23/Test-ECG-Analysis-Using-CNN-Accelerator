# ECG-ResViT — Runnable Pipeline

A hybrid CNN + Vision Transformer for classifying ECG signals into
Arrhythmia (ARR), Congestive Heart Failure (CHF), and Normal Sinus
Rhythm (NSR). This has been verified to run end-to-end (data
download → preprocessing → 5-fold CV → Keras Tuner search → final
model) with no errors before being handed to you.

## Files

| File | Purpose |
|---|---|
| `preprocessing.py` | Downloads `ECGData.mat` (PhysioNet MIT-BIH ARR/NSR + BIDMC CHF, via the MathWorks GitHub mirror), segments each 512s recording into windows, and balances the three classes. |
| `model.py` | Defines `build_cnn_vit_model()` — the ECG-ResViT architecture (residual dilated CNN blocks → Vision Transformer w/ positional encoding & multi-head attention → dense classification head). |
| `train.py` | Full pipeline: 5-fold stratified CV, Keras Tuner hyperparameter search, final model training + evaluation + save. |
| `requirements.txt` | Python dependencies. |

## Setup in Antigravity IDE

1. Open this folder as a project.
2. Create/activate a virtual environment, then:
   ```bash
   pip install -r requirements.txt
   ```
3. (Optional) If you have a GPU, install `tensorflow` with GPU support
   instead of the CPU wheel for much faster training — the CV + tuner
   run is compute-heavy (5 folds × up to 50 epochs, then a 10-trial
   search).

## Running

```bash
# Fast smoke test (~5-10 min on CPU) — confirms everything runs on your machine
python train.py --quick

# Full run — matches the scale of the original report
# (5-fold CV @ up to 50 epochs/fold, 10-trial tuner search @ 40 epochs,
# final model @ 40 epochs). Expect this to take a while on CPU;
# a GPU is strongly recommended.
python train.py
```

Outputs land in `results/`:
- `fold{1-5}_confusion_matrix.png`, `fold{1-5}_roc_curve.png`
- `foldfinal_confusion_matrix.png`, `foldfinal_roc_curve.png`
- `best_cnn_vit_model.keras` — the final trained model
- `ecg_resvit_tuning/` — Keras Tuner trial logs

## Notes on reconstruction

Your uploaded PDF contained the *results* of an existing run (training
logs, metrics, confusion matrices) plus a few code cells (the metrics
printing/plotting block, the final model build/train/evaluate calls),
but not the original `build_cnn_vit_model()` function or the data
loading/segmentation code. Those were reconstructed here from:
- the architecture description in your abstract/report (residual
  blocks, dilated convolutions, GAP, ViT with positional encoding +
  multi-head self-attention, Dense+GAP+Softmax head), and
- the dataset described in your report (MIT-BIH ARR, MIT-BIH NSR,
  BIDMC CHF via the MATLAB wavelet-analysis example's GitHub-hosted
  `ECGData.mat`).

Exact numbers (accuracy, loss, etc.) from a run of this reconstruction
will differ somewhat from your original report, since the precise
segmentation window size, exact model layer widths, and Keras Tuner
search space weren't recoverable from the PDF. If you have your
original `.ipynb`, sharing it would let me match the architecture and
preprocessing exactly instead of reconstructing them.
