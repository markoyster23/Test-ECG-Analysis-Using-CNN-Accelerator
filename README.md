# 🫀 ECG-ResViT — Hybrid CNN + Vision Transformer for ECG Classification

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Deep%20Learning-CNN%20%2B%20ViT-purple" alt="Deep Learning">
  <img src="https://img.shields.io/badge/ECG-Arrhythmia%20Classification-red" alt="ECG">
</p>

> 🧠 **ECG-ResViT** is a hybrid deep-learning pipeline that combines **Residual CNN blocks** with a **Vision Transformer (ViT)** to classify ECG signals into three cardiac categories:
>
> ❤️ **Arrhythmia (ARR)**  
> 💔 **Congestive Heart Failure (CHF)**  
> 💚 **Normal Sinus Rhythm (NSR)**



| File | Purpose |
|---|---|
| `preprocessing.py` | Downloads ECGData.mat, segments recordings into windows, and balances the three classes. |
| `model.py` | Defines the ECG-ResViT architecture using residual CNN blocks and Vision Transformer attention. |
| `train.py` | Runs 5-fold stratified cross-validation, hyperparameter tuning, model training, and evaluation. |
| `gui_app.py` | Standalone desktop GUI with ECG simulation, patient records, R-peak/BPM detection, AI classification, and training results. |
| `gui_server.py` | Web-based dashboard using Flask and Server-Sent Events at `http://localhost:5000`. |
| `requirements.txt` | Python dependencies. |



## 🌟 Project Overview

Electrocardiogram (ECG) signals contain important information about cardiac activity.

<<<<<<< HEAD
Traditional **Convolutional Neural Networks (CNNs)** are effective at learning local morphological features, but can have difficulty capturing long-range temporal relationships.
=======
## Launching the GUIs

### Option A: Standalone Native Desktop GUI
Run the CustomTkinter medical workstation with real-time waveform streaming, R-peak/BPM analysis, and interactive patient explorer:
```bash
python gui_app.py
```

### Option B: Web Dashboard GUI
Run the browser-based dashboard on port 5000:
```bash
python gui_server.py
# Open http://localhost:5000 in your browser
```

## Running Pipeline via CLI
>>>>>>> 9b33b2c (Update ECG DMAT with GUI, API and deployment support)

ECG-ResViT addresses this limitation by combining the strengths of CNNs and Vision Transformers.

### 🧠 Core Idea

```text
🫀 ECG Signal
      ↓
🧹 Preprocessing
      ↓
🧩 Residual CNN
      ↓
🌊 Dilated Convolutions
      ↓
📊 Global Average Pooling
      ↓
👁️ Vision Transformer
      ↓
📍 Positional Encoding
      ↓
🎯 Multi-Head Self-Attention
      ↓
🧠 Classification Head
      ↓
📊 ARR / CHF / NSR
```
# 🏗️ Proposed Architecture
```
The proposed ECG-ResViT architecture consists of several major stages.

                    🫀 RAW ECG SIGNAL
                           │
                           ▼
                  🧹 PREPROCESSING
                           │
                  ┌────────┴────────┐
                  │                 │
             ✂️ Segmentation    📐 Channel Dimension
                  │                 │
                  └────────┬────────┘
                           ▼
                🧩 CNN FEATURE EXTRACTOR
                           │
                  ┌────────┴────────┐
                  │                 │
             🔁 Residual Blocks   🌊 Dilated
                                  Convolutions
                  │                 │
                  └────────┬────────┘
                           ▼
                  📊 GLOBAL AVERAGE
                       POOLING
                           │
                           ▼
                 👁️ VISION TRANSFORMER
                           │
                  ┌────────┼────────┐
                  │        │        │
                  ▼        ▼        ▼
               📍 Pos.   🎯 Multi-  🧠 Feed
               Encoding   Head      Forward
                          Attention  Network
                  │        │        │
                  └────────┼────────┘
                           ▼
                  🎯 CLASSIFICATION
                         HEAD
                           │
                   Dense + GAP
                           │
                       Softmax
                           │
                           ▼
              ┌────────────┼────────────┐
              ▼            ▼            ▼
          ❤️ ARR       💔 CHF        💚 NSR
       Arrhythmia   Heart Failure   Normal Rhythm
```
# 📁 Project Structure
```     
ECG-ResViT/
│
├── 🧹 preprocessing.py
│   └── Dataset download, preprocessing,
│       segmentation and class balancing
│
├── 🧠 model.py
│   └── ECG-ResViT CNN + Vision Transformer
│       architecture
│
├── 🚂 train.py
│   └── Training, cross-validation,
│       hyperparameter tuning and evaluation
│
├── 📦 requirements.txt
│   └── Python dependencies
│
└── 📊 results/
    │
    ├── fold1_confusion_matrix.png
    ├── fold1_roc_curve.png
    │
    ├── fold2_confusion_matrix.png
    ├── fold2_roc_curve.png
    │
    ├── fold3_confusion_matrix.png
    ├── fold3_roc_curve.png
    │
    ├── fold4_confusion_matrix.png
    ├── fold4_roc_curve.png
    │
    ├── fold5_confusion_matrix.png
    ├── fold5_roc_curve.png
    │
    ├── foldfinal_confusion_matrix.png
    ├── foldfinal_roc_curve.png
    │
    ├── training_summary.json
    │
    ├── best_cnn_vit_model.keras
    │
    └── ecg_resvit_tuning/
        └── Keras Tuner trial logs
```
## 🗃️ Dataset

The project uses ECG recordings representing three cardiac conditions:

❤️ Arrhythmia — ARR

Arrhythmia represents abnormal cardiac rhythm patterns.

💔 Congestive Heart Failure — CHF

CHF represents ECG recordings associated with congestive heart failure.

💚 Normal Sinus Rhythm — NSR

NSR represents normal sinus rhythm ECG recordings.

# 📚 Dataset Sources

The datasets originate from publicly available PhysioNet databases.

🫀 MIT-BIH Arrhythmia Database
https://physionet.org/content/mitdb/1.0.0/

💚 MIT-BIH Normal Sinus Rhythm Database
https://physionet.org/content/nsrdb/1.0.0/

💔 BIDMC Congestive Heart Failure Database
https://physionet.org/content/chfdb/1.0.0/

The combined preprocessing approach follows the MATLAB time-series classification example:

https://in.mathworks.com/help/deeplearning/ug/classify-time-series-using-wavelet-analysis-and-deep-learning.html
