# Offline Quantum Teacher for Hand Pose Estimation (`quant-motion`)

> **Hypothesis:** An offline quantum teacher lets a classical model reach the same accuracy as a classical teacher using fewer human labels.

📄 **[Read the full research proposal →](docs/final_proposal.md)**

---

## Overview

Real-world AI agents collect unlabeled data they cannot make sense of on the fly. This project tests whether an **offline quantum kernel teacher** can pseudo-label unlabeled frames well enough to train a fast classical student model.

Hand pose estimation (via MediaPipe) is used as a controlled playground with a reliable answer key before applying the idea to harder problems.

```text
12 Videos → MediaPipe 2D (x, y) → 10 PCA Features → Quantum vs. Classical Teachers → Small MLP Student → 2 Unseen Test Videos
```
## Experiment at a Glance
| Component | Design |
|---|---|
| Dataset | 12 videos with distinct hand movements (10 train, 2 unseen test) |
| Features & Targets | 10 PCA numbers (fit on train only) → 21 2D (x, y) hand landmarks |
| Label Budgets | 20, 50, 100, 200, and 500 labeled frames × 5 random trials |
| Student Model | Small Multi-Layer Perceptron (MLP), identical across all teachers |
| Baselines | Entangled ZZ quantum, unentangled quantum (control), classical RBF, no teacher, and 100% real-label ceiling |
| Hardware Check | 10-qubit Qiskit check on a 20-frame subset to compare IBM hardware noise vs. simulator |


For the full methodology, fairness rules, evaluation metrics, limitations, and references, see [Final Proposal](docs/final_proposal.md).


Repository Structure
```text
├── data/
│   ├── training-vids/     # 10 training videos (.mp4)
│   ├── test-vids/    # 2 held-out test videos (.mp4)
│   ├── landmarks/         # MediaPipe hand landmarks per video (.json)
│   └── pca/               # 10-number PCA features for training and test frames
├── docs/
│   └── final_proposal.md  # Full research proposal
├── models/                # Saved PCA model and trained teachers/students
├── src/
│   ├── HandLandmarker.py  # Extracts hand landmarks with MediaPipe
│   ├── pcaExtract.py      # Compresses frames to 10 PCA numbers
│   ├── data_utils.py      # Loading and frame-selection helpers
│   ├── quantum_training.py  # Legacy: being rebuilt into the teacher pipeline
│   └── prediction.py        # Legacy: being rebuilt into the student evaluation
├── requirements.txt
└── README.md
```

## Requirements
To see the libraries and dependencies for this project. Check out the [Requirements](requirements.txt).

## Tech Stack
- **Python**
- **MediaPipe**: hand landmark extraction
- **OpenCV**: video frame reading
- **scikit-learn**: PCA, RBF kernel teacher, MLP student
- **IBM Qiskit + Qiskit Aer**: quantum kernel circuits and simulation
- **NumPy, SciPy, Pandas**: data handling and math
- **Matplotlib**: charts and visualizations