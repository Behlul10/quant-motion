from pathlib import Path

import joblib
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_utils import load_training_samples, select_evenly_by_video


# Teacher settings to compare using only the labeled training frames.
PARAM_GRID = {
    "kernelridge__alpha": [0.01, 0.1, 1],
    "kernelridge__gamma": [0.001, 0.01, 0.1],
}


def load_data(X, Y, picks, hidden_frames):
    """Split the PCA features and keep only the selected frames' (x, y) labels."""
    X_labeled = X[picks]
    X_unlabeled = X[hidden_frames]
    Y_labeled = Y[picks, :, :2].reshape(len(picks), 42)
    return X_labeled, Y_labeled, X_unlabeled


def landmark_error(y_true, y_pred):
    """Average distance between predicted and actual 2D landmark positions."""
    difference = (y_true - y_pred).reshape(-1, 21, 2)
    return np.linalg.norm(difference, axis=2).mean()


def train_teacher(X_labeled, Y_labeled, X_unlabeled, labeled_videos, seed):
    """Tune the RBF teacher and predict landmarks for the unlabeled frames."""
    teacher = make_pipeline(StandardScaler(), KernelRidge(kernel="rbf"))

    # Each validation fold needs at least one labeled frame from every video.
    _, frames_per_video = np.unique(labeled_videos, return_counts=True)
    cv = StratifiedKFold(
        n_splits=min(5, frames_per_video.min()),
        shuffle=True,
        random_state=seed,
    )
    splits = list(cv.split(X_labeled, labeled_videos))

    search = GridSearchCV(
        teacher,
        PARAM_GRID,
        cv=splits,
        scoring=make_scorer(landmark_error, greater_is_better=False),
    )
    search.fit(X_labeled, Y_labeled)
    return search.predict(X_unlabeled), search.best_params_


def build_student(seed):
    """Create a fresh MLP with the same architecture for every trial."""
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(32, 32),
            max_iter=500,
            random_state=seed,
        ),
    )


def make_student_targets(X, Y_labeled, picks, hidden_frames, predictions):
    """Combine the selected MediaPipe labels with the teacher's predictions."""
    # Keep every target in the same row as its PCA features in X.
    Y_student = np.full((len(X), 42), np.nan)
    Y_student[picks] = Y_labeled
    Y_student[hidden_frames] = predictions

    return Y_student


def train_student(X, targets, seed, model_path):
    """Fit and save a fresh scaler and MLP for one training condition."""
    student = build_student(seed)
    student.fit(X, targets)
    joblib.dump(student, model_path)
    return student


def main():
    X, Y, video_names, timestamps = load_training_samples()
    X = np.array(X)
    Y = np.array(Y)
    video_names = np.array(video_names)
    results_dir = Path("data/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path("models/students")
    models_dir.mkdir(parents=True, exist_ok=True)

    # The full-label baseline uses every training frame, regardless of budget.
    Y_full = Y[:, :, :2].reshape(len(X), 42)
    for seed in range(5):
        train_student(X, Y_full, seed, models_dir / f"full_labels_{seed}.joblib")

        for budget in [20, 50, 100, 200, 500]:
            picks, hidden_frames = select_evenly_by_video(
                X, Y, video_names, timestamps, budget, seed
            )
            X_labeled, Y_labeled, X_unlabeled = load_data(X, Y, picks, hidden_frames)

            # The no-teacher baseline gets exactly the same labeled rows as the teacher.
            train_student(
                X_labeled, Y_labeled, seed, models_dir / f"no_teacher_{budget}_{seed}.joblib"
            )

            predictions, best_params = train_teacher(
                X_labeled, Y_labeled, X_unlabeled, video_names[picks], seed
            )
            print(f"Budget {budget}, seed {seed}: {best_params}")

            np.savez(
                results_dir / f"rbf_{budget}_{seed}.npz",
                predictions=predictions,
                hidden_frames=hidden_frames,
                labeled_frames=picks,
                budget=budget,
                seed=seed,
            )

            Y_student = make_student_targets(X, Y_labeled, picks, hidden_frames, predictions)
            train_student(X, Y_student, seed, models_dir / f"rbf_{budget}_{seed}.joblib")


if __name__ == "__main__":
    main()
