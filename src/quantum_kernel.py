import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, state_fidelity
from data_utils import load_training_samples, select_evenly_by_video
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge
from classical_training import landmark_error
from sklearn.model_selection import StratifiedKFold

# Convert standardized PCA features into rotation angles
def pca_to_angles(standardized_pca, scale):
    return np.asarray(standardized_pca) * scale

# Encode one frame's PCA-derived angles into a quantum state
def encode_frame(angles, entangled=False):
    circuit = QuantumCircuit(len(angles))

    for i, angle in enumerate(angles):
        circuit.ry(angle, i)

    if entangled:
        for i in range(len(angles) - 1):
            pair_angle = angles[i] * angles[i + 1]
            circuit.rzz(pair_angle, i, i + 1)

    return Statevector.from_instruction(circuit)

def encode_frames(angles, entangled=False):
    states = []

    for frame_angles in angles:
        state = encode_frame(frame_angles, entangled=entangled)
        states.append(state.data)

    return np.array(states)

def kernel_matrix(states_a, states_b):
    overlaps = states_a @ states_b.conj().T
    return np.abs(overlaps) ** 2

# Compare the similarity of two frames using quantum fidelity
def quantum_similarity(angles_a, angles_b):
    state_a = encode_frame(angles_a)
    state_b = encode_frame(angles_b)

    return state_fidelity(state_a, state_b)

# X = PCA feats we've picked, Y_labeled = Landmark answers,
def tune_teacher(X_labeled, Y_labeled, labeled_videos, entangled, seed):
    errors = {}
    video_names, frames_per_video = np.unique(labeled_videos, return_counts=True)
    cv = StratifiedKFold(
        n_splits=min(5, frames_per_video.min()),
        shuffle=True,
        random_state=seed,
    )
    splits = list(cv.split(X_labeled, labeled_videos))

    for train_indices, val_indices in splits:
        #PCA
        X_train = X_labeled[train_indices]
        X_val = X_labeled[val_indices]

        #Landmarks
        Y_train = Y_labeled[train_indices]
        Y_val = Y_labeled[val_indices]

        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        for scale in [0.1, 0.5, 1]:
            train_angles  = pca_to_angles(X_train, scale)
            val_angles = pca_to_angles(X_val, scale)

            train_states = encode_frames(train_angles, entangled=entangled)
            val_states = encode_frames(val_angles, entangled=entangled)

            """ 
            scikit-learn's KernelRidge expects a specific orientation
            Rows: frames you want to predict →
            Columns: Frames the teacher trained on ↓
            """
            K_train = kernel_matrix(train_states, train_states)
            K_val = kernel_matrix(val_states, train_states)

            for alpha in [0.01, 0.1, 1]:
                teacher = KernelRidge(kernel="precomputed", alpha=alpha)
                teacher.fit(K_train, Y_train)
                predictions = teacher.predict(K_val)
                validation_error = landmark_error(Y_val, predictions)
                key = (scale, alpha)
                if key not in errors:
                    errors[key] = []
                errors[key].append(validation_error)
    averages = {}
    for key, scores in errors.items():
        averages[key] = np.mean(scores)

    best_key = min(averages, key=averages.get)
    best_scale, best_alpha = best_key
    return best_scale, best_alpha

def main():
    # X = PCA Features| Y = matching landmarks
    X, Y, video_names, timestamps = load_training_samples()
    X = np.array(X)
    Y = np.array(Y)

    picks, hidden = select_evenly_by_video(
        X, Y, video_names, timestamps, 20, 0
    )

    scaler = StandardScaler().fit(X[picks])

    Y_labeled = Y[picks, :, :2].reshape(len(picks), 42)  #selected landmarks for training
    Y_hidden = Y[hidden, :, :2].reshape(len(hidden), 42) #Hidden landmarks

    #loop through every frame that has a state of entangled
    for entangled in [False, True]:
        best_scale, best_alpha = tune_teacher(
            X[picks], Y_labeled, np.array(video_names)[picks], entangled, 0
        )
        angles = pca_to_angles(scaler.transform(X), scale=best_scale)

        states = encode_frames(angles, entangled=entangled)
        labeled = states[picks]

        K_train = kernel_matrix(labeled, labeled)
        K_hidden = kernel_matrix(states[hidden], labeled)

        teacher = KernelRidge(kernel="precomputed", alpha=best_alpha)
        teacher.fit(K_train, Y_labeled)

        predictions = teacher.predict(K_hidden)

        error = landmark_error(Y_hidden, predictions)
        print(f"Entangled={entangled}, Error={error:.6f}")

if __name__ == "__main__":
    main()