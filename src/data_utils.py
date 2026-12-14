import random
import json
from pathlib import Path

def load_matched_samples(pca_path, landmarks_dir, allowed_videos):
    landmark_lookup = {}
    with open(pca_path, "r", encoding="utf-8") as f:
        PCA_Data = json.load(f)

    print(PCA_Data[0])


    for landmark_path in sorted(Path(landmarks_dir).glob("*.json")):
        file_name = landmark_path.stem
        if file_name not in allowed_videos:
            continue
        print(file_name)

        with open(landmark_path, "r", encoding="utf-8") as g:
            LM_Data = json.load(g)
        for entry in LM_Data:
            key = (file_name, entry["timestamp"])
            landmark_lookup[key] = entry["landmarks"]

        print("Total Stored frames:", len(landmark_lookup))

    matched_count = 0
    X = []            # PCA features
    Y = []            # Matching landmark targets
    video_names = []  # Source video for each pair
    timestamps = []   # Source timestamp for each pair

    for pca_entry in PCA_Data:
        video_name = Path(pca_entry["video_path"].replace("\\", "/")).stem
        key = (video_name, pca_entry["timestamp_ms"])
        if key in landmark_lookup:
            matched_count += 1
            X.append(pca_entry["PCA_Data"])
            Y.append(landmark_lookup[key])
            video_names.append(video_name)
            timestamps.append(pca_entry["timestamp_ms"])
    print("PRINTING MATCHED COUNT: ",matched_count)
    return X, Y, video_names, timestamps


'''
    X – Match PCA and landmark entries by video name and timestamp.
    X – Return PCA features, landmark targets, video names, and timestamps.
    X – Only include names listed in allowed_videos.
    Support Windows-style and POSIX-style video paths stored in JSON.
    Return landmarks with shape (samples, 21, 3).
'''
def select_evenly_by_video(X, Y, video_names, timestamps, label_num_budget, seed_num):
    # Group Videos
    indices_by_video = {}
    random_num = random.Random(seed_num)
    selected_samples = []
    hidden_frames = []

    for i, video_name in enumerate(video_names):
        if video_name not in indices_by_video:
            video_list = []
            indices_by_video[video_name] = video_list

        indices_by_video[video_name].append(i)

    for indices in indices_by_video.values():
        selected = random_num.sample(indices, label_num_budget //10)
        selected_samples.extend(selected)
        for i in indices:
            if i not in selected_samples:
                hidden_frames.append(i)

    return selected_samples, hidden_frames

if __name__ == "__main__":
    X, Y, video_names, timestamps = load_matched_samples(
        pca_path="data/pca/training_pca.json",
        landmarks_dir="data/landmarks",
        allowed_videos={"01_hand_wave",
            "02_cream_on_hand",
            "03_hand_gestures",
            "04_hand_on_wall",
            "05_hand_reach",
            "06_hand_rubbing",
            "07_hand_swan",
            "08_hand_washing",
            "09_mouse_clicking",
            "10_playing_guitar",
        },
    )
    print("Matched examples:", len(X))
    print("Included videos:", sorted(set(video_names)))

    for budget in [20, 50, 100, 200, 500]:
        for seed in range(5):
            picks, hidden_frames = select_evenly_by_video(X, Y, video_names, timestamps, budget, seed)
