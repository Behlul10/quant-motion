from pathlib import Path
import json
import cv2
from sklearn.decomposition import PCA
import joblib
import numpy as np 

"""
Input the path of videos, and where you want the PCA data to live and whether its training data
Generates PCA data by n elements mathmatically representing each frame 
Data is saved as JSON and tagged with each frames video name & timestamp
"""
def extract_pca(video_paths, output_path, isTrainingData):
    frame_list = []
    metadata_list = []
    final_result = []
    model_path  = Path("models/quant/pca_model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    for video_path in sorted(video_paths):
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            print(f"Error: could not open the video file {video_path.name}")
            exit()
        ret, frame = cap.read() #read 1st frame
        while ret:
            """
            we need to make sure that every frame is the same size 
            but while were at it were making every frame a small scale
            + removing color because we don't need that data for training
            """
            gframe = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gframe = cv2.resize(gframe, (256, 256))
            frame_list.append(gframe.flatten()) #sicklit expects a 2D array of (num_frames, num_features) were making the 3D array to 1D
            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            metadata_list.append({"video_path": video_path.name, "timestamp_ms": timestamp_ms})
            ret, frame = cap.read() #keep reading frame while frame return true
        cap.release()

    if isTrainingData:
        pca = PCA(n_components=10)
        final_pca_data = pca.fit_transform(np.array(frame_list)).tolist()
        joblib.dump(pca, model_path)
    else:
        if not model_path.exists():
            raise FileNotFoundError(f"PCA model not found at {model_path}. Run on training data first.")
        pca = joblib.load(model_path)
        final_pca_data = pca.transform(np.array(frame_list)).tolist()
   
    for i in range(len(metadata_list)):
        final_result.append({
            "video_path": metadata_list[i]["video_path"],
            "timestamp_ms": metadata_list[i]["timestamp_ms"],
            "PCA_Data": final_pca_data[i]
        })


    with open(output_path, "w") as f:
        json.dump(final_result, f, indent=2)

if __name__ == "__main__":
    extract_pca(
        Path("data/training-vids").glob("*.mp4"),
        Path("data/pca/training_pca.json"),
        isTrainingData=True,
    )
    extract_pca(
        Path("data/test-vids").glob("*.mp4"),
        Path("data/pca/test_pca.json"),
        isTrainingData=False,
    )