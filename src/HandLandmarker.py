import sys
import mediapipe as mp
import cv2
import json
from pathlib import Path


model_path = f"{Path(__file__).parent.parent}/models/hand_landmarker.task"            #mediapipe model
video_path = sys.argv[1]                                                              #user input path to extract landmarks
output_path = f"{Path(__file__).parent.parent}/data/landmarks/{Path(video_path).stem}.json" #path to store landmarks


def extract_hand_landmarks(video_path, model_path, output_path):
    """
    Inputs: path of the video to extract, path of the mediapipe model to use for extraction, and output path of the landmarks to store.
    This function takes in videos and generates landmarks using the Mediapipe library, more specifically we're extracting hand landmarks from RGB Images.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: could not open the video file {video_path}")
        sys.exit(1)

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    landmarks = []

    # Configure the landmarker model: which model file, and VIDEO mode
    options = HandLandmarkerOptions( base_options = BaseOptions(model_asset_path= model_path), running_mode=VisionRunningMode.VIDEO)

    """
        we're creating a with as wrapper to close the MP ML model at the end
        Then looping through each frame from the video capture
        and converting the frame values into a format the MP model can take
    """

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                #ret is boolean return value = if you got the frame, frame is Numpy Array with (height, width, 3) -> 3 storing a list of BGR values for color
                ret, frame = cap.read()
                if ret == False:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
                result = landmarker.detect_for_video(image, timestamp_ms) #MP ML model computes the frame landmarks and store it in result var

                if result.hand_landmarks: #if list is not empty
                    temp_list = []
                    #loop through each landmark on the first hand
                    for point in result.hand_landmarks[0]: #this is a list of hands and 0 is the first hand we detect, so we're focusing on one hand
                        temp_list.append([point.x, point.y, point.z]) # save this landmark's x, y, z (21 per hand)
                    landmarks.append({"timestamp": timestamp_ms, "landmarks": temp_list})
    finally:
        cap.release()

    with open(output_path, "w") as f:
        json.dump(landmarks, f, indent=2)

if __name__ == "__main__":
    extract_hand_landmarks(video_path, model_path, output_path)
