# Do not run if already have files


import mediapipe as mp
import cv2
import time
import numpy as np
import os

from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import TensorBoard


#Mediapipe Tasks and Options
Base_Options = mp.tasks.BaseOptions

Face_Landmarker = mp.tasks.vision.FaceLandmarker
Face_Landmarker_Options = mp.tasks.vision.FaceLandmarkerOptions

Hand_Landmarker = mp.tasks.vision.HandLandmarker
Hand_Landmarker_Options = mp.tasks.vision.HandLandmarkerOptions

Pose_Landmarker = mp.tasks.vision.PoseLandmarker
Pose_Landmarker_Options = mp.tasks.vision.PoseLandmarkerOptions

Running_Mode = mp.tasks.vision.RunningMode

face_options =  Face_Landmarker_Options(
    base_options = Base_Options(
        model_asset_path = "face_landmarker.task"
    ), 
    running_mode = Running_Mode.VIDEO
)

hand_options = Hand_Landmarker_Options(
    base_options = Base_Options(
        model_asset_path = "hand_landmarker.task"
     ),
    running_mode = Running_Mode.VIDEO
)

pose_options = Pose_Landmarker_Options(
    base_options = Base_Options(
        model_asset_path = "pose_landmarker_full.task"
    ), running_mode = Running_Mode.VIDEO
)

face_landmarker = Face_Landmarker.create_from_options(face_options)
hand_landmarker = Hand_Landmarker.create_from_options(hand_options)
pose_landmarker = Pose_Landmarker.create_from_options(pose_options)


webcam = cv2.VideoCapture(0)

start_time = time.perf_counter()

#Path for data, numpy array
DATA_PATH = os.path.join("MP_Data")

DATA_PATH = "MP_DATA"

actions = np.array(['hello', 'thanks', 'iloveyou'])

#30 videos worth of data
num_sequences = 30

#Videos are going to be 30 frames in length
sequence_length = 30

sequences, labels = [], []



for action in actions: #Make files for frames
    for sequence in range(num_sequences):
        os.makedirs(
            os.path.join(DATA_PATH, action, str(sequence)),
            exist_ok=True)

def extract_keypoints(face_result, hand_result, pose_result):
    face = np.zeros(478*3)
    lh = np.zeros(21*3)
    rh = np.zeros(21*3)
    pose = np.zeros(33*4)

    if face_result.face_landmarks:

        face_data = []

        for detected_face in face_result.face_landmarks:
            for res in detected_face:
                face_landmarks = np.array([res.x, res.y, res.z])
                face_data.append(face_landmarks)
            
            face = np.array(face_data).flatten()
                
    if hand_result.hand_landmarks:

        for i, hand in enumerate(hand_result.hand_landmarks):

            hand_data = []

            for res in hand:
                hand_landmarks = np.array([res.x, res.y, res.z])
                hand_data.append(hand_landmarks)

            hand_array = np.array(hand_data).flatten()

            hand_type = hand_result.handedness[i][0].category_name

            if hand_type == "Right":
                rh = hand_array

            elif hand_type == "Left":
                lh = hand_array


    if pose_result.pose_landmarks:
        pose_data = []

        for detected_pose in pose_result.pose_landmarks:
            for res in detected_pose:
                pose_landmarks = np.array([res.x, res.y, res.z, res.visibility])
                pose_data.append(pose_landmarks)

        pose = np.array(pose_data).flatten()


        
    frame_data = np.concatenate([
        pose,
        face,
        lh,
        rh
    ])

    return frame_data

#1 folder for each action

#Hello

#inside each of these folders is 1 sequence of actions
#30 of those
##1 inside of this one 30 frames
##2 inside of this one 30 frames
##29 

#numpy arrays

#thanks

#iloveyou

for action in actions: #Recording Loop
    for sequence in range(num_sequences):
        for frame_num in range(sequence_length):
            success, frame = webcam.read()


            if not success:
                break

            h,w, c = frame.shape

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data = rgb)
                
            timestamp = int((time.perf_counter()-start_time) * 1000)
                
            face_result = face_landmarker.detect_for_video(
                mp_image, 
                timestamp
            )

            hand_result = hand_landmarker.detect_for_video(
                mp_image, 
                timestamp
                )

            pose_result = pose_landmarker.detect_for_video(
                mp_image, 
                timestamp
            )


            #Wait Logic
            if frame_num == 0: 
                    cv2.putText(frame, 'STARTING COLLECTION', (120,200), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255, 0), 4, cv2.LINE_AA)
                    cv2.putText(frame, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15,12), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                    
                    # Show to screen
                    cv2.imshow('OpenCV Feed', frame)
                    cv2.waitKey(2000)

            else: 
                cv2.putText(frame, 'Collecting frames for {} Video Number {}'.format(action, sequence), (15,12), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                
                # Show to screen
                cv2.imshow('OpenCV Feed', frame)


            result_test = extract_keypoints(face_result, hand_result, pose_result)
            npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
            np.save(npy_path, result_test)

                
            if cv2.waitKey(10) & 0xFF == ord('q'):
                break
                
webcam.release()
cv2.destroyAllWindows()
