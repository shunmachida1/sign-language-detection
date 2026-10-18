# Do not run if already have training files

import mediapipe as mp
import cv2
import time
import numpy as np
import os

from keypoints import extract_keypoints, create_landmarkers

#----------------------Configurations-----------------------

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

FACE_MODEL = "landmarkers/face_landmarker.task"
HAND_MODEL = "landmarkers/hand_landmarker.task"
POSE_MODEL = "landmarkers/pose_landmarker_full.task"


for action in actions: #Make files for frames
    for sequence in range(num_sequences):
        os.makedirs(
            os.path.join(DATA_PATH, action, str(sequence)),
            exist_ok=True)

face_landmarker, hand_landmarker, pose_landmarker = create_landmarkers()

webcam = cv2.VideoCapture(0)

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
                    
                    # Show to screen                    cv2.imshow('OpenCV Feed', frame)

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
