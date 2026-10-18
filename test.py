import cv2
import mediapipe as mp
import time
import tensorflow as tf
import numpy as np
from keypoints import extract_keypoints, create_landmarkers

model_number = 9

model = tf.keras.models.load_model(f"models/action_model{model_number}_best.keras")

face_landmarker, hand_landmarker, pose_landmarker = create_landmarkers()

actions = np.array(['hello', 'thanks', 'iloveyou'])

sequence = []
sentence = []
threshold = 0.4

webcam = cv2.VideoCapture(0)
start_time = time.perf_counter()

while webcam.isOpened():
    success, frame = webcam.read()

    if not success:
        break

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

    keypoints = extract_keypoints(face_result, hand_result, pose_result)
    sequence.append(keypoints)
    sequence = sequence[-30:]

    if len(sequence) == 30:
        res = model.predict(np.expand_dims(sequence, axis=0))[0]
        prediction = actions[np.argmax(res)]
        print(prediction)


    cv2.imshow("Test", frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

webcam.release()



    