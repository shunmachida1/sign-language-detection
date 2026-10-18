import numpy as np
import mediapipe as mp


def extract_keypoints(face_result, hand_result, pose_result): #Extract landmarks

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

def create_landmarkers(): #Create the mediapipe landmarkers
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
            model_asset_path = "landmarker_tasks/face_landmarker.task"
        ), 
        running_mode = Running_Mode.VIDEO
    )

    hand_options = Hand_Landmarker_Options(
        base_options = Base_Options(
            model_asset_path = "landmarker_tasks/hand_landmarker.task"
        ),
        running_mode = Running_Mode.VIDEO
    )

    pose_options = Pose_Landmarker_Options(
        base_options = Base_Options(
            model_asset_path = "landmarker_tasks/pose_landmarker_full.task"
        ), running_mode = Running_Mode.VIDEO
    )

    return (
        Face_Landmarker.create_from_options(face_options),
        Hand_Landmarker.create_from_options(hand_options),
        Pose_Landmarker.create_from_options(pose_options),
    )
 