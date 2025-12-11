"""
Author : Sandeep Kumar Suresh

Code for preprocessing the video data into npy files and frames.

The code process video frames and converts it into npy files based on the filter
config and also save the corresponding frames in the desired directory

Modification:

    Added hand and holistic keypoint extraction - Author: Cindrella

"""

import numpy as np
import mediapipe as mp
import os
import cv2
from dataclasses import dataclass
from typing import List
import yaml 
from concurrent.futures import ThreadPoolExecutor
import time
from mediapipe import solutions as mp_solutions
mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

@dataclass
class Feature_Filters():
    face_filter: List[int] 
    pose_filter: List[int] 
    lh_filter: List[int] 
    rh_filter: List[int] 


@dataclass
class Feature_Extraction():

    filters: Feature_Filters

    # function for keypoint detection using separate models
    def mediapipe_detection(self, frame, holistic_model, hands_model):
        # Convert frame to RGB (required for MediaPipe processing)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame.flags.writeable = False
        # changes
        # Process frame using both holistic and hands models
        holistic_results = holistic_model.process(frame)
        hands_results = hands_model.process(frame)

        frame.flags.writeable = True
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        return frame, holistic_results, hands_results
    #changes
    # function to extract keypoints
    def extract_keypoints(self, holistic_results, hands_results,frame):
        # print("Inside extract")
        # Extract face landmarks
        face = (
            np.array([[res.x, res.y, res.z] for res in holistic_results.face_landmarks.landmark])
            if holistic_results.face_landmarks
            else np.zeros((468, 3))
        )
        
        # print("face",face)

        # Extract pose landmarks
        # pose = (
        #     np.array([[res.x, res.y, res.z] for res in holistic_results.pose_landmarks.landmark if res.visibility >0.5])
        #     if holistic_results.pose_landmarks
        #     else np.zeros((33, 3))
        # )
        pose = (
            np.array([
                [res.x, res.y, res.z] if res.visibility > 0.5 else [0.0, 0.0, 0.0]
                for res in holistic_results.pose_landmarks.landmark
            ])
            if holistic_results.pose_landmarks
            else np.zeros((33, 3))
            )      

        # print("pose", pose.shape)

        # pose_landmarks = holistic_results.pose_landmarks.landmark
        # visibility_values = [lm.visibility for lm in pose_landmarks]
        # print("pose visibility:", visibility_values)


        # Extract left and right hand landmarks from the hands model
        
        # lh = (
        #     np.array([[res.x, res.y, res.z] for res in hands_results.multi_hand_landmarks[0].landmark])
        #     if hands_results.multi_hand_landmarks and len(hands_results.multi_hand_landmarks) > 0
        #     else np.zeros((21, 3))
        # )
        # print("lh", lh)

        # rh = (
        #     np.array([[res.x, res.y, res.z] for res in hands_results.multi_hand_landmarks[1].landmark])
        #     if hands_results.multi_hand_landmarks and len(hands_results.multi_hand_landmarks) > 1
        #     else np.zeros((21, 3)))
        # print("rh", rh)
        # lh = (
        #     np.array([[res.x, res.y, res.z] for res in hands_results.left_hand_landmarks.landmark])
        #     if hands_results.left_hand_landmarks is not None
        #     else np.zeros((21, 3))
        # )
        # if hands_results.left_hand_landmarks:
        #     mp_drawing.draw_landmarks(
        #     frame, 
        #     holistic_results.left_hand_landmarks,  # Right-hand landmarks
        #     mp_hands.HAND_CONNECTIONS,  # Right-hand connections
        #     mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=5),  # Landmark color
        #     mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)  # Connection color
        # )
        # # #
        # rh = (
        #     np.array([[res.x, res.y, res.z] for res in hands_results.right_hand_landmarks.landmark])
        #     if hands_results.right_hand_landmarks is not None
        #     else np.zeros((21, 3))
        # )
        # if hands_results.right_hand_landmarks:
        #     mp_drawing.draw_landmarks(
        #     frame, 
        #     holistic_results.right_hand_landmarks,  # Right-hand landmarks
        #     mp_hands.HAND_CONNECTIONS,  # Right-hand connections
        #     mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=5),  # Landmark color
        #     mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)  # Connection color
        # )
       
        # if hands_results.left_hand_landmarks:
        #     mp_drawing.draw_landmarks(
        #     frame, 
        #     holistic_results.left_hand_landmarks,  # Right-hand landmarks
        #     mp_hands.HAND_CONNECTIONS,  # Right-hand connections
        #     mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),  # Landmark color
        #     mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)  # Connection color
        # )


# # ##############################
#         lh =  next((
#             np.array([[pt.x, pt.y, pt.z] for pt in lm.landmark])
#             for lm, h in zip(hands_results.multi_hand_landmarks or [], hands_results.multi_handedness or [])
#             if h.classification[0].label == 'Right'
#         ), np.zeros((21, 3)))
# #################################

#         # if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
#         #     for hand_landmarks in hands_results.multi_hand_landmarks:
#         #         mp_drawing.draw_landmarks(
#         #             frame,
#         #             hand_landmarks,
#         #             mp_hands.HAND_CONNECTIONS,
#         #             mp_drawing.DrawingSpec(color=(0,0,255), thickness=1, circle_radius=1),

#                     # mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
#                 # )


#         # print("lh",lh)
       
# # ######################## 
#         rh = next((
#             np.array([[pt.x, pt.y, pt.z] for pt in lm.landmark])
#             for lm, h in zip(hands_results.multi_hand_landmarks or [], hands_results.multi_handedness or [])
#             if h.classification[0].label == 'Left'
            
#         ), np.zeros((21, 3)))

# #####################################

#         # if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
#         #     for idx, hand_landmarks in enumerate(hands_results.multi_hand_landmarks):
#         #         hand_info = hands_results.multi_handedness[idx].classification[0]
#         #         label = hand_info.label
#         #         score = hand_info.score
#         #         if label:
#         #             label = 'Right' if label == 'Left' else 'Left'
#         #         if label == 'Right':
#         #             color_conn = (0, 255, 0)   # Green for Right Hand
#         #             color_circle = (0, 0, 255) # Red for Right Hand
#         #         if label == 'Left':
#         #             color_conn = (255, 0, 0)   # Blue for Left Hand
#         #             color_circle = (0, 255, 255) # Yellow for Left Hand
#         #         # print(f"Frame {frame_count}, {label}")
#         #         mp_drawing.draw_landmarks(
#         #             frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
#         #             mp_drawing.DrawingSpec(color=color_conn, thickness=2, circle_radius=3),
#         #             mp_drawing.DrawingSpec(color=color_circle, thickness=2)
#         #         )
#         #         cv2.putText(frame, f"{label} ({score:.2f})", (10 + idx * 200, 30),
#         #                     cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)



#         # if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
#         #     for hand_landmarks in hands_results.multi_hand_landmarks:
#         #         mp_drawing.draw_landmarks(
#         #             frame,
#         #             hand_landmarks,
#         #             mp_hands.HAND_CONNECTIONS,
#         #             # mp_drawing.DrawingSpec(color=(255,0,0), thickness=1, circle_radius=1),
#         #             mp_drawing.DrawingSpec(color=(255,0,0), thickness=1, circle_radius=1),

#         #             # mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
#         #         )


#         # Draw both hands
#         if hands_results.multi_hand_landmarks and hands_results.multi_handedness:
#             for hand_landmarks, handedness in zip(hands_results.multi_hand_landmarks, hands_results.multi_handedness):
#                 hand_label = handedness.classification[0].label  # 'Left' or 'Right'

#                 if hand_label == 'Right':
#                     mp_drawing.draw_landmarks(
#                         frame,
#                         hand_landmarks,
#                         mp_hands.HAND_CONNECTIONS,
#                         mp_drawing.DrawingSpec(color=(0, 0, 255), circle_radius=1),  # Red for Right
#                         # mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1)
#                     )
#                 elif hand_label == 'Left':
#                     mp_drawing.draw_landmarks(
#                         frame,
#                         hand_landmarks,
#                         mp_hands.HAND_CONNECTIONS,
#                         mp_drawing.DrawingSpec(color=(255, 0, 0), circle_radius=1),  # Blue for Left
#                         # mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=1)
#                     )



        rh = np.zeros((21, 3))  # Right hand
        lh = np.zeros((21, 3))  # Left hand


        if hands_results and holistic_results:


            pose_lms = pose
            hands = hands_results.multi_hand_landmarks if hands_results and hands_results.multi_hand_landmarks else []
            handedness = hands_results.multi_handedness if hands_results and hands_results.multi_handedness else []

            # Get pose wrist coordinates# Extract wrist 3D coordinates as NumPy arrays
            # right_wrist = np.array([pose_lms[16].x, pose_lms[16].y, pose_lms[16].z])
            # left_wrist = np.array([pose_lms[15].x, pose_lms[15].y, pose_lms[15].z])
            # right_wrist = [pose_lms[16].x, pose_lms[16].y]
            # left_wrist = [pose_lms[15].x, pose_lms[15].y]
            right_wrist = [pose_lms[16][0], pose_lms[16][1]]
            left_wrist = [pose_lms[15][0], pose_lms[15][1]]

            # image_height, image_width, _ = frame.shape

            # # Convert normalized coordinates to pixel coordinates
            # right_wrist_coords = (int(pose_lms[16].x * image_width), int(pose_lms[16].y * image_height))
            # left_wrist_coords = (int(pose_lms[15].x * image_width), int(pose_lms[15].y * image_height))

            # # Draw circles on the wrist positions
            # cv2.circle(frame, right_wrist_coords, radius=6, color=(255, 0, 0), thickness=-1)  # blue
            # cv2.circle(frame, left_wrist_coords, radius=6, color=(0,255,0), thickness=-1)   #green

            
            if len(hands) == 1:
                hand = hands[0]
                hand_label = handedness[0].classification[0].label  # 'Left' or 'Right'
                hand_score = handedness[0].classification[0].score  # Confidence score (0–1)

                # print("Detected hand label:", hand_label)
                # print("Confidence score:", hand_score)
                # if hand_label == "Right":
                #     mp_drawing.draw_landmarks(
                #     frame, hand, mp_hands.HAND_CONNECTIONS,
                #     mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                #     mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
                #     )
                # else:
                #     mp_drawing.draw_landmarks(
                #     frame, hand, mp_hands.HAND_CONNECTIONS,
                #     mp_drawing.DrawingSpec(color=(0,0,255), thickness=2, circle_radius=3),
                #     mp_drawing.DrawingSpec(color=(0,0,255), thickness=2)
                #     )
                    

                # hand_wrist = np.array([hand.landmark[0].x, hand.landmark[0].y, hand.landmark[0].z])
                hand_wrist = np.array([hand.landmark[0].x, hand.landmark[0].y])


                # # Check if right wrist is zero (missing)
                # is_right_wrist_zero = np.allclose(right_wrist, 0)
                # is_left_wrist_zero = np.allclose(left_wrist, 0)

                # dist_to_right = np.inf
                # dist_to_left = np.inf

                # if not is_right_wrist_zero:
                dist_to_right = np.linalg.norm(hand_wrist - right_wrist)
                    
                # if not is_left_wrist_zero:
                dist_to_left = np.linalg.norm(hand_wrist - left_wrist)

                # print("One hand:")
                # print(" hand_wrist:", hand_wrist)
                # print(" right_wrist:", right_wrist)
                # print(" left_wrist:", left_wrist)
                # print(" Distance to right wrist:", dist_to_right)
                # print(" Distance to left wrist:", dist_to_left)

                if dist_to_right < dist_to_left:
                    # print(" Assigned as RIGHT hand")
                    rh = np.array([[pt.x, pt.y, pt.z] for pt in hand.landmark])
                    color = (0, 255, 0) # Green (Right hand)
                    
                else:
                    # print(" Assigned as LEFT hand")
                    lh = np.array([[pt.x, pt.y, pt.z] for pt in hand.landmark])
                    color = (0,0,255)  # Red (Left hand)


                # mp_drawing.draw_landmarks(
                #     frame, hand, mp_hands.HAND_CONNECTIONS,
                #     mp_drawing.DrawingSpec(color=color, thickness=2, circle_radius=3),
                #     mp_drawing.DrawingSpec(color=color, thickness=2)
            elif len(hands) == 2:

                dists_to_right = []
                dists_to_left = []

                for hand in hands:
                    hand_wrist = np.array([hand.landmark[0].x, hand.landmark[0].y])
                    dist_right = np.linalg.norm(hand_wrist - right_wrist)
                    dist_left = np.linalg.norm(hand_wrist - left_wrist)

                    dists_to_right.append((dist_right, hand))
                    dists_to_left.append((dist_left, hand))

                # Step 1: Assign the hand closest to the right wrist
                closest_right_dist, closest_right_hand = min(dists_to_right, key=lambda x: x[0])
                rh = np.array([[pt.x, pt.y, pt.z] for pt in closest_right_hand.landmark])
                assigned_hand_ids = {id(closest_right_hand)}

                # Step 2: From remaining hands, assign the one closest to left wrist
                dists_to_left_filtered = [(d, h) for d, h in dists_to_left if id(h) not in assigned_hand_ids]
                if dists_to_left_filtered:
                    closest_left_dist, closest_left_hand = min(dists_to_left_filtered, key=lambda x: x[0])
                    lh = np.array([[pt.x, pt.y, pt.z] for pt in closest_left_hand.landmark])
                else:
                    lh = None  # Optional: handle cases with only one distinguishable hand


            # elif len(hands) == 2:
            #     # print("Two hands detected.")
            #     dists_right = []
            #     dists_left = []

            #     for hand in hands:
                    
            #         hand_wrist = np.array([hand.landmark[0].x, hand.landmark[0].y])
            #         # print("hand_wrist", hand_wrist)
            #         dist_to_right = np.linalg.norm(hand_wrist - right_wrist)
            #         dist_to_left = np.linalg.norm(hand_wrist - left_wrist)
            #         # print("right_wrist",right_wrist)
            #         # print("left_wrist",left_wrist)
            #         # print("dist_to_right", dist_to_right)
            #         # print("dist_to_left", dist_to_left)

            #         dists_right.append((dist_to_right, hand))
            #         dists_left.append((dist_to_left, hand))
                
                

                
            #         # print("dists_right",dists_right)
            #         # print("dists_left", dists_left)

            #     assigned = set()
            #     # Assign closest to right wrist
            #     closest_right = min(dists_right, key=lambda x: x[0])
            #     # print("closest_right",closest_right)
            #     rh = np.array([[pt.x, pt.y, pt.z] for pt in closest_right[1].landmark])
            #     # print("rh", rh)
            #     assigned.add(id(closest_right[1]))
            #     # print("assigned", assigned)
            #     # print("closest_right",closest_right)
                

            #     # Draw right hand in green
            #     # mp_drawing.draw_landmarks(
            #     #     frame, closest_right[1], mp_hands.HAND_CONNECTIONS,
            #     #     mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),  # Green
            #     #     mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
            #     # )

            #     # Assign closest to left wrist (if it's a different hand)
            #     dists_left_filtered = [(d, h) for (d, h) in dists_left if id(h) not in assigned]
            #     # print("dists_left_filtered",dists_left_filtered)
            #     if dists_left_filtered:
            #         closest_left = min(dists_left_filtered, key=lambda x: x[0])
            #         # print("closest_left", closest_left)
            #         lh = np.array([[pt.x, pt.y, pt.z] for pt in closest_left[1].landmark])
            #         # print("lh", lh)
                    

                    # Draw left hand in red
                    # mp_drawing.draw_landmarks(
                    #     frame, closest_left[1], mp_hands.HAND_CONNECTIONS,
                    #     mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=3),  # Red
                    #     mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                    # )



        return True, face, pose, lh, rh

    # function to extract useful features from the landmarks
    def extract_features(self,face, pose, left_hand, right_hand, frame_width, frame_height):
        features = []
        # featurer=[]

        for indx, lm in enumerate(face):
            if indx in self.filters.face_filter:
                # print("")
                x = lm[0]
                y = lm[1]
                z = lm[2]
                # features.append([x, y])
                features.append([x, y, z])
        for indx, lm in enumerate(pose):
            if indx in self.filters.pose_filter:
                x = lm[0]
                y = lm[1]
                z = lm[2]
                # features.append([x, y])
                features.append([x, y, z])

        for indx, lm in enumerate(left_hand):
            # print("step1")
            if indx in self.filters.lh_filter:
                x = lm[0]
                y = lm[1]
                z = lm[2]
                # features.append([x, y])
                features.append([x, y, z])
                # print("Featuresl-----------------", len(features))
        for indx, lm in enumerate(right_hand):
            if indx in self.filters.rh_filter:
                x = lm[0]
                y = lm[1]
                z = lm[2]
                # features.append([x, y])
                features.append([x, y, z])
                # print("FeaturesR-----------------", len(features))

        # print("features",features)
        return np.array(features)



    def process_dir_video(self,video_dir,frame_output_path):


        os.makedirs(frame_output_path,exist_ok=True)

        dir_name = ["black" , "fall","girl","good","goodmorning","happy","loud","pen","quiet","smalllittle","thank you","white","year","you(plural)"]

        for video_folder in os.listdir(video_dir):
            print(video_folder)
            if video_folder in dir_name:
                for video_name in os.listdir(os.path.join(video_dir,video_folder)):
                    video_path = os.path.join(video_dir,video_folder,video_name).strip()
                    print(video_path)


                    cap = cv2.VideoCapture(video_path.strip())
                    frame_count = 0
                    while cap.isOpened():
                        ret, frame = cap.read()
                        # print(ret)
                        if ret:
                            frame_count += 1
                            frame_resized = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
                            save_path_frame = os.path.join(frame_output_path, video_name, f"{frame_count}.jpg")
                            cv2.imwrite(save_path_frame, frame_resized)
                        else:
                            print(f"Error processing {video_path}")
                            break
                    cap.release()
                    # cv2.destroyAllWindows()




######################## Below Added Code to Test Multithreading ###########################

    def process_video(self, video_path, save_video_path):
    # Initialize models
        holistic_model = mp_solutions.holistic.Holistic(
            min_detection_confidence=0.2, min_tracking_confidence=0.2
        )
        hands_model = mp_solutions.hands.Hands(
            min_detection_confidence=0.2, min_tracking_confidence=0.2
        )

        try:
            cap = cv2.VideoCapture(video_path)
            frame_count = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    frame_count += 1
                    # Use updated mediapipe_detection function
                    frame, holistic_results, hands_results = self.mediapipe_detection(
                        frame, holistic_model, hands_model
                    )
                    # frame_height = frame.shape[0]
                    # frame_width = frame.shape[1]

                    # Extract keypoints using both models
                    status, face, pose, left_hand, right_hand = self.extract_keypoints(
                        holistic_results, hands_results
                    )
                    if not status:
                        features = self.features_old
                    else:
                        features = self.extract_features(
                            face, pose, left_hand, right_hand
                        )
                        self.features_old = features

                    # Save keypoints as .npy
                    npy_path = os.path.join(save_video_path, f"{frame_count}.npy")
                    np.save(npy_path, features)

                else:
                    break
            cap.release()
        finally:
            # Clean up models
            holistic_model.close()
            hands_model.close()
            cv2.destroyAllWindows()



    def process_directory(self, dataset_dir, save_directory): #, frame_output_folder):
        
        # dir_to_process = ['anirudh','rounit','stephen','varmija','vinayak','cindrella','ishan','sandeep','surendhar','venkatesh','ranadeep']
        video_tasks = []

        for root, dirs, files in os.walk(dataset_dir):

            # Get the top-level directory relative to the dataset_dir
            relative_path = os.path.relpath(root, dataset_dir)
            
            top_level_dir = relative_path.split(os.sep)[0]  # Extract the first folder name

            
            # # Process only if the top-level directory is in dir_to_process
            # if top_level_dir not in dir_to_process:
            #     continue

            for video_file in files:
                video_extensions = ['.mp4', '.mov', '.MOV', '.MP4']
                if not any(video_file.endswith(ext) for ext in video_extensions):
                    continue

                # Construct paths
                relative_path = os.path.relpath(root, dataset_dir)
                video_path = os.path.join(root, video_file)
            
                save_video_path = os.path.join(save_directory, relative_path, video_file[:-4])
                os.makedirs(save_video_path, exist_ok=True)

                # frame_output_path = os.path.join(frame_output_folder, relative_path, video_file[:-4])
                # os.makedirs(frame_output_path, exist_ok=True)

                # Add task for each video to be processed
                video_tasks.append((video_path, save_video_path ))#, frame_output_path))

        # # Process videos concurrently
        # with ThreadPoolExecutor() as executor:
        #     futures = [executor.submit(self.process_video, video_path, save_video_path, frame_output_path)
        #                for video_path, save_video_path, frame_output_path in video_tasks]

        # Process videos concurrently
        with ThreadPoolExecutor() as executor:
            futures = [executor.submit(self.process_video, video_path, save_video_path ) #, frame_output_path)
                    for video_path, save_video_path  in video_tasks]

            # Wait for all threads to complete
            for future in futures:
                future.result()


def read_config(config_file):
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    return config


if __name__ == '__main__':

    # Reading the Config File
    config = read_config('config.yaml')

    # # Reading the directories from the Config Files
    # dataset_dir = config['paths']['dataset_dir']
    # save_directory = config['paths']['save_directory']
    # frame_output_folder = config['paths']['frame_output_folder']


    dataset_dir = '/4TBHD/ISL/ai4b_6signs'
    save_directory = './test_tmp'
    # frame_output_folder = '/4TBHD/ISL/data_preparation/v2_40sign_videos_54kpt_face/'


    # Reading the filter Configuration from the Config Files
    feature_filters = Feature_Filters(
        face_filter=config['filters']['face_filter'],
        pose_filter=config['filters']['pose_filter'],
        lh_filter=config['filters']['lh_filter'],
        rh_filter=config['filters']['rh_filter']
    )


    # Ensure the base output directories exist
    if not os.path.exists(save_directory):
        os.makedirs(save_directory)

    # if not os.path.exists(frame_output_folder):
    #     os.makedirs(frame_output_folder)

    feature_extractor = Feature_Extraction(filters=feature_filters)

    start = time.time()

    # # Process all videos in the directory structure
    # feature_extractor.process_directory(dataset_dir, save_directory, frame_output_folder)

    # Process all videos in the directory structure
    feature_extractor.process_directory(dataset_dir, save_directory)

    end = time.time()

    print("time needed for Execution : ", end - start)

    # frame_save_path = '/4TBHD/include_underperforming_class'
    # feature_extractor.process_dir_video('/4TBHD/include_50',frame_save_path)