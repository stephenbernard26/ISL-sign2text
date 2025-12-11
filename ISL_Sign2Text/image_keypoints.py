

import cv2
import numpy as np
import mediapipe as mp
from preprocess_1 import *
import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import random
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import pickle
from threading import Lock
from collections import defaultdict

def read_config(config_file):
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    return config

def set_random_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)  # if use multi-GPU

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    np.random.seed(random_seed)
    random.seed(random_seed)


def extract_npy_files(config,frame,npy_save_dir,frame_count,holistic_model,hands_model):

    # mp_holistic = mp.solutions.holistic  # used to extract full body keypoints

    # print("1")
    # frame_count = (frame_path.split('/')[-1]).split('.')[0]

    # print("inside extract npy files")
    features_old = np.zeros((54, 2))
    
    # config = read_config('../config.yaml')
    
    feature_filters = Feature_Filters(
        face_filter=config['filters']['face_filter'],
        pose_filter=config['filters']['pose_filter'],
        lh_filter=config['filters']['lh_filter'],
        rh_filter=config['filters']['rh_filter']
    )
    feature_extractor = Feature_Extraction(filters=feature_filters)
              
    frame, holistic_result, hand_result = feature_extractor.mediapipe_detection(frame, holistic_model, hands_model)
    frame_height = frame.shape[0]
    frame_width = frame.shape[1]
    # print("1")
    status, face, pose, left_hand, right_hand = feature_extractor.extract_keypoints(holistic_result,hand_result,frame)
    # print("2")
    if status == False:
        print("pose/hands not visible for feature extraction")

        features = features_old
    else:
        features = feature_extractor.extract_features(face, pose, left_hand, right_hand, frame_width, frame_height)
        features_old = features

    # if np.sum(features[[26,29,32,35],:]) != 0.0 or np.sum(features[[42,45,48,51],:]) != 0.0:  # Checking blured frames                                
        # print("saving features",frame_count)
        
    npy_path = os.path.join(npy_save_dir, f"{frame_count}.npy")
    np.save(npy_path, features)
    for lm in features:
        x = int(lm[0] * frame_width)
        y = int(lm[1] * frame_height)
        # x = int(lm[0])
        # y = int(lm[1])
        cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)
    image_save_path = os.path.join(npy_save_dir, f"{frame_count}.jpg")
    cv2.imwrite(image_save_path, frame)
    # temp_path = f"/home/janaghan/ISL_Mod/new_frame.jpg"
    # cv2.imwrite(temp_path, frame)
    print(f"Key frame {frame_count} saved at: {image_save_path}")
    return frame_count
    # else:
    #     return None
    


# === Image Cropping and Pose Alignment ===


mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)

# Function to crop the person from the image
def crop_person_from_pose(image_path, output_path):
    image = cv2.imread(image_path)
    height, width, _ = image.shape

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    result = pose.process(image_rgb)

    if not result.pose_landmarks:
        print("No pose landmarks detected.")
        return

    landmarks = result.pose_landmarks.landmark
    nose = landmarks[0]
    left_hip = landmarks[23]
    right_hip = landmarks[24]

    nose_x, nose_y = int(nose.x * width), int(nose.y * height)
    left_hip_x, left_hip_y = int(left_hip.x * width), int(left_hip.y * height)
    right_hip_x, right_hip_y = int(right_hip.x * width), int(right_hip.y * height)

    x1 = 0  # Keep the entire width
    x2 = width
    y1 = min(nose_y, min(left_hip_y, right_hip_y))
    y2 = max(left_hip_y, right_hip_y)

    padding_top = 100
    padding_bottom = -50
    y1 = max(y1 - padding_top, 0)  # Ensure y1 doesn't go above the image
    y2 = min(y2 + padding_bottom, height)

    cropped_image = image[y1:y2, x1:x2]
    output_path = "/home/janaghan/ISL_Mod/Sequence_Model/cropped_person.jpg"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, cropped_image)

# Function to get landmarks from the image
def get_landmarks(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)
    if not results.pose_landmarks:
        return None, None
    # print("results.pose_landmarks.landmark,", results.pose_landmarks.landmark)
    # print("image.shape[:2]", image.shape[:2])
    return results.pose_landmarks.landmark, image.shape[:2]

# Function to get the y coordinates of the nose and hips
def get_nose_hip_y(landmarks, img_height):
    nose_y = int(landmarks[mp_pose.PoseLandmark.NOSE].y * img_height)
    left_hip_y = int(landmarks[mp_pose.PoseLandmark.LEFT_HIP].y * img_height)
    right_hip_y = int(landmarks[mp_pose.PoseLandmark.RIGHT_HIP].y * img_height)
    hip_y = max(left_hip_y, right_hip_y)
    return nose_y, hip_y

# Main function to process image frames
def extract_seq_of_frames(config, video_path, npy_save_dir, lock, video_name, npy_dict, empty_embedding_dict, embed_model, holistic_model, hands_model, reference_image_path):
    """
    Process a sequence of frames, crop, align with reference, and save keypoints.
    """
    # Extract frame count from image filename
    frame_count = os.path.splitext(os.path.basename(video_path))[0]
    print("Frame count:", frame_count)

    # Step 1: Crop the person from the image
    temp_cropped_path = '/home/janaghan/ISL_Mod/Sequence_Model/cropped_person.jpg'
    crop_person_from_pose(video_path, temp_cropped_path)

    # Step 2: Read reference and cropped images
    ref_img = cv2.imread(reference_image_path)
    target_img = cv2.imread(temp_cropped_path)

    # Step 3: Get landmarks from both images
    ref_landmarks, ref_shape = get_landmarks(ref_img)
    target_landmarks, target_shape = get_landmarks(target_img)

    if ref_landmarks is None or target_landmarks is None:
        print("Pose not detected in one of the images.")
        return

    # Step 4: Get the y coordinates of the nose and hips
    ref_nose_y, ref_hip_y = get_nose_hip_y(ref_landmarks, ref_shape[0])
    target_nose_y, target_hip_y = get_nose_hip_y(target_landmarks, target_shape[0])

    # Step 5: Calculate scaling factor and resize the target image
    ref_head_hip_height = ref_hip_y - ref_nose_y
    target_head_hip_height = target_hip_y - target_nose_y
    scaling_factor = ref_head_hip_height / target_head_hip_height

    new_width = ref_img.shape[1]
    new_height = int(target_img.shape[0] * scaling_factor)
    resized_target = cv2.resize(target_img, (new_width, new_height))

    new_target_nose_y = int(target_nose_y * scaling_factor)
    vertical_offset = ref_nose_y - new_target_nose_y

    # Step 6: Align the target image with the reference
    if vertical_offset >= 0:
        top_pad = vertical_offset
        bottom_pad = ref_img.shape[0] - (resized_target.shape[0] + top_pad)
        aligned_target = cv2.copyMakeBorder(resized_target, top_pad, max(0, bottom_pad), 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    else:
        crop_start = abs(vertical_offset)
        aligned_target = resized_target[crop_start:crop_start + ref_img.shape[0], :]

    aligned_target = cv2.resize(aligned_target, (ref_img.shape[1], ref_img.shape[0]))

    # Step 7: Save the aligned image (after cropping and resizing)
    cv2.imwrite(temp_cropped_path, aligned_target)

    # Step 8: Extract keypoints from the aligned image and save as .npy
    frame_no = extract_npy_files(config, aligned_target, npy_save_dir, frame_count, holistic_model, hands_model)

    if frame_no:
        with lock:
            if video_name not in npy_dict:
                npy_dict[video_name] = []
                empty_embedding_dict[video_name] = []

            npy_dict[video_name].append(f'{npy_save_dir}/{frame_no}.npy')

# Process Image with Reference
def process_image(video_path, config, npy_base_dir, npy_dict, empty_embedding_dict, lock, holistic_model, hands_model, embed_model):
    """
    Process a list of image frames from a text file: extract keypoints, generate npy files, and update the dictionary.
    """
    video_name = os.path.dirname(video_path).split('/')[-1].lower()
    npy_save_dir = os.path.join(npy_base_dir, video_name)
    os.makedirs(npy_save_dir, exist_ok=True)

    try:
        reference_image_path = '/4TBHD/ISL/data_preparation/v2_40sign_videos_kpt_face/onlyface/ishan/garden/ishan_garden_1/8.jpg'

        # Process images
        extract_seq_of_frames(config, video_path, npy_save_dir, lock, video_name, npy_dict, empty_embedding_dict, embed_model, holistic_model, hands_model, reference_image_path)
        print("--------Extracting sequence of frames is done------")

    finally:
        print("Processing completed!")




def construct_npy_dictionary(config, npy_base_dir, test_data_path, npy_pickle_path='test.pkl'):
    """Construct npy dictionary with video_name as key and npy file paths as values."""
    npy_dict = defaultdict(list)
    lock = Lock()
    empty_embedding_dict = {key: None for key in npy_dict}
    # print(f"empty_embedding_dict")

    holistic_model = mp.solutions.holistic.Holistic(
        min_detection_confidence=0.2, min_tracking_confidence=0.2
    )
    # hands_model = mp.solutions.holistic.Holistic(
    #     min_detection_confidence=0.8, min_tracking_confidence=0.8, static_image_mode=True
    # )

    hands_model = mp.solutions.hands.Hands(
        min_detection_confidence=0.2, min_tracking_confidence=0.2, static_image_mode=True,
        max_num_hands=2,
        model_complexity=1
    )
   

    # embed_model = Embedding_Model()
    embed_model = 0
    file_path = test_data_path 

    with open(file_path, 'r') as f:
        video_paths = [line.strip() for line in f.readlines() if line.strip()]
        print(video_paths)
    with ThreadPoolExecutor(max_workers=1) as executor:#process_video
        futures = [
            executor.submit(process_image, video_path, config, npy_base_dir, npy_dict,empty_embedding_dict, lock,holistic_model,hands_model,embed_model)
            
            for video_path in video_paths
                
        ]
           

        # for future in as_completed(futures):
        #     future.result()  # Wait for all threads to complete
    
    # with open(npy_pickle_path, 'wb') as f:
    #     pickle.dump(dict(npy_dict), f)

    print("----------the npy dictionary is constructed-----------")




if __name__ == '__main__':

    # Checking the disk where to run the code

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    set_random_seed(21)
    # device = torch.device("cuda:1")  # Change to your desired GPU index
    generator = torch.Generator(device=device)

    # video_dataset_path = '/4TBHD/Janaghan/Text_files/asl100_test.txt'
    # video_dataset_path="/4TBHD/Janaghan/Text_files/100signs_asl.txt"

    video_dataset_path ="/4TBHD/Janaghan/codes/diff_output.txt"
    # video_dataset_path =["/4TBHD/Janaghan/Seq_model/tmp_npy_folder/960_right_palm/ishan_cook_13/31.jpg"]

    experiment_name = 'crop_ref_image' #'include_50_equal_embedding_256'
    # # npy_dict = {}
    # # npy_dict = defaultdict(list)
    npy_base_dir = f"/4TBHD/Janaghan/Seq_model/tmp_npy_folder/{experiment_name}"
    frame_tmp_dir = '/4TBHD/Janaghan/Seq_model/tmp/frames_tmp'
    seq_npy_dict = f'/4TBHD/Janaghan/pkl_files/{experiment_name}.pkl'
    os.makedirs(npy_base_dir,exist_ok=True)

    config = read_config('config.yaml')

    # if os.path.exists(seq_npy_dict):
    #     print("File exists, skipping construct_npy_dictionary")

    # else:        
    construct_npy_dictionary(config,npy_base_dir,video_dataset_path,seq_npy_dict)
    # path_to_sequence_data = seq_npy_dict

