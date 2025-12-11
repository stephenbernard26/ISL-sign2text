import cv2
import numpy as np
import mediapipe as mp
import torch
import random
import os
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
import sys
import os.path
parent_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
print(parent_dir)
sys.path.append(parent_dir)
from  preprocess import *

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

    # print("inside extract npy files")
    # features_old = np.zeros((54, 2))

    features_old = np.zeros((54, 3))

    
    # config = read_config('../config.yaml')
    
    feature_filters = Feature_Filters(
        face_filter=config['filters']['face_filter'],
        pose_filter=config['filters']['pose_filter'],
        lh_filter=config['filters']['lh_filter'],
        rh_filter=config['filters']['rh_filter']
    )
    feature_extractor = Feature_Extraction(filters=feature_filters)
    frame = cv2.resize(frame,(540,960))
              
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
    #     print("saving features",frame_count)
        
    npy_path = os.path.join(npy_save_dir, f"{frame_count}.npy")
    np.save(npy_path, features)
    for lm in features[0: 22]:
        x = int(lm[0] * frame_width)
        y = int(lm[1] * frame_height)

        # x = int(lm[0])
        # y = int(lm[1])
        cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)
    for lm in features[18:19]:
        x = int(lm[0] * frame_width)
        y = int(lm[1] * frame_height)
        cv2.circle(frame, (x, y), 4, (0, 165, 255), -1)
    for lm in features[19:20]:
        x = int(lm[0] * frame_width)
        y = int(lm[1] * frame_height)
        cv2.circle(frame, (x, y), 4, (220,209,255), -1)
    for lm in features[22: 38]:
        x = int(lm[0] * frame_width)
        y = int(lm[1] * frame_height)
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
    for lm in features[38:54]:
        x = int(lm[0] * frame_width)
        y = int(lm[1] * frame_height)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)        
    image_save_path = os.path.join(npy_save_dir, f"{frame_count}.jpg")
    cv2.imwrite(image_save_path, frame)
    # temp_path = f"/home/janaghan/ISL_Mod/new_frame.jpg"
    # cv2.imwrite(temp_path, frame)
    # print(f"Key frame {frame_count} saved at: {image_save_path}")
    return frame_count
    # else:
    #     return None
    
def extract_seq_of_frames(config, image_path, npy_save_dir,holistic_model, hands_model):
    """
    This function processes a sequence of frames.
    It extracts keypoints and saves them as .npy files.
    
    :param image_paths: List of image frame paths
    """
    frame_count = os.path.splitext(os.path.basename(image_path))[0]  

    frame = cv2.imread(image_path)  # Reads the image
    if frame is None:  # If the image is invalid
        print(f"Skipping invalid image: {image_path}")
    else:
        print(f"Processing image: {image_path}, Frame Count: {frame_count}")
    # Process image and extract keypoints
    frame_no = extract_npy_files(config, frame, npy_save_dir, frame_count, holistic_model, hands_model)
    

def process_images(video_path, config, npy_base_dir, holistic_model, hands_model):
    """
    Process a list of image frames from a text file: extract keypoints, generate npy files, and update the dictionary.

    :param image_list_txt: Path to the text file containing image paths
    """
    video_name = os.path.dirname(video_path).split('/')[-1].lower()
    npy_save_dir = os.path.join(npy_base_dir, video_name)
    os.makedirs(npy_save_dir, exist_ok=True)

    try:

        extract_seq_of_frames(config, video_path, npy_save_dir, holistic_model, hands_model)
        print("--------Extracting sequence of frames is done------")

    finally:
        print("Processing completed!")



def construct_npy_dictionary(config, npy_base_dir, test_data_path):
    """Construct npy dictionary with video_name as key and npy file paths as values."""
   

    holistic_model = mp.solutions.holistic.Holistic(
        min_detection_confidence=0.2, min_tracking_confidence=0.2
    )

    hands_model = mp.solutions.hands.Hands(
        min_detection_confidence=0.2, min_tracking_confidence=0.2, static_image_mode=True,
        max_num_hands=2,
        model_complexity=1
    )
   
    file_path = test_data_path 
    # video_paths=test_data_path
    with open(file_path, 'r') as f:
        video_paths = [line.strip() for line in f.readlines() if line.strip()]
        print(video_paths)
    with ThreadPoolExecutor(max_workers=1) as executor:#process_video
        futures = [

            executor.submit(process_images, video_path, config, npy_base_dir,holistic_model,hands_model)
            
            for video_path in video_paths
                
        ]
           
        for future in as_completed(futures):
            future.result()  # Wait for all threads to complete
    

    print("----------the npy dictionary is constructed-----------")


# For Reproducibility
def set_random_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)  # if use multi-GPU

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    np.random.seed(random_seed)
    random.seed(random_seed)

 
 
if __name__ == '__main__':

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    set_random_seed(21)
    # device = torch.device("cuda:0,1")  # Change to your desired GPU index
    generator = torch.Generator(device=device)
    # cpu_generator = torch.Generator(device='cpu')


    # generator = torch.Generator(device=device)

    video_dataset_path ="/4TBHD/Janaghan/codes/files/overall_img_npy_holistic.txt"

    experiment_name = 'itel_50_3d_vector' 
    npy_base_dir = f"/4TBHD/Janaghan/Seq_model/tmp_npy_folder/{experiment_name}"
    os.makedirs(npy_base_dir,exist_ok=True)

    config = read_config('config_dis.yaml')

 
    construct_npy_dictionary(config,npy_base_dir,video_dataset_path)
    