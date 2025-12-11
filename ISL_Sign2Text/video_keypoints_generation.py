import cv2
import numpy as np
import mediapipe as mp
import torch
import random
import os
import numpy as np
import pickle
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import time
import sys
import os.path
from threading import Lock
from collections import defaultdict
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



# # # Below is the multithreading code
def extract_npy_files(config,frame,npy_save_dir,frame_count,holistic_model,hands_model):

    # print("inside extract npy files")
    features_old = np.zeros((54, 2))

    
    feature_filters = Feature_Filters(
        face_filter=config['filters']['face_filter'],
        pose_filter=config['filters']['pose_filter'],
        lh_filter=config['filters']['lh_filter'],
        rh_filter=config['filters']['rh_filter']
    )
    feature_extractor = Feature_Extraction(filters=feature_filters)


    # with mp_holistic.Holistic(min_detection_confidence=0.2, min_tracking_confidence=0.2) as holistic:

    # Resize frame to (224, 224)
    # frame= cv2.resize(frame, (540, 960))

    # from PIL import Image
    # frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert to RGB
    # pil_image = Image.fromarray(frame_rgb)  # Convert to PIL Image

    # # Resize using PIL
    # resized_pil = pil_image.resize((540, 960), Image.BILINEAR)

    # # Convert back to OpenCV format (NumPy array in BGR)
    # frame = cv2.cvtColor(np.array(resized_pil), cv2.COLOR_RGB2BGR)

    # denoised = cv2.medianBlur(frame, 3)
    # frame = cv2.convertScaleAbs(denoised, alpha=1.1, beta=10)
    # frame= cv2.resize(frame, (512, 512))

#################RESIZING THE FRAME#######################   
    # if frame.shape[0] != 960 or frame.shape[1] != 540:
    #     # print("frame.shape[0]",frame.shape[0])
    #     # print("frame.shape[0]", frame.shape[1])
            # frame = cv2.resize(frame, (540, 960))
    # frame = cv2.resize(frame, (256, 256))
    # else:
    #     frame = frame

########################################################################
   
   
    # denoised = cv2.fastNlMeansDenoisingColored(
    #     frame, None, h=7, hColor=7, templateWindowSize=7, searchWindowSize=21
    # )

    # # 2. Brightness and contrast adjustment (convert scale)
    # adjusted = cv2.convertScaleAbs(denoised, alpha=1.1, beta=10)

    # 3. Gentle Edge-Preserving Filter (Bilateral Filter)
    # frame = cv2.bilateralFilter(adjusted, d=7, sigmaColor=50, sigmaSpace=50)
    # frame = cv2.GaussianBlur(frame, (5, 5), sigmaX=1)
    # temp = cv2.medianBlur(frame, 3)
    # frame = cv2.bilateralFilter(temp, d=9, sigmaColor=75, sigmaSpace=75)
    # denoised = cv2.medianBlur(frame, 3)
    # frame = cv2.convertScaleAbs(denoised, alpha=1.1, beta=10)



              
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

    if np.sum(features[[26,29,32,35],:]) != 0.0 or np.sum(features[[42,45,48,51],:]) != 0.0:  # Checking blured frames                                
        # print("saving features",frame_count)
        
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
        # image_save_path = os.pathghan/ISL_testing/new1_frame.jpg"
        # cv2.imwrite(temp_path, frame).join(npy_save_dir, f"{frame_count}.jpg")
        # cv2.imwrite(image_save_path, frame)
        # print(f"Key frame {frame_count} saved at: {image_save_path}")
        # temp_path = f"/4TBHD/Jana
        return frame_count
    else:
        return None
    
def extract_seq_of_frames(config,video_path,npy_save_dir,lock,video_name,npy_dict,empty_embedding_dict,embed_model,holistic_model,hands_model):
    """
    This function extracts the sequenc
    e of frames from start and 
    the end of the keyframe
    """
    # print("inside_extract")
    cap = cv2.VideoCapture(video_path)
    # data_rows = []


    frame_count = 1
    # print("1")
    # if cap is None :
    # print("video isempty", cap)
    while cap.isOpened():
        # print("video opened")
        ret, frame = cap.read()
        if not ret:
            # print("video")
            break
        # if frame_count >= key_frames[0] and frame_count <= key_frames[-1]:
        # temp_path = f"/4TBHD/Janaghan/ISL_testing/temp1_frame.jpg"
        # cv2.imwrite(temp_path, frame)

        # # Step 2: Read it back using imread
        # frame = cv2.imread(temp_path)

        # Instead of saving , directly giving to extract npy function
        frame_no = extract_npy_files(config,frame,npy_save_dir,frame_count,holistic_model,hands_model)
       

        # embed_img = embed_model.extract_hand_embedding(frame)
        if frame_no:
            with lock:
                if video_name not in npy_dict:
                    npy_dict[video_name] = []
                    # empty_embedding_dict[video_name] = []
                npy_dict[video_name].append(f'{npy_save_dir}/{frame_no}.npy')
                ######### img embedding code seperately  #############
                # print(f'embed-----------{empty_embedding_dict.keys()}')
                # print(f'npy-----------{npy_dict.keys()}')
                # empty_embedding_dict[video_name].append(embed_img)

        # if frame_count > key_frames[-1]:
        #     break
        frame_count += 1

    # Release the video capture object
    cap.release()
    

def process_video(video_path, config, npy_base_dir, npy_dict,empty_embedding_dict, lock,holistic_model,hands_model,embed_model):
    """Process a single video: extract frames, generate npy files, and update the dictionary."""
    video_name = os.path.basename(video_path).split('.')[0].lower()
    # video_name = video_name.replace("-", "_")
    print("video_name", video_name)
    # unique_tmp_dir = os.path.join(frame_tmp_base_dir, video_name)
    # os.makedirs(unique_tmp_dir, exist_ok=True)
   
    path = os.path.join(npy_base_dir, video_name)

    if os.path.exists(path) and os.listdir(path):  
        print(f" Skipping {video_name}  already processed at {path}")
    #

    else:    
        npy_save_dir = os.path.join(npy_base_dir, video_name)
        os.makedirs(npy_save_dir,exist_ok=True)

        ######### img embedding code seperately  #############
        # embed_model =0
        try:
            # keyframes = extract_start_end_frames_with_decrementing_threshold_function(video_path)
            extract_seq_of_frames(config,video_path, npy_save_dir, lock,video_name,npy_dict,empty_embedding_dict,embed_model,holistic_model,hands_model)
            print("--------extract seq frames is done------")
            
        finally:
            print("Hola Done") # Clean up the temporary directory after use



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
    # video_paths = [
    #     os.path.join(test_data_path, folders, video)
    #     # for Signers in os.listdir(test_data_path)
    #     for folders in os.listdir(os.path.join(test_data_path))  # Replace with actual folder logic if needed
    #     for video in os.listdir(os.path.join(test_data_path, folders))
    # ]
    file_path = test_data_path 
    # video_paths=test_data_path
    with open(file_path, 'r') as f:
        video_paths = [line.strip() for line in f.readlines() if line.strip()]
        print(video_paths)

    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = [

            executor.submit(process_video, video_path, config, npy_base_dir, npy_dict,empty_embedding_dict, lock,holistic_model,hands_model,embed_model)
            
            for video_path in video_paths
                
        ]
           
        for future in as_completed(futures):
            future.result()  # Wait for all threads to complete


    
    with open(npy_pickle_path, 'wb') as f:
        pickle.dump(dict(npy_dict), f)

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

    video_dataset_path = "/4TBHD/ArSL/arsl_test.txt"

    experiment_name = 'ArSL' 
    
    npy_base_dir = f"/data/Janaghan/Seq_model/tmp_npy_folder/{experiment_name}"
    frame_tmp_dir = '/data/Janaghan/Seq_model/tmp/frames_tmp'
    seq_npy_dict = f'/data/Janaghan/pkl_files/{experiment_name}.pkl'

    os.makedirs(npy_base_dir,exist_ok=True)

    config = read_config('config_dis.yaml')
 
    construct_npy_dictionary(config,npy_base_dir,video_dataset_path,seq_npy_dict)
    