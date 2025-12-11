
import torch
import os
import pickle
# from model import *
from sequence_classifier import *
from custom_dataloader import *
import yaml
import numpy as np
import math 
from itertools import chain
import sys
import mediapipe as mp
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from threading import Lock
from collections import defaultdict
from tqdm import tqdm
parent_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
print(parent_dir)
sys.path.append(parent_dir)
from extract_non_blur_frames_server import *
from preprocess import *
from sklearn.utils import resample
from shift_orgin import *
# from load_model_gpu import *
import time
if torch.cuda.is_available():  
    device = "cuda" 
else:  
    device = "cpu"  

# from npy_augment import augment_npy
# # from hand_embedding import Embedding_Model
# from binary_hand_embedding import Embedding_Model
# device = torch.device('cpu')

torch.set_default_tensor_type(torch.cuda.FloatTensor)



# Below is the multithreading code
def extract_npy_files(config,frame,npy_save_dir,frame_count,holistic_model,hands_model):

    # mp_holistic = mp.solutions.holistic  # used to extract full body keypoints


    # frame_count = (frame_path.split('/')[-1]).split('.')[0]

    
    features_old = np.zeros((54, 3))
    
    # config = read_config('../config.yaml')
    
    feature_filters = Feature_Filters(
        face_filter=config['filters']['face_filter'],
        pose_filter=config['filters']['pose_filter'],
        lh_filter=config['filters']['lh_filter'],
        rh_filter=config['filters']['rh_filter']
    )
    feature_extractor = Feature_Extraction(filters=feature_filters)


    # with mp_holistic.Holistic(min_detection_confidence=0.2, min_tracking_confidence=0.2) as holistic:

   

    frame, holistic_result, hand_result = feature_extractor.mediapipe_detection(frame, holistic_model, hands_model)
    
    frame_height = frame.shape[0]
    frame_width = frame.shape[1]

    status, face, pose, left_hand, right_hand = feature_extractor.extract_keypoints(holistic_result,hand_result,frame)
    # print("1")
    if status == False:
        features = features_old
    else:
        features = feature_extractor.extract_features(face, pose, left_hand, right_hand, frame_width, frame_height)
        features_old = features

    if np.sum(features[[26,29,32,35],:]) != 0.0 or np.sum(features[[42,45,48,51],:]) != 0.0:  # Checking blured frames                                
        print("saving features",frame_count)
        
        # npy_path = os.path.join(npy_save_dir, f"{frame_count}.npy")
        # np.save(npy_path, features)
        # for lm in features[0: 22]:
        #     x = int(lm[0] * frame_width)
        #     y = int(lm[1] * frame_height)

        #     # x = int(lm[0])
        #     # y = int(lm[1])
        #     cv2.circle(frame, (x, y), 4, (255, 0, 0), -1)
        # for lm in features[18:19]:
        #     x = int(lm[0] * frame_width)
        #     y = int(lm[1] * frame_height)

        #     # x = int(lm[0])
        #     # y = int(lm[1])
        #     cv2.circle(frame, (x, y), 4, (0, 165, 255), -1)
        # for lm in features[19:20]:
        #     x = int(lm[0] * frame_width)
        #     y = int(lm[1] * frame_height)

        #     # x = int(lm[0])
        #     # y = int(lm[1])
        #     cv2.circle(frame, (x, y), 4, (220,209,255), -1)
        # for lm in features[22: 38]:
        #     x = int(lm[0] * frame_width)
        #     y = int(lm[1] * frame_height)

        #     # x = int(lm[0])
        #     # y = int(lm[1])
        #     cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
        # for lm in features[38:54]:
        #     x = int(lm[0] * frame_width)
        #     y = int(lm[1] * frame_height)

        #     # x = int(lm[0])
        #     # y = int(lm[1])
        #     cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
        # # image_save_path = os.path.join(npy_save_dir, f"{frame_count}.jpg")
        # # cv2.imwrite(image_save_path, frame)
        # # print(f"Key frame {frame_count} saved at: {image_save_path}")
        # temp_path = f"/home/janaghan/ISL_Mod/new1_frame.jpg"
        # cv2.imwrite(temp_path, frame)
        # print("features", features)
        return features
    else:
        return None



def model_prediction(model,test_loader):
    # predictions_dict = {}  # Dictionary to store inputs and their predictions
    predictions_list =[]
    total = 0
    # Ensure the model is in evaluation mode
    model.eval()
    model.to(device)
    
 
    # Iterate through test dataset
    for images in test_loader:
        # print(len(images))
        # Extract the tensor from the list (since it's a list of inputs)
        images = images[0]  # Get the input tensor
        # print("images", images.shape)
        
        # Move images to the appropriate device (CPU/GPU)
        images = images.to(device)  # If using GPU, otherwise omit or use .to('cpu')
 
        # Forward pass to get logits/output
        with torch.no_grad():  # Disable gradient computation for inference
            # outputs = model(images)
            outputs = model(images)
            # print("predicted_labels",outputs)
          
            # print("outputs", outputs)
            # outputs = outputs[0] ########### last layer
            # # print(type(outputs))
            outputs =  outputs.tolist()
            # print("gfghhg",len(outputs[2]))
            predictions_list.extend(outputs)
            total += images.size(0)
 
    return predictions_list



def read_config(config_file):
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    return config

def dynamic_npy_read_v1(init_vector_models,keypoints_arrays,file_name,classification_dict,config_keypoint):
    batch_size = 100
    selected_feature_list=[]
    print("---->",file_name)
 
    # Code for non-shifted Orgin
    # if "right" in file_name:
    for feature in keypoints_arrays:
        # print((feature))
        selected_features = []
        for key in config_keypoint['feature_indices'][file_name]:
            # Construct the filter key from `filter_mapping`
            filter_key = f"{key}_filter"
            # print("filter_key", filter_key)
            # Only add mapped values if the filter key exists in `filter_mapping`
            if filter_key in config_keypoint['filter_mapping']:
                for item in config_keypoint['feature_indices'][file_name][key]:
                    # Append mapped value if it exists in the filter
                    if item in config_keypoint['filter_mapping'][filter_key]:
                        # print("item", item)
                        selected_features.append(config_keypoint['filter_mapping'][filter_key][item])
        # print("selected_features", selected_features)
        # print(f"{selected_features},type:{type(selected_features)}")
        selected_feature_list.append(feature[selected_features])
    # print("selected_feature_list---",len(selected_feature_list))
    prepro_name = file_name.replace("right_", "").replace("left_", "")
    method_name = f"preprocess_{prepro_name}"
    # print("method_name", method_name)
    method = getattr(init_vector_models, method_name, None)
    if callable(method):
        # selected_feature_list.append(method(feature[selected_features]))
        method_result = method(selected_feature_list)
        # selected_feature_list.append(method_result)
        # print("method_result_0",len(method_result))
        
        # print("----------sucessss------------------",len(method_result))
    else:
        raise ValueError(f"Method {method_name} not found in Vector_models class.")
        
    selected_feature_np = np.array(method_result)
    # print("method_result",len(method_result))
    # print("selected_feature_np", len(selected_feature_np))
    selected_feature_flat = selected_feature_np.reshape(len(selected_feature_np),-1)
    # print("selected_feature_flat", selected_feature_flat.shape)
    z_tensor = torch.tensor(selected_feature_flat, dtype=torch.float32)
    print("z_tensor",z_tensor.shape)
    test_data = torch.utils.data.TensorDataset(z_tensor)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size, shuffle=False)
    # else:
    #     keypoints_arrays_np = np.array(keypoints_arrays)
    #     print(len(keypoints_arrays_np))
 
    #     z_tensor = torch.tensor(keypoints_arrays_np.reshape(len(keypoints_arrays_np),-1), dtype=torch.float32)
    #     test_data = torch.utils.data.TensorDataset(z_tensor)
    #     test_loader = torch.utils.data.DataLoader(test_data, batch_size, shuffle=False)
    
    prediction_list = init_vector_models.model_predict(file_name, test_loader)
    # if not prediction_list:
    #     print("❌ prediction_list is completely empty.")
    # else:
    #     empty_indices = [i for i, item in enumerate(prediction_list) if not item]
    #     if empty_indices:
    #         print(f" Empty entries found at indices: {empty_indices}")
    #     else:
    #         print(" All entries in prediction_list are non-empty.")
    # print(f"Available keys in config['encoder']['{file_name}']: {list(config['encoder'][file_name].keys())}")
    # print(f"Offending prediction: {prediction_list}")

    # print("prediction_list", (prediction_list[2][0]))
#     prediction_list = [
#     config['encoder'][file_name][str(prediction if isinstance(prediction, list) else prediction)]
#     for prediction in prediction_list
# ]
    # label_to_index = config['encoder'][file_name]
    # index_to_label = {v: k for k, v in label_to_index.items()}
    # # print("prediction_list",prediction_list)
    # prediction_list = [
    # index_to_label[pred]  # round float to nearest int and map
    # for pred in prediction_list
    # ]

    # print("prediction_list", prediction_list)
   
    reconstructed_dict = {}
    index = 0  # Used to track the position in `processed_list`
 
    for key, value in classification_dict.items():
        sublist_length = len(value)  # Get the length of the list for this key
        # if index + sublist_length > len(prediction_list):
        #     print(f"⚠️ Skipping key {key} — not enough predictions left.")
        #     continue
        reconstructed_dict[key] = prediction_list[index:index + sublist_length]
        if len(prediction_list[index:index + sublist_length]) < sublist_length:
            print(f"⚠️ Skipping key {key} — not enough predictions left.")
        predicted_chunk = prediction_list[index:index + sublist_length]
        # print(f"\nKey: {key}")
        # print(f"Expected length: {sublist_length}")
        # print(f"Actual prediction chunk length: {len(predicted_chunk)}")
        index += sublist_length  # Move index forward by the length of the current list
 
    return reconstructed_dict

def construct_seq_dictionary(config,classification_dict,dataset_size,shift_orgin,init_vector_models,save_path = 'seq_ip_data.pkl'):
    print("Constructing sequence dictionary...--------------------------------------------")
    start_time = time.time()
     
    feature_list,img_path=[],[]
    # with open('/4TBHD/ISL/CodeBase/config.yaml', 'r') as file:
    #     config_keypoint = yaml.safe_load(file)
    with open('label_mapping_dis.yaml', 'r') as file:
        config_keypoint = yaml.safe_load(file)
        
    #-------------------------------------------------------#
    # print("classification_dict.values()",classification_dict)
    
    
    for sublist in classification_dict.values():
        # print("classification_dict.values", list(classification_dict.values())[1])
        if sublist is None:
            print("Found None")
        break
    flat_path_list = [item for sublist in classification_dict.values() for item in sublist] # list of ndarray
    for sublist in classification_dict.keys():
        # print((sublist))
        break
    # print(flat_path_list)
    if shift_orgin:
        keypoints_arrays = [shift_keypoints_to_new_orgin(path) for path in flat_path_list]
 
    else:
        if type(flat_path_list[0]) == str:
            keypoints_arrays = [np.load(path) for path in flat_path_list] # If the input is of path use this
        else:
            keypoints_arrays = [path for path in flat_path_list]   # If the input is input array
 
    print(len(keypoints_arrays))
 
    file_names = [
        "right_arm_folded",
        "right_forearm_orientation",
        "right_hand_position_along_body",
        "right_elbow_orientation",
        "right_palm_position",
        "right_fingers_joined",
        "right_fingertips_orientation",
        "right_finger_closeness_to_face",
        "left_arm_folded",  
        "left_forearm_orientation",
        "left_hand_position_along_body",    
        "left_elbow_orientation",  
        "left_palm_position",
        "left_fingers_joined",  
        "left_fingertips_orientation",
        "left_finger_closeness_to_face",
        "hands_involved",
        "joined_hand_orientation",
        "relative_hand_height",
        "hand_synchronization"
    ]
 
    # Initialize the dictionary to store results
    results_dict = {}
 
    # Loop over file names and run the dynamic_npy_read_v1 function
    for file_name in file_names:
        # Assuming dynamic_npy_read_v1 is defined and available
        # result = dynamic_npy_read_v1(init_vector_models, keypoints_arrays, file_name, classification_dict,config_keypoint,config)
        result = dynamic_npy_read_v1(init_vector_models, keypoints_arrays, file_name, classification_dict,config_keypoint)
        # print(result)
        # Store the result in the dictionary with file_name as the key
        results_dict[file_name] = result
    # print(results_dict.values())
    # The results_dict now contains the results for all file names as keys
    # print(len(results_dict))
    #------------------------------------------#
    # res_dict = dynamic_npy_read_v1(init_vector_models,keypoints_arrays,"left_arm_folded",classification_dict)
    # print("-----",len(res_dict))
    # Extract video names (assuming all keys have the same video names)
    vid_name = list(next(iter(results_dict.values())).keys())
    # print("vid_name", vid_name)
    print(len(vid_name[0]))
 
    # Initialize result vector
    result_vector = []
 
    # Iterate over video names
    for vid in vid_name:
        combined_vector = []
        
        # Iterate over each key in overall_dict
        for key in results_dict.keys():
            # print(f"Layer: {key}, Has video '{vid}':", vid in results_dict[key])

            # Get the list of values for the current key and video
            values = results_dict[key][vid]
            combined_vector.append(values)

        paired_vector = [tuple(chain(*items)) for items in zip(*combined_vector)]  # last layer output 
        

        result_vector.append(paired_vector)
 
    feature_list = [list(tup) for tup in result_vector]
    # Output the results
    # print("Result Video Names:", vid_name)
    # print("Result Vector:", type(feature_list[0]))
 
    index = 0  # Used to track the position in `processed_list`
    for key, value in classification_dict.items():
        sublist_length = len(value)  # Get the length of the list for this key
        img_path.append(flat_path_list[index:index + sublist_length])
        index += sublist_length  # Move index forward by the length of the current list
 
    labels = ["good"]
    # labels=[]
    vid_name = []

    for vid in classification_dict.keys():
        # labels.append(vid.split("_")[0])
        # labels.append(vid.split("_")[1])   # Later Kindly change to 1  ##### Remember ########################

        vid_name.append(vid)
    
    # Example DataFrame
    seq_ip_data = {'vid_name': vid_name,
            'feature_list': feature_list,
            'labels': labels,
            'img_path':img_path}
    
    if dataset_size == 'reduced':
 
        original_list = seq_ip_data['feature_list']
        vid_name = seq_ip_data['vid_name']
        labels = seq_ip_data['labels']
        original_img_path = seq_ip_data['img_path']
        new_vid_list,new_img_path = [],[]
        
        # Loop through the original list
        for i in range(len(original_list)):
            new_img_list = []
            new_path_list = []
            for j in range(len(original_list[i])):
                # Append the element to new_list only if it is not the same as the previous one
                if j == 0 or original_list[i][j] != original_list[i][j - 1]:
                    new_img_list.append(original_list[i][j])
                    new_path_list.append(original_img_path[i][j])
            new_vid_list.append(new_img_list)
            new_img_path.append(new_path_list)
 
        seq_ip_data = {'vid_name': vid_name,
                'feature_list': new_vid_list,
                'labels': labels,
                'img_path':new_img_path}
 

        return seq_ip_data
    else:
        return seq_ip_data
 

def extract_seq_of_frames(config,video_path,npy_save_dir, lock,video_name,npy_dict,empty_embedding_dict,embed_model,holistic_model,hands_model):
    """
    This function extracts the sequence of frames from start and 
    the end of the keyframe
    """
    cap = cv2.VideoCapture(video_path)
    frame_count = 1
    while cap.isOpened():
        
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (540, 960))
        features = extract_npy_files(config,frame,npy_save_dir,frame_count,holistic_model,hands_model)
        
        if type(features) != type(None):
            with lock:
                if video_name not in npy_dict:
                    npy_dict[video_name] = []
                    empty_embedding_dict[video_name] = []
                # npy_dict[video_name].append(f'{npy_save_dir}/{frame_no}.npy')
                npy_dict[video_name].append(features)
               
        frame_count += 1

    # Release the video capture object
    cap.release()

def process_video(video_path, config, npy_base_dir, embed_base_dir, npy_dict,empty_embedding_dict, lock,holistic_model,hands_model,embed_model):
    """Process a single video: extract frames, generate npy files, and update the dictionary."""
    video_name = os.path.basename(video_path).split('.')[0].lower()
   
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

def construct_npy_dictionary(config, npy_base_dir, test_data_path, holistic_model, hands_model, npy_dict):
    """Construct npy dictionary with video_name as key and npy file paths as values."""
    print("----------constructing npy dictionary blah blahhhhhhh-------------------------")
    npy_dict = defaultdict(list)
    lock = Lock()
    empty_embedding_dict = {key: None for key in npy_dict}
    # print(f"empty_embedding_dict")
    # embed_model = Embedding_Model()
    embed_model =0
    embed_base_dir = 0
    
    video_paths =[test_data_path]
    
    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = [
            executor.submit(process_video, video_path, config, npy_base_dir, embed_base_dir, npy_dict,empty_embedding_dict, lock,holistic_model,hands_model,embed_model)
            for video_path in video_paths
        ]
        for future in as_completed(futures):
            future.result()  # Wait for all threads to complete
   
    # with open(npy_pickle_path, 'wb') as f:
    #     pickle.dump(dict(npy_dict), f)

    print("----------the npy dictionary is constructed-----------")
    return npy_dict

