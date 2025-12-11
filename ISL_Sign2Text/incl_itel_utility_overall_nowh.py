"""
Author: Sandeep Kumar Suresh (EE23S059) 
        and Stephen L (CS22S026)
        
This file contains all the utilty fuction 

"""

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
from threading import Lock
from collections import defaultdict
# from tqdm import tqdm
parent_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
print(parent_dir)
sys.path.append(parent_dir)
from extract_non_blur_frames_server import *
from preprocess import *
from sklearn.utils import resample
import pandas as pd
from shift_orgin import *
# from load_model_gpu import *
import time
if torch.cuda.is_available():  
    device = "cuda" 
else:  
    device = "cpu"  

from npy_augment import augment_npy
# from hand_embedding import Embedding_Model
from binary_hand_embedding import Embedding_Model
# device = torch.device('cpu')

torch.set_default_tensor_type(torch.cuda.FloatTensor)

import torch
import pandas as pd
from sklearn.metrics import confusion_matrix
label_mapping = {"bank": 0, "biglarge": 1, "bird": 2, "black": 3, "boy": 4, "brother": 5, "car": 6, "cellphone": 7, "court": 8, "cow": 9, "death": 10, "dog": 11, "dry": 12, "election": 13, "fall": 14, "fan": 15, "father": 16, "girl": 17, "good": 18, "goodmorning": 19, "happy": 20, "hat": 21, "hello": 22, "hot": 23, "house": 24, "i": 25, "it": 26, "long": 27, "loud": 28, "monday": 29, "new": 30, "paint": 31, "pen": 32, "priest": 33, "quiet": 34, "red": 35, "shoes": 36, "short": 37, "smalllittle": 38, "storeorshop": 39, "summer": 40, "teacher": 41, "thankyou": 42, "time": 43, "trainticket": 44, "t-shirt": 45, "white": 46, "window": 47, "year": 48, "you(plural)": 49}


def calculate_model_classwise_accuracy(model, loss_fn, loader, device, num_classes,img_path,vid_name):#,vid_name,img_path
    model.eval()
    correct = {i: 0 for i in range(num_classes)}
    total = {i: 0 for i in range(num_classes)}
    overall_correct, overall_total, loss_val = 0, 0, 0
    all_true = []
    all_pred = []

    with torch.no_grad():
        for X, Y in loader:
            X = X.to(device)
            Y = Y.to(device)
            outputs = model(X)
            loss = loss_fn(outputs, Y)
            loss_val += loss.item()
            _, predicted = torch.max(outputs, 1)

            all_true.extend(Y.cpu().numpy())
            all_pred.extend(predicted.cpu().numpy())

            for label, prediction in zip(Y, predicted):
                if label == prediction:
                    correct[label.item()] += 1
                total[label.item()] += 1

            overall_total += Y.size(0)
            overall_correct += (predicted == Y).sum().item()

    overall_acc = 100 * overall_correct / overall_total
    loss_val /= len(loader)

    print("Overall Accuracy: {:.2f}%".format(overall_acc))
    print("Loss: {:.4f}".format(loss_val))

    print("\nClass-wise Accuracy:")
    for class_id in range(num_classes):
        if total[class_id] > 0:
            class_acc = 100 * correct[class_id] / total[class_id]
            print(f"Class {class_id}: {class_acc:.2f}%")
        else:
            print(f"Class {class_id}: No samples")

    # Invert the label mapping
    inv_label_mapping = {v: k for k, v in label_mapping.items()}

    # Convert label indices to label names
    actual_labels = [inv_label_mapping[i] for i in all_true]
    predicted_labels = [inv_label_mapping[i] for i in all_pred]

    # --------- Save detailed prediction info (no grouping) ----------
    rows = []
    for actual, predicted, img_path,vid_name in zip(actual_labels, predicted_labels,img_path,vid_name):
        rows.append({
            "Vid_name" : vid_name,
            "img_path": len(img_path),
            "Actual": actual,
            "Predicted": predicted

        })

    # Create DataFrame
    df_detailed = pd.DataFrame(rows)

    # Save to Excel
    df_detailed.to_excel("include_confusion_train.xlsx", index=False)
    print("Saved detailed predictions as 'wlasl_confusion_matrix_detailed.xlsx'")



def calculate_model_accuracy(model,loss_fn, loader,device):
    model.eval()  # Evaluation mode
    correct, total,loss_val = 0, 0 , 0
    with torch.no_grad():  # Disable gradient computation
        for X, Y in loader:
            X = X.to(device)
            Y = Y.to(device)
            outputs = model(X)
            loss = loss_fn(outputs,Y)
            loss_val += loss.item()
            _, predicted = torch.max(outputs, 1)  # Get the class with max score
            total += Y.size(0)
            correct += (predicted == Y).sum().item() 
    acc = 100 * correct / total
    loss_val /= len(loader)

    return acc , loss_val



def calculate_model_accuracy_test(model, loss_fn, loader, device):
    model.eval()  # Evaluation mode
    correct_top1, correct_top5, total, loss_val = 0, 0, 0, 0

    with torch.no_grad():  # Disable gradient computation
        for X, Y in loader:
            X = X.to(device)
            Y = Y.to(device)

            outputs = model(X)
            loss = loss_fn(outputs, Y)
            loss_val += loss.item()

            # ----- Top-1 Accuracy -----
            _, predicted = torch.max(outputs, 1)
            correct_top1 += (predicted == Y).sum().item()

            # ----- Top-5 Accuracy -----
            # Get indices of top 5 predictions
            _, top5_pred = outputs.topk(5, dim=1)
            # Check if true label is in top 5 predictions
            correct_top5 += sum(Y[i].item() in top5_pred[i] for i in range(Y.size(0)))

            total += Y.size(0)

    acc_top1 = 100 * correct_top1 / total
    acc_top5 = 100 * correct_top5 / total
    loss_val /= len(loader)

    return acc_top1, acc_top5, loss_val


def calculate_accuracy(predictions, labels):
    """Calculate the accuracy between two lists."""
    correct = sum(p == l for p, l in zip(predictions, labels))
    accuracy = (correct / len(labels)) * 100  # Convert to percentage
    return accuracy

def calculate_classwise_accuracy(pred, actual):
    class_wise_correct = Counter()
    class_wise_total = Counter()

    for p, a in zip(pred, actual):
        class_wise_total[a] += 1  # Count total instances of each class
        if p == a:
            class_wise_correct[a] += 1  # Count correct predictions for each class

    classwise_accuracy = {cls: class_wise_correct[cls] / class_wise_total[cls]
                          for cls in class_wise_total}
    return classwise_accuracy



# Below is the multithreading code
def extract_npy_files(config,frame,npy_save_dir,embed_model,frame_count,holistic_model,hands_model):

    # mp_holistic = mp.solutions.holistic  # used to extract full body keypoints


    # frame_count = (frame_path.split('/')[-1]).split('.')[0]

    
    features_old = np.zeros((54, 2))
    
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

            # x = int(lm[0])
            # y = int(lm[1])
            cv2.circle(frame, (x, y), 4, (0, 165, 255), -1)
        for lm in features[19:20]:
            x = int(lm[0] * frame_width)
            y = int(lm[1] * frame_height)

            # x = int(lm[0])
            # y = int(lm[1])
            cv2.circle(frame, (x, y), 4, (220,209,255), -1)
        for lm in features[22: 38]:
            x = int(lm[0] * frame_width)
            y = int(lm[1] * frame_height)

            # x = int(lm[0])
            # y = int(lm[1])
            cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)
        for lm in features[38:54]:
            x = int(lm[0] * frame_width)
            y = int(lm[1] * frame_height)

            # x = int(lm[0])
            # y = int(lm[1])
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
        image_save_path = os.path.join(npy_save_dir, f"{frame_count}.jpg")
        cv2.imwrite(image_save_path, frame)
        # print(f"Key frame {frame_count} saved at: {image_save_path}")
        temp_path = f"/home/janaghan/ISL_Mod/new1_frame.jpg"
        cv2.imwrite(temp_path, frame)
        return frame_count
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
 
 
        # Get predictions from the maximum value
        # _, predicted = torch.max(outputs.data, 1)
        # print(predicted)
        # Iterate through the batch and associate each input with its prediction
        # for img, pred in zip(images, outputs):
        #     # Store input and prediction in the dictionary
        #     # If you want to store the raw image tensor, do so directly:
        #     predictions_dict[img.cpu()] = pred  # Store input tensor and predicted label
 
        #     # If you prefer to store a simpler reference (e.g., index or image number), use:
        #     # predictions_dict[f"input_{total}"] = pred.cpu().item()  # Use a custom key instead of the raw image
 
        # # Update total number of processed images
        # total += images.size(0)
 
    # Now `predictions_dict` contains all the inputs and their corresponding predictions
    # print(len(predictions_dict))
        
    # print(f"Total predictions made: {total}")
    # return predictions_dict
    return predictions_list




class FeedforwardNeuralNetModelLeftHand(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, dropout_prob=0.5):
        super(FeedforwardNeuralNetModelLeftHand, self).__init__()
        
        self.fc_layers = nn.ModuleList()
        self.relu_layers = nn.ModuleList()
        self.dropout_layers = nn.ModuleList()
 
        self.hidden_dims = hidden_dims
        # print("input_dim",input_dim)
 
        self.fc_layers.append(nn.Linear(input_dim, hidden_dims[0]))
        self.relu_layers.append(nn.ReLU())
        self.dropout_layers.append(nn.Dropout(p=dropout_prob))
 
        for i in range(1, len(hidden_dims)):
            self.fc_layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))
            self.relu_layers.append(nn.ReLU())
            self.dropout_layers.append(nn.Dropout(p=dropout_prob))
 
        self.output_layer = nn.Linear(hidden_dims[-1], output_dim)
 
        self.apply(self.initialize_weights)
 
    def forward(self, x):
        for fc, relu, dropout in zip(self.fc_layers, self.relu_layers, self.dropout_layers):
            x = fc(x)
            x = relu(x)
            x = dropout(x)

        x = self.output_layer(x)
        return x

    #     predicted_labels = torch.argmax(x, dim=1)
    #     # print("Predicted Labels:", predicted_labels)
    #     # predicted_labels=predicted_labels.tolist()

    #     return  x # optionally also return predicted_labels if needed


 
    def initialize_weights(self, layer):
        if isinstance(layer, nn.Linear):
            torch.nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)
 
 
 
class Vector_models():
    def __init__(self,shift_orgin):
        
        self.config = read_config('config_dis.yaml')
        self.shift_orgin = shift_orgin
        # self.img_height, self.img_width, self.img_depth = 256,256,256
        self.img_height, self.img_width, self.img_depth = 960,540,256
        # Check if GPU is available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
 
        # Load config
        # config = read_config('config.yaml')
        # input_dim = config['inference']["input_dim"]
        # hidden_dim = config['inference']["hidden_dim"]
 
        if shift_orgin:
 
            self.models = {}
            self.model_configs = {
                "right_fingertips_orientation": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/right_fingertips_orientation.h5",
                "right_finger_closeness_to_face": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/right_finger_closeness_to_face.h5",
                "right_fingers_joined": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/right_fingers_joined.h5",
                "right_palm_position": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/right_palm_position.h5",
                "right_elbow_orientation": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/right_elbow_orientation.h5",
                "right_hand_position_along_body": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/right_hand_position_along_body.h5",
                "right_forearm_orientation": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/right_forearm_orientation.h5",
                "right_arm_folded": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_shifted_origin/right_arm_folded.h5",
                "hands_involved": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/hands_involved.h5",
                "joined_hand_orientation": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/joined_hand_orientation.h5",
                "relative_hand_height": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/relative_hand_height.h5",
                "hand_synchronization": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_shifted_origin/hand_synchronization.h5",
                "left_arm_folded": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/left_arm_folded.h5",
                "left_forearm_orientation": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/left_forearm_orientation.h5",
                "left_elbow_orientation": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/left_elbow_orientation.h5",
                "left_hand_position_along_body": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/left_hand_position_along_body.h5",
                "left_fingertips_orientation": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/left_fingertips_orientation.h5",
                "left_palm_position": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/left_palm_position.h5",
                "left_fingers_joined": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/left_fingers_joined.h5",
                "left_fingers_closeness_to_face": "/4TBHD/ISL/CodeBase/Model_Dir/vector_models/54keypoints_shifted_origin/left_fingers_closeness_to_face.h5",
            }
 
        else:
            ###################################last layer 128 ##########################
            self.models = {}
            # self.model_configs = {
            #     "right_fingertips_orientation": "/4TBHD/Janaghan/normalized/right_hand/right_fingertips_orientation.h5",
            #     "right_finger_closeness_to_face": "/4TBHD/Janaghan/normalized/right_hand/right_finger_closeness_to_face.h5",
            #     "right_fingers_joined": "/4TBHD/Janaghan/normalized/right_hand/right_fingers_joined.h5",
            #     "right_palm_position": "/4TBHD/Janaghan/normalized/right_hand/right_palm_position.h5",
            #     "right_elbow_orientation": "/4TBHD/Janaghan/normalized/right_hand/right_elbow_orientation.h5",
            #     "right_hand_position_along_body": "/4TBHD/Janaghan/normalized/right_hand/right_hand_position_along_body.h5",
            #     "right_forearm_orientation": "/4TBHD/Janaghan/normalized/right_hand/right_forearm_orientation.h5",
            #     "right_arm_folded": "/4TBHD/Janaghan/normalized/right_hand/right_arm_folded.h5",
            #     "hands_involved": "/4TBHD/Janaghan/normalized/two_hands/hands_involved.h5",
            #     "joined_hand_orientation": "/4TBHD/Janaghan/normalized/two_hands/joined_hand_orientation.h5",
            #     "relative_hand_height": "/4TBHD/Janaghan/normalized/two_hands/relative_hand_height.h5",
            #     "hand_synchronization": "/4TBHD/Janaghan/normalized/two_hands/hand_synchronization.h5",
            #     "left_arm_folded": "/4TBHD/Janaghan/normalized/left_hand/left_arm_folded.h5",
            #     "left_forearm_orientation": "/4TBHD/Janaghan/normalized/left_hand/left_forearm_orientation.h5",
            #     "left_elbow_orientation": "/4TBHD/Janaghan/normalized/left_hand/left_elbow_orientation.h5",
            #     "left_hand_position_along_body": "/4TBHD/Janaghan/normalized/left_hand/left_hand_position_along_body.h5",
            #     "left_fingertips_orientation": "/4TBHD/Janaghan/normalized/left_hand/left_fingertips_orientation.h5",
            #     "left_palm_position": "/4TBHD/Janaghan/normalized/left_hand/left_palm_position.h5",
            #     "left_fingers_joined": "/4TBHD/Janaghan/normalized/left_hand/left_fingers_joined.h5",
            #     "left_fingers_closeness_to_face": "/4TBHD/Janaghan/normalized/left_hand/left_fingers_closeness_to_face.h5",
            # }
            # Define model configurations
            ############################################2300 emeddings ###################################
            # self.model_configs = {
            #     "right_fingertips_orientation": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/right_fingertips_orientation.h5",
            #     "right_finger_closeness_to_face": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/right_finger_closeness_to_face.h5",
            #     "right_fingers_joined": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/right_fingers_joined.h5",
            #     "right_palm_position": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/right_palm_position.h5",
            #     "right_elbow_orientation": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/right_elbow_orientation.h5",
            #     "right_hand_position_along_body": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/right_hand_position_along_body.h5",
            #     "right_forearm_orientation": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/right_forearm_orientation.h5",
            #     "right_arm_folded": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/right_arm_folded.h5",
            #     "hands_involved": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/hands_involved.h5",
            #     "joined_hand_orientation": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/joined_hand_orientation.h5",
            #     "relative_hand_height": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/relative_hand_height.h5",
            #     "hand_synchronization": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/hand_synchronization.h5",
            #     "left_arm_folded": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/left_arm_folded.h5",
            #     "left_forearm_orientation": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/left_forearm_orientation.h5",
            #     "left_elbow_orientation": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/left_elbow_orientation.h5",
            #     "left_hand_position_along_body": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/left_hand_position_along_body.h5",
            #     "left_fingertips_orientation": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/left_fingertips_orientation.h5",
            #     "left_palm_position": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/left_palm_position.h5",
            #     "left_fingers_joined": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/left_fingers_joined.h5",
            #     "left_fingers_closeness_to_face": "/4TBHD/ISL/CodeBase/tmp_model_dir/54_without_shifted_origin/left_fingers_closeness_to_face.h5",
            # }
 
            #############################################2176 embeddings ##############################
            # self.model_configs = {
            #     "right_fingertips_orientation": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/right_fingertips_orientation.h5",
            #     "right_finger_closeness_to_face": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/right_finger_closeness_to_face.h5",
            #     "right_fingers_joined": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/right_fingers_joined.h5",
            #     "right_palm_position": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/right_palm_position.h5",
            #     "right_elbow_orientation": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/right_elbow_orientation.h5",
            #     "right_hand_position_along_body": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/right_hand_position_along_body.h5",
            #     "right_forearm_orientation": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/right_forearm_orientation.h5",
            #     "right_arm_folded": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/right_arm_folded.h5",
            #     "hands_involved": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/hands_involved.h5",
            #     "joined_hand_orientation": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/joined_hand_orientation.h5",
            #     "relative_hand_height": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/relative_hand_height.h5",
            #     "hand_synchronization": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/hand_synchronization.h5",
            #     "left_arm_folded": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/left_arm_folded.h5",
            #     "left_forearm_orientation": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/left_forearm_orientation.h5",
            #     "left_elbow_orientation": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/left_elbow_orientation.h5",
            #     "left_hand_position_along_body": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/left_hand_position_along_body.h5",
            #     "left_fingertips_orientation": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/left_fingertips_orientation.h5",
            #     "left_palm_position": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/left_palm_position.h5",
            #     "left_fingers_joined": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/left_fingers_joined.h5",
            #     "left_finger_closeness_to_face": "/4TBHD/Janaghan/normalized/logic_hands_540_none_lowdim_saved_model/left_finger_closeness_to_face.h5",
            # }

        ########################## no width and height #################################33
        self.model_configs = {
                "right_fingertips_orientation": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/right_fingertips_orientation.h5",
                "right_finger_closeness_to_face": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/right_finger_closeness_to_face.h5",
                "right_fingers_joined": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/right_fingers_joined.h5",
                "right_palm_position": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/right_palm_position.h5",
                "right_elbow_orientation": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/right_elbow_orientation.h5",
                "right_hand_position_along_body": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/right_hand_position_along_body.h5",
                "right_forearm_orientation": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/right_forearm_orientation.h5",
                "right_arm_folded": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/right_arm_folded.h5",
                "hands_involved": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/hands_involved.h5",
                "joined_hand_orientation": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/joined_hand_orientation.h5",
                "relative_hand_height": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/relative_hand_height.h5",
                "hand_synchronization": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/hand_synchronization.h5",
                "left_arm_folded": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/left_arm_folded.h5",
                "left_forearm_orientation": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/left_forearm_orientation.h5",
                "left_elbow_orientation": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/left_elbow_orientation.h5",
                "left_hand_position_along_body": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/left_hand_position_along_body.h5",
                "left_fingertips_orientation": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/left_fingertips_orientation.h5",
                "left_palm_position": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/left_palm_position.h5",
                "left_fingers_joined": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/left_fingers_joined.h5",
                "left_finger_closeness_to_face": "/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/left_finger_closeness_to_face.h5",
            }

        # Define models for each key in model_configs
        for model_name, path in self.model_configs.items():
            print(model_name)
            input_dim = self.config['input_dim_mapping'][model_name]
            output_dim = self.config['output_dim_mapping'][model_name]
            hidden_dim_key = self.config['hidden_dim_mapping'][model_name]
 
            # Initialize the model and load the state dictionary
            if model_name.split('_')[0] == 'right':
                # model = FeedforwardNeuralNetModel(input_dim, hidden_dim_key, output_dim).to(device)
                model = FeedforwardNeuralNetModelLeftHand(input_dim, hidden_dim_key, output_dim).to(device)  # For Shifted Orgin
                model.load_state_dict(torch.load(path, map_location=device))
         # Use a batch or a sample from dataset
                # print("input_dim being used:", input_dim)
        

            else:
                model = FeedforwardNeuralNetModelLeftHand(input_dim  , hidden_dim_key, output_dim).to(device)
                model.load_state_dict(torch.load(path, map_location=device))


            
            # Store model in the dictionary for later use
            self.models[model_name] = model
            print("----models loaded------")
    
    def model_predict(self, model_name, test_loader):
        print("Predicting using model:", model_name)
        # Ensure the model is in evaluation mode (no dropout, batchnorm etc.)
        model = self.models[model_name]
        model.to(device)
        model.eval()
        # print("model",model)
        # predictions_dict = model_prediction(model,test_loader)
        predictions_list =  model_prediction(model,test_loader)
        # print("predictions_dict", predictions_dict)
        # predictions_list = list(predictions_dict.values())
        # print("predictions_list",predictions_dict.values())
        return predictions_list
    
    def preprocess_elbow_orientation(self, selected_feature_list):
        processed_input = []
        for selected_keypoints in selected_feature_list:
            # if np.max(selected_keypoints) <= 1.0:
            # selected_keypoints[:, 0] *= self.img_width
            # selected_keypoints[:, 1] *= self.img_height

            # points_px = selected_keypoints.astype(int)
            points_px = selected_keypoints
            pt15, pt17 = points_px

            dx = pt15[0] - pt17[0]
            dy = -(pt15[1] - pt17[1])  # flip sign
            angle = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
            processed_input.append(angle)
        return processed_input

    def preprocess_hand_position_along_body(self, selected_feature_list):
        processed_input = []
        for selected_keypoints in selected_feature_list:
            points = selected_keypoints[0:4]
            points_finger = selected_keypoints[4:20]
            # points[:, 0] *= self.img_width
            # points[:, 1] *= self.img_height
            # points_px = points.astype(int)
            points_px = points

            # points_finger[:, 0] *= self.img_width
            # points_finger[:, 1]  *= self.img_height
            # points_fing = points_finger.astype(int)

            points_fing = points_finger

            # Assign to named variables for left hand
            forehead,chin,left_shoulder, left_hip = points_px
            # points_fing = points_fing[:, :2] 
            zero_rows = np.all(points_fing == 0, axis=1)
            if np.sum(zero_rows) >= 1:
                # label = "none"
                input_arr= [0, 0, 0, 0, 0]
            elif np.all(chin[:2]) ==0:
                input_arr = [1, 0, 0, 0, 0]
            else:

                # Find lowest finger along Y axis
                min_index = np.argmin(points_fing[:2, 1])
                fingers = points_fing[min_index]
                
                # For left hand
                diff_1 = left_hip[1] - left_shoulder[1]
                diff_2 = fingers[1] - left_shoulder[1]
                distance = diff_2 / diff_1
                input_arr = [int(fingers[1] < chin[1]), int(chin[1]< fingers[1] < left_shoulder[1]),int(0<=distance <= 0.55),
                        int(0.55<=distance <= 0.95), int(distance > 0.95)]
            processed_input.append(input_arr)
        return processed_input

    def preprocess_fingers_joined(self, selected_feature_list):
        processed_input = []
        for keypoints in selected_feature_list:
            # continue

            # keypoints[:, 0] *= self.img_width
            # keypoints[:, 1] *= self.img_height
            # keypoints[:, 2] *= self.img_depth
            # keypoints = keypoints.astype(int)
            index_tip = keypoints[0]  
            ring_fing = keypoints[1] 

            if np.all(index_tip[:2] != 0) and np.all(ring_fing[:2] != 0):
                dx, dy, dz = ring_fing - index_tip
                distance = np.linalg.norm([dx, dy, dz])
                orientation = "horizontal" if abs(dx) > abs(dy) else "vertical"
                orientation_1 = 0 if orientation == "horizontal" else 1
                input_arr = [orientation_1, dx, dy, dz]
            else:
                input_arr = [2, 0, 0, 0]
            processed_input.append(input_arr)
        return processed_input

    def preprocess_palm_position(self, selected_feature_list):
        processed_input = []
        for keypoints in selected_feature_list:
            selected_indices = [0, 1, 2]
            selected_points = keypoints[selected_indices]

            # if np.max(selected_points) <= 1.0:
            #     selected_points[:, 0] *= self.img_width
            #     selected_points[:, 1] *= self.img_height

            # points_px = selected_points.astype(int)
            points_px = selected_points
            pt18, pt24, pt35 = points_px

            # Calculate angles
            dx = pt35[0] - pt18[0]
            dy = -(pt35[1] - pt18[1])
            distance = np.linalg.norm([dx, dy])
            litt_fing = (np.degrees(np.arctan2(dy, dx)) + 360) % 360

            dx1 = pt24[0] - pt18[0]
            dy1 = -(pt24[1] - pt18[1])
            distance1 = np.linalg.norm([dx1, dy1])
            thumb = (np.degrees(np.arctan2(dy1, dx1)) + 360) % 360

            dx2  = pt35[0] - pt24[0]
            dy2 =pt35[1] - pt24[1]
            distance = np.linalg.norm([dx2, dy2])
            orientation = "horizontal" if abs(dx2) > abs(dy2) else "vertical"
            # keypoint_input = [round(thumb, 2),round(distance1,2), round(litt_fing, 2), round(distance,2)]
            if np.all(pt35[:2])!=0 and np.all(pt24[:2])!=0:
                keypoint_input = [round(thumb, 2), round(litt_fing, 2)]
                processed_input.append(keypoint_input)
            else:
                processed_input.append([0,0])

        return processed_input

    def preprocess_arm_folded(self, selected_feature_list):
        preprocessed_input = []
        def calculate_angle(a, b, c):
            a, b, c = np.array(a), np.array(b), np.array(c)
            ba, bc = a - b, c - b
            cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba)*np.linalg.norm(bc) + 1e-8)
            return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
        for keypoint in selected_feature_list:
            # print("keypoints", keypoint)
            FOLD_THRESH    = 40   # ≤ this ⇒ folded
            STRETCH_THRESH = 160  # ≥ this ⇒ stretched
            
            
            shoulder = keypoint[0][:2]
            elbow    = keypoint[1][:2]
            wrist    = keypoint[2][:2]

            # shoulder *= [self.img_width, self.img_height]
            # elbow    *= [self.img_width, self.img_height]
            # wrist    *= [self.img_width, self.img_height]

            angle = calculate_angle(shoulder, elbow, wrist)
            # print("angle",angle)
            preprocessed_input.append(angle)
            # print("preprocessed_input",preprocessed_input)
        return preprocessed_input
    
    def preprocess_forearm_orientation(self, selected_feature_list):
        preprocessed_input = []
        for keypoint in selected_feature_list:
            ex, ey = keypoint[0][:2]
            wx, wy = keypoint[1][:2]
            dx    = wx - ex
            dy    = ey - wy
            angle = math.degrees(math.atan2(dy, dx)) % 360
            preprocessed_input.append(angle)
        # print(preprocessed_input)
        return preprocessed_input
    def preprocess_finger_closeness_to_face(self, selected_keypoints):
        preprocessed_input =[]
        TIP_JOINT_MAP = {
            'thumb':  (1, 0),   # (tip_idx, mcp_idx)
            'index':  (3, 2),   # (tip, pip)
            'middle': (5, 4),
            'ring':   (7, 6),
            'pinky':  (9, 8),
        }

        FEATURE_SEEDS = {
            'nose':     [0],
            'lips':     [1],
            'eyes':     [2, 5, 11, 9],
            'ears':     [4, 13],
            'cheeks':   [8, 12],
            'chin':     [7],
            'forehead': [3, 6, 10]
        }

        SEED_TO_FEATURE = {idx: feat for feat, idxs in FEATURE_SEEDS.items() for idx in idxs}

        def find_best_with_hair(seed_pts, fingertips, face_width,
                                hair_frac=0.10, cutoff_frac=0.5):
            f_idxs = FEATURE_SEEDS['forehead']
            forehead_ymin = min(seed_pts[i][1] for i in f_idxs)
            cutoff = face_width * cutoff_frac

            best = {'feat': 'None', 'finger': None, 'pt': None, 'dist': None}
            for fname, (fx, fy) in fingertips.items():
                # Find nearest facial feature seed
                s_best, d_seed = min(
                    seed_pts.items(),
                    key=lambda kv: np.hypot(fx - kv[1][0], fy - kv[1][1])
                )
                d_seed = float(np.hypot(fx - seed_pts[s_best][0], fy - seed_pts[s_best][1]))
                feat_seed = SEED_TO_FEATURE[s_best]

                # If fingertip is above forehead, maybe it's pointing at hair
                d_hair = (forehead_ymin - fy) if fy < forehead_ymin else None

                if d_hair is not None and d_hair < d_seed:
                    feat, dist = 'hair', d_hair
                else:
                    feat, dist = feat_seed, d_seed

                # Apply cutoff to keep only valid close distances
                if dist <= cutoff and (best['dist'] is None or dist < best['dist']):
                    best.update(feat=feat, finger=fname, pt=(fx, fy), dist=dist)

            if best['feat'] == 'None':
                return [('None', None, None, None)]
            return [(best['feat'], best['finger'], best['pt'], best['dist'])]

        def get_dominant_finger(hands):
            def openness(px):
                d = {}
                for fname, (tip_i, joint_i) in TIP_JOINT_MAP.items():
                    tip = px[tip_i]
                    jnt = px[joint_i]
                    d[fname] = (np.hypot(tip[0] - jnt[0], tip[1] - jnt[1]), tip)
                return d

            best = {'finger': None, 'dist': -1.0, 'pt': None}
            ro = openness(hands)
            rf, (rd, rpt) = max(ro.items(), key=lambda kv: kv[1][0])
            best.update(finger=rf, dist=rd, pt=rpt)

            if not best['finger']:
                return {}
            return {best['finger']: best['pt']}


        # keypoints = np.array(keypoints)  # Ensure keypoints is a NumPy array
        # print(f"[DEBUG] keypoints shape: {keypoints.shape}")

        # Convert normalized keypoints to image-space pixels
        # face_px = [(int(x * self.img_width), int(y * self.img_height)) for x, y , z in keypoints[0:14]]
        for keypoints in selected_keypoints:
            face_px = []
            for point in keypoints[0:14]:
                # print("point", point.shape)
                x, y, z = point
            #     face_px.append((int(x * self.img_width), int(y * self.img_height)))
            # hands = [(int(x * self.img_width), int(y * self.img_height)) for x, y , z in keypoints[14:24]]
                face_px.append((x , y))
            hands = [(x , y ) for x, y , z in keypoints[14:24]]
        
        
            # Create seed point dictionary for face (index: (x, y))
            seed_pts = {i: face_px[i] for i in range(len(face_px))}

            # Estimate face width
            xs = [pt[0] for pt in seed_pts.values()]
            face_width = max(xs) - min(xs)

            # Find the most "open" finger (dominant finger)
            dom = get_dominant_finger(hands)

            # Match dominant finger to closest facial feature (or hair)
            matches = find_best_with_hair(seed_pts, dom, face_width)

            FEATURE_LIST = ['hair', 'forehead', 'eyes', 'nose', 'ears', 'lips', 'cheeks', 'chin', 'None']
            feature, finger, pt, _ = matches[0]
            label = [1 if feat == feature else 0 for feat in FEATURE_LIST]
            preprocessed_input.append(label)

        return preprocessed_input


    def preprocess_fingertips_orientation(self, selected_feature_list):
        processed_input = []
        FINGER_LANDMARKS = {
            'thumb': (1, 2, 3),
            'index': (4, 5, 6),
            'middle': (7, 8, 9),
            'ring': (10, 11, 12),
            'pinky': (13, 14, 15)
        }
        # Thresholds for angle-based categorization
        CLOSED_ANGLE_THRESH = 90.0        # angle <=90° -> closed
        PARTIAL_ANGLE_THRESH = 160.0      # 90°< angle <=160° -> partially open; >160° -> open

        # Threshold for thumb-tip closeness in normalized coordinates
        THUMB_CLOSE_THRESHOLD = 0.03      # normalized distance override for thumb closed

        def compute_signed_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
            """
            Compute the angle at point b between vectors ba and bc.
            """
            ba = a - b
            bc = c - b
            denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
            cos_theta = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
            return np.degrees(np.arccos(cos_theta))

        def get_finger_angles(landmarks: list) -> list[float]:
            """Return angles for [thumb,index,middle,ring,pinky] in degrees."""
            order = ['thumb', 'index', 'middle', 'ring', 'pinky']
            # print("landmarks[FINGER_LANDMARKS[f][0]",landmarks[FINGER_LANDMARKS["thumb"][2]])
            # print("landmarks[FINGER_LANDMARKS[f][0]",landmarks[FINGER_LANDMARKS["index"][2]])
            # print("landmarks[FINGER_LANDMARKS[f][0]",landmarks[FINGER_LANDMARKS["middle"][2]])
            # print("landmarks[FINGER_LANDMARKS[f][0]",landmarks[FINGER_LANDMARKS["ring"][2]])
            # print("landmarks[FINGER_LANDMARKS[f][0]",landmarks[FINGER_LANDMARKS["pinky"][2]])
            return [round(compute_signed_angle(
                            np.array(landmarks[FINGER_LANDMARKS[f][0]][:2]),
                            np.array(landmarks[FINGER_LANDMARKS[f][1]][:2]),
                            np.array(landmarks[FINGER_LANDMARKS[f][2]][:2])), 2)
                    for f in order]

        for keypoints in selected_feature_list:
            hand = keypoints[0:16] 
            landmarks = [tuple(pt) for pt in hand]
            if all(x == 0.0 and y == 0.0 for x, y, *_ in landmarks):
                processed_input.append([0,0,0,0,0])
            else:    
                angles = get_finger_angles(landmarks)
                processed_input.append(angles)
        return processed_input

    def preprocess_hand_synchronization(self, selected_keypoints):

        processed_input =[]
        
        for keypoints in selected_keypoints:
            # selected_indices = [1, 2, 3, 4, 6, 7, 8, 9, 0, 5]
            selected_indices = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            data = keypoints[selected_indices]
            # data[:, 0] *= self.img_width
            # data[:, 1] *= self.img_height
            # point_px = data.astype(int)

            selected_indexies_1 = list(range(0,5))
            selected_indexies_2 = list(range(5,10))

            point_1 = data[selected_indexies_1]
            point_2 = data[selected_indexies_2]

            pt25, pt28, pt31, pt34, pt37,= point_1
            pt41, pt44, pt47, pt50, pt53 = point_2

            # Count how many points are all-zero (assumes zero means [0, 0] or [0.0, 0.0])
            # zero_count = sum(np.all(pt[:2] == 0) for pt in point_px)
            d1 = (abs(pt25[1] - pt41[1]))
            d2 = (abs(pt28[1] - pt44[1]))
            d3 = (abs(pt31[1] - pt47[1]))
            d4 = (abs(pt34[1] - pt50[1]))
            d5 = (abs(pt37[1] - pt53[1]))

            # Proceed only if 0 or 1 zero points
            # if zero_count <= 1: 
            if np.all(point_1) != 0  and np.all(point_2 )!=0 :
                # processed_input.append([d1, d2, d3, d4, d5])
                processed_input.append([round(d1,4), round(d2,4), round(d3,4), round(d4,4),round(d5,4)])
            elif np.all(point_1) != 0  or np.all(point_2 )!=0 :
                processed_input.append([round(d1,4), round(d2,4), round(d3,4), round(d4,4),round(d5,4)])
            else:
                processed_input.append([0, 0, 0, 0, 0])

        return processed_input
    
    def preprocess_joined_hand_orientation(self, selected_keypoints):
        selected_indices = list(range(0, 16))     
        selected_indices1 = list(range(16, 32))  
        processed_input = []
        # min_dist = float('inf')

        for keypoints in selected_keypoints:
            # Ensure keypoints is valid
        
            points_1 = keypoints[selected_indices]
            points_2 = keypoints[selected_indices1]

            # points_1[:, 0] *= self.img_width
            # points_1[:, 1] *= self.img_height
            # points_2[:, 0] *= self.img_width
            # points_2[:, 1] *= self.img_height

            # points_1 = points_1.astype(int)
            # points_2 = points_2.astype(int)

            # Minimum non-zero distance between valid pairs
            min_dist = 0.0
            for i, pt1 in enumerate(points_1):
                for j, pt2 in enumerate(points_2):
                    if np.all(pt1 == 0) or np.all(pt2 == 0):
                        continue  # Skip invalid points

                    # Compute Euclidean distance
                    dist = np.linalg.norm(np.array(pt1) - np.array(pt2))

            # for pt1, pt2 in zip(points_1, points_2):
            #     if np.all(pt1[:2] == 0) or np.all(pt2[:2] == 0):
            #         continue  # skip invalid/missing keypoints
            #     dist = np.linalg.norm(pt1 - pt2)
                    if 0 < dist < min_dist:
                        min_dist = dist

            # if min_dist == float('inf') or min_dist == 0:
            #     min_dist = 0.0

            if min_dist != 0.0 :
                
                selected = [12, 28, 6, 15, 22, 31]  # keypoint indices
                point = keypoints[selected]

                # point[:, 0] *= self.img_width
                # point[:, 1] *= self.img_height
                # point = point.astype(int)

                # Defensive: if any keypoint is missing, use zeros
                pt34, pt50, pt28, pt37, pt44, pt53 = point

                dx = pt28[0] - pt37[0]
                dy = pt28[1] - pt37[1]
                dx1 = pt44[0] - pt53[0]
                dy1 = pt44[1] - pt53[1]
                x = pt34[0] - pt50[0]

                processed_input.append([round(min_dist, 4), round(dx,4), round(dy, 4), round(dx1, 4), round(dy1,4),round(x,4)])
            else:
                processed_input.append([0.0, 0, 0, 0, 0, 0])

        # print("processed_input", processed_input)
        return processed_input

    def preprocess_relative_hand_height(self, selected_keypoints):
        processed_input =[]
        for keypoints in selected_keypoints:
            selected_indices = [0, 1, 2, 3]

            data = keypoints[selected_indices]
            # data[:, 0] *= self.img_width
            # data[:, 1] *= self.img_height
            # point_px = data.astype(int)
            point_px = data
            pt20, pt21, pt22, pt38 = point_px

            pt22_valid = not np.all(pt22[:2] == 0)
            pt38_valid = not np.all(pt38[:2] == 0)
            if pt22_valid and pt38_valid:
                d1 = pt21[1] - pt38[1]
                d2 = pt20[1] - pt22[1]
                d3 = pt22[1] - pt38[1]
                processed_input.append([round(d1, 4), round(d2, 4), round(d3, 4)])
            else:
                processed_input.append([0, 0, 0])
        return processed_input

    def preprocess_hands_involved(self, selected_keypoints):
        processed_input =[]
        for keypoints in selected_keypoints:
            selected_indexies = [0, 1, 2, 3]
            data = keypoints[selected_indexies]
            # data[:, 0] *= self.img_width
            # data[:, 1] *= self.img_height
            # point_px = data.astype(int)
            point_px = data
            pt20, pt21, pt22, pt38 = point_px
            processed_input.append([int(pt20[1] > pt22[1] and pt22[1] != 0),int(pt21[1] > pt38[1] and pt38[1] != 0)])
        return processed_input

    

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
    print("selected_feature_list---",len(selected_feature_list))
    prepro_name = file_name.replace("right_", "").replace("left_", "")
    method_name = f"preprocess_{prepro_name}"
    print("method_name", method_name)
    method = getattr(init_vector_models, method_name, None)
    if callable(method):
        # selected_feature_list.append(method(feature[selected_features]))
        method_result = method(selected_feature_list)
        # selected_feature_list.append(method_result)
        print("method_result_0",len(method_result))
        
        print("----------sucessss------------------",len(method_result))
    else:
        raise ValueError(f"Method {method_name} not found in Vector_models class.")
        
    selected_feature_np = np.array(method_result)
    print("method_result",len(method_result))
    print("selected_feature_np", len(selected_feature_np))
    selected_feature_flat = selected_feature_np.reshape(len(selected_feature_np),-1)
    print("selected_feature_flat", selected_feature_flat.shape)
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
    #     print(" prediction_list is completely empty.")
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
        #     print(f" Skipping key {key} — not enough predictions left.")
        #     continue
        reconstructed_dict[key] = prediction_list[index:index + sublist_length]
        if len(prediction_list[index:index + sublist_length]) < sublist_length:
            print(f" Skipping key {key} — not enough predictions left.")
        predicted_chunk = prediction_list[index:index + sublist_length]
        # print(f"\nKey: {key}")
        # print(f"Expected length: {sublist_length}")
        # print(f"Actual prediction chunk length: {len(predicted_chunk)}")
        index += sublist_length  # Move index forward by the length of the current list
 
    return reconstructed_dict

def construct_seq_dictionary(config,classification_dict,dataset_size,shift_orgin,save_path = 'seq_ip_data.pkl'):
    print("Constructing sequence dictionary...--------------------------------------------")
    start_time = time.time()
    init_vector_models = Vector_models(shift_orgin)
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
            print(f"Layer: {key}, Has video '{vid}':", vid in results_dict[key])

            # Get the list of values for the current key and video
            values = results_dict[key][vid]
            # print(" Shape:", len(results_dict[key][vid]))
            # print("values",values)
            # print("values",len(values))
            # print("value 1", len(values[0]))
            # break
        # break
            combined_vector.append(values)
            # if isinstance(values, list) and all(isinstance(v, (list, tuple)) for v in values):
            #     combined_vector.append(values)
            #     print(f"valid--------------------: {values}")
            # else:
            #     print(f"Invalid values shape-----------: {values}")
            # print("combined_vector",combined_vector)
            # combined_vector.extend(values)
        # print(len(combined_vector))
 
        # Transpose the combined lists to pair elements across keys
        # paired_vector = list(zip(*combined_vector))  
        # Filter out empty layers
        # valid_vectors = [torch.tensor(v) for v in combined_vector if len(v) > 0]

        # if valid_vectors:
        #     paired_vector = torch.cat(valid_vectors, dim=0)  # final shape: (sum of all dims,)
        # else:
        #     paired_vector = torch.tensor([])
        # print(len(paired_vector))
        # print(len(paired_vector[0][0]))
        # print(len(paired_vector[0][2]))
        # print(len(paired_vector[0][3]))
        # print(len(paired_vector[0][5]))
        # print(len(paired_vector[0][10]))
        # for idx, items in enumerate(zip(*combined_vector)):
        #     print(f"[DEBUG] items[{idx}] = {items}")
        #     for i, element in enumerate(items):
        #         if not hasattr(element, '__iter__') or isinstance(element, float):
        #             print(f"  ⚠️ Non-iterable at items[{idx}][{i}]: {element} (type: {type(element)})")

    
        paired_vector = [tuple(chain(*items)) for items in zip(*combined_vector)]  # last layer output 
        
        # print(len(paired_vector))
        # print(len(paired_vector[0]))
        # print(len(paired_vector[2]))
        # print(len(paired_vector[3]))
        # print(len(paired_vector[5]))
        # print(len(paired_vector[10]))
        # break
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
 
    labels = []
    vid_name = []
    for vid in classification_dict.keys():
        # labels.append(vid.split("_")[0])
        labels.append(vid.split("_")[1])   # Later Kindly change to 1  ##### Remember ########################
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
 
        with open(save_path, 'wb') as f:
            pickle.dump(seq_ip_data, f)
    else:
 
        with open(save_path, 'wb') as f:
            pickle.dump(seq_ip_data, f)
    end_time = time.time()
    print(f"Execution Time: {end_time - start_time} seconds")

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
        # frame = cv2.resize(frame, (512, 256))
        # if frame_count >= key_frames[0] and frame_count <= key_frames[-1]:

        # Instead of saving , directly giving to extract npy function
        # embed_img = np.array(embed_model.extract_hand_embedding(frame))
        # print("-----",embed_img)
        frame_no = extract_npy_files(config,frame,npy_save_dir,embed_model,frame_count,holistic_model,hands_model)
        
        if frame_no:
            with lock:
                if video_name not in npy_dict:
                    npy_dict[video_name] = []
                    # empty_embedding_dict[video_name] = []
                npy_dict[video_name].append(f'{npy_save_dir}/{frame_no}.npy')
                ######### img embedding code seperately  #############
                # print(f'embed-----------{empty_embedding_dict.keys()}')
                # print(f'npy-----------{npy_dict.keys()}')
                # empty_embedding_dict[video_name].append(f'{embed_save_dir}/{frame_no}.npy')

        # if frame_count > key_frames[-1]:
        #     break
        frame_count += 1

    # Release the video capture object
    cap.release()

def process_video(video_path, config, npy_base_dir, embed_base_dir, npy_dict,empty_embedding_dict, lock,holistic_model,hands_model,embed_model):
    """Process a single video: extract frames, generate npy files, and update the dictionary."""
    video_name = os.path.basename(video_path).split('.')[0].lower()
    # unique_tmp_dir = os.path.join(frame_tmp_base_dir, video_name)
    # os.makedirs(unique_tmp_dir, exist_ok=True)
    print("video_name", video_name)
        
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
    print("----------constructing npy dictionary blah blahhhhhhh-------------------------")
    npy_dict = defaultdict(list)
    lock = Lock()
    empty_embedding_dict = {key: None for key in npy_dict}
    # print(f"empty_embedding_dict")

    holistic_model = mp.solutions.holistic.Holistic(
        min_detection_confidence=0.2, min_tracking_confidence=0.2
    )
    # hands_model = mp.solutions.hands.Hands(
    #     min_detection_confidence=0.2, min_tracking_confidence=0.2 
    # )
    hands_model = mp.solutions.hands.Hands(
        min_detection_confidence=0.2, min_tracking_confidence=0.2,static_image_mode=True,
        max_num_hands=2,
        model_complexity=1
    )
    # embed_model = Embedding_Model()
    embed_model =0
    embed_base_dir = 0
    # video_paths = [
    #     os.path.join(test_data_path, folders, video)
    #     # for Signers in os.listdir(test_data_path)
    #     for folders in os.listdir(os.path.join(test_data_path))  # Replace with actual folder logic if needed
    #     for video in os.listdir(os.path.join(test_data_path, folders))
    # ]
    # print(video_paths)
    file_path = test_data_path
    with open(file_path, 'r') as f:
        video_paths = [line.strip() for line in f.readlines() if line.strip()]
        print(video_paths)
    
    with ThreadPoolExecutor(max_workers=1) as executor:
        futures = [
            executor.submit(process_video, video_path, config, npy_base_dir, embed_base_dir, npy_dict,empty_embedding_dict, lock,holistic_model,hands_model,embed_model)
            for video_path in video_paths
        ]
        for future in as_completed(futures):
            future.result()  # Wait for all threads to complete
    
    with open(npy_pickle_path, 'wb') as f:
        pickle.dump(dict(npy_dict), f)

    print("----------the npy dictionary is constructed-----------")



def balance_classes(df, target_column):
    # Determine the maximum count of samples in any class
    max_count = 10

    # Resample each class to the max_count
    balanced_dfs = []
    for label, group in df.groupby(target_column):
        if len(group) < max_count:
            # Upsample
            balanced_group = resample(group, replace=True, n_samples=max_count, random_state=42)
        else:
            # Downsample
            balanced_group = group.sample(n=max_count, random_state=42)
        balanced_dfs.append(balanced_group)

    # Combine balanced dataframes
    balanced_df = pd.concat(balanced_dfs).reset_index(drop=True)
    return balanced_df


def crop_frame_for_processing(frame, predefined_width=1291, predefined_height=1080, margin=500, min_detection_confidence=0.2):
    """

    Author: Cindrella S K

    Crop a frame based on shoulder detection or retain original if conditions are met.

    Args:
        frame (numpy.ndarray): Input image frame.
        predefined_width (int): Predefined width for cropping.
        predefined_height (int): Predefined height for cropping.
        margin (int): Margin to add around detected shoulders.
        min_detection_confidence (float): Minimum detection confidence for Mediapipe Holistic.

    Returns:
        numpy.ndarray: Cropped or retained frame for further processing.
    """
    mp_holistic = mp.solutions.holistic

    # Check if frame matches predefined dimensions
    height, width, _ = frame.shape
    if width == predefined_width and height == predefined_height:
        print(f"Frame matches predefined dimensions ({predefined_width}x{predefined_height}). Retaining original frame.")
        return frame

    # Detect shoulders using Mediapipe Holistic
    with mp_holistic.Holistic(static_image_mode=True, min_detection_confidence=min_detection_confidence) as holistic:
        results = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if results.pose_landmarks:
            left_shoulder = results.pose_landmarks.landmark[mp_holistic.PoseLandmark.LEFT_SHOULDER]
            right_shoulder = results.pose_landmarks.landmark[mp_holistic.PoseLandmark.RIGHT_SHOULDER]

            if left_shoulder.visibility >= min_detection_confidence and right_shoulder.visibility >= min_detection_confidence:
                # Calculate cropping boundary
                left_x = int(left_shoulder.x * width)
                right_x = int(right_shoulder.x * width)
                shoulder_width = right_x - left_x
                overall_width = max(predefined_width, shoulder_width + (2 * margin))

                # Center cropping horizontally
                center_x = (left_x + right_x) // 2
                x_start = max(0, center_x - overall_width // 2)
                x_end = min(width, x_start + overall_width)

                # Center cropping vertically
                y_top = max(0, (height - predefined_height) // 2)
                y_bottom = min(height, y_top + predefined_height)

                # Crop the frame
                cropped_frame = frame[y_top:y_bottom, x_start:x_end]

                print(f"Frame cropped: {cropped_frame.shape}")
                return cropped_frame

    # Shoulders not detected
    print("Shoulders not detected. Retaining original frame.")
    return frame