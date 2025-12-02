 
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
from flask import Flask, request, jsonify, render_template
import cv2
import torch
import pandas as pd
import numpy as np
import pickle
from custom_dataloader import *
from utility_embedding_demo import *
from sequence_classifier import *
import mediapipe as mp


app = Flask(__name__)
Sign = "uploads"
app.config["Sign"] = Sign


# Load model
if torch.cuda.is_available():  
    device = "cuda" 
else:  
    device = "cpu"  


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
        # self.img_height, self.img_width, self.img_depth = 960,540,256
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
                point = keypoints[selected].copy()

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


def run_inference(video_path):
    config = read_config('config_dis.yaml')
    npy_base_dir = "/data/Janaghan/s2t_dis_demo/Seq_Model/tmp_npy_folder"
    os.makedirs(npy_base_dir, exist_ok=True)
    npy_dict = 'temp_npy.pkl'
    seq_dict = 'temp_seq.pkl'
    classification_dict = construct_npy_dictionary(config, npy_base_dir, video_path, holistic_model, hands_model, npy_dict)
    # if os.path.getsize(npy_dict) > 0:
    #     with open(npy_dict, 'rb') as f:
    #         classification_dict = pickle.load(f)
    
    if classification_dict:
        dataset_size = "reduced"
        seq_data = construct_seq_dictionary(config, classification_dict, dataset_size, shift_orgin, init_vector_models,save_path=seq_dict)
        # if os.path.getsize(seq_dict) > 0:
        #     with open(seq_dict, 'rb') as f:
        #         seq_data = pickle.load(f)

        predictions = []
        true_labels = []
        

        if seq_data:
            df_seq_data = pd.DataFrame(seq_data)
            X_test = df_seq_data['feature_list']
            y_test = df_seq_data['labels']
            # print("y_test",y_test)

            data = SequenceClassificationDataset(X_test, y_test)
            dataloader = torch.utils.data.DataLoader(data)
            
            
            with torch.no_grad():
                for X, Y in dataloader:
                    X, Y = X.to(device), Y.to(device)

                    # Forward pass
                    pred = model(X)
                    predicted_label = torch.argmax(pred, dim=1).item()    
                    top3_probs, top3_indices = torch.topk(pred, k=3, dim=1)  

                    # Convert to list
                    top3_indices = top3_indices.squeeze(0).tolist()
                    top3_labels = [inv_label_mapping.get(idx, "Unknown Label") for idx in top3_indices]

                    string_prediction = inv_label_mapping.get(predicted_label, "Unknown Label")

                    print(f"Top 3 Predictions: {top3_labels}")
                    print(f"Predicted Label: {string_prediction}")

                    return {
                        "prediction": string_prediction,
                        "top3": top3_labels
                    }  # Returns first result, rest are skipped.

    return {"prediction": "No Prediction", "top3": []}  # Always return JSON.


@app.route('/')
def index():
    # return render_template('new_index.html')
    # return render_template('modern_index.html')
    return render_template('modernized_index.html')


@app.route('/upload_video', methods=['POST'])

def upload_video():
    try:
        # Check if a file was uploaded
        if 'video' not in request.files:
            return jsonify({"error": "No video file received"})

        video_file = request.files['video']

        # Check if the file has a valid name
        if video_file.filename == '':
            return jsonify({"error": "No selected file"})

        filename = "captured_video.mp4"  # Fixed filename
        file_path = os.path.join(app.config["Sign"], filename)

        # Save the file
        video_file.save(file_path)
        print(f"Video saved at: {file_path}")
        
        # Run inference
        result = run_inference(file_path)
        

        return jsonify(result) 

    except Exception as e:
        print(f" Error: {str(e)}")
        return jsonify({"error": "File upload failed", "details": str(e)})
    
if __name__ == '__main__':
    # Define model parameters
    input_size = 348
    hidden_size = 256
    num_layers = 3
    output_size = 150
    dropout = 0.5
    seq_model = 'BiLSTM'
    model = Classifier(seq_model, input_size, hidden_size, num_layers, output_size, dropout)
    model.load_state_dict(torch.load("/data/Janaghan/s2t_dis_demo/Sequence_modal/saved_models/itel150_new_256_NumLayers-3_Dropout-0.5.h5", map_location=device))
    # model.load_state_dict(torch.load("/4TBHD/s2t_demo/Sequence_modal/saved_models/itel150_aug_LSTM_hidden-size:512_num-layers:3.h5", map_location=device))
    model.to(device)
    model.eval()
    # Label mapping
    # label_mapping = {'beautiful': 0, 'brush': 1, 'bye': 2, 'cook': 3, 'dead': 4, 'go': 5, 'good': 6, 'hello': 7, 'sorry': 8, 'thankyou': 9,
    #     'above': 10, 'aeroplane': 11, 'bed': 12, 'below': 13, 'black': 14, 'bob': 15, 'bowl': 16, 'cat': 17, 'coat': 18,
    #     'coffee': 19, 'conductor': 20, 'cup': 21, 'doctor': 22, 'dog': 23, 'door': 24, 'dustbin': 25, 'earmuffs': 26,
    #     'earth': 27, 'family': 28, 'fish': 29, 'garden': 30, 'gift': 31, 'glasses': 32, 'goodmorning': 33, 'hairband': 34,
    #     'key': 35, 'lock': 36, 'lorry': 37, 'mirror': 38, 'party': 39, 'room': 40, 'shoot': 41, 'summer': 42, 'swimming': 43,
    #     'talk': 44, 'teacher': 45, 'thursday': 46, 'train': 47, 'tubelight': 48, 'winter': 49}  # Itel full label mapping here
    label_mapping = {
            'beautiful': 0, 'brush': 1, 'bye': 2, 'cook': 3, 'dead': 4, 'go': 5, 'good': 6, 'hello': 7, 'sorry': 8, 'thankyou': 9, 'above': 10, 'aeroplane': 11, 'bed': 12, 'below': 13, 'black': 14, 
            'bob': 15, 'bowl': 16, 'cat': 17, 'coat': 18, 'coffee': 19, 'conductor': 20, 'cup': 21, 'doctor': 22, 'dog': 23, 'door': 24, 'dustbin': 25, 'earmuffs': 26, 'earth': 27, 'family': 28, 
            'fish': 29, 'garden': 30, 'gift': 31, 'glasses': 32, 'goodmorning': 33, 'hairband': 34, 'key': 35, 'lock': 36, 'lorry': 37, 'mirror': 38, 'party': 39, 'room': 40, 'shoot': 41, 
            'summer': 42, 'swimming': 43, 'talk': 44, 'teacher': 45, 'thursday': 46, 'train': 47, 'tubelight': 48, 'winter': 49, 'accept': 50, 'accessible': 51, 'add': 52, 'alert': 53, 
            'allow': 54, 'anger': 55, 'announce': 56, 'apple': 57, 'apply': 58, 'approve': 59, 'ask': 60, 'attach': 61, 'avoid': 62, 'aware': 63, 'beg': 64, 'begin': 65, 'bike': 66, 'bite': 67, 
            'bottom': 68, 'bounce': 69, 'boxing': 70, 'burfi': 71, 'cake': 72, 'cap': 73, 'careful': 74, 'carry': 75, 'cheer': 76, 'cherries': 77, 'close': 78, 'coconut': 79, 'college': 80, 
            'come': 81, 'communicate': 82, 'confirm': 83, 'cry': 84, 'delay': 85, 'dinner': 86, 'dosa': 87, 'duck': 88, 'education': 89, 'equal': 90, 'face': 91, 'fail': 92, 'false': 93, 'far': 94, 
            'fight': 95, 'finish': 96, 'first': 97, 'flowers': 98, 'fly': 99, 'free': 100, 'friend': 101, 'fry': 102, 'full': 103, 'get': 104, 'glass': 105, 'grill': 106, 'half': 107, 'head': 108, 
            'help': 109, 'hide': 110, 'hope': 111, 'improve': 112, 'kick': 113, 'late': 114, 'laugh': 115, 'loan': 116, 'meeting': 117, 'millions': 118, 'move': 119, 'name': 120, 'noodles': 121, 
            'observe': 122, 'open': 123, 'people': 124, 'pilot': 125, 'play': 126, 'possible': 127, 'promise': 128, 'pull': 129, 'push': 130, 'run': 131, 'salt': 132, 'scissors': 133, 'sleep': 134, 
            'smile': 135, 'square': 136, 'stand': 137, 'sun': 138, 'throw': 139, 'top': 140, 'touch': 141,'true': 142, 'up': 143, 'water': 144, 'welcome': 145, 'win': 146, 'wind': 147, 'write': 148, 'wrong': 149
            }
    inv_label_mapping = {v: k for k, v in label_mapping.items()}

    holistic_model = mp.solutions.holistic.Holistic(
        min_detection_confidence=0.2, min_tracking_confidence=0.2
        )
    hands_model = mp.solutions.hands.Hands(
        min_detection_confidence=0.2, min_tracking_confidence=0.2 
        )
    shift_orgin=False
    init_vector_models = Vector_models(shift_orgin)
    print("loaded")
    
    # app.run(debug=True, port =2113)
    app.run(debug=True, host="0.0.0.0", port=5000)

  
    app = Flask(__name__)

