import pandas as pd
from collections import defaultdict
import random
import csv
import os
import re
import numpy as np
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from torch.optim.lr_scheduler import CyclicLR
import torch.nn.functional as F
import torch.nn as nn
import random
from augment import (
    plus7rotation,
    minus7rotation,
    gaussSample,
    cutout,
    upsample,
    downsample,
)
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
import pickle


class FeedforwardNeuralNetModel(nn.Module):
    def __init__(self, input_dim, hidden_dims, output_dim, dropout_prob):
        """
        input_dim: Size of the input layer.
        hidden_dims: A list of integers where each integer specifies the number of neurons in that hidden layer.
        output_dim: Size of the output layer.
        dropout_prob: Dropout probability.
        """
        super(FeedforwardNeuralNetModel, self).__init__()
        
        # Create lists to hold the layers and dropouts dynamically
        self.fc_layers = nn.ModuleList()
        self.relu_layers = nn.ModuleList()
        self.dropout_layers = nn.ModuleList()

        # First hidden layer (input_dim -> first hidden layer size)
        self.fc_layers.append(nn.Linear(input_dim, hidden_dims[0]))
        self.relu_layers.append(nn.ReLU())
        self.dropout_layers.append(nn.Dropout(p=dropout_prob))

        # Create hidden layers dynamically (hidden_dims[i-1] -> hidden_dims[i])
        for i in range(1, len(hidden_dims)):
            self.fc_layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))
            self.relu_layers.append(nn.ReLU())
            self.dropout_layers.append(nn.Dropout(p=dropout_prob))

        # Output layer (last hidden layer -> output_dim)
        self.output_layer = nn.Linear(hidden_dims[-1], output_dim)

        # Apply fixed weight initialization
        self.apply(self.initialize_weights)

    def forward(self, x):
        # Pass through each hidden layer with activation and dropout
        for fc, relu, dropout in zip(self.fc_layers, self.relu_layers, self.dropout_layers):
            x = fc(x)
            x = relu(x)
            x = dropout(x)

        # Output layer (no activation here, since it could be for classification or regression)
        x = self.output_layer(x)
        return x

    def initialize_weights(self, layer):
        if isinstance(layer, nn.Linear):
            # Initialize weights with Xavier uniform
            torch.nn.init.xavier_uniform_(layer.weight)
            # Initialize biases with zeros
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)

def set_random_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)  # if use multi-GPU
 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
 
    np.random.seed(random_seed)
    random.seed(random_seed)

def augment_sample(input_df,augs):  
    output_dict = {}
    augmented_samples = []
    # print("input_df",input_df.shape)

    # print("len input_df",len(input_df))
    for augmentation in augs:
        # print("augmentation",str(augmentation))
        df_augmented = augmentation(input_df)
        # print("df_augmented.shape",df_augmented.shape)
        
        
        # Iterate through the DataFrame to reconstruct the original dictionary
        for _, row in df_augmented.iterrows():
            uid = row["uid"] + "_" + augmentation.__name__
            pose = row["pose"]
            hand2 = row["hand2"]  # This was `face` in the original code
            hand1 = row["hand1"]
            # print("df_augmented[uid]",uid)
            # Combine face, pose, and hand into a single list
            combined = hand2 + pose + hand1
            
            # Convert to numpy array (if needed) and store in the dictionary
            output_dict[uid] = np.array(combined)

    return output_dict

def augment_keypoints(element,orientation_key):
    augs = [plus7rotation,
                minus7rotation,
                gaussSample,
                cutout,
                upsample,
                downsample,
            ]
    face = []  # To store the first 14 sub-lists of each element
    pose = []  # To store the next 6 sub-lists of each element
    hand = []  # To store the remaining sub-lists of each element
    element = element.tolist()
    if len(element) == 54:
        face.append(element[:14])  # First 14 sub-lists
        pose.append(element[14:20])  # Next 6 sub-lists
        hand.append(element[20:])  # Remaining sub-lists
    else:
        print(f"Error: Element of length {len(element)} ")
        # continue

    # Create DataFrame for augmentation
    df = pd.DataFrame({
        "uid": orientation_key,
        "pose": pd.Series(pose),
        "hand2": pd.Series(face),  # face
        "hand1": pd.Series(hand),
        "label": orientation_key,
    })
    # print("df shape",df.shape)
    # Generate augmented samples
    augmented_samples = augment_sample(df, augs)
    # print("length of augmented samples", type(list(augmented_samples.values())[0]))
    # print("augmented samples", list(augmented_samples.values())[0])
    return list(augmented_samples.values())

import math


# def compute_geometric_features(A):
#     features = []
#     for i in range(len(A)-1):
#         x1, y1 = A[i]
#         x2, y2 = A[i + 1]
#         dx = x2 - x1
#         dy = y2 - y1
#         distance = math.sqrt(dx**2 + dy**2)
#         angle = math.atan2(dy, dx)
#         features.append((distance, angle))
#     return features
    
def compute_geometric_features(A):
    # A is a list of [x, y] points
    features = []
    x0, y0 = A[0]  # the first point
    for point in A[1:]:
        x, y = point
        dx = x - x0
        dy = y - y0
        # distance = math.sqrt(dx**2 + dy**2)
        angle = math.atan2(dy, dx)
        features.append((angle, angle))
    return features

# import math

# def compute_geometric_features(A):
#     features=[]
#     A = np.array(A).flatten().tolist()


#     # Manually extracting points
#     x0, y0 = A[0], 0
#     x1, y1 = A[1], 1
#     x2, y2 = A[2], 2

#     angle1 = math.atan2(y1 - y0, x1 - x0)
#     angle2 = math.atan2(y2 - y0, x2 - x0)

#     features.append((angle1,angle2))
    
#     return features

# # Example usage
# # A = [14, 12, 16]
# # print(compute_geometric_features(A))

# def compute_geometric(A):
    
#     print("A", A)
#     features=[]
#     x1, y1 = A[2]      # First point
#     x2, y2 = A[0]  # Middle point (vertex)
#     x3, y3 = A[-1]  # Last point
#     # dx = x1 - x2
#     # dy = y1 - y2
#     # distance = math.sqrt(dx**2 + dy**2)
#     # angle = math.atan2(dy, dx)
#     # Compute vectors
#     v1 = (x1 - x2, y1 - y2)  # Vector from second to first point
#     v2 = (x3 - x2, y3 - y2)  # Vector from second to third point
 
#     # Compute dot product and magnitudes
#     dot_product = np.dot(v1, v2)
#     mag_v1 = np.linalg.norm(v1)
#     mag_v2 = np.linalg.norm(v2)
 
#     # Compute angle in radians (handle edge cases)
#     if mag_v1 == 0 or mag_v2 == 0:
#         angle = 0.0  # Avoid division by zero
#     else:
#         angle = math.acos(max(-1, min(1, dot_product / (mag_v1 * mag_v2))))  # Clamp value to avoid numerical issues
 
#     angle_deg = math.degrees(angle)
#     print("angle_deg", angle_deg)
 
#     u,v = A[2]
#     u0,v0 = A[-1]
#     dx = u - u0
#     dy = v - v0
#     distance = math.sqrt(dx**2 + dy**2)
 
#     features.append((angle_deg,angle_deg))
#     return features
 
import math
import numpy as np

def compute_geometric(A):
    print("A", A)
    """
    Computes the elbow angle between Shoulder (12), Elbow (14), and Wrist (16).

    :param A: A list or NumPy array containing keypoints for Shoulder (12), Elbow (14), and Wrist (16)
    :return: Elbow angle (degrees)
    """
    A = np.array(A)  # Ensure input is a NumPy array

    # Extract keypoints: Shoulder (12), Elbow (14), Wrist (16)
    shoulder = A[1]  # Shoulder (12)
    elbow = A[0]     # Elbow (14) - Reference point (vertex)
    wrist = A[2]     # Wrist (16)

    # Compute vectors
    v1 = shoulder - elbow  # Vector from Elbow to Shoulder
    v2 = wrist - elbow     # Vector from Elbow to Wrist

    # Compute magnitudes
    mag_v1 = np.linalg.norm(v1)
    mag_v2 = np.linalg.norm(v2)

    if mag_v1 == 0 or mag_v2 == 0:
        print("Warning: One of the vectors has zero magnitude. Returning 0°.")
        return 0.0  # Return 0 degrees if the magnitude is zero

    # Compute cosine of angle using dot product formula
    cosine_angle = np.dot(v1, v2) / (mag_v1 * mag_v2)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)  # Clip value to avoid numerical errors
    elbow_angle = math.degrees(math.acos(cosine_angle))  # Convert to degrees

    print(f"Elbow Angle: {elbow_angle:.2f}°")
    return elbow_angle


   





def data_preparation(data,vector_config,config,file_name):
    set_random_seed(42)
    count_zeros = 0 
    x,y=[],[]
    # print(data.columns)
    for index, row in data.iterrows():
        # print(index)
        # image_name = row[data.columns[0]].replace(",","")
        degree = row[data.columns[1]]
        orientation_key = row[data.columns[2]]
        # print("orientation_key", orientation_key)

        # npy_file_path = os.path.join(image_name.replace('onlyface','keypoints').replace('.jpg','.npy'))
        # features = np.load(npy_file_path)
        # features=degree # normal
        import ast

        if isinstance(degree, str):
            degree_list = ast.literal_eval(degree)  # Convert string representation of list to actual list
            features = np.array(degree_list, dtype=np.float32)
        else:
            features = degree
        # print("features",features)
        augmented_features = []
        # print("features",len(features))
        # print("features[0]",len(features[0]))
        # augmented_features = augment_keypoints(features,orientation_key)
        augmented_features.append(features)
        # print("augmented_features",len(augmented_features))
        # print("augmented_features[0]",len(augmented_features[0]))
        # augmented_features = features
        for img_feature in augmented_features:
 
            x.append([img_feature])
            # print(x)

            # print("Zeroscount:",count)
            # x.append(img_feature[selected_features])
            # x.append(geometric_features)
            # x.append(np.load(npy_file_path))
            # y.append(vector_config['encoder'][file_name][orientation_key.replace(" ","_")])
            y.append(vector_config['encoder'][file_name][orientation_key.replace(" ", "_") if " " in orientation_key else orientation_key])
            # print(y)

    print("Total no of zeros",count_zeros)    
    print("number of classes --> ",len(list(set(y))))
    print("number of keypoints to be used -->",len(x[0]))

    data_x = np.array(x)  # shape (1000, 64, 2)
    data_y = np.array(y)  # shape
    print("length of data_x",len(data_x))
    # Flatten x to (num_samples, 128)
    data_x_flat = data_x.reshape(len(data_x), -1)
    print("data_x_flat", data_x_flat)
    # # Example data (replace with actual data)
    num_samples = len(data_x)
    batch_size =  8

    # Convert to PyTorch tensors
    x_tensor = torch.tensor(data_x_flat, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)

    # # # Split data into train and test sets
    x_train, x_temp, y_train, y_temp = train_test_split(x_tensor, y_tensor, test_size=0.2, random_state=42, stratify=y_tensor)
    x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=42,stratify=y_temp )

    # # print("x_train", x_train)
    # count_84_8449 = 0
    # count_845_8499 = 0

    # for i in x_train:
    #     if 84.0 <= i < 84.5:
    #         count_84_8449 += 1
    #     elif 84.5 <= i < 85.0:
    #         count_845_8499 += 1

    # print(f"Count from 84.0 to 84.49: {count_84_8449}")
    # print(f"Count from 84.5 to 84.99: {count_845_8499}")


    # DataLoader
    train_data = torch.utils.data.TensorDataset(x_train, y_train)
    train_loader = torch.utils.data.DataLoader(train_data, batch_size, shuffle=True)

    val_data = torch.utils.data.TensorDataset(x_val, y_val)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size, shuffle=False)

    test_data = torch.utils.data.TensorDataset(x_test, y_test)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

if __name__ == '__main__':
    # l = [ 'left_arm_folded', 'left_elbow_orientation', 'left_finger_closeness_to_face', 'left_fingers_joined',
    # 'left_forearm_orientation', 'left_hand_position_along_body','left_palm_position',
    # 'hand_synchronization', 'hands_involved', 'joined_hand_orientation', 'relative_hand_height' ,
    # 'right_arm_folded','right_elbow_orientation','right_finger_closeness_to_face', 'right_fingers_joined',
    #  'right_forearm_orientation', 'right_hand_position_along_body','right_palm_position','right_fingertips_orientation','left_fingertips_orientation'
    # ]
    # l =["right_fingers_joined","left_fingers_joined","right_elbow_orientation","left_elbow_orientation"]
    l =["left_palm_position","right_palm_position","relative_hand_height"]
    # l=['right_fingertips_orientation','left_fingertips_orientation','left_palm_position','hand_synchronization']
    # l=['right_fingertips_orientation','left_fingertips_orientation']
    csv_file_name = "hands_model_Vector_training.csv"
    with open(csv_file_name, mode='w', newline='') as file:
        writer = csv.writer(file)
 
        # Write headers
        writer.writerow(["Features", "train", "valid", "test","batch_size","Random_Seed","Learning_Rate","Weight_Decay"])
        folder = "logic_annotation_none_nowh"
        
        for file_name in l:
            # if file_name.startswith("left"):
            #     folder = "shifted_origin_data_v1_left_modified"
            # elif file_name.startswith("right"):
            #     folder = "shifted_origin_data_v1_right_modified"
            # else:
            #     folder = "shifted_origin_data_v1_twohands_modified"
               
            data = pd.read_csv(f'/4TBHD/Janaghan/Dataset/{folder}/{file_name}.csv')
            # data = pd.read_csv(f'/home/harini/ISL_not_git/right_palm_position_250.csv')
            # data = pd.read_csv(f'/4TBHD/Janaghan/Dataset/{file_name}.csv')

 


            # file_name = 'right_forearm_orientation'
            print("file_name ---> ", file_name)
            #         # data = pd.read_csv(f'/4TBHD/ISL/CodeBase/Dataset/right_hand_dataset/Train/shifted_origin_v2_post4.7k/{file_name}.csv')
            # # data = pd.read_csv(f'/4TBHD/Janaghan/{file_name}.csv')
            # # data = pd.read_csv(f'/4TBHD/Janaghan/Dataset/holistic_v1/{file_name}.csv')
            # data = pd.read_csv(f'/4TBHD/Janaghan/Dataset/hands_v1/{file_name}.csv')

        

            # data = pd.read_csv("/4TBHD/Janaghan/codes/right_palm_position_downwards_removed.csv")
            with open('/4TBHD/Janaghan/config_common/label_mapping.yaml', 'r') as file:
                    vector_config = yaml.safe_load(file)
            with open('/4TBHD/Janaghan/config_common/config.yaml', 'r') as file:
                    config = yaml.safe_load(file)

            if torch.cuda.is_available():  
                device = "cuda" 
            else:  
                device = "cpu"  

            train_loader, val_loader, test_loader = data_preparation(data,vector_config,config,file_name)

            # model = FeedforwardNeuralNetModel(vector_config['input_dim_mapping'][file_name]*2, vector_config['hidden_dim_mapping'][file_name], vector_config['output_dim_mapping'][file_name], vector_config['dropout_prob'])
            model = FeedforwardNeuralNetModel(vector_config['input_dim_mapping'][file_name], vector_config['hidden_dim_mapping'][file_name], vector_config['output_dim_mapping'][file_name], vector_config['dropout_prob'])
            
            model.to(device)
            # criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.0001,weight_decay=1e-3)
            # optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)            # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                # optimizer, T_max=50, eta_min=1e-5
            # )
            # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            #     optimizer, mode='max', factor=0.5, patience=10, verbose=True
            #     )    
            # scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.1)            # scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            #     optimizer, T_0=50, T_mult=2, eta_min=1e-5
            # )
            # scheduler = CyclicLR(optimizer,base_lr=1e-5,max_lr=1e-3,step_size_up=3000,mode='triangular2')
 
            num_epochs = 1000
            iter = 0
            best_val_loss = float('inf')  # Initialize best validation loss to infinity
            patience = 20  #10 # Number of epochs to wait before stopping if no improvement
            trigger_times = 0  # Counts how many times there was no improvement
            loss_list=[]
            val_loss_list = []

            for epoch in range(num_epochs):
                correct = 0
                total = 0
                running_loss = 0.0
                train=[]
            #     label_map = {
            # 0: "horizontal",
            # 1: "vertical",
            # 2: "lowerdiagonal",
            # 3: "upperdiagonal"
            # }
                
                
                for i, (images, labels) in enumerate(train_loader):
                    # print("images",images)
                    # print("labels",labels)

                    # Load images with gradient accumulation capabilities
                    # images = images.view(-1, 28*28).requires_grad_()

                    # # Clear gradients w.r.t. parameters
                    # optimizer.zero_grad()
                    images = images.to(device)
                    labels = labels.to(device)
                    
                    # Forward pass to get output/logits
                    outputs = model(images)
                    # print("images", images.shape)
                    # print("outputs", outputs.shape)
                    # print("labels",labels.shape)

                    # Calculate Loss: softmax --> cross entropy loss
                    loss = criterion(outputs, labels)

                    # Accumulate the loss
                    running_loss += loss.item()

                    # Getting gradients w.r.t. parameters
                    loss.backward()

                    # Updating parameters
                    optimizer.step()

                    # Clear gradients w.r.t. parameters
                    optimizer.zero_grad()

                    # Get predictions from the maximum value
                    _, predicted = torch.max(outputs.data, 1)

                    # Total number of labels
                    total += labels.size(0)

                    # Total correct predictions
                    correct += (predicted == labels).sum().item()


                    iter += 1

                # scheduler.step()
                    
                # Calculate training loss and accuracy
                avg_loss = running_loss / len(train_loader)
                accuracy = 100 * correct / total
                loss_list.append(avg_loss)
                
                # Print Loss and Accuracy for each epoch
                print(f'Epoch: {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}, Accuracy: {accuracy:.2f}%')
            
                # Validation phase
                model.eval()  # Set model to evaluation mode
                val_running_loss = 0.0
                with torch.no_grad():
                    for images, labels in val_loader:
                        images = images.to(device)
                        labels = labels.to(device)

                        # Forward pass
                        outputs = model(images)

                        # Calculate validation loss
                        val_loss = criterion(outputs, labels)
                        val_running_loss += val_loss.item()

                avg_val_loss = val_running_loss / len(val_loader)
                val_loss_list.append(avg_val_loss)
                # scheduler.step(avg_val_loss)
                

                # Print validation loss
                print(f'Validation Loss: {avg_val_loss:.4f}')

                # Early stopping check
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    trigger_times = 0
                    # Save the best model
                    torch.save(model.state_dict(), 'best_model.pth')
                    print(f'Best model saved at epoch {epoch+1}')
                else:
                    trigger_times += 1
                    print(f'No improvement for {trigger_times} epoch(s)')

                if trigger_times >= patience:
                    print(f'Early stopping triggered after {trigger_times} epochs.')
                    break

            # Calculate Accuracy         
            correct = 0
            total = 0
            val_loss = 0
            # Iterate through test dataset
            for images, labels in val_loader:
                # Forward pass only to get logits/output
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)

                # Get predictions from the maximum value
                _, predicted = torch.max(outputs.data, 1)

                v_loss = criterion(outputs, labels)
                val_loss += v_loss.item()

                # Total number of labels
                total += labels.size(0)

                # Total correct predictions
                correct += (predicted == labels).sum()

            val_loss /= len(val_loader)
            val_accuracy = 100 * correct / total

            # Print Loss
            print('validation : Iteration: {}. Loss: {}. Accuracy: {}'.format(iter, loss.item(), val_accuracy))
            # scheduler.step(val_loss)

            correct = 0
            total = 0
            test_loss = 0
            results = []
            # label_map = {
            # 0: "horizontal",
            # 1: "vertical",
            # 2: "lowerdiagonal",
            # 3: "upperdiagonal"
            # }
            # Iterate through test dataset
            # print("test_loader", test_loader)
            for images, labels in test_loader:
                # Load images with gradient accumulation capabilities
                # images = images.view(-1, 28*28).requires_grad_()

                # Forward pass only to get logits/output
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                # print("outputs",outputs)
                # print("labels",labels)

                # Get predictions from the maximum valuelogic_hlogic_hands_540_none_nowh_lowdim_saved_modelands_540_none_nowh_lowdim_saved_model
                _, predicted = torch.max(outputs.data, 1)

                test_loss = criterion(outputs, labels)
                test_loss += test_loss.item()

                # Total number of labels
                total += labels.size(0)
                # print("total", total)

                # Total correct predictions
                correct += (predicted == labels).sum()
                # print("labels",labels)
                # for i in range(len(labels)):
                #     actual_label = labels[i].item()
                #     predicted_label = predicted[i].item()
                #     if actual_label != predicted_label:

                #     # If "degree" is part of the input or calculated, add it here
                #     # Placeholder: Replace with your actual degree calculation
                #         degree = images[i] # Replace with your logic

                #         # if 84 <= degree <= 84.9:
                #         results.append({
                #             'Degree': degree,
                #             'Actual': label_map[actual_label],
                #             'Predicted': label_map[predicted_label]
                #         })
            # print("correct", correct)
            test_loss /= len(test_loader)
            test_accuracy = 100 * correct / total

            writer.writerow([file_name, accuracy, val_accuracy.item(), test_accuracy.item(),8, 42, 1e-3, 1e-4])

            # Print Loss
            print('Test: Iteration: {}. Loss: {}. Accuracy: {}'.format(iter, loss.item(), test_accuracy))
            # df = pd.DataFrame(results)
            # df.to_excel("test_results.xlsx", index=False)
            # print("Results saved to test_results.xlsx")
            # df = pd.DataFrame(train)
            # df.to_excel("train_results.xlsx", index=False)
            # print("Results saved to train_results.xlsx")

            # torch.save(model.state_dict(), f'/4TBHD/Janaghan/normalized/compute_hands_holistic2300_saved_models/{file_name}.h5')
            torch.save(model.state_dict(), f'/4TBHD/Janaghan/normalized/logic_hands_none_nowh_lowdim_saved_model/{file_name}.h5')

