'''Author: Stephen L
        CS22S026
        
This file contains code to augment videos'''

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
import pickle
from tqdm.auto import tqdm
import pickle

def combine_xy(x, y):
    x, y = np.array(x), np.array(y)
    _, length = x.shape
    x = x.reshape((-1, length, 1))
    y = y.reshape((-1, length, 1))
    return np.concatenate((x, y), -1).astype(np.float32)


def split_xy(data):
    value_x, value_y = [], []
    for row in data:
        row = np.asarray(row)
        if row.shape == ():
            continue
        value_x.append(row[:, 0])
        value_y.append(row[:, 1])
    value_x, value_y = np.asarray(value_x), np.asarray(value_y)
    return value_x, value_y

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
            output_dict[uid] = np.array(combined, dtype=object)

    return output_dict

def augment_npy(dict_path):
    # dict_path = '/4TBHD/ISL/CodeBase/Sequence_Model/ai4b_50.pkl'
    with open(dict_path, 'rb') as file:
        dict_vec = pickle.load(file)
    print("before augmentation--",len(dict_vec))
    augs = [plus7rotation,
                minus7rotation,
                gaussSample,
                cutout,
                upsample,
                downsample,
            ]
    # Dictionary to store loaded numpy arrays
    loaded_dict = {}
    augumented_dict = {}
    # Iterate through the keys and file paths
    for key, paths in dict_vec.items():
        loaded_arrays = []  # List to store loaded numpy arrays for each key
        for path in paths:
            # Load the numpy array
            loaded_array = np.load(path, allow_pickle=True)
            loaded_arrays.append(loaded_array)
        # Add the loaded arrays to the new dictionary
        loaded_dict[key] = loaded_arrays

    pbar = tqdm(total=len(loaded_dict), desc=f"Augmenting file....")
    result_dict = {}  # To store the final result in the desired format

    for i, input_keys in enumerate(loaded_dict.keys()):
        vid_list = []
        label = input_keys.split('_')[1]
        # print("Processing key:", input_keys)

        # Iterate through each image in the list
        for img_index, element in enumerate(loaded_dict[input_keys]):
            face = []  # To store the first 14 sub-lists of each element
            pose = []  # To store the next 6 sub-lists of each element
            hand = []  # To store the remaining sub-lists of each element
            element = element.tolist()
            if len(element) == 54:
                face.append(element[:14])  # First 14 sub-lists
                pose.append(element[14:20])  # Next 6 sub-lists
                hand.append(element[20:])  # Remaining sub-lists
            else:
                print(f"Error: Element of length {len(element)} found in {input_keys} (expected 54).")
                continue

            # Create DataFrame for augmentation
            df = pd.DataFrame({
                "uid": input_keys,
                "pose": pd.Series(pose),
                "hand2": pd.Series(face),  # face
                "hand1": pd.Series(hand),
                "label": label,
            })
            # print("df shape",df.shape)
            # Generate augmented samples
            augmented_samples = augment_sample(df, augs)  # Returns 6 different augmentations
            # print("augmented_samples keys",len(augmented_samples))
            
            # Store augmented data in a temporary dictionary
            for j, augmented_df in enumerate(augmented_samples):
                # print("augmented_df-cin-var",augmented_df)
                # print(augmented_samples[augmented_df])
                if augmented_df not in result_dict:
                    result_dict[augmented_df] = []
                # if i not in result_dict[augmented_df]:
                # if i > len(result_dict[augmented_df])-1:
                #     result_dict[augmented_df][i] = []
                result_dict[augmented_df].append(augmented_samples[augmented_df].astype(float))  # Append augmentation results
        # print("img frames in vid",input_keys,len(result_dict[augmented_df]))
        pbar.update(1)
        # break
    
    print("after augmentation--",len(result_dict))
    result_dict.update(loaded_dict)
    augment_save_dir = dict_path.replace(".pkl","_aug.pkl")
    with open(augment_save_dir, "wb") as file:  # "wb" mode is used for writing in binary
        pickle.dump(result_dict, file)
    
