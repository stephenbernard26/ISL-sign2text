
import pickle
import pandas as pd
import numpy as np
import random

# ------------------ Load Pickle File ------------------
# with open('/4TBHD/Janaghan/Seq_model/wlasl_dishands_256_expanded_test_sequence_vector.pkl', 'rb') as f:
#     df = pickle.load(f)
#     # print("df",df)
# df = pd.DataFrame(df)

# if not isinstance(df, pd.DataFrame):
#     raise ValueError("Pickle file must contain a DataFrame.")

# ---------------- Augmentation Functions ----------------

def inject_noise(seq):
    """
    Add small random Gaussian noise to each frame in the sequence.

    Parameters:
    - seq (list of lists): The input sequence, where each inner list is a frame with feature values.
    - noise_level (float): Standard deviation of the noise. Higher means more noise.

    Returns:
    - List of lists: The noisy version of the input sequence.
    """

    # Convert the sequence to a NumPy array for easier math operations
    seq_array = np.array(seq)

    # Generate random noise from a normal distribution (mean = 0, std = noise_level)
    noise = np.random.normal(loc=0.0, scale=0.01, size=seq_array.shape)

    # Add the noise to the original sequence
    noisy_seq = seq_array + noise

    # Convert back to list format
    return noisy_seq.tolist()



def downsample_sequence(seq, num_frames_to_drop=5):
    """Randomly drop exactly `num_frames_to_drop` frames."""
    if len(seq) <= num_frames_to_drop:
        return seq
    drop_indices = set(random.sample(range(len(seq)), num_frames_to_drop))
    return np.array([frame for i, frame in enumerate(seq) if i not in drop_indices]).tolist()


# def upsample_sequence(sequence,target_len= None):
#     # print("target_len",target_len)
#     """
#     Upsamples a sequence to a target length using linear interpolation.

#     Parameters:
#     - sequence: List of frames (each frame is a list of features).
#     - target_length: Desired number of frames in the output sequence.

#     Returns:
#     - A list of frames, upsampled to the specified target length.
#     """
#     sequence = np.array(sequence)  # Convert to NumPy array for easier operations

#     if len(sequence) < 2:
#         # Not enough frames to interpolate; return original
#         return sequence.tolist()

#     original_length = len(sequence)
#     num_features = sequence.shape[1]  # Number of features per frame
#     # print("num_features", num_features)

#     # Generate evenly spaced "target" indices to interpolate onto
#     new_frame_positions = np.linspace(0, original_length - 1, num=target_len)

#     # Interpolate each feature dimension independently
#     interpolated_sequence = []
#     for feature_index in range(num_features):
#         # Get the values for this feature across all original frames
#         feature_values = sequence[:, feature_index]

#         # Interpolate to the new positions
#         interpolated_feature = np.interp(
#             new_frame_positions,                # where we want values
#             np.arange(original_length),         # original frame indices
#             feature_values                      # values to interpolate
#         )

#         interpolated_sequence.append(interpolated_feature)

#     # Transpose back: now we have shape (target_length, num_features)
#     upsampled_sequence = np.stack(interpolated_sequence, axis=1)

#     return upsampled_sequence.tolist()

def upsample_sequence(sequence, target_len=None):
    """
    Upsamples a sequence to a target length by duplicating frames.

    Parameters:
    - sequence: List or np.array of shape (original_len, num_features)
    - target_len: Desired number of frames in the output sequence

    Returns:
    - A list of duplicated frames to reach target_len
    """
    sequence = np.array(sequence)
    original_len = len(sequence)

    # Calculate indices to repeat using np.linspace + rounding
    # print("target_len",target_len)
    repeat_indices = np.linspace(0, original_len - 1, target_len).astype(int)
    # print("repeat_indices",repeat_indices)

    # Use indexing to duplicate frames
    duplicated_sequence = sequence[repeat_indices]

    return duplicated_sequence.tolist()

# ---------------- Apply Augmentations (5x Each) ----------------
def augment_seq(dict, df):
    with open(df, 'rb') as f:
        df = pickle.load(f)
        # print("df",df)
    df = pd.DataFrame(df)
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Pickle file must contain a DataFrame.")

    augmented_rows = []

    for idx, row in df.iterrows():
        original_seq = row['feature_list']

        # if not isinstance(original_seq, list) or len(original_seq) == 0:
        #     continue

        for i in range(15):     #15    # Run each augmentation 5 times
            # for aug_type, func in zip(
            #     ['downsample', 'upsample', 'noise_injection'],
            #     [downsample_sequence, upsample_sequence, inject_noise]
            # ):
            for aug_type, func in zip(
            ['downsample', 'upsample'],
            [downsample_sequence, upsample_sequence]
            ):
                # Apply the augmentation
                if aug_type == 'downsample':
                    aug_seq = func(original_seq, num_frames_to_drop=5)
                elif aug_type == 'upsample':
                    target_len = len(original_seq) + random.randint(16,22)
                    
                    aug_seq = func(original_seq, target_len=target_len)
                # else:  # noise_injection
                #     aug_seq = func(original_seq)

                # Copy all other columns, modify only 'feature_list' and add augmentation metadata
                new_row = row.copy()
                new_row['feature_list'] = aug_seq
                new_row['augmentation_type'] = f"{aug_type}_{i + 1}"
        
                augmented_rows.append(new_row)

    # ---------------- Combine with Original ----------------

    df['augmentation_type'] = 'original'


    aug_df = pd.DataFrame(augmented_rows)
    final_df = pd.concat([df, aug_df], ignore_index=True)

    # ---------------- Optional: Save ----------------
    augment_save_dir = dict.replace(".pkl", "_5aug.pkl")
    with open(augment_save_dir, "wb") as file:
        pickle.dump(final_df, file)

    return augment_save_dir

