

import numpy as np
import pickle

# Set joint indices (adjust based on your keypoint format)
LEFT_WRIST = 18
LEFT_HIP = 20
RIGHT_WRIST = 19
RIGHT_HIP = 21

    

def extract_active_frames(video_data):
    filtered_video_data = {}
    with open(video_data, 'rb') as f:
        video_data = pickle.load(f)

    for video_name, npy_paths in video_data.items():
        active_npy_paths = []

        for frame_path in npy_paths:
            pose = np.load(frame_path)  

            # Extract Y coordinates
            y_coords = pose[:, 1]

            # Get relevant joints
            lw = y_coords[LEFT_WRIST]
            lh = y_coords[LEFT_HIP]
            rw = y_coords[RIGHT_WRIST]
            rh = y_coords[RIGHT_HIP]

            # Check active condition
            if (lw < lh) or (rw < rh):
                active_npy_paths.append(frame_path)

        # Only store if there are any active frames
        if active_npy_paths:
            filtered_video_data[video_name] = active_npy_paths

    # return filtered_video_data


    output_file_path = 'active_frames.pkl'
    with open(output_file_path, 'wb') as f:
        pickle.dump(filtered_video_data, f)

    return output_file_path
