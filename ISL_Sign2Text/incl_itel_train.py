"""
Author: Sandeep Kumar Suresh
        EE23S059

This code is used to train the sequence model .

Input : Directory which contains the videos for training

Output : Model Checkpoint

"""
import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import random
import os
import numpy as np
from sklearn.model_selection import train_test_split
import sys
import numpy as np
# from inference import extract_npy_files
from custom_dataloader import *
# from utility_embedding import *
# from incl_itel_utility_overall import *
from incl_itel_utility_overall_nowh import *
# from asl_msl_utility_overall_nowh import *
# from incl_itel_utility import *
from sequence_classifier import *
from hwgate_seq_classifier import *
from torch.optim.lr_scheduler import CyclicLR
from seq_augment import *
from active_frames import *
# from interpolation import *






parent_dir = os.path.abspath(os.path.join(os.getcwd(), os.pardir))
print(parent_dir)
sys.path.append(parent_dir)
from extract_non_blur_frames_server import *
from preprocess import *
# from torchsummary import summary


# import wandb


# For Reproducibility
def set_random_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed)  # if use multi-GPU

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    np.random.seed(random_seed)
    random.seed(random_seed)




# The below code activate the sweep mode for finding the best hyperparameters
# The below code was used to find the best hyperparameter configurations 

import wandb
sweep_configuration = {
    'method': 'bayes',  # 'grid' or 'random'
    'metric': {
        'name': 'validation_accuracy',
        'goal': 'maximize'   
    },
    'parameters': {
        'hidden_size': {  # LSTM hidden state size
            'values': [8,16,32,64,128,256]
        },
        'num_layers': {  # Number of stacked LSTM layers
            'values': [1, 2, 3, 4]
        },
        'dropout': {  # Dropout rate to prevent overfitting
            'values': [0.2, 0.3, 0.5]
        },
        'learning_rate': {  # Learning rate for optimizer
            'values': [1e-4, 1e-3]
        },
        'num_epoch':{
            'values':[150,100]
        },
        # 'model_name':{
        #     'values':['LSTM','BiLSTM']
        # }
    }
}

def do_sweep():
    sweep_id = wandb.sweep(sweep=sweep_configuration, project="LSA")
    wandb.agent(sweep_id, function=train, count=100)
    

import random

def generate_varied_hidden_sizes(num_layers, max_hidden_size):
    """
    Generates a list of varied hidden sizes for LSTM layers.

    Args:
        num_layers (int): Number of LSTM layers.
        max_hidden_size (int): Maximum hidden size allowed.

    Returns:
        list: List of hidden sizes per layer (ascending or descending).
    """
    # Define a pool of sizes smaller or equal to max
    size_pool = [8,16, 32, 64, 128, 256]
    size_pool = [s for s in size_pool if s <= max_hidden_size]

    # Ensure we have enough sizes
    while len(size_pool) < num_layers:
        size_pool.append(size_pool[-1])

    # Randomly decide sorting direction
    mode = random.choice(['ascending', 'descending'])

    if mode == 'descending':
        size_pool = sorted(size_pool, reverse=True)
    else:
        size_pool = sorted(size_pool)

    # Select the top num_layers sizes
    hidden_sizes = size_pool[:num_layers]

    print(f"Chosen mode: {mode}, Hidden sizes: {hidden_sizes}")
    return hidden_sizes

def train():


    wandb.init()
    config = wandb.config
    print("W&B config keys:", list(config.keys()))
    
    
    run_name = (
        " | Hidden Size:" + str(config.hidden_size) +
        " | Num Layers:" + str(config.num_layers) +
        " | Dropout:" + str(config.dropout)
        )
    print(run_name)
    wandb.run.name = run_name

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    early_stopping = EarlyStopping(patience=10, min_delta=0.01)

    input_size =  348  #348 #20
    hidden_size = config.hidden_size
    num_layers = config.num_layers
    output_size = 64
    dropout = config.dropout
    model_name = 'BiLSTM'

    # hidden_Layer = generate_varied_hidden_sizes(num_layers, hidden_size)
    # print(f"Layer-wise hidden sizes: {hidden_Layer}")

    model = Classifier(model_name,input_size, hidden_size, num_layers, output_size ,dropout)
    model.to(device)
    
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate,weight_decay=1e-4)

    model.train()

    # Training loop
    for epoch in range(config.num_epoch):
        model.train()  # Training mode
        total_loss = 0

        for X, Y in train_dataloader:
            X = X.to(device)
            Y = Y.to(device)

            pred = model(X)
            loss = loss_fn(pred, Y)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Print epoch loss
        print(f'Epoch [{epoch+1}/{config.num_epoch}], Loss: {total_loss:.4f}')



        # Training accuracy
        train_acc , _ = calculate_model_accuracy(model,loss_fn,train_dataloader,device)
        print(f'Training Accuracy: {train_acc:.2f}%')

        # Validation accuracy
        val_acc , val_loss = calculate_model_accuracy(model,loss_fn,val_dataloader,device)
        print(f'Validation Accuracy: {val_acc:.2f}%')

        wandb.log({'training_loss':round(total_loss, 4) , "training_accuracy": train_acc , "validation_accuracy":val_acc })
        print(f'training_loss: {round(total_loss, 4)}  training_accuracy: '+f'{train_acc}  '+ f'validation_accuracy: {val_acc}\n')

        # Check early stopping condition
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"Early stopping at epoch {epoch+1}")
            break
    # Test accuracy (after training completes)
    # test_acc , test_loss = calculate_model_accuracy(model,loss_fn,test_dataloader,device)
    top1, top5, val_loss = calculate_model_accuracy_test(model, loss_fn, test_dataloader, device)
    print(f"Top-1 Accuracy: {top1:.2f}% | Top-5 Accuracy: {top5:.2f}% | Loss: {val_loss:.4f}")
    wandb.log({'training_loss':round(total_loss, 4),"training_accuracy": train_acc , "validation_accuracy":val_acc,"Top-1 Accuracy": round(top1,2), "Top-5 Accuracy":round(top5,2)})


    print('Training complete.')


def fit(model,loss_fn,optimizer,max_epoch,model_save_name):

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    # Initialize early stopping
    early_stopping = EarlyStopping(patience=5, min_delta= 0.001)

    # state_dict = torch.load('/4TBHD/Janaghan/New_model/pretrained_itel50_overall_bilstm.pth')
    # model.load_state_dict(state_dict, strict=False)
    # model.load_state_dict(torch.load('/4TBHD/Janaghan/New_model/pretrained_itel50_overall_bilstm.pth'))

    # Training loop with early stopping
    # for epoch in range(max_epoch):
    #     model.train()  # Training mode
    #     total_loss = 0
        # for anchor, positive, negative, _ in train_dataloader:
        #     anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)

        #     anchor_out = model(anchor)     # [B, D]
        #     positive_out = model(positive) # [B, D]
        #     negative_out = model(negative) # [B, D]

            # loss = criterion(anchor_out, positive_out, negative_out)
    for epoch in range(max_epoch):
        model.train()  # Training mode
        total_loss = 0

        for X, Y in train_dataloader:
            # print("X",X.shape)
            # print("Y",Y)
            X, Y = X.to(device), Y.to(device) #old code

            pred = model(X)
            loss = loss_fn(pred, Y)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        
        

        n = total_loss/len(train_dataloader)
        # print(n)
        # Print epoch loss
        train_acc,train_loss = calculate_model_accuracy(model, loss_fn,train_dataloader,device)
        # new
        # train_acc,train_loss = calculate_model_accuracy(model, criterion, train_dataloader, device)
        print(f'Epoch [{epoch+1}/{max_epoch}], Training Loss: {total_loss:.4f} training accuracy: {train_acc:.2f}% training loss fn: {train_loss}')

        # # Calculate validation loss
        # model.eval()  # Evaluation mode
        # val_loss = 0
        # with torch.no_grad():
        #     for X_val, Y_val in val_dataloader:
        #         X_val, Y_val = X_val.to(device), Y_val.to(device)
        #         pred_val = model(X_val)
        #         loss_val = loss_fn(pred_val, Y_val)
        #         val_loss += loss_val.item()

        # val_loss /= len(val_dataloader)
        # print("val_loss1",val_loss)

        val_acc,val_loss = calculate_model_accuracy(model, loss_fn,val_dataloader,device)
        #new
        # val_acc,val_loss = calculate_model_accuracy(model, criterion, train_dataloader, device)
        print("val_loss2",val_loss)
        print(f'Validation Loss: {val_loss:.4f}')

        # Validation accuracy
        print(f'Validation Accuracy: {val_acc:.2f}%')

        # Check early stopping condition
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"Early stopping at epoch {epoch+1}")
            break

    # model_name = f"pretrained_{experiment_name}"
    # torch.save(model.state_dict(), f'/{model_name}.pth')
    # torch.save(model.state_dict(), '/4TBHD/Janaghan/New_model/pretrained_itel50_overall_bilstm.pth')


    # Test accuracy (after training completes or early stopping triggers)
    # test_acc ,_  = calculate_model_accuracy_test(model,loss_fn, test_dataloader,device)
    #new
    top1, top5, val_loss = calculate_model_accuracy_test(model, loss_fn, test_dataloader, device)
    print(f"Top-1 Accuracy: {top1:.2f}% | Top-5 Accuracy: {top5:.2f}% | Loss: {val_loss:.4f}")

    
    # print(f'Test Accuracy: {test_acc:.2f}%')

    # model_name = f"{experiment_name}_{hidden_size}_NumLayers-{num_layers}_Dropout-{dropout}"
    # torch.save(model.state_dict(), f'/4TBHD/Janaghan/New_model/{model_name}.h5')

    calculate_model_classwise_accuracy(model,loss_fn, test_dataloader,device,output_size,img_path,vid_name)
    
    print('Training complete.')

def collate_fn(batch):
    batch = [item for item in batch if item is not None]
    return torch.utils.data.default_collate(batch)

def read_text_file(file_path):
    with open(file_path, 'r') as f:
        return {os.path.splitext(os.path.basename(line.strip()))[0] for line in f.readlines()}
 
def extract_from_files(path_to_sequence_vector, file = "include50"):
 
    df = pd.read_pickle(path_to_sequence_vector)
    df = pd.DataFrame(df)
 
 
    # Read identifiers from text files
    train_identifiers = read_text_file(f"Pretrained_Embedding/{file}_train.txt")
    test_identifiers = read_text_file(f"Pretrained_Embedding/{file}_test.txt")
    
    # Initialize empty DataFrames with the same columns as df
    train_data = pd.DataFrame(columns=df.columns)
    test_data = pd.DataFrame(columns=df.columns)
    
    for _, row in df.iterrows():
        vid_name = row['vid_name']
 
        if vid_name in train_identifiers:
            train_data = pd.concat([train_data, row.to_frame().T], ignore_index=True)
            # print("train_data type:", type(train_data))
 
        elif vid_name in test_identifiers:
            test_data = pd.concat([test_data, row.to_frame().T], ignore_index=True)
 
 
 
    return train_data,test_data

def extract_last_element(file_path):
    with open(file_path, 'r') as file:
        return [(line.strip().split('/')[-1]).replace(".mp4","") for line in file]

# def extract_train_test_dict(train_path,test_path,overall_dict):
#     train_list = extract_last_element(train_path)
#     test_list = extract_last_element(test_path)
#     train_dict = {item: overall_dict.get(item) for item in train_list}
#     test_dict = {item: overall_dict.get(item) for item in test_list}
#     return train_dict, test_dict

# def extract_train_test_dict(train_path,test_path,val_path,overall_dict):
#     train_list = extract_last_element(train_path)
#     test_list = extract_last_element(test_path)
#     val_list = extract_last_element(val_path)
#     train_dict = {item: overall_dict.get(item) for item in train_list}
#     test_dict = {item: overall_dict.get(item) for item in test_list}
#     val_dict = {item: overall_dict.get(item) for item in val_list}
#     return train_dict, test_dict, val_dict

def extract_train_test_dict(train_path,test_path,val_path,overall_dict):
    train_list = extract_last_element(train_path)
    # print("inside extract_train_test_dict-----",train_list[0])
    test_list = extract_last_element(test_path)
    val_list = extract_last_element(val_path)
    # train_dict = {item: overall_dict.get(item) for item in train_list} 
    train_dict = {item: overall_dict.get(item) for item in train_list if overall_dict.get(item) is not None}
    print("train dict",train_dict[train_list[0]])
    test_dict = {item: overall_dict.get(item) for item in test_list if overall_dict.get(item) is not None}
    val_dict = {item: overall_dict.get(item) for item in val_list}
    all_list = [train_dict,test_dict,val_dict]
    for i in all_list:
        for key,values in i.items():
            if values is None:
                print(key)
                print("None is here")
                break
    print("cleared----------")
    return train_dict, test_dict, val_dict
def print_none_keys(dictionary, dict_name):
    none_keys = [key for key, value in dictionary.items() if value is None]
    if none_keys:
        print(f"Keys with None values in {dict_name}: {none_keys}")
    else:
        print(f"No None values in {dict_name}.")


if __name__ == '__main__':

    # Checking the disk where to run the code

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    set_random_seed(42)
    # generator = torch.Generator(device=device)
    device  = torch.device("cuda:0")
    generator = torch.Generator(device)
    
    video_dataset_path = '/4TBHD/Janaghan/codes/files/errorlog.txt'
    experiment_name = 'itel150_new' #include_50_equal_embedding_256'
    # experiment_name = 'include_overall_nowh'
    # experiment_name = "augment_check"
    # npy_dict = {}
    # # npy_dict = defaultdict(list)
    npy_base_dir = f"/data/Janaghan/Seq_model/tmp_npy_folder/{experiment_name}"
    frame_tmp_dir = '/data/Janaghan/Seq_model/tmp/frames_tmp'
    seq_npy_dict = f'/data/Janaghan/pkl_files/{experiment_name}.pkl'
    os.makedirs(npy_base_dir,exist_ok=True)
    
    config = read_config('config_dis.yaml')

    if os.path.exists(seq_npy_dict):
        print("File exists, skipping construct_npy_dictionary")

    else:        
        construct_npy_dictionary(config,npy_base_dir,video_dataset_path,seq_npy_dict)
    path_to_sequence_data = seq_npy_dict




    # path_to_sequence_data="/data/Janaghan/pkl_files/itel150_new.pkl"
    # path_to_sequence_data = "/4TBHD/Janaghan/pkl_files/include_1350.pkl"
    # path_to_sequence_data="/4TBHD/Janaghan/pkl_files/wlasl_dishands_256.pkl"
    # path_to_sequence_data = extract_active_frames(path_to_sequence_data)
    # print("path_to_sequence_data",path_to_sequence_data)
    

    # # Uncomment the below if you want to run for a specific model
    # # path_to_train = '/4TBHD/ISL/CodeBase/Sequence_Model/asl_train.pkl'
    # # path_to_val = '/4TBHD/ISL/CodeBase/Sequence_Model/asl_val.pkl'
    # # path_to_test = '/4TBHD/ISL/CodeBase/Sequence_Model/asl_test.pkl'
    # # if os.path.getsize(path_to_train) > 0:
    # #     with open(path_to_train, 'rb') as f:
    # #         train_dict = pickle.load(f)
    # # if os.path.getsize(path_to_val) > 0:
    # #     with open(path_to_val, 'rb') as f:
    # #         val_dict = pickle.load(f)
    # # if os.path.getsize(path_to_test) > 0:
    # #     with open(path_to_test, 'rb') as f:
    # #         test_dict = pickle.load(f)
    # # else:
    # #     print("The file is empty.")

    if os.path.getsize(path_to_sequence_data) > 0:
        with open(path_to_sequence_data, 'rb') as f:
            classification_dict = pickle.load(f)
            # print("classification_dict", classification_dict.values())
            # train_dict = pickle.load(f)
    else:
        print("The file is empty.")

    
    disjoint = True
    aug = False
    # #################################### Disjoint ##########################
    # if disjoint:
    #     train_txt = "/home/stephen/git/s2t1/ISL/Sequence_Model/include50_train_test/include50_train.txt"
    #     test_txt = "/home/stephen/git/s2t1/ISL/Sequence_Model/include50_train_test/include50_test.txt"
    #     train_dict,test_dict = extract_train_test_dict(train_txt,test_txt,classification_dict)
    #     print("train_dict",train_dict['ai4b_paint_15'])
    # else:
    #     # Split keys into train and test (80%-20% split)
    #     keys = list(classification_dict.keys())
    #     train_keys, test_keys = train_test_split(keys, test_size=0.1, random_state=42)
    #     train_dict = {k: classification_dict[k] for k in train_keys}
    #     test_dict = {k: classification_dict[k] for k in test_keys}
    if disjoint:
        # train_txt = "/4TBHD/Janaghan/Text_files/MSASL100_train.txt"
        # test_txt = "/4TBHD/Janaghan/Text_files/MSASL100_test.txt"
        # val_txt = "/4TBHD/Janaghan/Text_files/MSASL100_val.txt"

        # train_txt = "/4TBHD/Janaghan/ai4b/Aib_O/train_test_paths/include50_disjoint_train.txt"
        # test_txt = "/4TBHD/Janaghan/ai4b/Aib_O/train_test_paths/include50_disjoint_test.txt"
        # val_txt= "/4TBHD/Janaghan/ai4b/Aib_O/train_test_paths/include50_disjoint_val.txt"

        # train_txt = "/4TBHD/Janaghan/Text_files/include260_train.txt"
        # test_txt = "/4TBHD/Janaghan/Text_files/include260_test.txt"
        # val_txt = "/4TBHD/Janaghan/Text_files/include260_val.txt"

        # train_txt = "/4TBHD/Janaghan/Text_files/include50_train.txt"
        # test_txt = "/4TBHD/Janaghan/Text_files/include50_test.txt"
        # val_txt = "/4TBHD/Janaghan/Text_files/include50_val.txt"
        
        train_txt = "/4TBHD/Janaghan/Text_files/itel150_train.txt"
        test_txt = "/4TBHD/Janaghan/Text_files/itel150_test.txt"
        val_txt = "/4TBHD/Janaghan/Text_files/itel150_val.txt"

        train_dict,test_dict,val_dict = extract_train_test_dict(train_txt,test_txt,val_txt,classification_dict)
    print_none_keys(train_dict, "train_dict")
    print_none_keys(test_dict, "test_dict")
    print_none_keys(val_dict, "val_dict")   
        
    # # else:
    # #     # Split keys into train and test (80%-20% split)
    # #     keys = list(classification_dict.keys())
    # #     temp_keys, test_keys = train_test_split(keys, test_size=0.1, random_state=42)
    # #     train_keys, val_keys = train_test_split(keys, test_size=0.1, random_state=42)
    # #     train_dict = {k: classification_dict[k] for k in train_keys}
    # #     val_dict = {k: classification_dict[k] for k in val_keys}
    # #     test_dict = {k: classification_dict[k] for k in test_keys}
    # # # ########################################################################
    # # # ######################### Augmentation ##############################
    if aug:
        # aug_path = "/home/stephen/git/s2t1/ISL/Sequence_Model/resize_512*256_hands_asl100_disjoint_aug.pkl"
        aug_path = augment_npy(seq_npy_dict,train_dict)
        if os.path.getsize(aug_path) > 0:
            with open(aug_path, 'rb') as f:
                train_npy_dict = pickle.load(f)
        test_npy_dict = test_dict
        val_npy_dict = val_dict
    else:
        train_npy_dict = train_dict
        test_npy_dict = test_dict
        val_npy_dict = val_dict

    #####################################################################
    
    # train test
    # file_path_train="/data/Janaghan/Seq_model/itel150_new_expanded_train_sequence_vector_aug.pkl"
    file_path_train = f'/data/Janaghan/Seq_model/{experiment_name}_expanded_train_sequence_vector.pkl'
    file_path_val = f'/data/Janaghan/Seq_model/{experiment_name}_expanded_val_sequence_vector.pkl'
    file_path_test = f'/data/Janaghan/Seq_model/{experiment_name}_expanded_test_sequence_vector.pkl'

    dataset_size = "Expanded" # reduced/Expanded
    shift_orgin = False

    # # # construct_seq_dictionary(config,classification_dict,dataset_size,shift_orgin,save_path=file_path_2)
    # construct_seq_dictionary(config,train_npy_dict,dataset_size,shift_orgin,save_path=file_path_train)
    # construct_seq_dictionary(config,test_npy_dict,dataset_size,shift_orgin,save_path=file_path_test)
    # construct_seq_dictionary(config,val_npy_dict,dataset_size,shift_orgin,save_path=file_path_val)

    augment = False

    if augment:
        file_path_train = augment_seq(file_path_train, file_path_train) 
    # # ########################################### BiLSTM Training ###################################
    
    df_train = pd.read_pickle(file_path_train)
    df_seq_ip_train = pd.DataFrame(df_train)
    
    df_val = pd.read_pickle(file_path_val)
    df_seq_ip_val = pd.DataFrame(df_val)

    df_test = pd.read_pickle(file_path_test)
    df_seq_ip_test = pd.DataFrame(df_test)
    print('column names',df_seq_ip_train.columns)
    # print(type(df_seq_ip_train['feature_list'].iloc[0]))
    # print(df_seq_ip_train['feature_list'].iloc[0])


    X_train = df_seq_ip_train['feature_list']  # Selecting the input features
    y_train = df_seq_ip_train['labels']                  # Target labels
    print("X_train",len(df_seq_ip_train['feature_list'][1]))
    print("X_train",df_seq_ip_train['vid_name'][1])

    if any(element is None for element in X_train):
        print("The list contains NoneType elements.")
    else:
        print("The list does not contain any NoneType elements.")

    X_test = df_seq_ip_test['feature_list']  # Selecting the input features
    y_test = df_seq_ip_test['labels'] 
    img_path = df_seq_ip_test['img_path']
    vid_name = df_seq_ip_test['vid_name']

    X_val = df_seq_ip_val['feature_list']  # Selecting the input features
    y_val = df_seq_ip_val['labels'] 

    print(np.unique(y_train))

    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    X_val = X_val.reset_index(drop=True)

    print(np.unique(y_train))
    print(np.unique(y_test))
    print(np.unique(y_val))
    print(len(np.unique(y_train)))
    print(len(np.unique(y_test)))
    print(len(np.unique(y_val)))

    # from sklearn.preprocessing import StandardScaler


    # # Step 1: Flatten all time steps into one array for fitting
    # all_timesteps = np.concatenate([np.array(seq) for seq in X_train], axis=0)  # Shape: (total_timesteps, 296)

    # # Step 2: Fit the scaler on all training time steps
    # scaler = StandardScaler()
    # scaler.fit(all_timesteps)

    # # Step 3: Transform each sample (each is a 2D array of shape (T, 296))
    # X_train = [scaler.transform(np.array(seq)) for seq in X_train]
    # X_val = [scaler.transform(np.array(seq)) for seq in X_val]
    # X_test = [scaler.transform(np.array(seq)) for seq in X_test]

    
    # device  = torch.device("cuda:0")
    # generator = torch.Generator(device)

    train_dataset = SequenceClassificationDataset(X_train,y_train)
    val_dataset = SequenceClassificationDataset(X_val,y_val)
    test_dataset = SequenceClassificationDataset(X_test,y_test)

    # train_dataset = TripletDataset(X_train,y_train)
    # val_dataset = TripletDataset(X_val,y_val)
    # test_dataset = TripletDataset(X_test,y_test)

    train_dataloader = torch.utils.data.DataLoader(train_dataset,shuffle=True,generator=generator)
    val_dataloader = torch.utils.data.DataLoader(val_dataset,shuffle=False,generator=generator)
    test_dataloader = torch.utils.data.DataLoader(test_dataset,shuffle=False,generator=generator)

    # Comment the below when not doing sweep
    # input_size = 348 # 349 #776 #2368
    # hidden_size = 64 #64
    # num_layers =  3 #3  #5
    # output_size =  50
    # dropout = 0.3   # 0.3 #0.5
    # max_epoch = 1000
    # learning_rate = 0.0001              # Transfer Learning
    # nhead = 6

    input_size = 348 # 348 #776 #2368
    hidden_size = 256 #256 #64
    num_layers =  1 #3128  #5
    output_size =  150
    dropout = 0.3  # 0.3 #0.5
    max_epoch = 1000
    learning_rate = 0.001

    
    # input_size = 348 # 348 #776 #2368
    # hidden_size = 64 #64
    # num_layers =  2 #3128  #5
    # output_size =  150
    # dropout = 0.5   # 0.3 #0.5
    # max_epoch = 1000
    # learning_rate = 0.0001
    
    nhead = 6
   		
    seq_model = 'BiLSTM'
    # seq_model = 'Transformer'
    # seq_model = STGCN

    # model = STGCN(
    # input_size,
    # hidden_size,
    # num_layers,
    # output_size,
    # dropout,
    # )

    model = Classifier(seq_model,input_size, hidden_size, num_layers, output_size ,dropout) 
    # model = Classifier(seq_model,input_size, hidden_size, num_layers, output_size ,dropout,nhead) 
    # model = STGCN_Block(seq_model, input_size, hidden_size, num_layers, output_size, dropout)

    model.to(device)
    # for name, param in model.named_parameters():
    #     if "output_size" in name:  # Replace with the actual layer name or condition
    #         param.requires_grad = True

    # label_counts = Counter(y_train)
    # total_samples = len(y_train)
    # class_weights = []
    # for i in range(output_size):
    #     count = label_counts.get(i, 1)  # Default to 1 to avoid division by zero
    #     class_weights.append(total_samples / count)

    # Move to device (GPU if available)
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # loss_fn = nn.CrossEntropyLoss()
    loss_fn = nn.CrossEntropyLoss()
    # loss_fn=nn.CrossEntropyLoss(weight=class_weights)
    # optimizer = optim.Adam(model.parameters(), lr=learning_rate,weight_decay=1e-4)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate,weight_decay=1e-4)
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)


    
    # criterion = nn.TripletMarginLoss(margin=0.2)
    # checkpoint = torch.load("/4TBHD/Janaghan/New_model/itel_include_wlasl_finetuned.pth", map_location=device)
    # model.load_state_dict(checkpoint)

    model_name = f'{experiment_name}_LSTM_hidden-size:{hidden_size}_num-layers:{num_layers}'

    fit(model,loss_fn,optimizer,max_epoch,model_name)
    # do_sweep()

