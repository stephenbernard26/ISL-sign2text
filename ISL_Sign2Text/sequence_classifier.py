"""
Author: Sandeep Kumar Suresh
        EE23S059

The code contains the model class

"""
import torch
import torch.nn as nn
import torch.optim as optim

# class Classifier(nn.Module):
#     def __init__(self, seq_model, input_size, hidden_size, num_layers, num_classes,dropout):
#         super(Classifier, self).__init__()

#         self.input_size = input_size
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#         self.seq_model = seq_model

#         if self.seq_model == 'RNN':
#             self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
#         else:    
#             self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        
#         self.dropout = nn.Dropout(p=dropout)
#         self.fc = nn.Linear(hidden_size, num_classes)
    
#     def forward(self, x):

#         x = x.float()

#         if self.seq_model == 'RNN':
#             h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device) 
#             out,_ = self.rnn(x,h0)
#         else:
#             h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#             c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#             out, _ = self.lstm(x, (h0, c0))

#         out = self.dropout(out) 
#         out = self.fc(out[:, -1, :])
        
#         return out


# class Classifier(nn.Module):
#     def __init__(self, seq_model, input_size, hidden_size, num_layers, num_classes, dropout):
#         super(Classifier, self).__init__()

#         self.input_size = input_size
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#         self.seq_model = seq_model

#         if self.seq_model == 'RNN':
#             self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
#         elif self.seq_model == 'LSTM':
#             self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
#         elif self.seq_model == 'BiLSTM':
#             self.bilstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
#         else:
#             raise ValueError("Invalid seq_model type. Choose from 'RNN', 'LSTM', or 'BiLSTM'.")

#         # Adjust the input size for the fully connected layer if using BiLSTM
#         self.fc_input_size = hidden_size * 2 if self.seq_model == 'BiLSTM' else hidden_size

#         self.dropout = nn.Dropout(p=dropout)
#         self.fc = nn.Linear(self.fc_input_size, num_classes)
    
#     def forward(self, x):Feed
#         x = x.float()

#         if self.seq_model == 'RNN':
#             h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#             out, _ = self.rnn(x, h0)
#         elif self.seq_model == 'LSTM':
#             h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#             c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#             out, _ = self.lstm(x, (h0, c0))
#         elif self.seq_model == 'BiLSTM':
#             h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)  # 2 for bidirectional
#             c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
#             out, _ = self.bilstm(x, (h0, c0))

#         out = self.dropout(out)
#         out = self.fc(out[:, -1, :])  # Take the last time-step for classification
        
#         return out


# class EarlyStopping:

#     def __init__(self, patience=5, min_delta=0):
#         self.patience = patience
#         self.min_delta = min_delta
#         self.counter = 0
#         self.best_score = None
#         self.early_stop = False

#     def __call__(self, val_loss):
#         if self.best_score is None:
#             self.best_score = val_loss
#         elif val_loss > self.best_score - self.min_delta:
#             self.counter += 1
#             if self.counter >= self.patience:
#                 self.early_stop = True
#         else:
#             self.best_score = val_loss
#             self.counter = 0


################### BiLSTM ###############################################

import torch.nn.functional as F
 
class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attn_weights = nn.Linear(hidden_size, 1, bias=False)
    
    def forward(self, rnn_output):
        attn_scores = self.attn_weights(rnn_output).squeeze(-1)  # Shape: (batch_size, seq_len)
        attn_weights = F.softmax(attn_scores, dim=1)  # Shape: (batch_size, seq_len)
        context = torch.sum(rnn_output * attn_weights.unsqueeze(-1), dim=1)  # Weighted sum
        return context
 
class Classifier(nn.Module):
    def __init__(self, seq_model, input_size, hidden_size, num_layers, num_classes, dropout):
        super(Classifier, self).__init__()
 
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.seq_model = seq_model
        # self.hidden_Layer = hidden_Layer
        
 
        if self.seq_model == 'RNN':
            self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        elif self.seq_model == 'LSTM':
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        elif self.seq_model == 'BiLSTM':
            self.bilstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
        
        else:
            raise ValueError("Invalid seq_model type. Choose from 'RNN', 'LSTM', or 'BiLSTM'.")
        # print("input_size", input_size)
        self.layer_norm = nn.LayerNorm(hidden_size * 2 if self.seq_model == 'BiLSTM' else hidden_size)
        self.attention = Attention(hidden_size * 2 if self.seq_model == 'BiLSTM' else hidden_size)
        self.fc = nn.Linear(hidden_size * 2 if self.seq_model == 'BiLSTM' else hidden_size, num_classes)
        self.dropout = nn.Dropout(p=dropout)
 
        self._initialize_weights()
 
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.RNN) or isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name or 'weight_hh' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'bias' in name:
                        nn.init.zeros_(param)
    
    def forward(self, x):
        x = x.float()
        # print(type(x)) 
        
        # print("xbefore",x)

        # Ensure input is batched
        # if x.dim() == 2:
        #     x = x.unsqueeze(0)  # Convert (seq_len, input_size) → (1, seq_len, input_size)
        #     print("x",x)

        batch_size = x.size(0)
 
        if self.seq_model == 'RNN':
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            out, _ = self.rnn(x, h0)
        elif self.seq_model == 'LSTM':
            h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
            out, _ = self.lstm(x, (h0, c0))
        elif self.seq_model == 'BiLSTM':
            h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
            c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
            out, _ = self.bilstm(x, (h0, c0))
 
        out = self.layer_norm(out)  # Apply Layer Normalization
        context = self.attention(out)  # Apply attention mechanism
        out = self.dropout(context)
        out = self.fc(out)
        
        return out
 
 ################################## 

######################## STGCN ########################################
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import math

# # --------------------------
# # Graph Convolution Unit (3D input)
# # --------------------------
# class ConvTemporalGraphical(nn.Module):
#     """Simplified GCN for 3D embeddings (N, C, T)"""
#     def __init__(self, in_channels, out_channels, kernel_size=1, bias=True):
#         super().__init__()
#         self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)

#     def forward(self, x, A=None):
#         # x: (N, C, T)
#         # ignore A since num_nodes = 1
#         x = self.conv(x)  # (N, out_channels, T)
#         return x, None

# # --------------------------
# # ST-GCN Block
# # --------------------------
# class STGCN_BLOCK(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=9, stride=1, dropout=0.5, residual=True):
#         super().__init__()
#         padding = kernel_size // 2
#         self.gcn = ConvTemporalGraphical(in_channels, out_channels)
#         self.tcn = nn.Sequential(
#             nn.BatchNorm1d(out_channels),
#             nn.ReLU(inplace=True),
#             nn.Conv1d(out_channels, out_channels, kernel_size, stride=stride, padding=padding),
#             nn.BatchNorm1d(out_channels),
#             nn.Dropout(dropout)
#         )

#         if not residual:
#             self.residual = lambda x: 0
#         elif in_channels == out_channels and stride == 1:
#             self.residual = lambda x: x
#         else:
#             self.residual = nn.Sequential(
#                 nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride),
#                 nn.BatchNorm1d(out_channels)
#             )
#         self.relu = nn.ReLU(inplace=True)

#     def forward(self, x, A=None):
#         res = self.residual(x)
#         x, _ = self.gcn(x)
#         x = self.tcn(x) + res
#         return self.relu(x), None

# # --------------------------
# # Full ST-GCN Model (3D embeddings)
# # --------------------------
# class STGCN(nn.Module):
#     def __init__(self, input_size=348, hidden_size=256, num_layers=3, num_classes=150, dropout=0.5):
#         super().__init__()
#         self.data_bn = nn.BatchNorm1d(input_size)

#         layers = []
#         in_c = input_size
#         out_c = hidden_size
#         for _ in range(num_layers):
#             layers.append(STGCN_BLOCK(in_c, out_c, kernel_size=9, dropout=dropout))
#             in_c = out_c
#         self.st_gcn_networks = nn.ModuleList(layers)

#         self.fc = nn.Linear(hidden_size, num_classes)
#         self._init_weights()

#     def _init_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Conv1d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.Linear):
#                 nn.init.xavier_uniform_(m.weight)
#                 nn.init.zeros_(m.bias)
#             elif isinstance(m, nn.BatchNorm1d):
#                 nn.init.ones_(m.weight)
#                 nn.init.zeros_(m.bias)

#     def forward(self, x):
#         """
#         x: (N, T, C)
#         returns: logits (N, num_classes)
#         """
#         # convert to (N, C, T) for Conv1d
#         x = x.permute(0, 2, 1).contiguous()
#         x = self.data_bn(x)

#         for gcn in self.st_gcn_networks:
#             x, _ = gcn(x)

#         # global average pooling over time
#         x = x.mean(dim=2)  # (N, hidden_size)
#         return self.fc(x)

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class STGCN_Block(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size=(3,3), stride=1, dropout=0.3):
#         super(STGCN_Block, self).__init__()
#         self.gcn = nn.Conv2d(in_channels, out_channels, kernel_size=(1, kernel_size[1]))
#         self.tcn = nn.Conv2d(out_channels, out_channels, kernel_size=(kernel_size[0], 1), stride=stride, padding=(1,0))
#         self.bn = nn.BatchNorm2d(out_channels)
#         self.dropout = nn.Dropout(dropout)

#     def forward(self, x):
#         x = F.relu(self.gcn(x))
#         x = self.bn(F.relu(self.tcn(x)))
#         x = self.dropout(x)
#         return x

# class STGCN(nn.Module):
#     def __init__(self, input_size, hidden_size, num_layers, dropout=0.3, num_nodes=54):
#         super(STGCN, self).__init__()
#         self.num_nodes = num_nodes
#         self.layers = nn.ModuleList()
#         # First layer: input_size -> hidden_size
#         self.layers.append(STGCN_Block(input_size, hidden_size, dropout=dropout))
#         for _ in range(num_layers - 1):
#             self.layers.append(STGCN_Block(hidden_size, hidden_size, dropout=dropout))
#         self.global_pool = nn.AdaptiveAvgPool2d((1,1))

#     def forward(self, x):
#         """
#         x: (batch, time, features)  # from .pkl file
#         """
#         # Add nodes dimension by repeating features across nodes
#         if x.dim() == 3:
#             # x: (batch, time, features)
#             x = x.unsqueeze(3)  # (batch, time, features, 1)
#             x = x.repeat(1, 1, 1, self.num_nodes)  # (batch, time, features, num_nodes)

#         # Permute to (batch, channels=features, time, nodes)
#         x = x.permute(0, 2, 1, 3)  # (batch, channels=input_size, time, num_nodes)

#         for layer in self.layers:
#             x = layer(x)

#         x = self.global_pool(x)  # (batch, hidden_size, 1, 1)
#         x = x.view(x.size(0), -1)  # flatten -> (batch, hidden_size)
#         return x


# class Classifier(nn.Module):
#     def __init__(self, seq_model, input_size, hidden_size, num_layers, output_size, dropout):
#         super(Classifier, self).__init__()
#         self.seq_model = seq_model(input_size, hidden_size, num_layers, dropout)
#         self.fc = nn.Linear(hidden_size, output_size)

#     def forward(self, x):
#         x = self.seq_model(x)
#         x = self.fc(x)
#         return x
    
 ########### Transformer #########################

# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# class Attention(nn.Module):
#     def __init__(self, hidden_size):
#         super(Attention, self).__init__()
#         self.attn_weights = nn.Linear(hidden_size, 1, bias=False)

#     def forward(self, rnn_output):  # rnn_output: (batch_size, seq_len, hidden_size)
#         attn_scores = self.attn_weights(rnn_output).squeeze(-1)  # (batch_size, seq_len)
#         attn_weights = F.softmax(attn_scores, dim=1)  # Attention over sequence
#         context = torch.sum(rnn_output * attn_weights.unsqueeze(-1), dim=1)  # Weighted sum
#         return context


# class Classifier(nn.Module):
#     def __init__(self, seq_model, input_size, hidden_size, num_layers, num_classes, dropout, nhead): #,batch_size,Feedforward_Size
#         super(Classifier, self).__init__()

#         self.seq_model = seq_model
#         self.input_size = input_size
#         self.hidden_size = hidden_size
#         self.num_layers = num_layers
#         self.nhead =nhead
#         # self.batch_size = batch_size
#         # self.Feedforward_Size = Feedforward_Size

#         if self.seq_model == 'Transformer':

#             encoder_layer = nn.TransformerEncoderLayer(
#                 d_model=input_size,
#                 nhead=nhead,
#                 # dim_feedforward=Feedforward_Size,
#                 dim_feedforward=hidden_size,
#                 dropout=dropout,
#                 activation='relu',
#                 batch_first=True
#             )

#             self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
#             rnn_output_size = input_size  # output of Transformer layer
#         else:
#             raise ValueError("Invalid seq_model type. Use 'Transformer' for this version.")

#         self.layer_norm = nn.LayerNorm(rnn_output_size)
#         self.attention = Attention(rnn_output_size)
#         self.dropout = nn.Dropout(p=dropout)
#         self.fc = nn.Linear(rnn_output_size, num_classes)

#         self._initialize_weights()

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.xavier_uniform_(m.weight)
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)

#     def forward(self, x):
#         x = x.float()  # Shape: (batch_size, seq_len, input_size)
#         batch_size = x.size(0)  

#         if self.seq_model == 'Transformer':
#             out = self.transformer(x)  # (batch_size, seq_len, input_size)

#         out = self.layer_norm(out)
#         context = self.attention(out)  # (batch_size, hidden_size)
#         out = self.dropout(context)
#         out = self.fc(out)  # (batch_size, num_classes)

#         return out

######################### BILSTM Triplet loss ########################
# import torch.nn.functional as F
# class Classifier(nn.Module):
#     def __init__(self, seq_model, input_size, hidden_size, num_layers, num_classes,dropout):
#         super(Classifier, self).__init__()

#         self.seq_model = seq_model
#         self.hidden_size = hidden_size  
#         self.num_layers = num_layers

#         if seq_model == 'RNN':
#             self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
#         elif seq_model == 'LSTM':
#             self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
#         elif seq_model == 'BiLSTM':
#             self.bilstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, bidirectional=True)
#         else:
#             raise ValueError("Invalid seq_model type")

#         final_hidden = hidden_size * 2 if seq_model == 'BiLSTM' else hidden_size
#         self.layer_norm = nn.LayerNorm(final_hidden)
#         self.attention = Attention(final_hidden)
#         self.dropout = nn.Dropout(dropout)

#         self._initialize_weights()

#     def _initialize_weights(self):
#         for m in self.modules():
#             if isinstance(m, nn.Linear):
#                 nn.init.xavier_uniform_(m.weight)
#                 if m.bias is not None:
#                     nn.init.zeros_(m.bias)
#             elif isinstance(m, (nn.RNN, nn.LSTM)):
#                 for name, param in m.named_parameters():
#                     if 'weight_ih' in name or 'weight_hh' in name:
#                         nn.init.xavier_uniform_(param)
#                     elif 'bias' in name:
#                         nn.init.zeros_(param)

#     def forward(self, x):
#         x = x.float()
#         if self.seq_model == 'RNN':
#             h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#             out, _ = self.rnn(x, h0)
#         elif self.seq_model == 'LSTM':
#             h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#             c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
#             out, _ = self.lstm(x, (h0, c0))
#         elif self.seq_model == 'BiLSTM':
#             h0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
#             c0 = torch.zeros(self.num_layers * 2, x.size(0), self.hidden_size).to(x.device)
#             out, _ = self.bilstm(x, (h0, c0))

#         out = self.layer_norm(out)
#         context = self.attention(out)
#         context = self.dropout(context)

#         # Normalize the embedding
#         return F.normalize(context, p=2, dim=1)


 
class EarlyStopping:
 
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
 
    def __call__(self, val_loss):
        if self.best_score is None:
            self.best_score = val_loss
        elif val_loss > self.best_score - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_loss
            self.counter = 0
