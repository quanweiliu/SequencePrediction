import torch
import torch.nn as nn
from torch.nn import init

# class Lstm(nn.Module):

#     def __init__(self, input_channels, hidden_size):
#         # The proposed network model uses a single recurrent layer that adopts our modified GRUs of size 64 with sigmoid gate activation and PRetanh activation functions for hidden representations
#         super(Lstm, self).__init__()
#         self.input_channels = input_channels
#         self.hidden_size = hidden_size
#         # #(each_input_size, hidden_state, num_layers
#         self.gru = nn.LSTM(1, self.hidden_size[0], 1, bidirectional=False) 
#         self.gru_bn = nn.BatchNorm1d(self.hidden_size[0] * input_channels)
        
#         self.tanh = nn.Tanh()
#         self.fc = nn.Linear(self.hidden_size[0] * input_channels, 1)

#     def forward(self, x):
#         x = x.squeeze()
#         # print(x.size())
#         x = x.unsqueeze(0)
#         # print(x.size())
#         # x is in 1, N, C but we expect C, N, 1 for GRU layer
#         x = x.permute(2, 1, 0)
#         # print(x.size())
#         x = self.gru(x)[0]
#         # x is in C, N, 64, we permute back
#         x = x.permute(1, 2, 0).contiguous()
#         x = x.view(x.size(0), -1)
#         x = self.gru_bn(x)
#         x = self.tanh(x)
#         x = self.fc(x)
#         return x

# Define LSTM Neural Networks
class LstmRNN(nn.Module):
    """
        Parameters：
        - input_size: feature size
        - hidden_size: number of hidden units
        - output_size: number of output
        - num_layers: layers of LSTM to stack
    """
 
    def __init__(self, input_size, hidden_size=1, output_size=1, num_layers=2):
        super().__init__()
 
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers)  # utilize the LSTM model in torch.nn
        self.linear1 = nn.Linear(hidden_size, output_size) # 全连接层
 
    def forward(self, _x):
        _x = _x.unsqueeze(0)
        # print("x1.shape", _x.shape)    # [1, 32, 3]

        # _x = _x.permute(2, 1, 0)
        # print("x2.shape", _x.shape)    # [3, 32, 1]

        x, _ = self.lstm(_x)
        # print("x3.shape", x.shape)        # [1, 32, 20]
        # x = x.permute(1, 2, 0).contiguous()
    
        s, b, h = x.shape
        x = x.view(s * b, h)
        # print("x3.shape", x.shape)        # [32, 20]
        x = self.linear1(x)
        # print("x4.shape", x.shape)        # [32, 1]

        # x = x.view(s, b, -1)
        # print("x5.shape", x.shape)        # [1, 32, 1]
        return x

# ————————————————
# 版权声明：本文为CSDN博主「ting_qifengl」的原创文章，遵循CC 4.0 BY-SA版权协议，转载请附上原文出处链接及本声明。
# 原文链接：https://blog.csdn.net/ting_qifengl/article/details/113039454