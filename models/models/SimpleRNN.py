import torch
import torch.nn as nn
from torch.nn import init

# class SimpleRNN(nn.Module):
#     def __init__(self, x_size, hidden_size, n_layers, batch_size, output_size):
#         super(SimpleRNN, self).__init__()
#         self.hidden_size = hidden_size
#         self.n_layers = n_layers
#         self.batch_size = batch_size
#         #self.inp = nn.Linear(1, hidden_size) 
#         self.rnn = nn.RNN(x_size, hidden_size, n_layers, batch_first=True)
#         self.out = nn.Linear(hidden_size, output_size) # 10 in and 10 out
 
#     def forward(self, inputs):
#         hidden = self.__init__hidden()
#         # print("Forward hidden {}".format(hidden.shape))   # Forward hidden torch.Size([1, 16, 32])
#         # print("Forward inps {}".format(inputs.shape))     # Forward inps torch.Size([16, 3])
#         # train_x.double().unsqueeze(2), hidden_size
#         output, hidden = self.rnn(inputs.float().unsqueeze(2), hidden.float())
#         # print("Out1 {}".format(output.shape))             # [16, 3, 32]
#         output = self.out(output.float())
#         # print("Forward outputs {}".format(output.shape))     # [16, 3, 1]
 
#         return output
 
#     def __init__hidden(self):
#         hidden = torch.zeros(self.n_layers, self.batch_size, self.hidden_size, dtype=torch.float64)
#         return hidden

class SimpleRNN(nn.Module):
    """
    Deep recurrent neural networks for hyperspectral image classification
    Lichao Mou, Pedram Ghamisi, Xiao Xang Zhu
    https://ieeexplore.ieee.org/document/7914752/
    """

    @staticmethod
    def weight_init(m):
        # All weight matrices in our RNN and bias vectors are initialized with a uniform distribution, and the values of these weight matrices and bias vectors are initialized in the range [−0.1,0.1]
        if isinstance(m, (nn.Linear, nn.GRU)):
            init.uniform_(m.weight.data, -0.1, 0.1)
            init.uniform_(m.bias.data, -0.1, 0.1)

    def __init__(self, input_channels, hidden_size):
        # The proposed network model uses a single recurrent layer that adopts our modified GRUs of size 64 with sigmoid gate activation and PRetanh activation functions for hidden representations
        super(SimpleRNN, self).__init__()
        self.input_channels = input_channels
        self.hidden_size = hidden_size
        # #(each_input_size, hidden_state, num_layers
        self.gru = nn.GRU(1, self.hidden_size[0], 1, bidirectional=False)  # TODO: try to change this ?
        self.gru_bn = nn.BatchNorm1d(self.hidden_size[0] * input_channels)
        
        self.tanh = nn.Tanh()
        self.fc = nn.Linear(self.hidden_size[0] * input_channels, 1)

    def forward(self, x):
        # x = x.squeeze()
        # print(x.size())
        x = x.unsqueeze(0)
        # print("x1", x.size())     # [1, 32, 3]
        # x is in 1, N, C but we expect C, N, 1 for GRU layer
        x = x.permute(2, 1, 0)
        # print("x2", x.size())     # [3, 32, 1]

        x = self.gru(x)[0]
        # x is in C, N, 64, we permute back
        x = x.permute(1, 2, 0).contiguous()
        # print("x3", x.size())     # [32, 16, 3]

        x = x.view(x.size(0), -1)
        # print("x4", x.size())     # [32, 48]

        x = self.gru_bn(x)
        x = self.tanh(x)
        x = self.fc(x)
        # print("fc.shape", x.shape)        # [32, 1]
        return x



# https://blog.csdn.net/HiWangWenBing/article/details/121526014