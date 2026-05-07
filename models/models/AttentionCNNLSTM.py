import torch
from torch import nn
from torch.nn import Parameter, Softmax
import math

class CAM_Module(nn.Module):
    """ Channel attention module"""
    def __init__(self, in_dim):
        super(CAM_Module, self).__init__()
        self.chanel_in = in_dim

        self.gamma = Parameter(torch.zeros(1))
        self.softmax  = Softmax(dim=-1)
    def forward(self,x):
        # print("come into attention")
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X C X C
        """
        m_batchsize, C, height = x.size()
        proj_query = x.view(m_batchsize, C, -1)
        # print(proj_query.shape)                                                 # torch.Size([B, 30, 225])
        proj_key = x.view(m_batchsize, C, -1).permute(0, 2, 1)
        # print(proj_key.shape)                                                   # torch.Size([B, 225, 30])
        energy = torch.bmm(proj_query, proj_key)
        # print(energy.shape)                                                     # torch.Size([B, 30, 30])
        energy_new = torch.max(energy, -1, keepdim=True)[0].expand_as(energy)-energy
        # print(energy_new.shape)                                                 # torch.Size([B, 30, 30])
        attention = self.softmax(energy_new)
        proj_value = x.view(m_batchsize, C, -1)
        # print(proj_value.shape)                                                 # torch.Size([B, 30, 225])

        out = torch.bmm(attention, proj_value)   # [1, 30, 30] * [1, 30, 225]
        # print(out.shape)                                                        # torch.Size([B, 30, 225])
        out = out.view(m_batchsize, C, height)
        # print(out.shape)                                                        # torch.Size([B, 30, 15, 15])

        out = self.gamma*out + x
        return out

class AttentionCNNLSTM(nn.Module):
    """
    Deep Convolutional Neural Networks for Hyperspectral Image Classification
    Wei Hu, Yangyu Huang, Li Wei, Fan Zhang and Hengchao Li
    Journal of Sensors, Volume 2015 (2015)
    https://www.hindawi.com/journals/js/2015/258619/
    """
    # def _get_final_flattened_size(self):
    #     with torch.no_grad():
    #         x = torch.zeros(1, 1, self.input_channels)
    #         x = self.pool(self.conv1(x))
    #         print("x", x.shape)        # [1, 32, 1]
    #         x = self.conv2(x)
    #     return x.numel()

    def __init__(self, input_channels, n_classes=1, kernel_size=1, pool_size=3):
        super(AttentionCNNLSTM, self).__init__()
        if kernel_size is None:
            # [In our experiments, k1 is better to be [ceil](n1/9)]
            kernel_size = math.ceil(input_channels * 9)
        # if pool_size is None:
        #     # The authors recommand that k2's value is chosen so that the pooled features have 30~40 values
        #     # ceil(kernel_size/5) gives the same values as in the paper so let's assume it's okay
        #     pool_size = math.ceil(kernel_size / 5)
        self.input_channels = input_channels

        # [The first hidden convolution layer C1 filters the n1 x 1 input data with 20 kernels of size k1 x 1]
        self.conv1 = nn.Conv1d(1, 32, kernel_size)
        self.pool = nn.MaxPool1d(pool_size)
        self.conv2 = nn.Conv1d(32, 32, kernel_size)
        self.att = CAM_Module(32)

        # self.features_size = self._get_final_flattened_size()
        self.lstm1 = nn.LSTM(32, 20, 1)
        self.lstm2 = nn.LSTM(32, 20, 1)
        # [n4 is set to be 100]
        self.fc1 = nn.Linear(40, 16)
        self.fc2 = nn.Linear(16, n_classes)

    def forward(self, x):
        # print("x1", x.shape)        # 32,3 
        # [In our design architecture, we choose the hyperbolic tangent function tanh(u)]
        # x = x.squeeze(dim=-1).squeeze(dim=-1)
        x = x.unsqueeze(1) 
        # print("x1", x.shape)        # [32, 1, 3]

        x = self.conv1(x)
        # print("x2", x.shape)          # [32, 32, 3]
        x = torch.tanh(self.pool(x))
        # print("x3", x.shape)          # [32, 32, 1]

        x = x.permute(2, 0, 1).contiguous()
        # print("x4", x.shape)          # [1, 32, 32]

        x = self.att(x)

        x1, _ = self.lstm1(x)
        x2, _ = self.lstm2(x)
        x = torch.cat((x1, x2), dim=-1)
        # print("x5", x.shape)          # [1, 32, 40]

        # print("self.features_size", self.features_size)        # 32
        x = x.view(-1, 40)
        x = torch.tanh(self.fc1(x))
        x = self.fc2(x)
        # print(x.shape)
        return x