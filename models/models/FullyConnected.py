import torch
import torch.nn as nn
from torch.nn import functional as F

class FullyConnected(nn.Module):
    def __init__(self, x_size, hidden_size):
        super(FullyConnected, self).__init__()
        self.hidden_size = hidden_size
 
        self.linear_with_tanh = nn.Sequential(
            nn.Linear(x_size, self.hidden_size[0]),
            nn.Tanh(),
            nn.Linear(self.hidden_size[0], self.hidden_size[1]),
            nn.Tanh(),
            nn.Linear(self.hidden_size[1], 1)
        )
        
    def forward(self, x):
        # print("x", x.shape)       # [16, 3]
        yhat = self.linear_with_tanh(x)
        # print("yhat", yhat.shape)     # [16, 1]
        
        return yhat

# https://blog.csdn.net/HiWangWenBing/article/details/121526014