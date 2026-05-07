import torch
import torch.nn as nn
from torch.nn import functional as F

class MLP(nn.Module):
    def __init__(self, x_size, hidden_size):
        super(MLP, self).__init__()
        self.hidden_size = hidden_size
        
        self.layer1 = nn.Linear(x_size, self.hidden_size[0])
        self.layer2 = nn.Linear(self.hidden_size[0], self.hidden_size[1])
        self.out = nn.Linear(self.hidden_size[1],1)

    def forward(self, X):
        X = F.relu(self.layer1(X))
        X = F.relu(self.layer2(X))
        X = self.out(X)
        # print("fc.shape", X.shape)        # [32, 1]
        return X