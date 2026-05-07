import torch
import torch.nn as nn
from torch.nn import init

# Define LSTM Neural Networks
class PolyBiLstmRNN(nn.Module):
    """
        Parameters：
        - input_size: feature size
        - hidden_size: number of hidden units
        - output_size: number of output
        - num_layers: layers of LSTM to stack
    """
 
    def __init__(self, input_size, hidden_size=1, output_size=1, num_layers=2):
        super(PolyBiLstmRNN, self).__init__()
 
        self.lstm1 = nn.LSTM(input_size, hidden_size, num_layers, bidirectional=False)  # utilize the LSTM model in torch.nn
        self.lstm2 = nn.LSTM(input_size, hidden_size, num_layers, bidirectional=False)  # utilize the LSTM model in torch.nn
        self.linear1 = nn.Linear(hidden_size*2, output_size) # 全连接层
 
    def forward(self, _x):
        _x = _x.unsqueeze(0)
        # print("x1.shape", _x.shape)    # [1, 32, 3]

        # _x = _x.permute(2, 1, 0)
        # print("x2.shape", _x.shape)    # [3, 32, 1]

        x1, _ = self.lstm1(_x)
        x2, _ = self.lstm2(_x)
        # print("x3.shape", x.shape)        # [1, 32, 20]
        x = torch.cat((x1,x2), dim=-1)
        # x = x.permute(1, 2, 0).contiguous()
    
        s, b, h = x.shape
        x = x.view(s * b, h)
        # print("x3.shape", x.shape)        # [32, 20]
        x = self.linear1(x)
        # print("x4.shape", x.shape)        # [32, 1]

        # x = x.view(s, b, -1)
        # print("x5.shape", x.shape)        # [1, 32, 1]
        return x
