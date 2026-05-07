import torch
from torch import nn
from torch.nn import init
import math

class CNN1D(nn.Module):
    """
    Deep Convolutional Neural Networks for Hyperspectral Image Classification
    Wei Hu, Yangyu Huang, Li Wei, Fan Zhang and Hengchao Li
    Journal of Sensors, Volume 2015 (2015)
    https://www.hindawi.com/journals/js/2015/258619/
    https://blog.csdn.net/ch206265/article/details/108880708
    """
    def _get_final_flattened_size(self):
        with torch.no_grad():
            x = torch.zeros(1, 1, self.input_channels)
            x = self.pool1(self.conv1(x))
            x = self.pool2(self.conv2(x))
        return x.numel()

    def __init__(self, input_channels, n_classes=1, kernel_size=1, pool_size=2):
        super(CNN1D, self).__init__()
        if kernel_size is None:
            # [In our experiments, k1 is better to be [ceil](n1/9)]
            kernel_size = math.ceil(input_channels * 9)
        if pool_size is None:
            # The authors recommand that k2's value is chosen so that the pooled features have 30~40 values
            # ceil(kernel_size/5) gives the same values as in the paper so let's assume it's okay
            pool_size = math.ceil(kernel_size / 5)
        self.input_channels = input_channels

        # [The first hidden convolution layer C1 filters the n1 x 1 input data with 20 kernels of size k1 x 1]
        self.conv1 = nn.Conv1d(1, 96, kernel_size)
        self.pool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(96, 64, kernel_size)
        self.pool2 = nn.MaxPool1d(kernel_size=1)
        self.drop = nn.Dropout(0.2)
        self.features_size = self._get_final_flattened_size()
        # [n4 is set to be 100]
        self.fc1 = nn.Linear(self.features_size, 16)
        self.fc2 = nn.Linear(16, n_classes)

    def forward(self, x):
        # print("x1", x.shape)        # 32,3 
        # [In our design architecture, we choose the hyperbolic tangent function tanh(u)]
        # x = x.squeeze(dim=-1).squeeze(dim=-1)
        x = x.unsqueeze(1)            # 32, 1, 3

        x = self.conv1(x)
        # print("x2", x.shape)        # [32, 20, 1]
        x = torch.tanh(self.pool1(x))
        # print("x3", x.shape)        # [32, 20, 1]
        x = torch.tanh(self.pool2(self.conv2(x)))
        x = self.drop(x)
        # print("self.features_size", self.features_size)        # 20
        x = x.view(-1, self.features_size)
        x = torch.tanh(self.fc1(x))
        x = self.fc2(x)
        # print(x.shape)
        return x