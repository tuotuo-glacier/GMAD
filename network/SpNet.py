import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt

def conv3x3(in_channels, out_channels):
    layer = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                     stride=1, padding=1, bias=True)
    # nn.init.orthogonal(layer.weight)
    # nn.init.constant(layer.bias, 0)
    return layer

# 
class conv_relu_res_relu_block(nn.Module):
    def __init__(self):
        super(conv_relu_res_relu_block, self).__init__()
        self.conv1 = conv3x3(64, 64)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(64, 64)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.relu1(out)
        out = self.conv2(out)
        out = torch.add(out,residual)
        out = self.relu2(out)
        return out
#
class resblock(nn.Module):
    def __init__(self, block, block_num, input_channel, output_channel):
        super(resblock, self).__init__()

        self.in_channels = input_channel
        self.out_channels = output_channel
        self.input_conv = conv3x3(self.in_channels, out_channels=64)
        self.conv_seq = self.make_layer(block, block_num)
        self.conv = conv3x3(64, 64)
        self.relu = nn.ReLU(inplace=True)
        self.output_conv = conv3x3(in_channels=64,  out_channels=self.out_channels)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # nn.init.orthogonal(m.weight)
                # nn.init.constant(m.bias, 0)
                n=m.kernel_size[0]*m.kernel_size[1]*m.out_channels
                m.weight.data.normal_(0,sqrt(2./n))

    def make_layer(self,block,num_layers):
        layers = []
        for i in range(num_layers):
            layers.append(block())
        return nn.Sequential(*layers)

    def forward(self, x):

        out = self.input_conv(x)
        residual = out
        out = self.conv_seq(out)
        out = self.conv(out)
        out = torch.add(out,residual)
        out = self.relu(out)
        out = self.output_conv(out)
        return out
