import torch
import torch.nn as nn
import numpy as np
import math
import math
import torch
from torch.nn.parameter import Parameter
# from .. import functional as F
from torch.nn import init
from torch.nn import Module
from torch.nn.modules.utils import _single, _pair, _triple


def get_upsample_filter(size):
    """Make a 2D bilinear kernel suitable for upsampling"""
    factor = (size + 1) // 2
    if size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = np.ogrid[:size, :size]
    filter = (1 - abs(og[0] - center) / factor) * \
             (1 - abs(og[1] - center) / factor)
    return torch.from_numpy(filter).float()


def get_WB_filter(size):
    """make a 2D weight bilinear kernel suitable for WB_Conv"""
    ligne = []
    colonne = []
    for i in range(size):
        if (i + 1) <= np.floor(math.sqrt(16)):
            ligne.append(i + 1)
            colonne.append(i + 1)
        else:
            ligne.append(ligne[i - 1] - 1.0)
            colonne.append(colonne[i - 1] - 1.0)
    BilinearFilter = np.zeros(size * size)
    for i in range(size):
        for j in range(size):
            BilinearFilter[(j + i * size)] = (ligne[i] * colonne[j] / 16)
    filter0 = np.reshape(BilinearFilter, (7, 7))
    return torch.from_numpy(filter0).float()

def get_WB_filter_msfa(msfa_size):
    """make a 2D weight bilinear kernel suitable for WB_Conv"""
    size = 2*msfa_size-1
    ligne = []
    colonne = []
    for i in range(size):
        if (i + 1) <= np.floor(math.sqrt(msfa_size**2)):
            ligne.append(i + 1)
            colonne.append(i + 1)
        else:
            ligne.append(ligne[i - 1] - 1.0)
            colonne.append(colonne[i - 1] - 1.0)
    BilinearFilter = np.zeros(size * size)
    for i in range(size):
        for j in range(size):
            BilinearFilter[(j + i * size)] = (ligne[i] * colonne[j] / (msfa_size**2))
    filter0 = np.reshape(BilinearFilter, (size, size))
    return torch.from_numpy(filter0).float()

class _Conv_Block(nn.Module):
    def __init__(self):
        super(_Conv_Block, self).__init__()
        self.relu = nn.PReLU()
        self.cov_block = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.PReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1, bias=True),
            nn.PReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1, padding=1, bias=True),
        )

    def forward(self, x):
        residual = x
        output_1 = self.cov_block(x)
        output_2 = torch.add(output_1, residual)
        # output = output + residual
        output_3 = self.relu(output_2)
        return output_3

class _Conv3D_Block(nn.Module):
    def __init__(self, inC, outC):
        super(_Conv3D_Block, self).__init__()
        self.conv = nn.Conv3d(in_channels=inC, out_channels=outC, kernel_size=3, stride=1, padding=1, bias=True)
        self.relu = nn.ReLU()
        self.cov_block = nn.Sequential(
            nn.Conv3d(in_channels=inC, out_channels=outC, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(),
            nn.Conv3d(in_channels=outC, out_channels=outC, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(),
        )

    def forward(self, x):
        residual = x
        output = self.cov_block(x)
        residual_1 = self.conv(residual)
        residual_2 = self.relu(residual_1)
        output = torch.add(output, residual_2)
        # output += residual
        return output

class _Conv3D_Block_1(nn.Module):
    def __init__(self, inC, outC):
        super(_Conv3D_Block_1, self).__init__()
        self.conv = nn.Conv3d(in_channels=inC, out_channels=outC, kernel_size=3, stride=1, padding=1, bias=True)
        self.relu = nn.ReLU()
        self.cov_block = nn.Sequential(
            nn.Conv3d(in_channels=inC, out_channels=outC, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(),
            nn.Conv3d(in_channels=outC, out_channels=outC, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(),
            nn.Conv3d(in_channels=outC, out_channels=outC, kernel_size=3, stride=1, padding=1, bias=True),
            nn.ReLU(),
        )

    def forward(self, x):
        residual = x
        output = self.cov_block(x)
        residual_1 = self.conv(residual)
        residual_2 = self.relu(residual_1)
        output = torch.add(output, residual_2)
        # output += residual
        return output


class Net(nn.Module):
    def __init__(self, msfa_size):
        super(Net, self).__init__()
        self.scale = 1
        self.outC = msfa_size**2
        if msfa_size == 5:
            self.mcm_ksize = msfa_size + 2
        else:
            self.mcm_ksize = 5
        self.WB_Conv = nn.Conv2d(in_channels=msfa_size**2, out_channels=msfa_size**2, kernel_size=2*msfa_size-1, stride=1, padding=msfa_size-1, bias=False, groups=msfa_size**2)
        self.convt_F1 = self.make_3Dlayer(_Conv3D_Block, 1, 2*msfa_size)
        self.convt_F2 = self.make_3Dlayer(_Conv3D_Block, 2*msfa_size, msfa_size**2)
        self.convt_F3 = self.make_3Dlayer(_Conv3D_Block_1, msfa_size**2, 2*msfa_size**2)
        self.convt_F4 = self.make_3Dlayer(_Conv3D_Block_1, 2*msfa_size**2, (2*msfa_size)**2)
        self.convt_F5 = self.make_3Dlayer(_Conv3D_Block_1, (2*msfa_size)**2, (2*msfa_size)**2)
        self.rec_Conv = nn.Conv3d(in_channels=(2*msfa_size)**2, out_channels=1, kernel_size=1, stride=1, padding=0, bias=True)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
                if m.groups == msfa_size ** 2:
                    c1, c2, h, w = m.weight.data.size()
                    WB = get_WB_filter_msfa(msfa_size)
                    for i in m.parameters():
                        i.requires_grad = False
                    m.weight.data = WB.view(1, 1, h, w).repeat(c1, c2, 1, 1)
                if m.bias is not None:
                    m.bias.data.zero_()

    def make_layer(self, block):
        layers = []
        layers.append(block())
        return nn.Sequential(*layers)

    def make_3Dlayer(self, block, inC, outC):
        layers = []
        layers.append(block(inC, outC))
        return nn.Sequential(*layers)

    def forward_once(self, x):
        x1 = self.front_conv_input(x)
        x2 = self.convt_F1(x1)
        out = self.convt_F2(x2)
        return out

    def repeat_y(self, y):
        scale_int = math.ceil(self.scale)
        N, C, H, W = y.size()
        y = y.view(N, C, H, 1, W, 1)

        y = torch.cat([y] * scale_int, 3)
        y = torch.cat([y] * scale_int, 5).permute(0, 3, 5, 1, 2, 4)

        return y.contiguous().view(-1, C, H, W)

    def forward(self, data, pos_mat):
        x, y = data
        WB = self.WB_Conv(x)
        N, D, H, W = WB.size()
        WB = WB.view(N, 1, D, H, W)
        F1 = self.convt_F1(WB)
        F2 = self.convt_F2(F1)
        F3 = self.convt_F3(F2)
        F4 = self.convt_F4(F3)
        F5 = self.convt_F5(F4)
        F6 = self.rec_Conv(F5)
        F7 = torch.add(F6, WB)
        N, C, D, H, W = F7.size()
        F8= F7.view(N,D,H,W)
        return  F8


class L1_Charbonnier_loss(nn.Module):
    """L1 Charbonnierloss."""

    def __init__(self):
        super(L1_Charbonnier_loss, self).__init__()
        self.eps = 1e-6

    def forward(self, X, Y):
        diff = torch.add(X, -Y)
        error = torch.sqrt(diff * diff + self.eps)
        loss = torch.sum(error)
        return loss