import torch
import torch.nn as nn
from torch.autograd import Variable
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
from libtiff import TIFFfile, TIFFimage
from sklearn.metrics import  mean_squared_error
from os import listdir
from os.path import join
from PIL import Image
import random
import os
import math
import cv2

def flatten_and_normalize(arr):
    """
    Vectorize a NxMxC matrix and normalize it for error calculation
    :param arr: Array to vectorize
    :return: Normalized N*MxC array
    """
    h, w, c = arr.shape
    arr = arr.reshape([h * w, c])
    norms = np.linalg.norm(arr, ord=2, axis=-1)
    norms[norms == 0] = 1  # remove zero division problems

    return arr / norms[:, np.newaxis]


def normalization(x):
    """"
    归一化到区间{0,1]
    返回副本
    """
    _range = np.max(x) - np.min(x)
    return (x - np.min(x)) / _range


def computePlanck_full(temp, wavevector):
    """ output the value of illumination which size is the same as the wavevector"""
    wl = wavevector * 1.E-009
    wl_5 = np.power(wl, -5.0)
    M = np.divide((3.7418E-016 * wl_5), (np.exp(0.014388 / np.multiply(temp, wl)) - 1.0))
    return M

def compute_sam(a, b):
    """
    spectral angle mapper

    :param a: first array
    :param b: second array with the same shape

    :return: mean of per pixel SAM
    """
    assert a.shape == b.shape
    # normalize each array per pixel, so the dot product will be determined only by the angle
    a = flatten_and_normalize(a)
    b = flatten_and_normalize(b)
    angles = np.sum(a * b, axis=1)
    angles = np.clip(angles, -1, 1)
    sams = np.arccos(angles)

    return sams.mean()

def compute_mse(a, b):
    """
    Compute the mean squared error between two arrays

    :param a: first array
    :param b: second array with the same shape

    :return: MSE(a, b)
    """
    assert a.shape == b.shape
    diff = a - b
    return np.power(diff, 2)

def compute_psnr(a, b, peak):
    """
    compute the peak SNR between two arrays

    :param a: first array
    :param b: second array with the same shape
    :param peak: scalar of peak signal value (e.g. 255, 1023)

    :return: psnr (scalar)
    """
    sqrd_error = compute_mse(a, b)
    mse = sqrd_error.mean()
    # TODO do we want to take psnr of every pixel first and then mean?
    # return 10 * np.log10((peak ^ 2) / mse), mse
    psnr = 10 * np.log10((peak ** 2) / mse)
    return psnr, mse

def multiband_psnr(x_true, x_pred):
    """
    input：多个波段
    func：计算每个波段的PSNR并返回平均值
    error：使用掩码来跳过最大值为零的波段
    """
    n_bands = x_true.shape[2]
    PSNR = np.zeros(n_bands)
    MSE = np.zeros(n_bands)
    mask = np.ones(n_bands)
    x_true=x_true[:,:,:]
    for k in range(n_bands):
        x_true_k = x_true[  :, :,k].reshape([-1])
        x_pred_k = x_pred[  :, :,k,].reshape([-1])

        MSE[k] = mean_squared_error(x_true_k, x_pred_k, )


        MAX_k = np.max(x_true_k)
        if MAX_k != 0 :
            # PSNR[k] = 10 * math.log10(math.pow(MAX_k, 2) / MSE[k])
            PSNR[k] = 10 * math.log10(math.pow(255, 2) / MSE[k])
            #print ('P', PSNR[k])
        else:
            mask[k] = 0

    psnr = PSNR.sum() / mask.sum()
    mse = MSE.mean()
    # print('psnr', psnr)
    # print('mse', mse)
    return psnr, mse

def multi_psnr(img, img2, peak=1.0):
    """
    compute the peak SNR between two arrays
    :param a: first array
    :param b: second array with the same shape
    :param peak: scalar of peak signal value (e.g. 255, 1023)
    :return: psnr (scalar)
    """
    sqrd_error = compute_mse(img, img2)
    mse = sqrd_error.mean()
    # TODO do we want to take psnr of every pixel first and then mean?
    # return 10 * np.log10((peak ^ 2) / mse), mse
    psnr = 10 * np.log10((peak ** 2) / mse)

    return psnr
    
def PSNR(pred, gt, shave_border=0):
    """
    input：二维数组
    params：裁剪掉图像边缘的 shave_border 个像素
    func：计算整体的PSNR值
    error：在RMSE为零时返回特定的PSNR值
    """
    height, width = pred.shape[:2]
    pred = pred[shave_border:height - shave_border, shave_border:width - shave_border]
    gt = gt[shave_border:height - shave_border, shave_border:width - shave_border]
    imdff = pred - gt
    rmse = math.sqrt(np.mean(imdff ** 2))
    if rmse == 0:
        return 100
    return 20 * math.log10(255.0 / rmse)

def com_sam(x_true,x_pre):
    buff1 = x_true*x_pre
    buff_sin = x_true[:,:,0]
    buff_sin1 = x_pre[:, :, 0]
    buff2 = np.sum(buff1, 2)
    buff2[buff2 == 0] = 2.2204e-16
    buff4 = np.sqrt(np.sum(x_true * x_true, 2))
    buff4[buff4 == 0] = 2.2204e-16
    buff5 = np.sqrt(np.sum(x_pre * x_pre, 2))
    buff5[buff5 == 0] = 2.2204e-16
    buff6 = buff2/buff4
    buff8 = buff6/buff5
    buff8[buff8 > 1] = 1
    buff10 = np.arccos(buff8)
    buff9 = np.mean(np.arccos(buff8))
    SAM = (buff9) * 180 / np.pi
    return SAM

def ssim(x_true,x_pre):

    num=x_true.shape[2]
    ssimm=np.zeros(num)
    c1=0.0001
    c2=0.0009
    n=0
    for x in range(x_true.shape[2]):
        z = np.reshape(x_pre[:, :,x], [-1])
        sa=np.reshape(x_true[:,:,x],[-1])
        y=[z,sa]
        cov=np.cov(y)
        oz=cov[0,0]
        osa=cov[1,1]
        ozsa=cov[0,1]
        ez=np.mean(z)
        esa=np.mean(sa)
        ssimm[n]=((2*ez*esa+c1)*(2*ozsa+c2))/((ez*ez+esa*esa+c1)*(oz+osa+c2))
        n=n+1
    SSIM=np.mean(ssimm)
    # print ('SSIM',SSIM)
    return SSIM


def _ssim(img, img2, peak):
    """Calculate SSIM (structural similarity) for one channel images.
    It is called by func:`calculate_ssim`.
    Args:
        img (ndarray): Images with range [0, 255] with order 'HWC'.
        img2 (ndarray): Images with range [0, 255] with order 'HWC'.
    Returns:
        float: ssim result.
    """

    c1 = (0.01 * peak)**2
    c2 = (0.03 * peak)**2
    img = img.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(img**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))

    return ssim_map.mean()

def reorder_image(img, input_order='HWC'):
    """Reorder images to 'HWC' order.

    If the input_order is (h, w), return (h, w, 1);
    If the input_order is (c, h, w), return (h, w, c);
    If the input_order is (h, w, c), return as it is.

    Args:
        img (ndarray): Input image.
        input_order (str): Whether the input order is 'HWC' or 'CHW'.
            If the input image shape is (h, w), input_order will not have
            effects. Default: 'HWC'.

    Returns:
        ndarray: reordered image.
    """

    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f"Wrong input_order {input_order}. Supported input_orders are 'HWC' and 'CHW'")
    if len(img.shape) == 2:
        img = img[..., None]
    if input_order == 'CHW':
        img = img.transpose(1, 2, 0)
    return img
    
def multi_ssim(img, img2, peak=1.0, input_order='HWC'):
    """Calculate SSIM (structural similarity).
    Ref:
    Image quality assessment: From error visibility to structural similarity
    The results are the same as that of the official released MATLAB code in
    https://ece.uwaterloo.ca/~z70wang/research/ssim/.

    For three-channel images, SSIM is calculated for each channel and then
    averaged.

    Args:
        img (ndarray): Images with range [0, 255].
        img2 (ndarray): Images with range [0, 255].
        crop_border (int): Cropped pixels in each edge of an image. These
            pixels are not involved in the SSIM calculation.
        input_order (str): Whether the input order is 'HWC' or 'CHW'.
            Default: 'HWC'.
    Returns:
        float: ssim result.
    """
    img = reorder_image(img, input_order=input_order)
    img2 = reorder_image(img2, input_order=input_order)
    img = img.astype(np.float64)
    img2 = img2.astype(np.float64)

    ssims = []
    for i in range(img.shape[2]):
        ssims.append(_ssim(img[..., i], img2[..., i], peak))

    return np.array(ssims).mean()