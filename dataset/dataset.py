from os import listdir
from os.path import join
import torch
import torch.utils.data as data
from libtiff import TIFFfile
from PIL import Image
import numpy as np
import random
from utils.demosaic import mask_input, msfaTOcube, load_img, loadCube, loadMosaic, loadICVLCube
from utils.reckon import computePlanck_full
from utils.Illuminant import Illumiant_VIS
from dataset.data_info import get_data_min_max, selectBand2RGB
import string
import h5py

ALLOWED_DATASETS = ["CAVE", "CAVE_dip", "NTIRE", "Mosaic25", "Mosaic25_dip", "Stereo", "Stereo_dip","ICVL"]

def is_image_file(filename):
    return any(filename.endswith(extension) for extension in [".png", ".jpg", ".jpeg", ".tif"])


def load_img_for_msfa(filepath, msfa_size):
    tif = TIFFfile(filepath)
    picture, _ = tif.get_samples()
    img = picture[0].transpose(2, 1, 0)
    # img_test = Image.fromarray(img[:,:,1])
    _, _, c = img.shape
    img = img[:, :, 0::(c//(msfa_size**2-1))]
    return img[:, :, 0:msfa_size**2]

def randcrop(a, crop_size):
    wid, hei, nband = a.shape
    # 确保裁剪尺寸不会超过图像的任何维度
    if crop_size > wid or crop_size > hei:
        raise ValueError(f"Crop size ({crop_size}) must be less than the dimensions of the input array (h:{hei}, w:{wid}).")
    
    Width = random.randint(0, wid - crop_size)
    Height = random.randint(0, hei - crop_size)

    return a[Width:(Width + crop_size), Height:(Height + crop_size), :]

def calculate_valid_crop_size(crop_size, upscale_factor):
    return crop_size - (crop_size % upscale_factor)

def crop_msfa_cube(a, msfa_size):
    [wid, hei, _] = a.shape
    Width = wid//msfa_size*msfa_size
    Height = hei//msfa_size*msfa_size
    return a[0: Width, 0: Height, :]
           
def randcrop_multi_cube(a,b, crop_size, msfa_size):
    [wid, hei, _] = a.shape
    Width = random.randint(0, wid - crop_size)
    Height = random.randint(0, hei - crop_size)
    return a[Width:(Width + crop_size),  Height:(Height + crop_size),:],\
           b[Width:(Width + crop_size),  Height:(Height + crop_size),:]

def randcrop_realmosaic(a, crop_size, msfa_size):
    [wid, hei]=a.shape
    # Width = random.randint(0, wid - crop_size - 1)
    Width = random.randint(0, (wid - crop_size)//msfa_size)*msfa_size
    # Height = random.randint(0, hei - crop_size - 1)
    Height = random.randint(0, (hei - crop_size)//msfa_size)*msfa_size
    return a[Width:(Width + crop_size),  Height:(Height + crop_size)]

def randcrop_mosaic_cube(a, b, crop_size, msfa_size):
    [wid, hei] = a.shape
    # Width = random.randint(0, wid - crop_size - 1)
    Width = random.randint(0, (wid - crop_size)//msfa_size)*msfa_size
    # Height = random.randint(0, hei - crop_size - 1)
    Height = random.randint(0, (hei - crop_size)//msfa_size)*msfa_size
    return a[Width:(Width + crop_size),  Height:(Height + crop_size)], \
           b[Width:(Width + crop_size), Height:(Height + crop_size), :]

def randcrop_mosaic_2cube(a, b, c, crop_size, msfa_size):
    [wid, hei] = a.shape
    # Width = random.randint(0, wid - crop_size - 1)
    Width = random.randint(0, (wid - crop_size)//msfa_size)*msfa_size
    # Height = random.randint(0, hei - crop_size - 1)
    Height = random.randint(0, (hei - crop_size)//msfa_size)*msfa_size
    return a[Width:(Width + crop_size),  Height:(Height + crop_size)], \
           b[Width:(Width + crop_size), Height:(Height + crop_size), :], \
           c[Width:(Width + crop_size), Height:(Height + crop_size), :]

def randcrop_mosaic_3cube(a, b, c, d, crop_size, msfa_size):
    [wid, hei] = a.shape
    Width = random.randint(0, (wid - crop_size)//msfa_size)*msfa_size
    Height = random.randint(0, (hei - crop_size)//msfa_size)*msfa_size
    return a[Width:(Width + crop_size),  Height:(Height + crop_size)], \
           b[Width:(Width + crop_size), Height:(Height + crop_size), :], \
           c[Width:(Width + crop_size), Height:(Height + crop_size), :], \
           d[Width:(Width + crop_size), Height:(Height + crop_size), :]

def randcrop_4cube(a, b, c, d, crop_size, msfa_size):
    [wid, hei, bands] = a.shape
    # Width = random.randint(0, wid - crop_size - 1)
    Width = random.randint(0, (wid - crop_size)//msfa_size)*msfa_size
    # Height = random.randint(0, hei - crop_size - 1)
    Height = random.randint(0, (hei - crop_size)//msfa_size)*msfa_size
    return a[Width:(Width + crop_size),  Height:(Height + crop_size), :], \
           b[Width:(Width + crop_size), Height:(Height + crop_size), :], \
           c[Width:(Width + crop_size), Height:(Height + crop_size), :], \
           d[Width:(Width + crop_size), Height:(Height + crop_size), :]

class DatasetFromFolder(data.Dataset):
    def __init__(self, opt, image_dir, input_transform=None, target_transform=None, augment=False):
        super(DatasetFromFolder, self).__init__()
        self.opt = opt
        self.dataset_name = self.opt.dataset_name
        self.image_dir = image_dir
        self.image_filenames = [join(self.image_dir, x) for x in listdir(self.image_dir)]
        self.image_Names = [x.split(".")[0] for x in listdir(self.image_dir)]
        self.image_type = self.image_filenames[0].split(".")[-1]
        # print(f"self.image_type={self.image_type}")
        # random.shuffle(self.image_filenames)
        self.msfa_size = self.opt.msfa_size
        self.patch_size = self.calculate_valid_crop_size(self.opt.patch_size, self.opt.msfa_size)
        self.input_transform = input_transform
        self.target_transform = target_transform
        self.augment = augment
        self.dataset_name = self.opt.dataset_name
        self.linear_norm_flag = opt.dataset_name in ALLOWED_DATASETS

    def calculate_valid_crop_size(self, patch_size, msfa_size):
        return patch_size - (patch_size % msfa_size)

    def __len__(self):
        return len(self.image_filenames)

    @staticmethod  
    def linear_norm(data, dataset_name):
        # data: whc or hwc
        data_min, data_max = get_data_min_max(dataset_name)
        num_dims = data.ndim
        # 将 mean 和 std 转换为 合适形状 以便广播
        if num_dims == 3:  # 三维数据 whc 或 hwc
            data_min = np.array(data_min, dtype=data.dtype).reshape(1, 1, -1)
            data_max = np.array(data_max, dtype=data.dtype).reshape(1, 1, -1)
        elif num_dims == 2:  # 二维数据 hc 或 wc
            data_min = np.array(data_min, dtype=data.dtype).reshape(1, -1)
            data_max = np.array(data_max, dtype=data.dtype).reshape(1, -1)
        else:
            raise ValueError("Unsupported data dimensionality. Expected 2D or 3D array.")
        out_data = (data-data_min)/(data_max-data_min)                  
        return out_data

    def augment_data(self, data):
        if np.random.uniform() < 0.5:
            data = np.fliplr(data).copy()  # 使用.copy()确保数据副本没有负步长
        if np.random.uniform() < 0.5:
            data = np.flipud(data).copy()  # 使用.copy()确保数据副本没有负步长
        if np.random.uniform() < 1.0:  # 假设总是要旋转
            data = np.rot90(data, k=np.random.randint(0, 4)).copy()  # 使用.copy()确保数据副本没有负步长
        return data
    
    def __getitem__(self, index):
        image_name = self.image_Names[index]
        
        if self.image_type in ['tiff', 'tif']:
            target = load_img(self.image_filenames[index]).astype(np.float32)     # chw->whc
        elif self.image_type == 'mat': 
            target = loadCube(self.image_filenames[index])[0].astype(np.float32)  # chw->whc
        else:
            print(f"data type {self.image_type} is unknown, only support mat and tiff file.")

        target = crop_msfa_cube(target, self.msfa_size)
        if self.patch_size:    # whc 
            target = randcrop(target, self.patch_size)
        if self.augment:
            target = self.augment_data(target)
        
        if self.linear_norm_flag:
            target = self.linear_norm(target, self.dataset_name)
        else:
            if target.max()>1.0:
                target = target/255.0
        #print(f"target.shape={target.shape}")
        
        input_image = target.copy()
        input_image = mask_input(input_image, self.msfa_size)    
        # whc to chw
        # target = target.transpose(2, 1, 0)            
        # input_image = input_image.transpose(2, 1, 0)        
        # print(f"target.shape={target.shape}")
         
        if self.input_transform:
            raw = input_image.sum(axis=2)
            raw = self.input_transform(raw)
            # raw = torch.Tensor(raw)
            # raw = raw.unsqueeze(0)
            input_image = self.input_transform(input_image)
        if self.target_transform:
            target = self.target_transform(target)

        return raw, input_image, target, image_name


# use for USD, the real-world data don't have gt
class RawDatasetFromFolder(data.Dataset):
    def __init__(self, opt, image_dir, input_transform=None):
        super(RawDatasetFromFolder, self).__init__()
        self.opt = opt
        self.image_filenames = [join(image_dir, x) for x in listdir(image_dir)]
        self.image_Names = [x.split(".")[0] for x in listdir(image_dir)]
        self.msfa_size = self.opt.msfa_size
        self.patch_size = self.opt.patch_size
        self.crop_size = calculate_valid_crop_size(self.opt.patch_size, self.opt.msfa_size)
        self.input_transform = input_transform
        self.dataset_name = self.opt.dataset_name
        self.linear_norm_flag = opt.dataset_name in ALLOWED_DATASETS
        self.image_type = self.image_filenames[0].split(".")[-1]

    @staticmethod  
    def linear_norm(data, dataset_name):
        # data: whc or hwc
        data_min, data_max = get_data_min_max(dataset_name)
        # 获取输入数据的维度数
        num_dims = data.ndim
        # 将 mean 和 std 转换为 合适形状 以便广播
        if num_dims == 3:  # 三维数据 whc 或 hwc
            data_min = np.array(data_min, dtype=data.dtype).reshape(1, 1, -1)
            data_max = np.array(data_max, dtype=data.dtype).reshape(1, 1, -1)
        elif num_dims == 2:  # 二维数据 hc 或 wc
            data_min = np.array(data_min, dtype=data.dtype).reshape(1, -1)
            data_max = np.array(data_max, dtype=data.dtype).reshape(1, -1)
        else:
            raise ValueError("Unsupported data dimensionality. Expected 2D or 3D array.")
        out_data = (data-data_min)/(data_max-data_min)                  
        return out_data

    def __getitem__(self, index):
        image_name = self.image_Names[index]
        # stereo

        if self.dataset_name in ["Mosaic25", "Mosaic25_dip"]:
            raw = Image.open(self.image_filenames[index])
            raw = np.array(raw).astype(np.float32)
        elif self.image_type in ['tiff', 'tif']:
            input_image = load_img(self.image_filenames[index]).astype(np.float32)  # whc
            input_image = input_image.transpose(1, 0, 2)
            raw = input_image.squeeze()
        if self.linear_norm_flag:
            raw = self.linear_norm(raw, self.dataset_name)
        else:
            if raw.max()>1.0:
                raw = raw/255.0
        input_image = msfaTOcube(raw, self.msfa_size)
        print(f"input_image={input_image.shape}, max={input_image.max()}")
        print(f"raw={raw.shape}, max={raw.max()}")

        if self.input_transform:
            raw = self.input_transform(raw)
            input_image = self.input_transform(input_image)

        return raw, input_image, image_name

    def __len__(self):
        return len(self.image_filenames)
        