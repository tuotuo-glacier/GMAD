import sys
sys.path.append('../')
import tarfile
from os import remove
from os.path import exists, join, basename
from six.moves import urllib
from torchvision.transforms import Compose, CenterCrop, ToTensor, Resize, ToPILImage

from .dataset import *

def calculate_valid_crop_size(crop_size, upscale_factor):
    return crop_size - (crop_size % upscale_factor)


def input_transform( ):
    return Compose([
        # ToPILImage(),
        # CenterCrop(crop_size),
        # Resize(crop_size // upscale_factor),
        ToTensor(),
    ])


def target_transform( ):
    return Compose([
        # CenterCrop(crop_size),
        ToTensor(),
    ])


# for Raw
def get_real_mosaic(opt):
    return RawDatasetFromFolder(opt,
                             opt.test_root,
                             input_transform=input_transform( ),
                             )       
# NTIRE is .mat file
def get_train_NTIRE(opt):
    return DatasetFromFolder(opt,
                             opt.train_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment = True
                             )
def get_val_NTIRE(opt):
    return DatasetFromFolder(opt,
                             opt.val_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )

def get_test_NTIRE(opt):
    return DatasetFromFolder(opt,
                             opt.test_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )

# Stereo is .tiff file
def get_train_Stereo(opt):
    return DatasetFromFolder(opt,
                             opt.train_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment = True
                             )
def get_val_Stereo(opt):
    return DatasetFromFolder(opt,
                             opt.val_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )
                             
def get_test_Stereo_dip(opt):
    return DatasetFromFolder(opt,
                             opt.test_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )

# ICVL16 is .tiff file
def get_train_ICVL(opt):
    return DatasetFromFolder(opt,
                             opt.train_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment = True
                             )
def get_val_ICVL(opt):
    return DatasetFromFolder(opt,
                             opt.val_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )

def get_test_ICVL(opt):
    return DatasetFromFolder(opt,
                             opt.test_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )

# CAVE16 is .tiff file
def get_train_CAVE16(opt):
    return DatasetFromFolder(opt,
                             opt.train_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment = True
                             )
def get_val_CAVE16(opt):
    return DatasetFromFolder(opt,
                             opt.val_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )

def get_test_CAVE16(opt):
    return DatasetFromFolder(opt,
                             opt.test_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )             
     
# for mosaic25                          
def get_train_mosaic25_dip(opt):
    return DatasetFromFolder(opt,
                             opt.train_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=True
                             )   
                                   
def get_val_mosaic25_dip(opt):
    return DatasetFromFolder(opt,
                             opt.val_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )  
def get_test_mosaic25_dip(opt):
    return DatasetFromFolder(opt,
                             opt.test_root,
                             input_transform=input_transform(),
                             target_transform=target_transform(),
                             augment=False
                             )  
                        