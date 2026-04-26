import sys
import argparse, os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ['NCCL_P2P_DISABLE']='1' 
os.environ['CUDA_LAUNCH_BLOCKING']='1' 

import time
import torch
import random
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
from network.lapsrn import L1_Charbonnier_mean_loss, L1_Charbonnier_loss
from network.USD_LSA import reconstruction_loss
# network
from network.lapsrn import DeepNet_NRITE as GMAD
from network.MCAN import Net as MCAN
from network.USD_LSA import Mpattern_opt as USD
from network.SpNet import resblock, conv_relu_res_relu_block
from network.InNet import Net as InNet


from network.USD_LSA import get_sparsecube_raw, transform_opt
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from dataset.data import *
from sets import *

def parse_option():
    # Training settings
    parser = argparse.ArgumentParser(description="PyTorch LapSRN")
      
    parser.add_argument("--mode", type=str, default='test') 
    parser.add_argument("--network", type=str, default="USD_LSA")
    
    parser.add_argument("--dataset_name", default="CAVE", type=str, help="CAVE, CAVE_dip, NTIRE, Mosaic25, Mosaic25_dip, Stereo, Stereo_dip, ICVL")
    parser.add_argument('--msfa_size', '-uf',  type=int,    default=4,     help="the size of square msfa")
    parser.add_argument("--patch_size",       default=0,  type=int, help="patience, Default: 8")
    
    parser.add_argument("--batchSize",        type=int, default=16,     help="training batch size, dataloader will automatically change it in pytorch.")
    parser.add_argument("--nEpochs",          type=int, default=5000,   help="number of epochs to train for")
    parser.add_argument("--lr",               type=float, default=1e-4, help="Learning Rate. Default=1e-4")
    parser.add_argument("--lr_drate",         type=float, default=0.5,  help="Learning Rate decreasing rate. Default=0.5")
    parser.add_argument("--step",             type=int, default=800,    help="Sets the learning rate to the initial LR decayed by momentum every n epochs, Default: n=10")
    parser.add_argument("--threads",          type=int, default=0,      help="Number of threads for data loader to use, Default: 1")
    parser.add_argument('--ngpus_per_node',   default=4, type=int)
    parser.add_argument("--momentum",         default=0.9, type=float,  help="Momentum, Default: 0.9")
    parser.add_argument("--weight-decay", "--wd", default=1e-4, type=float, help="weight decay, Default: 1e-4")
    parser.add_argument("--patience",          default=8, type=int,     help="patience, Default: 8")
    

    parser.add_argument('--augment_flag',      default=True,            help="whether using augment when training")
    parser.add_argument("--start-epoch",  default=1, type=int, help="Manual epoch number (useful on restarts)")

    parser.add_argument("--resume",     default="", type=str, help="Path to checkpoint (default: none)")
    parser.add_argument("--pretrained",   default="", type=str, help="path to pretrained model (default: None)")
    parser.add_argument('--train_root',   type=str, default="")
    parser.add_argument('--val_root',     type=str, default="")
    parser.add_argument('--test_root',    type=str, default="")
   
    parser.add_argument('--save_folder',       type=str, default="")    # 
    parser.add_argument('--saveOutput_flag',   default=True)
    parser.add_argument('--img_save_folder',   type=str, default="", help="output image save folder.")
    
    return parser.parse_args()

def trainAndValidate(opt, model):
    print(f"===> Loading {opt.dataset_name} datasets")    
    if opt.dataset_name == "NTIRE": 
        train_set = get_train_NTIRE(opt)
        val_set = get_val_NTIRE(opt)
    elif opt.dataset_name == "Stereo_dip":  
        train_set = get_train_Stereo(opt)
        val_set = get_val_Stereo(opt)
    elif opt.dataset_name in ["CAVE", "CAVE_dip"]: 
        train_set = get_train_CAVE16(opt)
        val_set = get_val_CAVE16(opt)
    elif opt.dataset_name == "ICVL": 
        train_set = get_train_ICVL(opt)
        val_set = get_val_ICVL(opt)
    elif opt.dataset_name == "Mosaic25_dip": 
        train_set = get_train_mosaic25_dip(opt)
        val_set = get_val_mosaic25_dip(opt)
    else:
        print("dataset is illegal.")
    train_loader = DataLoader(train_set, batch_size=opt.batchSize, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)
    print("===> Setting Optimizer")
    criterion = L1_Charbonnier_loss()
    criterion = criterion.cuda()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=opt.lr)
    
    save_opt(opt)

    print("===> Training")      
    results = {'loss': [], 'psnr': [], 'ssim': [], 'sam': []}
    for epoch in range(opt.start_epoch, opt.nEpochs + 1):
        if epoch % 5 == 1:
            val_results = val(val_loader, model, epoch, opt)
        running_results = train(train_loader, optimizer, model, criterion, epoch, opt)
          
        results['loss'].append(running_results['loss'] / running_results['batch_sizes'])
        results['psnr'].append(val_results['psnr'])
        results['ssim'].append(val_results['ssim'])
        results['sam'].append(val_results['sam'])
        
        save_statistics(opt, results, epoch)
        if epoch%5 == 0:
            save_checkpoint(opt, model, epoch)
    
def testAndLog(opt, model):
    print(f"===> Loading {opt.dataset_name} datasets")
    if opt.dataset_name == "NTIRE": 
        test_set = get_test_NTIRE(opt)
    elif opt.dataset_name == "Stereo_dip": 
        test_set = get_test_Stereo_dip(opt)
    elif opt.dataset_name in ["CAVE", "CAVE_dip"]: 
        test_set = get_test_CAVE16(opt)
    elif opt.dataset_name == "ICVL": 
        test_set = get_test_ICVL(opt)
    elif opt.dataset_name == "Mosaic25_dip": 
        test_set = get_test_mosaic25_dip(opt)
    else:
        print("dataset is illegal!")
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False)
    test_results = val(test_loader, model, 1, opt)


def test_noGT(opt, model):
    print(f"===> Loading {opt.dataset_name} datasets")
    test_set = get_real_mosaic(opt)
    test_loader = DataLoader(test_set, batch_size=1, shuffle=False)
    test(test_loader, model, 1, opt)
    
def main(opt):
    device=torch.device("cuda") 
    
    # getNetwork function
    if opt.network == 'GMAD':
        model = GMAD(opt.msfa_size)
        print("===> Building model: DeepNet_NRITE")
    if opt.network == 'MCAN':
        model = MCAN(opt.msfa_size)
        print("===> Building model: MCAN")
        # opt.lr = 2e-3 # which is work not good
    if opt.mode == 'test_noGT' or opt.mode == 'test':
        opt.patch_size = 0
    
    print(opt)
    save_opt(opt)
    # Convert generator to list to use len()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # print(f"total_param = {total_params}, trainable_params = {trainable_params}.")
    # print(f"fintune ratio = {trainable_params/total_params}.")
    model.to(device) 
    # print(model)
    # optionally resume from a checkpoint
    if opt.resume:
        if os.path.isfile(opt.resume):
            print("=> loading checkpoint '{}'".format(opt.resume))
            checkpoint = torch.load(opt.resume, map_location=lambda storage, loc: storage)
            opt.start_epoch = checkpoint["epoch"] + 1
            # new added
            new_state_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in checkpoint['model'].state_dict().items() if k in new_state_dict and new_state_dict[k].size() == v.size()}
            new_state_dict.update(pretrained_dict)
            model.load_state_dict(new_state_dict)
        else:
            print("=> no checkpoint found at '{}'".format(opt.resume))

    # optionally copy weights from a checkpoint
    if opt.pretrained:
        if os.path.isfile(opt.pretrained):
            print("=> loading model '{}'".format(opt.pretrained))
            checkpoint = torch.load(opt.pretrained, map_location=lambda storage, loc: storage)
            # new added
            new_state_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in checkpoint['model'].state_dict().items() if k in new_state_dict and new_state_dict[k].size() == v.size()}
            new_state_dict.update(pretrained_dict)
            model.load_state_dict(new_state_dict)
        else:
            print("=> no model found at '{}'".format(opt.pretrained))


    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    ###########################################################
    if opt.mode == 'train':
        print("mode: train")
        trainAndValidate(opt, model)
    elif opt.mode == 'test':
        print("mode: test")
        testAndLog(opt, model)
    elif opt.mode == 'test_noGT':
        print("mode: test with out GT")
        test_noGT(opt, model)
    else:
        print("mode is illegal")
    ###########################################################
    # Waits for everything to finish running
    end.record()
    torch.cuda.synchronize()
    print(f"time cost = {start.elapsed_time(end)} ms.")

if __name__ == "__main__":
    opt = parse_option()
    opt.seed = random.randint(1, 10000)
    torch.cuda.manual_seed(opt.seed)
    cudnn.benchmark = True

    main(opt)
