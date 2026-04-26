import sys
import argparse, os
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Variable
from tqdm import tqdm
import pandas as pd
from dataset.data import *
# from progress_bar import progress_bar
from math import log10
from utils.demosaic import input_matrix_wpn as input_matrix_wpn_msfasize
from utils.demosaic import saveCube
from utils.reckon import multi_ssim, multi_psnr, com_sam
import numpy
import matplotlib.pyplot as plt
from network.USD_LSA import transform_opt, get_sparsecube_raw
import random
from dataset.data_info import selectBand2RGB, inverse_linear_norm


def saveOUT(cube, path, opt):                
    # to save in mat or tiff format
    # print("save_cube.shape =", cube.shape)     # mat.shape = (16, 480, 480)
    saveCube(path + ".mat", cube.astype(np.float32))        # shape = chw, 0~1
    """
    from libtiff import TIFFfile, TIFFimage # TIFFimage using chw format
    tiff = TIFFimage(cube.astype(np.float32), description='')
    tiff.write_file(path + ".tiff", compression='none')
    del tiff  # flushes data to disk
    """
    cube = cube.transpose(1, 2, 0) # shape = hwc, 0~1
    if 'icvl' in opt.img_save_folder.lower(): 
        cube = cube.transpose(1, 0, 2)     # rotate
    cube = selectBand2RGB(cube, opt.dataset_name)
    print("save_png.shape =", cube.shape)     # mat.shape = (16, 480, 480)
    plt.imsave(path + ".png", cube) 
    

def adjust_learning_rate(opt, optimizer, epoch):
    """Sets the learning rate to the initial LR decayed by 10 every 10 epochs"""
    lr = opt.lr * (opt.lr_drate ** (epoch // opt.step))
    return lr

def train(training_data_loader, optimizer, model, criterion, epoch, opt):
    # torch.autograd.set_detect_anomaly(True)    # debug
    
    lr = adjust_learning_rate(opt, optimizer, epoch-1)

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    # print("Epoch={}, lr={}".format(epoch, optimizer.param_groups[0]["lr"]))

    train_bar = tqdm(training_data_loader)
    running_results = {'batch_sizes': 0, 'loss': 0}
    model.train()

    # for batch_num, (raw, input, target) in enumerate(training_data_loader):
    
    for batch in train_bar:
        # iteration
        raw, input, target, img_name= Variable(batch[0].float()), Variable(batch[1].float()), Variable(batch[2], requires_grad=False), batch[3][0]

        # running_results['batch_sizes'] += batch_size
        N, C, H, W = batch[0].size()
        # print(f"input.shape={input.shape}")
        
        # N, C, H, W  = target.shape
        running_results['batch_sizes'] += N 
        
        scale_coord_map = input_matrix_wpn_msfasize(H, W, opt.msfa_size)

        raw = raw.cuda()
        input = input.cuda()    # input.shape: torch.Size([32, 16, 128, 128])
        target = target.cuda()
        scale_coord_map = scale_coord_map.cuda()

        if opt.network == "SpNet":
            out = model(input)
        else:
            out = model([input, raw], scale_coord_map)
        cube_final = out / torch.max(out)  # difference, which maps to 0~1 but change luminance
        out_fin = out.clamp(0.,1.)
        
        if opt.saveOutput_flag:  
            # img format: mat, shape = N, C, H, W
            out_fin = out_fin.detach().cpu().numpy().squeeze(0)  
            target = target.detach().cpu().numpy().squeeze(0)
            saveOUT(out_fin, opt.img_save_folder+str(img_name)+"_out" , opt)
            saveOUT(target,  opt.img_save_folder+str(img_name)+"_target" , opt)
        
        # l1 loss
        loss = criterion(out, target)

        #optimizer.zero_grad()
        #loss.backward(loss.clone().detach())
        #optimizer.step()
        optimizer.zero_grad()
        loss.backward(retain_graph = True)
        optimizer.step()       
        # Try to remove all inplace operations such as x += res and see, if this would help.
        running_results['loss'] = running_results['loss'] + loss.item()
        
        # train_bar.set_description(desc='[%d/%d] L1Loss: %.5f' % ( epoch, opt.nEpochs, running_results['loss'] / running_results['batch_sizes'] ))
    train_bar.set_description(desc='[%d/%d] running_loss: %.5f' % (epoch, opt.nEpochs, running_results['loss']) )
    
    return running_results

def val(valing_data_loader, model, epoch, opt):

    val_bar = tqdm(valing_data_loader)
    val_results = {'batch_sizes': 0, 'psnr': 0, 'ssim': 0, 'sam': 0}
    model.eval()
    sum_psnr = []
    sum_ssim = []
    sum_sam = []
    with torch.no_grad():
        # for batch_num, (raw, input, target) in enumerate(training_data_loader):
        for batch in val_bar: 
            raw, input, target, img_name= Variable(batch[0].float()), Variable(batch[1].float()), Variable(batch[2], requires_grad=False), batch[3][0]
            print(f"img_name={img_name}.")
            # print(f"raw.shape={raw.shape}, input.shape={input.shape}, target.shape={target.shape}")
            N, C, H, W = batch[0].size()
            
            val_results['batch_sizes'] += N
            scale_coord_map = input_matrix_wpn_msfasize(H, W, opt.msfa_size)

            input = input.cuda()
            raw = raw.cuda()
            target = target.cuda()
            scale_coord_map = scale_coord_map.cuda()

            if opt.network == "SpNet":
                out = model(input)
            else:
                out = model([input, raw], scale_coord_map)
            cube_final = out / torch.max(out)  # difference, which maps to 0~1 but change luminance
            out_fin = out.clamp(0., 1.)
            """
            from thop import profile
            ## 统计flops, params
            flops, params = profile(model, inputs=([input, raw], scale_coord_map, ))
            
            print('FLOPs = ' + str(flops/1000**3) + 'G')
            print('Params = ' + str(params/1000**2) + 'M')
            
            """
            # img format: mat, shape = N, C, H, W
            out_fin = out_fin.detach().cpu().numpy().squeeze(0)  
            target = target.detach().cpu().numpy().squeeze(0)  
            out_fin = out_fin.transpose(1, 2, 0)
            target = target.transpose(1, 2, 0)
            psnr = multi_psnr(out_fin, target, peak=1.0)
            ssim = multi_ssim(out_fin, target, peak=1.0)
            sam = com_sam(out_fin, target)
               
            if opt.saveOutput_flag: 
                # CHW
                out_fin = out_fin.transpose(2, 0, 1)
                target = target.transpose(2, 0, 1)
                out_fin = inverse_linear_norm(out_fin, opt.dataset_name)
                target = inverse_linear_norm(target, opt.dataset_name)
                saveOUT(out_fin, opt.img_save_folder+str(img_name)+"_out" , opt)
                saveOUT(target,  opt.img_save_folder+str(img_name)+"_target" , opt)
         
            val_bar.set_description(desc='[%d/%d], psnr: %.4f, ssim: %4f, sam: %4f. ' % ( 
                epoch, opt.nEpochs, psnr, ssim, sam))     
            sum_psnr.append(psnr)
            sum_ssim.append(ssim)  
            sum_sam.append(sam)  
    print(f"\navr_psnr={np.mean(sum_psnr):.4f}")
    print(f"avr_ssim={np.mean(sum_ssim):.4f}")
    print(f"avr_sam={np.mean(sum_sam):.4f}\n")
    val_results['psnr'] = np.mean(sum_psnr)
    val_results['ssim'] = np.mean(sum_ssim)
    val_results['sam'] = np.mean(sum_sam) 
    return val_results
    
# without gt label
def test(testing_data_loader, model, epoch, opt):
    
    test_bar = tqdm(testing_data_loader)
    test_results = {'batch_sizes': 0, 'psnr': 0}
    model.eval()

    with torch.no_grad():
        # for batch_num, (raw, input, target) in enumerate(training_data_loader):
        for batch in test_bar: 
            raw, input, img_name= Variable(batch[0].float()), Variable(batch[1].float()), batch[2][0]
            # print(f"!!raw.shape={raw.shape}")
            # print(f"!!input.shape={input.shape}")
            N, C, H, W = batch[0].size()
            
            test_results['batch_sizes'] += N
            scale_coord_map = input_matrix_wpn_msfasize(H, W, opt.msfa_size)

            input = input.cuda()
            raw = raw.cuda()
            scale_coord_map = scale_coord_map.cuda()

            if opt.network == "SpNet":
                out = model(input)
            else:
                out = model([input, raw], scale_coord_map)
            
            out_fin = out.clamp(0.,1.)
            if opt.saveOutput_flag:
                # img format: mat, shape = N, C, H, W
                out_fin = out_fin.detach().cpu().numpy().squeeze(0)  
                out_fin = inverse_linear_norm(out_fin, opt.dataset_name)   
                saveOUT(out_fin, opt.img_save_folder+str(img_name)+"_out" , opt)


def save_checkpoint(opt, model, epoch):
    model_folder = opt.save_folder
    model_out_path = model_folder + "epoch_{}.pth".format(epoch)
    state = {"epoch": epoch ,"model": model}  # save all model, instead of model.state_dict()
    if not os.path.exists(model_folder):
        os.makedirs(model_folder)

    torch.save(state, model_out_path)
    print("Checkpoint saved to {}".format(model_out_path))

def save_opt(opt):
    statistics_folder = opt.save_folder
    if not os.path.exists(statistics_folder):
        os.makedirs(statistics_folder)
    data_frame = pd.DataFrame(
        data=vars(opt), index=range(1, 2))
    data_frame.to_csv(statistics_folder + str(opt.start_epoch) + '_opt.csv', index_label='Epoch')
    print("save--opt")

def save_statistics(opt, results, epoch):
    statistics_folder = opt.save_folder
    if not os.path.exists(statistics_folder):
        os.makedirs(statistics_folder)
    data_frame = pd.DataFrame(
        data=results, index=range(opt.start_epoch, epoch + 1))
    data_frame.to_csv(statistics_folder + str(opt.start_epoch) + 'train_results.csv', index_label='Epoch')
