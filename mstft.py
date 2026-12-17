from auraloss.freq import MultiResolutionSTFTLoss as MSTFT
import librosa
import numpy as np
import torch
from glob import glob
from os import path
from tqdm import tqdm

def mstft_dir(gt, pred, gpu=0):
    pred_files = glob(path.join(pred, '*.wav'))
    values = []
    device = torch.device('cpu' if gpu is None else f'cuda:{gpu}')
    mstft = MSTFT(device=device)
    for pred_file in tqdm(pred_files):
        values.append(mstft_file(gt,pred,pred_file,mstft))
    values = torch.FloatTensor(values)
    # print("mstft = {:f}".format(values.mean().item()))
    return values.mean()

def mstft_file(gt, pred, pred_file, MSTFT):
    basename = path.basename(pred_file)
    gt_file = path.join(gt, basename) 
    assert path.isfile(gt_file)
    gt = torch.FloatTensor(librosa.load(gt_file, sr = 22050, mono=True)[0]).view(1,1,-1)
    pred = torch.FloatTensor(librosa.load(pred_file, sr = 22050, mono=True)[0]).view(1,1,-1)
    return MSTFT(pred, gt)
