from pesq import pesq
import librosa
import numpy as np
import torch
from glob import glob
from os import path
from tqdm import tqdm

def pesq_dir(gt, pred):
    pred_files = glob(path.join(pred, '*.wav'))
    values = []
    for pred_file in tqdm(pred_files):
        values.append(pesq_file(gt,pred,pred_file))
    values = torch.FloatTensor(values)
    # print("pesq score = {:f}".format(values.mean().item()))
    return values.mean()

def pesq_file(gt, pred, pred_file):
    basename = path.basename(pred_file)
    gt_file = path.join(gt, basename) 
    assert path.isfile(gt_file)
    gt, _ = librosa.load(gt_file, sr = 16000, mono=True)
    pred, _ = librosa.load(pred_file, sr = 16000, mono=True)
    return pesq(16000, gt, pred, mode='wb')
