import functools
import json

import torch
import tqdm

import cargan

from glob import glob
from os import path
###############################################################################
# Objective evaluation
###############################################################################


def pitch(gt, pred, num=1024, gpu=0):
    """Perform objective evaluation"""
    # Evaluate on each dataset
    pred_files = glob(path.join(pred, '*.wav'))
    # Setup metrics
    metrics = cargan.evaluate.objective.metrics.Pitch()

    # Pitch and periodicity extraction
    pitch_fn = functools.partial(
        cargan.preprocess.pitch.from_audio,
        gpu=gpu)
    device = torch.device('cpu' if gpu is None else f'cuda:{gpu}')
    for pred_file in tqdm.tqdm(pred_files):
        basename = path.basename(pred_file)
        gt_file = path.join(gt, basename) 
        audio = cargan.load.audio(gt_file)
        # Get true pitch
        audio = audio.to(device)
        true_pitch, true_periodicity = pitch_fn(audio)

        # Vocode
        vocoded = cargan.load.audio(pred_file)
        vocoded = vocoded.to(device)

        # Estimate pitch
        pred_pitch, pred_periodicity = pitch_fn(vocoded)
        
        # Get metrics for this file
        metrics.update(
            true_pitch,
            true_periodicity,
            pred_pitch,
            pred_periodicity)

    results = metrics()
    # print(results)
    return results
