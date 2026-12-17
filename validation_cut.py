from scipy.io.wavfile import read, write
from glob import glob
from os import path, makedirs
import argparse

def main(args):
    input_dir = args.input_dir
    validation_file = args.validation_file
    output_dir = args.output_dir
    hop_size = args.hop_size
    with open(validation_file, 'r', encoding='utf-8') as fi:
        validation_filelist = [path.join(input_dir, x.split('|')[0] + '.wav')
                          for x in fi.read().split('\n') if len(x) > 0]
    if not path.exists(output_dir):
        makedirs(output_dir)
    for input_file in validation_filelist:
        basename_wav = path.basename(input_file)
        output_file = path.join(output_dir, basename_wav)
        sr, audio_input = read(input_file)
        assert sr == 22050
        cut_index = (len(audio_input) // hop_size) * hop_size
        audio_input_cut = audio_input[:cut_index]
        write(output_file, 22050, audio_input_cut)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', type=str, default='LJSpeech-1.1/wavs')
    parser.add_argument('--validation_file', default='LJSpeech-1.1/validation.txt')
    parser.add_argument('--output_dir', type=str, default='LJSpeech-1.1/wavs_cut')
    parser.add_argument('--hop_size', type=int, default=256)
    args = parser.parse_args()
    main(args)