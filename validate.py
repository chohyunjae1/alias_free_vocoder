from cargan_eval import pitch
import argparse
from mcd import mcd
from mstft import mstft_dir
from pesq_score import pesq_dir

def main(args):
    gt = args.gt
    pred = args.pred
    result_dict = {}
    result_dict['pitch'] = pitch(gt, pred)
    result_dict['mcd'] = mcd(gt, pred)
    result_dict['mstft'] = mstft_dir(gt, pred)
    result_dict['pesq'] = pesq_dir(gt, pred)
    print(result_dict)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', type=str, default='LJSpeech-1.1/wavs_cut')
    parser.add_argument('--pred', required=True)
    args = parser.parse_args()
    import warnings
    warnings.filterwarnings(action='ignore')
    main(args)
