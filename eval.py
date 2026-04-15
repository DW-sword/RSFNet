import torch
import torch.backends.cudnn as cudnn

import os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import argparse
import numpy as np
from tqdm import tqdm
from utils import compute_errors, convert_arg_line_to_args
import torch.nn.functional as F

from dataloaders.dataloader import NewDataLoader


from networks.RSFNet.model import Model

parser = argparse.ArgumentParser(description='URCDC PyTorch implementation.', fromfile_prefix_chars='@')
parser.convert_arg_line_to_args = convert_arg_line_to_args

parser.add_argument('--encoder',                   type=str,   help='type of encoder, base07, large07', default='large07')
parser.add_argument('--checkpoint_path',           type=str,   help='path to a checkpoint to load', default='')

# Dataset
parser.add_argument('--dataset',                   type=str,   help='dataset to train on, kitti or nyu', default='nyu')
parser.add_argument('--input_height',              type=int,   help='input height', default=480)
parser.add_argument('--input_width',               type=int,   help='input width',  default=640)
parser.add_argument('--min_depth',                 type=float, help='minimum depth in estimation', default=0)
parser.add_argument('--max_depth',                 type=float, help='maximum depth in estimation', default=10)

# Eval
parser.add_argument('--data_path',            type=str,   help='path to the data for evaluation', required=False)
parser.add_argument('--filenames_file_eval',       type=str,   help='path to the filenames text file for evaluation', required=False)
parser.add_argument('--min_depth_eval',            type=float, help='minimum depth for evaluation', default=0)
parser.add_argument('--max_depth_eval',            type=float, help='maximum depth for evaluation', default=8)

parser.add_argument('--gpu',                       type=int,   help='GPU id to use', default=0)

if sys.argv.__len__() == 2:
    arg_filename_with_prefix = '@' + sys.argv[1]
    args = parser.parse_args([arg_filename_with_prefix])
else:
    args = parser.parse_args()


def eval(model, dataloader_eval):
    eval_measures = torch.zeros(10).cuda()
    for _, eval_sample_batched in enumerate(tqdm(dataloader_eval.data)):
        with torch.no_grad():
            image = eval_sample_batched['rgb'].cuda()
            STR_image = eval_sample_batched['STR'].cuda()
            gt_depth = eval_sample_batched['depth']
            file_name = eval_sample_batched['file_name'][0]

            pred_depth = model(image, STR_image)


            pred_depth = pred_depth.cpu().numpy().squeeze()
            gt_depth = gt_depth.cpu().numpy().squeeze()
            

        pred_depth[pred_depth < args.min_depth_eval] = args.min_depth_eval
        pred_depth[pred_depth > args.max_depth_eval] = args.min_depth_eval
        pred_depth[np.isinf(pred_depth)] = args.min_depth_eval
        pred_depth[np.isnan(pred_depth)] = args.min_depth_eval

        valid_mask = np.logical_and(gt_depth > args.min_depth_eval, gt_depth < args.max_depth_eval)

        measures = compute_errors(gt_depth[valid_mask], pred_depth[valid_mask])
        eval_measures[:9] += torch.tensor(measures).cuda()
        eval_measures[9] += 1

    eval_measures_cpu = eval_measures.cpu()
    cnt = eval_measures_cpu[9].item()
    eval_measures_cpu /= cnt
    print('Computing errors for {} eval samples'.format(int(cnt)))
    print("{:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}".format('silog', 'abs_rel', 'log10', 'rms',
                                                                                    'sq_rel', 'log_rms', 'd1', 'd2',
                                                                                    'd3'))
    for i in range(8):
        print('{:7.4f}, '.format(eval_measures_cpu[i]), end='')
    print('{:7.4f}'.format(eval_measures_cpu[8]))
    return eval_measures_cpu

def main_worker(args):

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    model = Model(in_channels1=3, in_channels2=3, min_depth=args.min_depth, max_depth=args.max_depth)
    model = model.to(device)

    num_params = sum([np.prod(p.size()) for p in model.parameters()])
    print("== Total number of parameters: {}".format(num_params))
    num_params_update = sum([np.prod(p.shape) for p in model.parameters() if p.requires_grad])
    print("== Total number of learning parameters: {}".format(num_params_update))


    print("== Model Initialized")

    if args.checkpoint_path != '' and os.path.isfile(args.checkpoint_path):
        print("== Loading checkpoint '{}'".format(args.checkpoint_path))
        checkpoint = torch.load(args.checkpoint_path, map_location=f'cuda:{args.gpu}')
        model.load_state_dict(checkpoint['model'])
        print("== Loaded checkpoint '{}'".format(args.checkpoint_path))
        print("global_step: {}".format(checkpoint['global_step']))
        print("best_eval_measures_higher_better: {}".format(checkpoint['best_eval_measures_higher_better']))
        print("best_eval_measures_lower_better: {}".format(checkpoint['best_eval_measures_lower_better']))
        print("best_eval_steps: {}".format(checkpoint['best_eval_steps']))
        del checkpoint

    cudnn.benchmark = True

    dataloader_eval = NewDataLoader(args, 'online_eval')

    # ===== Evaluation ======
    model.eval()
    with torch.no_grad():
        eval_measures = eval(model, dataloader_eval)


def main():
    torch.cuda.empty_cache()
    main_worker(args)


if __name__ == '__main__':
    main()
