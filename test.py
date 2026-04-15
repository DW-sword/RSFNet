from __future__ import absolute_import, division, print_function
import os, sys, errno
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import torch
import torch.nn as nn
from torch.autograd import Variable

import argparse
import time
import numpy as np
import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime
from utils import convert_arg_line_to_args

from dataloaders.dataloader import NewDataLoader

from networks.RSFNet.model import Model


parser = argparse.ArgumentParser(description='URCDC PyTorch implementation.', fromfile_prefix_chars='@')
parser.convert_arg_line_to_args = convert_arg_line_to_args


parser.add_argument('--encoder', type=str, help='type of encoder, base07, large07', default='large07')
parser.add_argument('--data_path', type=str, help='path to the data', required=True)
parser.add_argument('--filenames_file_test', type=str, help='path to the filenames text file', required=True)
parser.add_argument('--input_height', type=int, help='input height', default=480)
parser.add_argument('--input_width', type=int, help='input width', default=640)
parser.add_argument('--min_depth', type=float, help='minimum depth in estimation', default=0)
parser.add_argument('--max_depth', type=float, help='maximum depth in estimation', default=10)
parser.add_argument('--min_depth_eval',type=float, help='minimum depth for evaluation', default=0)
parser.add_argument('--max_depth_eval',type=float, help='maximum depth for evaluation', default=8)
parser.add_argument('--checkpoint_path', type=str, help='path to a specific checkpoint to load', default='')
parser.add_argument('--dataset', type=str, help='dataset to train on', default='nyu')
parser.add_argument('--save_dir', type=str, help='directory to save the results', default='./results/')
parser.add_argument('--gt_save_dir', type=str, help='directory to save the ground truth results', default='./results/gt/')

if sys.argv.__len__() == 2:
    arg_filename_with_prefix = '@' + sys.argv[1]
    args = parser.parse_args([arg_filename_with_prefix])
else:
    args = parser.parse_args()

model_dir = os.path.dirname(args.checkpoint_path)
sys.path.append(model_dir)

if not os.path.exists(args.save_dir):
    os.makedirs(args.save_dir)


def get_num_lines(file_path):
    f = open(file_path, 'r')
    lines = f.readlines()
    f.close()
    return len(lines)

def test(params):
    """Test function."""
    args.mode = 'test'
    dataloader = NewDataLoader(args, 'test')
    
    torch.cuda.empty_cache()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = Model(in_channels1=3, in_channels2=3, min_depth=args.min_depth, max_depth=args.max_depth)
    model = model.to(device)

    
    checkpoint = torch.load(args.checkpoint_path)
    model.load_state_dict(checkpoint['model'])
    model.eval()
 

    num_params = sum([np.prod(p.size()) for p in model.parameters()])
    print("Total number of parameters: {}".format(num_params))

    num_test_samples = get_num_lines(args.filenames_file_test)

    print('now testing {} files with {}'.format(num_test_samples, args.checkpoint_path))

    os.mkdir(args.save_dir) if not os.path.exists(args.save_dir) else None
    
    with torch.no_grad():
        for _, sample in enumerate(tqdm(dataloader.data)):
            image = Variable(sample['rgb'].cuda())
            STR_image = Variable(sample['STR'].cuda())
            gt_depth = sample['depth'].cuda()

            file_name = sample['file_name'][0]

            pred_depth = model(image, STR_image)

            pred_depth = pred_depth.cpu().numpy().squeeze()
            pred_depth[pred_depth < args.min_depth_eval] = 0
            pred_depth[pred_depth > args.max_depth_eval] = 0
            pred_depth[np.isinf(pred_depth)] = 0
            pred_depth[np.isnan(pred_depth)] = 0

            #渲染深度图
            pred_depth = cv2.resize(pred_depth, (672,376), interpolation=cv2.INTER_LINEAR)
            gt_depth = gt_depth.cpu().numpy().squeeze()
            gt_depth = cv2.resize(gt_depth, (672,376), interpolation=cv2.INTER_LINEAR)
            valid_mask = np.logical_and(gt_depth > 0, gt_depth < 10)
            pred_depth_to_colorshow = pred_depth.copy()
            pred_depth_to_colorshow[~valid_mask] = 0
            pred_depth_to_colorshow = cv2.normalize(pred_depth_to_colorshow, None, 0, 255, cv2.NORM_MINMAX)
            pred_depth_to_colorshow = pred_depth_to_colorshow.astype(np.uint8)
            pred_depth_to_colorshow = cv2.applyColorMap(pred_depth_to_colorshow, cv2.COLORMAP_JET)
            cv2.imwrite(os.path.join(args.save_dir, file_name), pred_depth_to_colorshow)

            

if __name__ == '__main__':
    test(args)
