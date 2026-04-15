import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import Sampler
from torchvision import transforms
import matplotlib.pyplot as plt
import os, sys
import numpy as np
import math
import torch
import re, shlex
import torch.nn.functional as F


def convert_arg_line_to_args(arg_line):
    """
    支持：
    - 空行
    - 整行注释：# 或 //
    - 行尾注释：参数后接 # 或 //（需有空白分隔）
    - 引号包含的参数值（用 shlex 解析）
    """
    line = arg_line.strip()
    if not line:
        return []
    if line.startswith('#') or line.startswith('//'):
        return []
    # 去掉行尾注释（以空白后跟 # 或 // 视为注释开始）
    line = re.split(r'\s+(?:#|//)\s*', line, maxsplit=1)[0].strip()
    if not line:
        return []
    try:
        # 返回可迭代（生成器或列表均可）
        return shlex.split(line)
    except ValueError:
        # 兜底：退回到简单拆分
        return line.split()


eval_metrics = ['silog', 'abs_rel', 'log10', 'rms', 'sq_rel', 'log_rms', 'd1', 'd2', 'd3']


def compute_errors(gt, pred):
    thresh = np.maximum((gt / pred), (pred / gt))
    d1 = (thresh < 1.25).mean()
    d2 = (thresh < 1.25 ** 2).mean()
    d3 = (thresh < 1.25 ** 3).mean()

    rms = (gt - pred) ** 2
    rms = np.sqrt(rms.mean())

    log_rms = (np.log(gt) - np.log(pred)) ** 2
    log_rms = np.sqrt(log_rms.mean())

    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel = np.mean(((gt - pred) ** 2) / gt)

    err = np.log(pred) - np.log(gt)
    silog = np.sqrt(np.mean(err ** 2) - np.mean(err) ** 2) * 100

    err = np.abs(np.log10(pred) - np.log10(gt))
    log10 = np.mean(err)

    return [silog, abs_rel, log10, rms, sq_rel, log_rms, d1, d2, d3]

def compute_errors_kb(gt, pred):
    thresh = np.maximum((gt / pred), (pred / gt))
    d1 = (thresh < 1.25).mean()
    d2 = (thresh < 1.25 ** 2).mean()
    d3 = (thresh < 1.25 ** 3).mean()
    
    gt_inv = 1.0 / (1e-3 * gt + 1e-8)
    pred_inv = 1.0 / (1e-3 * pred + 1e-8)

    rms = (gt - pred) ** 2
    rms = np.sqrt(rms.mean())

    irms = (gt_inv - pred_inv) ** 2
    irms = np.sqrt(irms.mean())

    log_rms = (np.log(gt) - np.log(pred)) ** 2
    log_rms = np.sqrt(log_rms.mean())

    abs_rel = np.mean(np.abs(gt - pred) / gt) * 100
    sq_rel = np.mean(((gt - pred) / gt) ** 2) * 100

    err = np.log(pred) - np.log(gt)
    silog = np.sqrt(np.mean(err ** 2) - np.mean(err) ** 2) * 100

    err = np.abs(np.log10(pred) - np.log10(gt))
    log10 = np.mean(err)

    return [silog, abs_rel, log10, rms, sq_rel, log_rms, d1, d2, d3, irms]

class silog_loss(nn.Module):
    def __init__(self, variance_focus=0.85):
        super(silog_loss, self).__init__()
        self.variance_focus = variance_focus

    def forward(self, depth_est, depth_gt, mask):
        d = torch.log(depth_est[mask]) - torch.log(depth_gt[mask])
        return torch.sqrt((d ** 2).mean() - self.variance_focus * (d.mean() ** 2)) * 10.0

class SILogLoss(nn.Module):  
    """Scale-Invariant Log Loss"""
    def __init__(self):
        super(SILogLoss, self).__init__()
        self.name = 'SILog'

    def forward(self, input, target, mask=None, interpolate=True):
        if interpolate:
            input = nn.functional.interpolate(input, target.shape[-2:], mode='bilinear', align_corners=True)

        if mask is not None:
            input = input[mask]
            target = target[mask]
        g = torch.log(input) - torch.log(target)

        Dg = torch.var(g) + 0.15 * torch.pow(torch.mean(g), 2)
        return torch.sqrt(Dg)
    
class MSELossWithInterpolation(nn.Module):
    def __init__(self):
        super(MSELossWithInterpolation, self).__init__()
        self.mse_loss = nn.MSELoss()
        self.name = "MSELossWithInterpolation"
    
    def forward(self, pred, gt, mask, interpolate=True):
        
        if interpolate:
            pred = F.interpolate(pred, gt.shape[-2:], mode='bilinear', align_corners=True)
        gt= gt[mask] 
        pred=pred[mask]
        
        loss = 10 * self.mse_loss(pred,gt)
        
        return loss

class DiffLoss(nn.Module):
    def __init__(self, lambd=0.5):
        super().__init__()
        self.lambd = lambd

    def forward(self, pred, target, u_map=None, mask=None):
        if u_map==None:
            mask = mask
            loss = ((torch.abs(target - pred) / (target + pred + 1e-7)) * mask).sum() / (mask + 1e-7).sum()
            return loss
        # else:
            # eps = (abs(u_map) ==0).float()*1e-7
            # u_map = u_map+eps
            # mask = (target > 0).detach().float()
            # loss = (torch.abs(target - pred) / (target + pred + 1e-7))/u_map+torch.log(u_map)
            # loss = (loss * mask).sum() / (mask + 1e-7).sum()   
        # mask = (target > 0).detach().float()
        if mask==None:
            mask_u = u_map
        else:
            mask_u = mask * u_map
            # loss = ((torch.abs(target - pred) / (target + pred + 1e-7)) * mask).sum() / (mask + 1e-7).sum()
        loss = (torch.abs(target - pred) * mask_u).sum() / (mask_u + 1e-7).sum()        
        return loss
    
def normalize_result(value, vmin=None, vmax=None):
    value = value.cpu().detach().numpy()[0, :, :]

    vmin = value.min() if vmin is None else vmin
    vmax = value.max() if vmax is None else vmax

    if vmin != vmax:
        value = (value - vmin) / (vmax - vmin)
    else:
        value = value * 0.

    return np.expand_dims(value, 0)


inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)