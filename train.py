import os, sys, time
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import argparse
import numpy as np
from tqdm import tqdm
from tensorboardX import SummaryWriter
from utils import *
from datetime import datetime
from dataloaders.dataloader import NewDataLoader


from networks.RSFNet.model import Model

parser = argparse.ArgumentParser(description='PyTorch implementation.', fromfile_prefix_chars='@')
parser.convert_arg_line_to_args = convert_arg_line_to_args

parser.add_argument('--mode',                      type=str,   help='train or test', default='train')
parser.add_argument('--encoder',                   type=str,   help='type of encoder, base07, large07', default='large07')
parser.add_argument('--pretrain',                  type=str,   help='path of pretrained encoder', default=None)

# Dataset
parser.add_argument('--dataset',                   type=str,   help='dataset to train on, kitti or nyu', default='nyu')
parser.add_argument('--data_path',                 type=str,   help='path to the data', required=True)
parser.add_argument('--filenames_file_train',            type=str,   help='path to the filenames text file', required=True)
parser.add_argument('--input_height',              type=int,   help='input height', default=480)
parser.add_argument('--input_width',               type=int,   help='input width',  default=640)
parser.add_argument('--min_depth',                 type=float, help='minimum depth in estimation', default=0)
parser.add_argument('--max_depth',                 type=float, help='maximum depth in estimation', default=10)

# Log and save
parser.add_argument('--log_directory',             type=str,   help='directory to save checkpoints and summaries', default='./logs')
parser.add_argument('--checkpoint_path',           type=str,   help='path to a checkpoint to load', default='')
parser.add_argument('--log_freq',                  type=int,   help='Logging frequency in global steps', default=100)
parser.add_argument('--save_freq',                 type=int,   help='Checkpoint saving frequency in global steps', default=5000)

# Training
parser.add_argument('--weight_decay',              type=float, help='weight decay factor for optimization', default=1e-2)
parser.add_argument('--retrain',                               help='if used with checkpoint_path, will restart training from step zero', action='store_true')
parser.add_argument('--batch_size',                type=int,   help='batch size', default=4)
parser.add_argument('--num_epochs',                type=int,   help='number of epochs', default=50)
parser.add_argument('--learning_rate',             type=float, help='initial learning rate', default=1e-4)
parser.add_argument('--end_learning_rate',         type=float, help='end learning rate', default=-1)

# Online eval
parser.add_argument('--do_online_eval',                        help='if set, perform online eval in every eval_freq steps', action='store_true')
parser.add_argument('--filenames_file_eval',       type=str,   help='path to the filenames text file for online evaluation', required=False)
parser.add_argument('--min_depth_eval',            type=float, help='minimum depth for evaluation', default=0)
parser.add_argument('--max_depth_eval',            type=float, help='maximum depth for evaluation', default=8)
parser.add_argument('--eval_freq',                 type=int,   help='Online evaluation frequency in global steps', default=500)

# Training settings
parser.add_argument('--num_threads',               type=int,   help='number of threads to use for data loading', default=4)
parser.add_argument('--gpu',                       type=int,   help='GPU id to use', default=0)

if sys.argv.__len__() == 2:
    arg_filename_with_prefix = '@' + sys.argv[1]
    args = parser.parse_args([arg_filename_with_prefix])
else:
    args = parser.parse_args()

def online_eval(model, dataloader_eval):
    """在线评估函数"""
    eval_measures = torch.zeros(10).cuda()
    
    for _, eval_sample_batched in enumerate(tqdm(dataloader_eval.data)):
        with torch.no_grad():
            image = eval_sample_batched['rgb'].cuda()
            STR_image = eval_sample_batched['STR'].cuda()
            gt_depth = eval_sample_batched['depth']
            file_name = eval_sample_batched['file_name'][0]

            # mymodel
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

    # 计算平均值
    eval_measures_cpu = eval_measures.cpu()
    cnt = eval_measures_cpu[9].item()
    eval_measures_cpu /= cnt
    
    print('Evaluated {} samples'.format(int(cnt)))
    print("{:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}".format(
        'silog', 'abs_rel', 'log10', 'rms', 'sq_rel', 'log_rms', 'd1', 'd2', 'd3'))
    for i in range(8):
        print('{:7.4f}, '.format(eval_measures_cpu[i]), end='')
    print('{:7.4f}'.format(eval_measures_cpu[8]))
    
    torch.cuda.empty_cache()
    return eval_measures_cpu


def main():
    """主训练函数"""
    
    if args.mode != 'train':
        print('train.py is only for training.')
        return -1

    torch.cuda.empty_cache()
    torch.cuda.set_device(args.gpu)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    # 创建日志目录
    log_path = args.log_directory
    os.makedirs(log_path, exist_ok=True)
    print(f"Logs will be saved to: {log_path}")
    
    # 保存配置
    if len(sys.argv) > 1:
        import shutil
        config_file = sys.argv[1]
        if os.path.exists(config_file):
            shutil.copy(config_file, os.path.join(log_path, 'config.txt'))
    
    # 创建模型
    print("Creating model...")

    model = Model(in_channels1=3, in_channels2=3, min_depth=args.min_depth, max_depth=args.max_depth)

    model = model.to(device)
    model.train()

    num_params = sum([np.prod(p.size()) for p in model.parameters()])
    print(f"Total parameters: {num_params:,}")
    num_params_update = sum([np.prod(p.shape) for p in model.parameters() if p.requires_grad])
    print(f"Trainable parameters: {num_params_update:,}")

    # 初始化训练状态
    global_step = 0
    best_eval_measures_lower_better = torch.zeros(6).cpu() + 1e3
    best_eval_measures_higher_better = torch.zeros(3).cpu()
    best_eval_steps = np.zeros(9, dtype=np.int32)

    # 创建优化器
    optimizer = torch.optim.Adam(
        [{'params': model.parameters()}],
        lr=args.learning_rate
    )

    # 加载checkpoint
    if args.checkpoint_path != '' and os.path.isfile(args.checkpoint_path):
        print(f"Loading checkpoint: {args.checkpoint_path}")
        checkpoint = torch.load(args.checkpoint_path, map_location=f'cuda:{args.gpu}')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        
        if not args.retrain:
            try:
                global_step = checkpoint['global_step']
                best_eval_measures_higher_better = checkpoint['best_eval_measures_higher_better'].cpu()
                best_eval_measures_lower_better = checkpoint['best_eval_measures_lower_better'].cpu()
                best_eval_steps = checkpoint['best_eval_steps']
                print(f"Resumed from global_step {global_step}")
            except KeyError:
                print("Could not load evaluation history")
        del checkpoint

    cudnn.benchmark = True

    # 加载数据
    print("Loading datasets...")
    dataloader = NewDataLoader(args, 'train')
    if args.do_online_eval:
        dataloader_eval = NewDataLoader(args, 'online_eval')

    # 创建日志记录器
    writer = SummaryWriter(os.path.join(log_path, 'summaries'), flush_secs=30)
    if args.do_online_eval:
        eval_summary_writer = SummaryWriter(os.path.join(log_path, 'eval'), flush_secs=30)

    # loss
    silog_criterion = silog_loss()
    L2_criterion = nn.MSELoss()
    L1_criterion = nn.L1Loss()

    # 训练参数
    start_time = time.time()
    num_log_images = min(args.batch_size, 4)
    end_learning_rate = args.end_learning_rate if args.end_learning_rate != -1 else 0.1 * args.learning_rate
    steps_per_epoch = len(dataloader.data)
    num_total_steps = args.num_epochs * steps_per_epoch
    epoch = global_step // steps_per_epoch

    print(f"\nTraining Configuration:")
    print(f"  Epochs: {args.num_epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Total steps: {num_total_steps}")
    print(f"  Starting from step: {global_step}\n")

    # 主训练循环
    
    while epoch < args.num_epochs:
        for step, sample_batched in enumerate(dataloader.data):
            optimizer.zero_grad()
            before_op_time = time.time()

            # 数据准备
            image = sample_batched['rgb'].cuda(non_blocking=True)
            image2 = sample_batched['STR'].cuda(non_blocking=True)
            depth_gt = sample_batched['depth'].cuda(non_blocking=True)
            

            # mymodel的推理
            pred_depth = model(image, image2)
            mask = (depth_gt > 0) & (pred_depth > 0)
            loss1 = silog_criterion(pred_depth, depth_gt, mask.to(torch.bool))
            loss2 = L2_criterion(pred_depth[mask], depth_gt[mask])
            loss3 = L1_criterion(pred_depth[mask], depth_gt[mask])
            loss = loss1 + 0.5*loss2 + 0.5*loss3

            # 反向传播
            loss.backward()

            # 学习率衰减，多项式衰减
            current_lr = (args.learning_rate - end_learning_rate) * (1 - global_step / num_total_steps) ** 0.9 + end_learning_rate
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

            optimizer.step()

            # 日志记录
            if global_step % args.log_freq == 0:
                examples_per_sec = args.batch_size / (time.time() - before_op_time)
                time_sofar = (time.time() - start_time) / 3600
                training_time_left = (num_total_steps / (global_step + 1) - 1.0) * time_sofar
                
                print(f'[Epoch {epoch}][{step}/{steps_per_epoch}][Step {global_step}] '
                      f'lr: {current_lr:.2e}, loss: {loss:.4f}, '
                      f'{examples_per_sec:.1f} ex/s, '
                      f'elapsed: {time_sofar:.1f}h, left: {training_time_left:.1f}h')
                
                if np.isnan(loss.cpu().item()):
                    print('NaN in loss! Aborting.')
                    return -1

                # TensorBoard记录
                writer.add_scalar('loss/total', loss, global_step)
                writer.add_scalar('lr', current_lr, global_step)

                # 记录图像
                depth_gt_vis = torch.where(depth_gt < 1e-3, depth_gt * 0 + 1e3, depth_gt)
                for i in range(num_log_images):
                    writer.add_image(f'depth_gt/{i}', normalize_result(1/depth_gt_vis[i]), global_step)
                    writer.add_image(f'image/{i}', inv_normalize(image[i]), global_step)
                    writer.add_image(f'image2/{i}', inv_normalize(image2[i]), global_step)
                writer.flush()

            # 在线评估
            if (args.do_online_eval and global_step and global_step % args.eval_freq == 0) or (global_step == num_total_steps-1):
                print("\n" + "="*50)
                print(f"Running evaluation at step {global_step}")
                print("="*50)
                
                model.eval()
                with torch.no_grad():
                    eval_measures = online_eval(model, dataloader_eval)

                # 保存结果到文本文件
                log_txt = os.path.join(log_path, 'eval_logs.txt')
                with open(log_txt, 'a') as f:
                    f.write(f"\n{'='*70}\n")
                    f.write(f"Step: {global_step}\n")
                    f.write(f"{'='*70}\n")
                    f.write("Metrics: silog, abs_rel, log10, rms, sq_rel, log_rms, d1, d2, d3\n")
                    f.write("Values: " + ", ".join([f"{m:.4f}" for m in eval_measures[:9]]) + "\n")

                # 保存最佳模型
                for i in range(9):
                    eval_summary_writer.add_scalar(eval_metrics[i], eval_measures[i], global_step)
                    measure = eval_measures[i]
                    is_best = False
                    
                    if i < 6 and measure < best_eval_measures_lower_better[i]:
                        best_eval_measures_lower_better[i] = measure.item()
                        is_best = True
                    elif i >= 6 and measure > best_eval_measures_higher_better[i-6]:
                        best_eval_measures_higher_better[i-6] = measure.item()
                        is_best = True
                    
                    if is_best:
                        # 保存新的最佳模型
                        best_eval_steps[i] = global_step
                        model_best_path = os.path.join(log_path, f'model_best_{eval_metrics[i]}.pth')
                        model_archive_path = os.path.join(log_path, f'model_{global_step}_best_{eval_metrics[i]}_{measure:.4f}.pth')
                        
                        print(f'  New best {eval_metrics[i]}: {measure:.4f}, saving to {os.path.basename(model_best_path)}')
                        
                        checkpoint = {
                            'global_step': global_step,
                            'model': model.state_dict(),
                            'optimizer': optimizer.state_dict(),
                            'best_eval_measures_higher_better': best_eval_measures_higher_better,
                            'best_eval_measures_lower_better': best_eval_measures_lower_better,
                            'best_eval_steps': best_eval_steps
                        }
                        torch.save(checkpoint, model_best_path)     # 最新最佳（可被覆盖）
                
                eval_summary_writer.flush()
                model.train()
                print("="*50 + "\n")

            global_step += 1

        epoch += 1

if __name__ == '__main__':
    main()
