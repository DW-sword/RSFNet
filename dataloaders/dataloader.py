from __future__ import absolute_import
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import torch.nn.functional as F

import numpy as np
from PIL import Image,ImageOps
import random
import cv2
import copy
import os, sys
import tf.transformations as tf

def _is_pil_image(img):
    return isinstance(img, Image.Image)


def _is_numpy_image(img):
    return isinstance(img, np.ndarray) and (img.ndim in {2, 3})


def preprocessing_transforms(mode):
    return transforms.Compose([
        ToTensor(mode=mode)
    ])


class NewDataLoader(object):
    """数据加载器 - 单GPU版本"""
    def __init__(self, args, mode):
        if mode == 'train':
            self.training_samples = DataLoadPreprocess(args, mode, transform=preprocessing_transforms(mode))
            
            self.data = DataLoader(
                self.training_samples, 
                args.batch_size,
                shuffle=True,
                num_workers=args.num_threads,
                pin_memory=True
            )

        elif mode == 'online_eval':
            self.testing_samples = DataLoadPreprocess(args, mode, transform=preprocessing_transforms(mode))
            
            self.data = DataLoader(
                self.testing_samples, 
                1,
                shuffle=False,
                num_workers=1,
                pin_memory=True
            )
        
        elif mode == 'test':
            self.testing_samples = DataLoadPreprocess(args, mode, transform=preprocessing_transforms(mode))
            self.data = DataLoader(self.testing_samples, 1, shuffle=False, num_workers=1)

        else:
            print('mode should be one of \'train, test, online_eval\'. Got {}'.format(mode))
            
            
class DataLoadPreprocess(Dataset):
    """数据预处理和增强"""
    def __init__(self, args, mode, transform=None):
        self.args = args
        
        # 加载文件列表
        if mode == 'online_eval':
            with open(args.filenames_file_eval, 'r') as f:
                self.filenames = f.readlines()
        elif mode == 'test':
            with open(args.filenames_file_test, 'r') as f:
                self.filenames = f.readlines()
        elif mode == 'train':
            with open(args.filenames_file_train, 'r') as f:
                self.filenames = f.readlines()
        else:
            print('mode should be one of \'train, test, online_eval\'. Got {}'.format(mode))
    
        self.mode = mode
        self.transform = transform
        self.to_tensor = ToTensor

        # gazebo
        self.STR = STR(mode='gazebo',threshold=5, num_transforms=3)
        # tank
        # self.STR = STR(mode='tank',threshold=5, num_transforms=3)

    
    def __getitem__(self, idx):
        sample_path = self.filenames[idx]

        if self.mode == 'train' or self.mode == 'online_eval' or self.mode == 'test':
            file_name = sample_path.split()[0]

            rgb_image = cv2.imread(os.path.join(self.args.data_path, 'uwrgb',file_name), 1)
            sonar_image = cv2.imread(os.path.join(self.args.data_path, 'sonar',file_name),0)
            depth_gt = cv2.imread(os.path.join(self.args.data_path, 'depth',file_name),-1)

            rgb_image_norm = np.asarray(rgb_image, dtype=np.float32) / 255.0

            STR_image = self.STR.compute_STR(sonar_image)

            depth_gt = np.asarray(depth_gt, dtype=np.float32)
            depth_gt = np.expand_dims(depth_gt, axis=2)
            depth_gt = depth_gt / 1000.0


            if rgb_image_norm.shape[0] != self.args.input_height or rgb_image_norm.shape[1] != self.args.input_width:
                rgb_image_norm = cv2.resize(rgb_image_norm, (self.args.input_width, self.args.input_height), interpolation=cv2.INTER_LINEAR)
                STR_image = cv2.resize(STR_image, (self.args.input_width, self.args.input_height), interpolation=cv2.INTER_LINEAR)
                depth_gt = cv2.resize(depth_gt, (self.args.input_width, self.args.input_height), interpolation=cv2.INTER_LINEAR)
                depth_gt = np.expand_dims(depth_gt, axis=2)

            sample = {'rgb': rgb_image_norm, 'STR': STR_image,'depth': depth_gt}

        if self.transform:
            sample = self.transform(sample)

        sample['file_name'] = file_name

        return sample
    

    def __len__(self):
        return len(self.filenames)

class STR:
    def __init__(self, mode='gazebo',threshold=5, num_transforms=3):

        self.threshold = threshold
        self.num_transforms = num_transforms

        if mode == 'gazebo':
            self.a_range = 5
            self.res = 0.008333333767950535
            self.rows = 600
            self.cols = 771
            self.height = self.rows * self.res
            self.width = self.cols * self.res
            self.Ko = np.array([[581.9674257507463, 0, 336.5],
                        [0, 581.9674257507463, 188.5],
                        [0, 0, 1]])
        elif mode == 'tank':
            self.a_range = 5
            self.res = 0.0099601593625
            self.rows = 502
            self.cols = 910
            self.height = self.rows * self.res
            self.width = self.cols * self.res
            self.Ko = np.array([[518.9398, 0, 341.8154],
                        [0, 522.8888, 190.5301],
                        [0, 0, 1]])
        
        self.Qo = np.array([[1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0]])
        self.Ks = np.array([[1/self.res, 0, self.cols/2],
                    [0, -1/self.res, self.rows],
                    [0, 0, 1]])
        self.Qs = np.array([[1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 0, 1]])
        
        self.To_s_pool = self._get_To_s_pool()
        # print(self.To_s_pool)

        self.Ks_Qs_pinv = np.linalg.pinv(self.Ks @ self.Qs)
        self.Ko_Qo = self.Ko @ self.Qo
    def _get_To_s_pool(self):
        """生成变换矩阵池"""
        # 声呐link坐标系 -> 声呐坐标系s
        q_ls = [0, 0, 1, 0]  # xyzw
        T_l_s = tf.quaternion_matrix(q_ls)
        
        # 生成多个 T_o_l 变换矩阵
        oulax_current = -1.5707963268
        verticalFOV = (12/180) * np.pi
        
        # 根据 num_transforms 生成均匀分布的角度
        if self.num_transforms == 1:
            oulax_range = np.array([oulax_current])
        else:
            oulax_range = np.linspace(
                oulax_current - verticalFOV/2,
                oulax_current + verticalFOV/2,
                self.num_transforms
            )
        
        To_s_pool = np.zeros((self.num_transforms, 4, 4))
        
        for i, oulax in enumerate(oulax_range):
            # T_o_l 的欧拉角和平移
            oulay, oulaz = 0, 3.14159265359
            translation = [0, -0.1, 0]

            # 欧拉角转四元数
            q_ol = tf.quaternion_from_euler(oulax, oulay, oulaz)
            
            # 构建 T_o_l 变换矩阵
            T_o_l = tf.quaternion_matrix(q_ol)
            T_o_l[:3, 3] = translation
            
            # 计算 T_o_s
            T_o_s = np.dot(T_o_l, T_l_s)
            To_s_pool[i] = T_o_s

        return To_s_pool
    
    def _sonar2camera_single(self, sonar_img, To_s):
        """
        单个变换：声呐图像 -> 深度图
        
        Args:
            sonar_img: 声呐图像 (600, 771) 或 (1, 600, 771)
            To_s: 变换矩阵 (4, 4)
        
        Returns:
            depth_img: 深度图 (376, 672)
        """
        # 确保是2D数组
        if sonar_img.ndim == 3:
            sonar_img = sonar_img[0]
        
        # 找到满足阈值的像素点
        Vs, Us = np.where(sonar_img > self.threshold)
        Vs, Us = Vs + 1, Us + 1
        
        depth_img = np.zeros((376, 672), dtype=np.float32)
        
        if len(Us) == 0:
            return depth_img
        
        # 构建声呐齐次坐标矩阵 (3, N)
        sonar_coords_homo = np.vstack([Us, Vs, np.ones(len(Us))])
        
        # 批量变换：声呐坐标 -> 相机坐标 (4, N)
        Po_batch = To_s @ self.Ks_Qs_pinv @ sonar_coords_homo
        
        # 提取Z坐标并过滤有效点
        Z_coords = Po_batch[2, :]
        valid_mask = np.abs(Z_coords) > 1e-6
        
        if not np.any(valid_mask):
            return depth_img
        
        # 过滤有效点
        Po_valid = Po_batch[:, valid_mask]
        Z_valid = Z_coords[valid_mask]
        
        # 批量投影到图像平面 (3, N_valid)
        camera_coords_homo = self.Ko_Qo @ Po_valid
        
        # 透视除法
        uo_batch = camera_coords_homo[0, :] / Z_valid
        vo_batch = camera_coords_homo[1, :] / Z_valid
        
        # 转换为整数像素坐标
        uo_int = np.round(uo_batch).astype(int)
        vo_int = np.round(vo_batch).astype(int)
        
        # 边界检查
        valid_pixels = (uo_int >= 0) & (uo_int < 672) & (vo_int >= 0) & (vo_int < 376)
        
        # 更新深度图
        if np.any(valid_pixels):
            uo_final = uo_int[valid_pixels]
            vo_final = vo_int[valid_pixels]
            Z_final = Z_valid[valid_pixels]
            
            # 批量赋值
            depth_img[vo_final, uo_final] = Z_final
        
        return depth_img

    def compute_STR(self, sonar_image):
        """
        计算 Sonar-to-RGB 特征
        
        Args:
            sonar_image: 输入声呐图像 
                - numpy array (600, 771) 或 (1, 600, 771)
                - 或已经是 (H, W) 的灰度图
        
        Returns:
            STR_image: 拼接的STR图像 (num_transforms, 376, 672)
                      shape = (3, 376, 672) when num_transforms=3
        """
        # 确保输入是正确的尺寸
        if sonar_image.ndim == 2:
            if sonar_image.shape != (self.rows, self.cols):
                # 如果不是声呐尺寸，假设是已经处理过的图像，直接resize
                sonar_image = cv2.resize(sonar_image, (self.cols, self.rows), 
                                        interpolation=cv2.INTER_LINEAR)
        elif sonar_image.ndim == 3:
            # 如果是3D，取第一个通道
            sonar_image = sonar_image[0] if sonar_image.shape[0] == 1 else sonar_image[:, :, 0]
        
        # 生成多个深度图
        depth_imgs = []
        for i in range(self.num_transforms):
            depth_img = self._sonar2camera_single(sonar_image, self.To_s_pool[i])
            depth_imgs.append(depth_img)
        
        # 堆叠为 (376, 672, num_transforms)
        STR_image = np.stack(depth_imgs, axis=2).astype(np.float32)
        
        return STR_image

class ToTensor(object):
    def __init__(self, mode):
        """
        初始化ToTensor转换器
        Args:
            mode: 转换模式，用于决定如何处理输入数据
        """
        self.mode = mode
        # 定义标准化参数，使用ImageNet的均值和标准差
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    def __call__(self, sample):
        result = {}
        
        # 处理 RGB
        if 'rgb' in sample:
            rgb = self.to_tensor(sample['rgb'])
            rgb = self.normalize(rgb)
            result['rgb'] = rgb
        
        # 处理 STR
        if 'STR' in sample:
            STR = self.to_tensor(sample['STR'])
            result['STR'] = STR
        
        # 处理 depth
        if 'depth' in sample:
            depth = self.to_tensor(sample['depth'])
            result['depth'] = depth
        
        # 处理 IMT (CDUDepth需要)
        if 'IMT' in sample:
            imt = sample['IMT']
            imt = self.to_tensor(imt)
            imt = self.normalize(imt)
            result['IMT'] = imt
        
        # 处理 RMI (UDepth需要)
        if 'RMI' in sample:
            rmi = sample['RMI']
            rmi = self.to_tensor(rmi)
            rmi = self.normalize(rmi)
            result['RMI'] = rmi
        
        # 保留文件名
        if 'file_name' in sample:
            result['file_name'] = sample['file_name']
        
        return result
    
    def to_tensor(self, pic):
        if not (_is_pil_image(pic) or _is_numpy_image(pic)):
            raise TypeError(
                'pic should be PIL Image or ndarray. Got {}'.format(type(pic)))
        
        if isinstance(pic, np.ndarray):
            img = torch.from_numpy(pic.transpose((2, 0, 1)))
            return img
        
        # handle PIL Image
        if pic.mode == 'I':
            img = torch.from_numpy(np.array(pic, np.int32, copy=False))
        elif pic.mode == 'I;16':
            img = torch.from_numpy(np.array(pic, np.int16, copy=False))
        else:
            img = torch.ByteTensor(torch.ByteStorage.from_buffer(pic.tobytes()))
        # PIL image mode: 1, L, P, I, F, RGB, YCbCr, RGBA, CMYK
        if pic.mode == 'YCbCr':
            nchannel = 3
        elif pic.mode == 'I;16':
            nchannel = 1
        else:
            nchannel = len(pic.mode)
        img = img.view(pic.size[1], pic.size[0], nchannel)
        
        img = img.transpose(0, 1).transpose(0, 2).contiguous()
        if isinstance(img, torch.ByteTensor):
            return img.float()
        else:
            return img

