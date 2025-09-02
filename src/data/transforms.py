import torchvision.transforms as T
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
import torch
from typing import List, Optional

class GrayToRGB:
    """将单通道灰度图像转换为三通道RGB图像"""
    
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        将单通道图像复制为三通道
        Args:
            image: 单通道灰度图像 (H, W)
        Returns:
            三通道RGB图像 (H, W, 3)
        """
        if len(image.shape) == 2:  # 单通道图像
            return np.stack([image] * 3, axis=-1)
        return image

class DefectTransforms:
    """缺陷检测的数据变换"""
    
    @staticmethod
    def get_train_transforms(img_size: int = 480, 
                           use_albumentations: bool = True,
                           convert_to_rgb: bool = False) -> object:
        """训练时的数据增强"""
        transforms = []
        
        # 如果需要转换为RGB，添加灰度转RGB变换
        if convert_to_rgb:
            transforms.append(GrayToRGB())
        
        if use_albumentations:
            albu_transforms = [
                A.Resize(img_size, img_size),
                A.Rotate(limit=15, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2, 
                    contrast_limit=0.2, 
                    p=0.3
                ),
                A.GaussNoise(var_limit=(10, 50), p=0.2),
                A.ElasticTransform(p=0.2),
            ]
            
            # 根据是否转换为RGB选择不同的归一化参数
            if convert_to_rgb:
                albu_transforms.append(A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
            else:
                albu_transforms.append(A.Normalize(mean=[0.5], std=[0.5]))
                
            albu_transforms.append(ToTensorV2())
            return A.Compose(transforms + albu_transforms)
        else:
            torch_transforms = [
                T.ToPILImage(),
                T.Resize((img_size, img_size)),
                T.RandomRotation(15),
                T.RandomHorizontalFlip(0.5),
                T.RandomVerticalFlip(0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2),
                T.ToTensor(),
            ]
            
            # 根据是否转换为RGB选择不同的归一化参数
            if convert_to_rgb:
                torch_transforms.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
            else:
                torch_transforms.append(T.Normalize(mean=[0.5], std=[0.5]))
                
            return T.Compose(transforms + torch_transforms)
    
    @staticmethod
    def get_val_transforms(img_size: int = 480, 
                          use_albumentations: bool = True,
                          convert_to_rgb: bool = False) -> object:
        """验证时的数据变换"""
        transforms = []
        
        # 如果需要转换为RGB，添加灰度转RGB变换
        if convert_to_rgb:
            transforms.append(GrayToRGB())
        
        if use_albumentations:
            albu_transforms = [
                A.Resize(img_size, img_size),
            ]
            
            # 根据是否转换为RGB选择不同的归一化参数
            if convert_to_rgb:
                albu_transforms.append(A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
            else:
                albu_transforms.append(A.Normalize(mean=[0.5], std=[0.5]))
                
            albu_transforms.append(ToTensorV2())
            return A.Compose(transforms + albu_transforms)
        else:
            torch_transforms = [
                T.ToPILImage(),
                T.Resize((img_size, img_size)),
                T.ToTensor(),
            ]
            
            # 根据是否转换为RGB选择不同的归一化参数
            if convert_to_rgb:
                torch_transforms.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
            else:
                torch_transforms.append(T.Normalize(mean=[0.5], std=[0.5]))
                
            return T.Compose(transforms + torch_transforms)
