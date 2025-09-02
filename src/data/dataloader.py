import torch
from torch.utils.data import DataLoader
from src.data.defect_dataset import DefectDataset
from src.data.transforms import DefectTransforms
from typing import Tuple, Dict, Any

def get_dataloaders(config: Dict[str, Any]) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和验证数据加载器
    
    Args:
        config: 配置字典，包含数据相关参数
        
    Returns:
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
    """
    data_config = config['data']
    
    # 获取是否转换为RGB的参数（默认为False保持向后兼容）
    convert_to_rgb = config.get('convert_to_rgb', False)
    
    # 创建数据变换
    train_transforms = DefectTransforms.get_train_transforms(
        img_size=data_config['img_size'],
        use_albumentations=True,
        convert_to_rgb=convert_to_rgb
    )
    
    val_transforms = DefectTransforms.get_val_transforms(
        img_size=data_config['img_size'],
        use_albumentations=True,
        convert_to_rgb=convert_to_rgb
    )
    
    # 创建数据集
    train_dataset = DefectDataset(
        data_dir='data/processed/train',
        labels_file='data/metadata/train_labels.csv',
        transform=train_transforms
    )
    
    val_dataset = DefectDataset(
        data_dir='data/processed/val',
        labels_file='data/metadata/val_labels.csv',
        transform=val_transforms
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=data_config['batch_size'],
        shuffle=True,
        num_workers=data_config['num_workers']
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=data_config['batch_size'],
        shuffle=False,
        num_workers=data_config['num_workers']
    )
    
    return train_loader, val_loader
