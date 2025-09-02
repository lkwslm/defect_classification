import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Callable, Tuple, List


class DefectDataset(Dataset):
    """缺陷分类数据集（目录结构: root/class/*.jpg）"""
    
    def __init__(self, 
                 data_dir: str,
                 transform: Optional[Callable] = None,
                 target_transform: Optional[Callable] = None,
                 extensions: Tuple[str] = (".jpg", ".jpeg", ".png")):
        """
        Args:
            data_dir: 数据目录，子文件夹名为类别 (如 0, 1, 2 ...)
            transform: 图像变换
            target_transform: 标签变换
            extensions: 支持的图像扩展名
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.target_transform = target_transform
        self.extensions = extensions

        self.image_paths: List[Path] = []
        self.labels: List[int] = []
        self.classes = sorted([d.name for d in self.data_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}

        # 遍历所有类别目录
        for cls_name in self.classes:
            cls_dir = self.data_dir / cls_name
            for img_path in cls_dir.iterdir():
                if img_path.suffix.lower() in self.extensions:
                    self.image_paths.append(str(img_path))
                    self.labels.append(self.class_to_idx[cls_name])

    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # 读取单通道图像
        image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Cannot load image: {img_path}")
        
        # 确保大小一致
        if image.shape != (480, 480):
            image = cv2.resize(image, (480, 480))
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        if self.target_transform:
            label = self.target_transform(label)
        
        # return image, torch.tensor(label, dtype=torch.long)
        return image, label
