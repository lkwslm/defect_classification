# 缺陷分类项目结构

## 项目目录结构

```
defect_classification/
├── README.md
├── requirements.txt
├── setup.py
├── .gitignore
├── config/
│   ├── __init__.py
│   ├── base_config.py
│   ├── model_configs/
│   │   ├── __init__.py
│   │   ├── resnet.yaml
│   │   ├── efficientnet.yaml
│   │   └── custom_cnn.yaml
│   └── training_configs/
│       ├── __init__.py
│       ├── base_training.yaml
│       └── augmented_training.yaml
├── data/
│   ├── raw/
│   │   ├── surface/
│   │   └── non_surface/
│   ├── processed/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── metadata/
│       ├── train_labels.csv
│       ├── val_labels.csv
│       └── test_labels.csv
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── dataset.py
│   │   ├── transforms.py
│   │   └── dataloader.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base_model.py
│   │   ├── backbone/
│   │   │   ├── __init__.py
│   │   │   ├── resnet.py
│   │   │   ├── efficientnet.py
│   │   │   └── custom_cnn.py
│   │   ├── heads/
│   │   │   ├── __init__.py
│   │   │   └── classification_head.py
│   │   └── model_factory.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   ├── losses.py
│   │   ├── metrics.py
│   │   └── callbacks.py
│   ├── inference/
│   │   ├── __init__.py
│   │   ├── predictor.py
│   │   └── ensemble.py
│   └── utils/
│       ├── __init__.py
│       ├── logger.py
│       ├── checkpoint.py
│       ├── visualization.py
│       └── file_utils.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── data_preprocessing.py
│   └── model_comparison.py
├── tests/
│   ├── __init__.py
│   ├── test_data/
│   ├── test_models/
│   └── test_training/
├── notebooks/
│   ├── data_exploration.ipynb
│   ├── model_analysis.ipynb
│   └── results_visualization.ipynb
├── experiments/
│   ├── exp_001_baseline/
│   ├── exp_002_augmentation/
│   └── exp_003_ensemble/
├── models/
│   ├── checkpoints/
│   ├── best_models/
│   └── exported/
└── logs/
    ├── training/
    ├── evaluation/
    └── inference/
```

## 主要文件说明

### 1. 数据模块 (`src/data/`)

**dataset.py** - 数据集类
```python
import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from typing import Optional, Callable, Tuple

class DefectDataset(Dataset):
    def __init__(self, 
                 data_dir: str,
                 labels_file: str,
                 transform: Optional[Callable] = None,
                 target_transform: Optional[Callable] = None):
        pass
    
    def __len__(self) -> int:
        pass
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pass
```

**transforms.py** - 数据预处理和增强
```python
import torchvision.transforms as T
from typing import List

class DefectTransforms:
    @staticmethod
    def get_train_transforms(img_size: int = 480) -> T.Compose:
        return T.Compose([
            T.ToPILImage(),
            T.Resize((img_size, img_size)),
            T.RandomRotation(15),
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5])  # 单通道
        ])
    
    @staticmethod
    def get_val_transforms(img_size: int = 480) -> T.Compose:
        return T.Compose([
            T.ToPILImage(),
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5])
        ])
```

### 2. 模型模块 (`src/models/`)

**base_model.py** - 基础模型抽象类
```python
import torch
import torch.nn as nn
from abc import ABC, abstractmethod

class BaseModel(nn.Module, ABC):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.num_classes = num_classes
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass
    
    def get_feature_dim(self) -> int:
        """返回特征维度"""
        pass
```

**model_factory.py** - 模型工厂
```python
from typing import Dict, Any
from .backbone.resnet import ResNetBackbone
from .backbone.efficientnet import EfficientNetBackbone
from .backbone.custom_cnn import CustomCNN

class ModelFactory:
    _models = {
        'resnet18': ResNetBackbone,
        'resnet50': ResNetBackbone,
        'efficientnet_b0': EfficientNetBackbone,
        'custom_cnn': CustomCNN,
    }
    
    @classmethod
    def create_model(cls, model_name: str, config: Dict[str, Any]):
        if model_name not in cls._models:
            raise ValueError(f"Model {model_name} not supported")
        
        return cls._models[model_name](**config)
    
    @classmethod
    def register_model(cls, name: str, model_class):
        """注册新模型，支持扩展"""
        cls._models[name] = model_class
```

### 3. 训练模块 (`src/training/`)

**trainer.py** - 训练器
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, List
import logging

class DefectTrainer:
    def __init__(self, 
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 criterion: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
                 device: str = 'cuda',
                 callbacks: Optional[List] = None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.callbacks = callbacks or []
    
    def train_epoch(self) -> Dict[str, float]:
        """训练一个epoch"""
        pass
    
    def validate_epoch(self) -> Dict[str, float]:
        """验证一个epoch"""
        pass
    
    def train(self, num_epochs: int) -> Dict[str, List[float]]:
        """完整训练流程"""
        pass
```

### 4. 配置文件示例

**config/model_configs/resnet.yaml**
```yaml
model:
  name: "resnet18"
  pretrained: true
  in_channels: 1  # 单通道图像
  num_classes: 2
  dropout_rate: 0.2

backbone:
  freeze_layers: 0  # 冻结前N层

head:
  hidden_dims: [512, 256]
  activation: "relu"
  batch_norm: true
```

**config/training_configs/base_training.yaml**
```yaml
data:
  batch_size: 32
  num_workers: 4
  img_size: 480

training:
  epochs: 100
  learning_rate: 0.001
  weight_decay: 0.0001
  scheduler: "cosine"
  early_stopping_patience: 10

loss:
  name: "cross_entropy"
  class_weights: null  # 可以设置类别权重处理不平衡

optimizer:
  name: "adam"
  betas: [0.9, 0.999]

augmentation:
  enabled: true
  rotation: 15
  flip_h: 0.5
  flip_v: 0.5
  brightness: 0.2
  contrast: 0.2
```

### 5. 脚本文件

**scripts/train.py** - 训练脚本
```python
import argparse
import yaml
from pathlib import Path
from src.models.model_factory import ModelFactory
from src.training.trainer import DefectTrainer
from src.data.dataloader import get_dataloaders

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--model_config', type=str, required=True)
    parser.add_argument('--exp_name', type=str, default='experiment')
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config) as f:
        config = yaml.safe_load(f)
    
    with open(args.model_config) as f:
        model_config = yaml.safe_load(f)
    
    # 创建模型
    model = ModelFactory.create_model(
        model_config['model']['name'],
        model_config
    )
    
    # 创建数据加载器
    train_loader, val_loader = get_dataloaders(config)
    
    # 创建训练器并训练
    trainer = DefectTrainer(model, train_loader, val_loader, ...)
    trainer.train(config['training']['epochs'])

if __name__ == '__main__':
    main()
```

## 使用方式

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 准备数据
```bash
python scripts/data_preprocessing.py --raw_data_dir data/raw --output_dir data/processed
```

### 3. 训练模型
```bash
python scripts/train.py \
    --config config/training_configs/base_training.yaml \
    --model_config config/model_configs/resnet.yaml \
    --exp_name resnet18_baseline
```

### 4. 评估模型
```bash
python scripts/evaluate.py \
    --model_path models/best_models/resnet18_baseline.pth \
    --data_dir data/processed/test \
    --config config/model_configs/resnet.yaml
```

### 5. 预测
```bash
python scripts/predict.py \
    --model_path models/best_models/resnet18_baseline.pth \
    --input_dir path/to/new/images \
    --output_dir results/predictions
```

## 扩展性说明

### 添加新模型
1. 在 `src/models/backbone/` 创建新的模型文件
2. 继承 `BaseModel` 类
3. 在 `ModelFactory` 中注册新模型
4. 创建对应的配置文件

### 添加新的数据增强
1. 在 `src/data/transforms.py` 中添加新的变换
2. 在配置文件中添加相应参数

### 添加新的损失函数
1. 在 `src/training/losses.py` 中实现
2. 在训练配置中指定使用

这个项目结构具有高度的模块化和扩展性，可以轻松添加新的模型、数据处理方法和训练策略。