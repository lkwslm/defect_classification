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