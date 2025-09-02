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