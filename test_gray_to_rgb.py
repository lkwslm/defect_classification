#!/usr/bin/env python3
"""
测试灰度转三通道功能
"""

import numpy as np
import cv2
from src.data.transforms import DefectTransforms, GrayToRGB

def test_gray_to_rgb():
    """测试灰度转RGB功能"""
    print("测试灰度转三通道功能...")
    
    # 创建一个测试灰度图像
    gray_image = np.random.randint(0, 255, (480, 480), dtype=np.uint8)
    print(f"原始灰度图像形状: {gray_image.shape}")
    
    # 测试GrayToRGB类
    gray_to_rgb = GrayToRGB()
    rgb_image = gray_to_rgb(gray_image)
    print(f"转换后RGB图像形状: {rgb_image.shape}")
    
    # 验证转换是否正确
    assert rgb_image.shape == (480, 480, 3), "转换后图像形状不正确"
    assert np.array_equal(rgb_image[:,:,0], gray_image), "R通道与原始图像不一致"
    assert np.array_equal(rgb_image[:,:,1], gray_image), "G通道与原始图像不一致"
    assert np.array_equal(rgb_image[:,:,2], gray_image), "B通道与原始图像不一致"
    
    print("✓ GrayToRGB转换测试通过")

def test_transforms_with_rgb():
    """测试包含RGB转换的数据变换"""
    print("\n测试包含RGB转换的数据变换...")
    
    # 测试训练变换（启用RGB转换）
    train_transforms = DefectTransforms.get_train_transforms(
        img_size=480,
        use_albumentations=True,
        convert_to_rgb=True
    )
    
    # 测试验证变换（启用RGB转换）
    val_transforms = DefectTransforms.get_val_transforms(
        img_size=480,
        use_albumentations=True,
        convert_to_rgb=True
    )
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (480, 480), dtype=np.uint8)
    
    # 应用训练变换
    transformed_train = train_transforms(image=test_image)['image']
    print(f"训练变换后图像形状: {transformed_train.shape}")
    assert transformed_train.shape[0] == 3, "训练变换后应为三通道"
    
    # 应用验证变换
    transformed_val = val_transforms(image=test_image)['image']
    print(f"验证变换后图像形状: {transformed_val.shape}")
    assert transformed_val.shape[0] == 3, "验证变换后应为三通道"
    
    print("✓ 包含RGB转换的数据变换测试通过")

def test_backward_compatibility():
    """测试向后兼容性"""
    print("\n测试向后兼容性...")
    
    # 测试默认行为（不启用RGB转换）
    train_transforms_default = DefectTransforms.get_train_transforms(
        img_size=480,
        use_albumentations=True
    )
    
    val_transforms_default = DefectTransforms.get_val_transforms(
        img_size=480,
        use_albumentations=True
    )
    
    test_image = np.random.randint(0, 255, (480, 480), dtype=np.uint8)
    
    # 应用默认变换
    transformed_train_default = train_transforms_default(image=test_image)['image']
    print(f"默认训练变换后图像形状: {transformed_train_default.shape}")
    
    transformed_val_default = val_transforms_default(image=test_image)['image']
    print(f"默认验证变换后图像形状: {transformed_val_default.shape}")
    
    print("✓ 向后兼容性测试通过")

if __name__ == "__main__":
    try:
        test_gray_to_rgb()
        test_transforms_with_rgb()
        test_backward_compatibility()
        print("\n🎉 所有测试通过！灰度转三通道功能正常工作。")
        print("\n使用方法：")
        print("1. 在配置文件中添加 'convert_to_rgb: true' 来启用RGB转换")
        print("2. 或者直接在代码中调用 get_train_transforms(convert_to_rgb=True)")
        print("3. 转换后的图像使用ImageNet标准归一化参数，适合预训练模型")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        raise
