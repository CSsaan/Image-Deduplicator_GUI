import torch
import torch.onnx
import torchvision
from torchvision import models, transforms
import numpy as np
from PIL import Image
import onnxruntime as ort
import os


class PyTorchToONNXConverter:
    """
    将PyTorch模型转换为ONNX格式，并提供ONNX模型的加载和推理功能
    """
    def __init__(self, model_path=None, model_name='resnet50'):
        """
        初始化转换器
        :param model_path: PyTorch模型路径，如果为None则使用预训练模型
        :param model_name: 模型名称，默认为resnet50
        """
        self.model_path = model_path
        self.model_name = model_name
        self.model = None
        self.input_shape = (1, 3, 224, 224)  # 默认输入形状 (batch_size, channels, height, width)
        
    def load_pytorch_model(self):
        """
        加载PyTorch模型
        """
        if self.model_name == 'resnet50':
            if self.model_path:
                # 加载本地模型
                model = models.resnet50()
                model.load_state_dict(torch.load(self.model_path, map_location='cpu'))
            else:
                # 加载预训练模型
                model = models.resnet50(pretrained=True)
            
            # 移除分类层，只保留特征提取部分
            self.model = torch.nn.Sequential(*list(model.children())[:-1])
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
        
        self.model.eval()  # 设置为评估模式
        return self.model
    
    def export_to_onnx(self, onnx_path, opset_version=11, batch_size=1, input_shape=(3, 224, 224)):
        """
        将PyTorch模型导出为ONNX格式
        :param onnx_path: ONNX模型保存路径
        :param opset_version: ONNX操作集版本
        :param batch_size: 批处理大小
        :param input_shape: 输入形状 (channels, height, width)
        """
        if self.model is None:
            self.load_pytorch_model()
        
        # 创建虚拟输入
        dummy_input = torch.randn(batch_size, *input_shape)
        
        # 导出ONNX模型
        torch.onnx.export(
            self.model,                    # 要导出的模型
            dummy_input,                   # 模型的输入
            onnx_path,                     # 输出ONNX文件路径
            export_params=True,            # 是否导出模型参数
            opset_version=opset_version,   # ONNX操作集版本
            do_constant_folding=True,      # 是否执行常量折叠优化
            input_names=['input'],         # 输入名称
            output_names=['output'],       # 输出名称
            dynamic_axes={
                'input': {0: 'batch_size'},     # 动态输入轴
                'output': {0: 'batch_size'}     # 动态输出轴
            }
        )
        
        print(f"ONNX模型已成功导出到: {onnx_path}")
    
    def validate_onnx_model(self, onnx_path):
        """
        验证ONNX模型的有效性
        :param onnx_path: ONNX模型路径
        """
        import onnx
        try:
            model = onnx.load(onnx_path)
            onnx.checker.check_model(model)
            print("ONNX模型验证成功！")
            return True
        except Exception as e:
            print(f"ONNX模型验证失败: {e}")
            return False


class ONNXFeatureExtractor:
    """
    使用ONNX模型提取图像特征
    """
    def __init__(self, onnx_model_path, use_gpu=True):
        """
        初始化ONNX特征提取器
        :param onnx_model_path: ONNX模型路径
        :param use_gpu: 是否使用GPU进行推理
        """
        self.onnx_model_path = onnx_model_path
        
        # 配置ONNX Runtime的执行提供者
        providers = []
        
        if use_gpu:
            # 检查是否有可用的GPU
            available_providers = ort.get_available_providers()
            print(f"可用的ONNX Runtime执行提供者: {available_providers}")
            
            # 优先使用CUDA Execution Provider，如果不可用则尝试其他GPU提供者
            if 'CUDAExecutionProvider' in available_providers:
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                print("使用CUDA GPU进行ONNX推理")
            elif 'TensorrtExecutionProvider' in available_providers:
                providers = ['TensorrtExecutionProvider', 'CPUExecutionProvider']
                print("使用TensorRT进行ONNX推理")
            else:
                providers = ['CPUExecutionProvider']
                print("GPU不可用，回退到CPU进行ONNX推理")
        else:
            providers = ['CPUExecutionProvider']
            print("使用CPU进行ONNX推理")
        
        # 创建ONNX运行时会话
        self.session = ort.InferenceSession(onnx_model_path, providers=providers)
        
        # 定义图像预处理变换
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    
    def extract_feature(self, image_path):
        """
        从图像路径提取特征向量
        :param image_path: 图像路径
        :return: 特征向量
        """
        try:
            # 加载图像
            image = Image.open(image_path).convert('RGB')
            
            # 预处理图像
            image_tensor = self.transform(image).unsqueeze(0).numpy()  # 添加batch维度并转换为numpy
            
            # 获取ONNX模型的输入名称
            input_name = self.session.get_inputs()[0].name
            
            # 运行推理
            outputs = self.session.run(None, {input_name: image_tensor})
            
            # 获取特征向量（输出通常是(batch_size, feature_dim)）
            feature_vector = outputs[0].squeeze(0)  # 移除batch维度
            
            return feature_vector
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None
    
    def extract_features_batch(self, image_paths):
        """
        批量提取图像特征
        :param image_paths: 图像路径列表
        :return: 特征向量列表
        """
        features = []
        for image_path in image_paths:
            feature = self.extract_feature(image_path)
            if feature is not None:
                features.append(feature)
        return np.array(features)


def main():
    """
    示例：使用转换器将PyTorch模型转换为ONNX格式并进行特征提取
    """
    # 定义模型路径（如果使用本地模型）
    pytorch_model_path = './weight/resnet50-11ad3fa6.pth'  # 本地模型路径
    
    # 检查本地模型是否存在
    if os.path.exists(pytorch_model_path):
        print(f"使用本地模型: {pytorch_model_path}")
        converter = PyTorchToONNXConverter(model_path=pytorch_model_path)
    else:
        print("本地模型不存在，使用预训练模型")
        converter = PyTorchToONNXConverter()
    
    # 加载PyTorch模型
    pytorch_model = converter.load_pytorch_model()
    
    # 导出ONNX模型
    onnx_model_path = './weight/resnet50_features.onnx'
    os.makedirs(os.path.dirname(onnx_model_path), exist_ok=True)
    converter.export_to_onnx(onnx_model_path)
    
    # 验证ONNX模型
    converter.validate_onnx_model(onnx_model_path)
    
    # 创建ONNX特征提取器，尝试使用GPU
    onnx_extractor = ONNXFeatureExtractor(onnx_model_path, use_gpu=True)
    
    # 测试特征提取（使用示例图像路径）
    # 注意：您需要提供实际的图像路径进行测试
    test_image_path = './test_image.jpg'  # 示例图像路径
    if os.path.exists(test_image_path):
        feature = onnx_extractor.extract_feature(test_image_path)
        if feature is not None:
            print(f"提取的特征向量维度: {feature.shape}")
            print(f"特征向量前5个值: {feature[:5]}")
        else:
            print("特征提取失败")
    else:
        print(f"测试图像不存在: {test_image_path}")
        print("请提供一个有效的图像路径进行测试")


if __name__ == "__main__":
    main()