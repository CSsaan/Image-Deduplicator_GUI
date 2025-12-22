import os
import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import pickle
import hashlib

class ImageDeduplicator:
    def __init__(self, model_name='resnet50', num_threads=8, gpu_id=0):
        """
        初始化去重器
        :param model_name: 使用的预训练模型名称（目前仅支持 resnet50）
        :param num_threads: 多线程的线程数
        :param gpu_id: 指定使用的 GPU ID。如果设置为 -1，则使用 CPU。
        """
        self.device = self._set_device(gpu_id)
        self.model = self._load_model(model_name).to(self.device).eval()
        self.num_threads = num_threads
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def _set_device(self, gpu_id):
        """设置设备（GPU 或 CPU）"""
        if gpu_id == -1 or not torch.cuda.is_available():
            print("Using CPU for computation.")
            return torch.device("cpu")
        
        try:
            # 尝试检查设备能力
            device = torch.device(f"cuda:{gpu_id}")
            # 简单测试是否能在此设备上运行
            test_tensor = torch.zeros(1).to(device)
            print(f"Using GPU: {test_tensor} {gpu_id}")
            return device
        except Exception as e:
            print(f">>>>>> Failed to use GPU {gpu_id}: {e}")
            print(">>>>>> Falling back to CPU for computation.")
            return torch.device("cpu")

    # def _load_model(self, model_name):
    #     """加载预训练模型，并移除分类层"""
    #     if model_name != 'resnet50':
    #         raise ValueError(f"Unsupported model: {model_name}")
    #     from torchvision.models import ResNet50_Weights
    #     weights = ResNet50_Weights.DEFAULT
    #     model = models.resnet50(weights=weights)
    #     return torch.nn.Sequential(*list(model.children())[:-1])
    def _load_model(self, model_name):
        """加载预训练模型，并移除分类层"""
        if model_name != 'resnet50':
            raise ValueError(f"Unsupported model: {model_name}")
        
        # 如果已有本地权重文件
        model = models.resnet50()
        model.load_state_dict(torch.load('./weight/resnet50-11ad3fa6.pth'))
        return torch.nn.Sequential(*list(model.children())[:-1])

    def _extract_feature(self, image_path):
        """提取单张图像的特征向量"""
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            with torch.no_grad():
                feature_vector = self.model(image_tensor).squeeze().cpu().numpy()
                return feature_vector
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None

    def _compute_file_hash(self, filepath):
        """计算文件的MD5哈希值"""
        hash_md5 = hashlib.md5()
        try:
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            print(f"Error computing hash for {filepath}: {e}")
            return None

    def extract_features(self, image_paths):
        """使用多线程提取图像特征"""
        with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
            results = list(tqdm(executor.map(self._extract_feature, image_paths), total=len(image_paths), desc="Extracting features"))
        
        valid_features = [res for res in results if res is not None]
        valid_indices = [i for i, res in enumerate(results) if res is not None]
        
        if not valid_features:
            return np.array([]), []
            
        return np.array(valid_features), valid_indices

    def save_features(self, features, image_paths, valid_indices, filepath):
        """
        保存特征向量到文件
        :param features: 特征矩阵 (N x D)
        :param image_paths: 原始图像路径列表
        :param valid_indices: 有效特征的索引
        :param filepath: 保存文件路径
        """
        # 计算每个图像文件的哈希值
        file_hashes = {}
        valid_paths = [image_paths[i] for i in valid_indices]
        for path in valid_paths:
            file_hashes[path] = self._compute_file_hash(path)
        
        data = {
            'features': features,
            'image_paths': valid_paths,
            'valid_indices': valid_indices,
            'file_hashes': file_hashes,
            'num_total_images': len(image_paths)
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"Features saved to {filepath}")

    def load_features(self, filepath):
        """
        从文件加载特征向量
        :param filepath: 特征文件路径
        :return: 特征矩阵, 图像路径列表, 有效索引列表, 文件哈希字典
        """
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        print(f"Features loaded from {filepath}")
        return data.get('features'), data.get('image_paths'), data.get('valid_indices'), data.get('file_hashes'), data.get('num_total_images')

    def validate_features(self, image_paths, file_hashes):
        """
        验证图像文件是否与保存的哈希值匹配
        :param image_paths: 图像路径列表
        :param file_hashes: 文件哈希字典
        :return: 是否匹配的布尔值
        """
        if not file_hashes:
            return False
            
        for path in image_paths:
            if path not in file_hashes:
                print(f"New image detected: {path}")
                return False
                
            current_hash = self._compute_file_hash(path)
            if current_hash != file_hashes[path]:
                print(f"Image file changed: {path}")
                return False
                
        # 检查是否有缺失的图像
        original_paths = set(file_hashes.keys())
        current_paths = set(image_paths)
        if original_paths != current_paths:
            missing = original_paths - current_paths
            if missing:
                print(f"Missing images: {missing}")
                return False
                
        return True

    def find_similar_groups(self, features, threshold=0.95, batch_size=1000):
        """
        查找相似图片分组
        :param features: 特征矩阵 (N x D)
        :param threshold: 相似度阈值
        :param batch_size: 批处理大小
        :return: 相似图片分组列表
        """
        num_images = features.shape[0]
        if num_images == 0:
            return []
            
        # 标准化特征向量 (L2 norm)
        features_norm = features / np.linalg.norm(features, axis=1, keepdims=True)

        similar_groups = []
        processed = np.zeros(num_images, dtype=bool)

        for i in tqdm(range(num_images), desc="Finding similar groups", unit="image"):
            if processed[i]:
                continue
                
            # 当前组至少包含自己
            group = [i]
            processed[i] = True
            
            # 查找未处理的图片
            remaining_indices = np.where(~processed)[0]
            
            # 分批处理
            for j in range(0, len(remaining_indices), batch_size):
                batch_indices = remaining_indices[j:j + batch_size]
                batch_features = features_norm[batch_indices]
                
                # 计算余弦相似度
                similarities = np.dot(features_norm[i:i+1], batch_features.T).squeeze()
                
                # 找到相似的图片
                similar_indices = batch_indices[similarities > threshold]
                group.extend(similar_indices.tolist())
                processed[similar_indices] = True
            
            # 只有当组内有多于一个元素时才认为是相似组
            if len(group) > 1:
                similar_groups.append(group)
        
        return similar_groups

    def deduplicate_by_similarity(self, features, threshold=0.95, batch_size=1000):
        """
        基于相似度进行去重
        :param features: 特征矩阵 (N x D)
        :param threshold: 相似度阈值
        :param batch_size: 批处理大小
        :return: 保留的图像索引列表, 相似图片分组列表
        """
        num_images = features.shape[0]
        if num_images == 0:
            return [], []
            
        # 标准化特征向量 (L2 norm)
        features_norm = features / np.linalg.norm(features, axis=1, keepdims=True)

        to_keep = []
        excluded = np.zeros(num_images, dtype=bool)
        similar_groups = []

        for i in tqdm(range(num_images), desc="Deduplicating", unit="image"):
            if excluded[i]:
                continue
            
            to_keep.append(i)
            # 查找与当前图片相似的其他图片
            similar_group = [i]  # 当前组至少包含自己
            
            # Find indices of images that are not yet excluded
            remaining_indices = np.where(~excluded[i + 1:])[0] + i + 1
            if len(remaining_indices) == 0:
                if len(similar_group) > 1:  # 只有当组内有多于一个元素时才认为是相似组
                    similar_groups.append(similar_group)
                continue
            
            # Process in batches
            for j in range(0, len(remaining_indices), batch_size):
                batch_indices = remaining_indices[j:j + batch_size]
                batch_features = features_norm[batch_indices]
                
                # Calculate cosine similarity
                similarities = np.dot(features_norm[i:i+1], batch_features.T).squeeze()
                
                # Find similar images
                similar_mask = similarities > threshold
                similar_indices = batch_indices[similar_mask]
                similar_group.extend(similar_indices.tolist())
                
                # Mark duplicates
                excluded[batch_indices[similar_mask]] = True
            
            # 只有当组内有多于一个元素时才认为是相似组
            if len(similar_group) > 1:
                similar_groups.append(similar_group)
        
        return to_keep, similar_groups

    def deduplicate(self, image_paths, threshold=0.95, batch_size=1000):
        """
        对图像路径列表去重
        :return: 去重后的图像路径列表
        """
        print(f"Found {len(image_paths)} images to process.")
        
        features, valid_indices = self.extract_features(image_paths)
        if features.shape[0] == 0:
            print("No valid features extracted. Exiting.")
            return []
            
        original_valid_paths = [image_paths[i] for i in valid_indices]
        
        indices_to_keep, _ = self.deduplicate_by_similarity(features, threshold, batch_size)
        
        unique_paths = [original_valid_paths[i] for i in indices_to_keep]
        return unique_paths