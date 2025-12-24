import os
from deduplicator import ONNXImageDeduplicator

def find_image_files(directory):
    """查找目录及其子目录下的所有图片文件"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif'}
    image_paths = []
    for root, _, files in os.walk(directory):
        for file in files:
            if os.path.splitext(file)[1].lower() in image_extensions:
                image_paths.append(os.path.join(root, file))
    return image_paths

def save_similar_groups(similar_groups, image_paths, output_file):
    """保存相似图片分组到文件"""
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"发现 {len(similar_groups)} 组相似图片:\n\n")
            for i, group in enumerate(similar_groups):
                f.write(f"第 {i+1} 组 ({len(group)} 张):\n")
                for idx in group:
                    # 确保索引在有效范围内
                    if idx < len(image_paths):
                        f.write(f"  {image_paths[idx]}\n")
                    else:
                        f.write(f"  [无效索引: {idx}]\n")
                f.write("\n")
        print(f"相似图片分组已保存到 '{output_file}'")
    except Exception as e:
        print(f"保存相似图片分组时出错: {e}")

def deduplicate_images(input_dir, threshold=0.95, output_file="test/unique_results.txt", 
                      similar_groups_file="test/similar_groups.txt", threads=8,
                      extract_features_only=False, features_file="weight/features.pkl", save_features=None,
                      use_gpu=True, onnx_model_path=None):
    """
    对图像进行去重处理的函数
    :param input_dir: 输入图像目录
    :param threshold: 相似度阈值
    :param output_file: 去重结果输出文件
    :param similar_groups_file: 相似图片分组输出文件
    :param threads: 特征提取线程数
    :param extract_features_only: 是否只提取特征
    :param features_file: 特征文件路径
    :param save_features: 保存特征文件路径
    :param use_gpu: 是否使用GPU
    :param onnx_model_path: ONNX模型路径
    """
    
    if not os.path.isdir(input_dir):
        print(f"Error: Input directory '{input_dir}' not found.")
        return

    print(f"Scanning for images in '{input_dir}'...")
    image_paths = find_image_files(input_dir)
    
    if not image_paths:
        print("No images found.")
        return
    
    if not onnx_model_path:
        print("Error: ONNX model path not specified.")
        return
        

    deduplicator = ONNXImageDeduplicator(
        onnx_model_path=onnx_model_path,
        use_gpu=use_gpu,
        num_threads=threads)
    
    # 如果指定了特征文件，则从中加载特征
    if features_file:
        if os.path.exists(features_file):
            features, valid_image_paths, valid_indices, file_hashes, num_total_images = deduplicator.load_features(features_file)
            
            # 验证图像是否与保存的特征匹配
            print("Validating images against saved features...")
            if deduplicator.validate_features(image_paths, file_hashes):
                print("Images validated successfully. Using saved features.")
            else:
                print("Images have changed or don't match saved features. Re-extracting features...")
                features, valid_indices = deduplicator.extract_features(image_paths)
                valid_image_paths = [image_paths[i] for i in valid_indices]
                
                # 如果指定了保存特征，则保存到文件
                if save_features:
                    deduplicator.save_features(features, image_paths, valid_indices, save_features)
                elif features_file:
                    # 如果原来指定了features-file但没指定save-features，则覆盖原文件
                    deduplicator.save_features(features, image_paths, valid_indices, features_file)
        else:
            print(f"Features file {features_file} not found. Extracting features from images...")
            features, valid_indices = deduplicator.extract_features(image_paths)
            valid_image_paths = [image_paths[i] for i in valid_indices]
            
            # 如果指定了保存特征，则保存到文件
            if save_features:
                deduplicator.save_features(features, image_paths, valid_indices, save_features)
            elif features_file:
                # 如果原来指定了features-file但文件不存在且没指定save-features，则创建新文件
                deduplicator.save_features(features, image_paths, valid_indices, features_file)
    else:
        # 否则从图像中提取特征
        print(f"Found {len(image_paths)} images to process.")
        features, valid_indices = deduplicator.extract_features(image_paths)
        valid_image_paths = [image_paths[i] for i in valid_indices]
        
        # 如果指定了保存特征，则保存到文件
        if save_features:
            deduplicator.save_features(features, image_paths, valid_indices, save_features)
    
    # 如果只提取特征，则退出
    if extract_features_only:
        print("Feature extraction completed.")
        return
    
    # 进行去重
    if features.size > 0:
        indices_to_keep, similar_groups = deduplicator.deduplicate_by_similarity(features, threshold=threshold)
        unique_paths = [valid_image_paths[i] for i in indices_to_keep]

        print(f"\n--- Process Complete ---")
        print(f"Original images found: {len(image_paths)}")
        print(f"Valid images processed: {len(valid_image_paths)}")
        print(f"Unique images kept: {len(unique_paths)}")
        print(f"Similar groups found: {len(similar_groups)}")
        
        # 保存去重结果
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                for path in unique_paths:
                    f.write(path + '\n')
            print(f"List of unique image paths saved to '{output_file}'")
        except Exception as e:
            print(f"Error writing to output file: {e}")
            
        # 如果指定了相似图片分组文件，则保存相似图片分组
        if similar_groups_file:
            save_similar_groups(similar_groups, valid_image_paths, similar_groups_file)
    else:
        print("No valid features to process.")