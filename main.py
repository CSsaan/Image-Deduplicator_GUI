import os
import argparse
from deduplicator import ImageDeduplicator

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
        with open(output_file, 'w') as f:
            f.write(f"发现 {len(similar_groups)} 组相似图片:\n\n")
            for i, group in enumerate(similar_groups):
                f.write(f"第 {i+1} 组 ({len(group)} 张):\n")
                for idx in group:
                    f.write(f"  {image_paths[idx]}\n")
                f.write("\n")
        print(f"相似图片分组已保存到 '{output_file}'")
    except Exception as e:
        print(f"保存相似图片分组时出错: {e}")

def main():
    parser = argparse.ArgumentParser(description="A tool to find and remove duplicate images based on feature similarity.")
    parser.add_argument("--input-dir", type=str, help="Directory containing images to deduplicate.")
    parser.add_argument("--output-file", type=str, default="test/unique_results.txt", help="File to save the list of unique image paths.")
    parser.add_argument("--similar-groups-file", type=str, default="test/similar_groups.txt", help="File to save similar image groups information.")
    parser.add_argument("--threshold", type=float, default=0.95, help="Similarity threshold for deduplication (0.0 to 1.0). Default is 0.95.")
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU ID to use. Set to -1 for CPU. Default is 0.")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads for feature extraction. Default is 8.")
    
    # 新增参数支持特征提取和相似度查询分离
    parser.add_argument("--extract-features-only", action="store_true", help="Only extract features and save to file, don't deduplicate.")
    parser.add_argument("--features-file", type=str, help="Path to features file for loading previously extracted features.")
    parser.add_argument("--save-features", type=str, help="Path to save extracted features.")
    
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' not found.")
        return

    print(f"Scanning for images in '{args.input_dir}'...")
    image_paths = find_image_files(args.input_dir)
    
    if not image_paths:
        print("No images found.")
        return

    deduplicator = ImageDeduplicator(gpu_id=args.gpu_id, num_threads=args.threads)
    
    # 如果指定了特征文件，则从中加载特征
    if args.features_file:
        if os.path.exists(args.features_file):
            features, valid_image_paths, valid_indices, file_hashes, num_total_images = deduplicator.load_features(args.features_file)
            
            # 验证图像是否与保存的特征匹配
            print("Validating images against saved features...")
            if deduplicator.validate_features(image_paths, file_hashes):
                print("Images validated successfully. Using saved features.")
            else:
                print("Images have changed or don't match saved features. Re-extracting features...")
                features, valid_indices = deduplicator.extract_features(image_paths)
                valid_image_paths = [image_paths[i] for i in valid_indices]
                
                # 如果指定了保存特征，则保存到文件
                if args.save_features:
                    deduplicator.save_features(features, image_paths, valid_indices, args.save_features)
                elif args.features_file:
                    # 如果原来指定了features-file但没指定save-features，则覆盖原文件
                    deduplicator.save_features(features, image_paths, valid_indices, args.features_file)
        else:
            print(f"Features file {args.features_file} not found. Extracting features from images...")
            features, valid_indices = deduplicator.extract_features(image_paths)
            valid_image_paths = [image_paths[i] for i in valid_indices]
            
            # 如果指定了保存特征，则保存到文件
            if args.save_features:
                deduplicator.save_features(features, image_paths, valid_indices, args.save_features)
            elif args.features_file:
                # 如果原来指定了features-file但文件不存在且没指定save-features，则创建新文件
                deduplicator.save_features(features, image_paths, valid_indices, args.features_file)
    else:
        # 否则从图像中提取特征
        print(f"Found {len(image_paths)} images to process.")
        features, valid_indices = deduplicator.extract_features(image_paths)
        valid_image_paths = [image_paths[i] for i in valid_indices]
        
        # 如果指定了保存特征，则保存到文件
        if args.save_features:
            deduplicator.save_features(features, image_paths, valid_indices, args.save_features)
    
    # 如果只提取特征，则退出
    if args.extract_features_only:
        print("Feature extraction completed.")
        return
    
    # 进行去重
    if features.size > 0:
        indices_to_keep, similar_groups = deduplicator.deduplicate_by_similarity(features, threshold=args.threshold)
        unique_paths = [valid_image_paths[i] for i in indices_to_keep]

        print(f"\n--- Process Complete ---")
        print(f"Original images found: {len(image_paths)}")
        print(f"Valid images processed: {len(valid_image_paths)}")
        print(f"Unique images kept: {len(unique_paths)}")
        print(f"Similar groups found: {len(similar_groups)}")
        
        # 保存去重结果
        try:
            with open(args.output_file, 'w') as f:
                for path in unique_paths:
                    f.write(path + '\n')
            print(f"List of unique image paths saved to '{args.output_file}'")
        except Exception as e:
            print(f"Error writing to output file: {e}")
            
        # 如果指定了相似图片分组文件，则保存相似图片分组
        if args.similar_groups_file:
            save_similar_groups(similar_groups, valid_image_paths, args.similar_groups_file)
    else:
        print("No valid features to process.")

if __name__ == "__main__":
    main()