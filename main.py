import os
import argparse
from deduplicator_api import deduplicate_images

def main():
    parser = argparse.ArgumentParser(description="A tool to find and remove duplicate images based on feature similarity.")
    parser.add_argument("--input-dir", type=str, required=True, help="Directory containing images to deduplicate.")
    parser.add_argument("--output-file", type=str, default="test/unique_results.txt", help="File to save the list of unique image paths.")
    parser.add_argument("--similar-groups-file", type=str, default="test/similar_groups.txt", help="File to save similar image groups information.")
    parser.add_argument("--threshold", type=float, default=0.95, help="Similarity threshold for deduplication (0.0 to 1.0). Default is 0.95.")
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU ID to use. Set to -1 for CPU. Default is 0.")
    parser.add_argument("--threads", type=int, default=8, help="Number of threads for feature extraction. Default is 8.")
    
    # 新增参数支持特征提取和相似度查询分离
    parser.add_argument("--extract-features-only", action="store_true", help="Only extract features and save to file, don't deduplicate.")
    parser.add_argument("--features-file", type=str, default="weight/features.pkl", help="Path to features file for loading previously extracted features.")
    parser.add_argument("--save-features", type=str, help="Path to save extracted features.")
    
    args = parser.parse_args()
    
    # 调用封装的函数
    deduplicate_images(
        input_dir=args.input_dir,
        threshold=args.threshold,
        output_file=args.output_file,
        similar_groups_file=args.similar_groups_file,
        gpu_id=args.gpu_id,
        threads=args.threads,
        extract_features_only=args.extract_features_only,
        features_file=args.features_file,
        save_features=args.save_features
    )

if __name__ == "__main__":
    main()