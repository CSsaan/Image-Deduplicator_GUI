# 🤖 高性能图像去重工具 (High-Performance Image Deduplicator)

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-PyTorch-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

一个基于深度学习特征和余弦相似度的高性能图像去重工具，能够快速、准确地从海量图像中找出并移除重复或高度相似的图片。

---

## 🚀 主要特性

- **✨ 基于深度学习**：使用预训练的 ResNet50 模型提取图像深层特征，比传统哈希算法（如 pHash）更能识别经过缩放、裁剪、轻微色调变化的相似图像。
- **⚡️ 高性能计算**：利用 PyTorch 和 GPU 加速特征提取；通过分批次的矩阵运算高效计算相似度，轻松处理数万张图片。
- **🔧 灵活可调**：可自由调整相似度阈值，控制去重的严格程度。
- **📁 多线程处理**：并行提取图像特征，充分利用多核 CPU 资源。
- **💾 特征缓存**：支持将图像特征保存到文件，避免重复计算，可在不同阈值下快速进行多次查询。
- **🔍 自动验证**：自动检测图像文件的更改，确保特征与图像的一致性。
- **📋 详细报告**：不仅输出去重后的图片列表，还能输出相似图片的分组信息。
- **🖥️ 图形界面**：提供直观易用的图形用户界面，方便操作。
- **易于使用**：提供简单的命令行接口，只需几行命令即可完成去重任务。

---

## 🔬 工作流程

本工具的去重流程主要分为两步：

1.  **特征提取 (Feature Extraction)**
    * 使用预训练的 ResNet50 模型（已移除最后的分类层）处理每一张输入图像。
    * 将每张图像转换为一个高维特征向量（2048维）。
    * 最终，所有图像的特征被整合成一个形状为 `(N, 2048)` 的特征矩阵，其中 `N` 是图像总数。

2.  **相似度计算与去重 (Deduplication)**
    * 对特征矩阵进行L2范数归一化，使得后续的点积运算等价于计算 **余弦相似度**。
    * 遍历所有图像，将当前图像与尚未被标记为重复的图像进行比较。
    * 为优化性能，相似度计算采用**分批 (batch)** 方式进行。
    * 若两张图片的特征向量余弦相似度超过预设阈值（如 `0.95`），则将其中一张标记为重复。
    * 最终，输出所有未被标记的、独一无二的图像列表。

---

## 🛠️ 安装指南

1.  **克隆项目**
    ```bash
    git clone https://github.com/SeanWong17/Image-Deduplicator.git
    cd Image-Deduplicator
    ```

2.  **安装依赖**
    建议在一个虚拟环境中安装。PyTorch 的安装请参考其[官方网站](https://pytorch.org/get-started/locally/)，根据您的 CUDA 版本选择合适的命令。
    ```bash
    # 安装 PyTorch (示例，请根据您的环境修改)
    # pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

    # 安装其他依赖
    pip install -r requirements.txt
    ```

---

## 📖 使用方法

本工具提供了一个简单的命令行接口。

### 基本用法：

```bash
python main.py --input-dir /path/to/your/images --output-file unique_images.txt
```

### 参数说明：

* `--input-dir` (必须): 包含待去重图像的文件夹路径。程序会自动扫描该目录下的所有子文件夹。
* `--output-file` (必须): 用于保存去重后唯一图片路径列表的文本文件名。
* `--threshold` (可选): 相似度阈值，介于 0 和 1 之间。值越高，去重越严格。默认为 `0.95`。
* `--gpu-id` (可选): 指定使用的 GPU ID。如果设置为 `-1` 或无可用 GPU，则自动使用 CPU。默认为 `0`。
* `--threads` (可选): 用于特征提取的线程数。默认为 `8`。

### 高级用法（特征提取与相似度查询分离）：

为了提高效率，特别是在需要尝试多个阈值的情况下，您可以先提取并保存图像特征，然后基于保存的特征进行多次查询：

1. **仅提取并保存特征**:
   ```bash
   python main.py --input-dir /path/to/your/images --extract-features-only --save-features features.pkl
   ```

2. **基于已保存的特征进行去重**:
   ```bash
   python main.py --features-file features.pkl --output-file unique_images.txt --threshold 0.95
   python main.py --features-file features.pkl --output-file unique_images_strict.txt --threshold 0.98
   ```

当您对图像进行了增删改操作后，工具会自动检测到这些更改并重新提取特征，确保结果的准确性。

### 其他参数：

* `--extract-features-only`: 只提取特征，不进行去重操作
* `--features-file`: 加载预先提取的特征文件
* `--save-features`: 提取特征后将其保存到指定文件

**示例：**
```bash
# 对 'data/my_dataset' 文件夹下的图片去重，相似度阈值为0.98，结果保存到 results.txt
python main.py --input-dir test/data --output-file test/results.txt --threshold 0.98
uv run main.py --input-dir test/data --output-file test/results.txt --threshold 0.98

# 先提取特征并保存
python main.py --input-dir test/data --extract-features-only --save-features test/features.pkl

# 使用已保存的特征进行去重，不同阈值
python main.py --input-dir test/data --features-file test/features.pkl --output-file test/results_loose.txt --threshold 0.90
python main.py --input-dir test/data --features-file test/features.pkl --output-file test/results_strict.txt --threshold 0.98
```
直接运行即可：` uv run main.py --input-dir test/data --features-file test/features.pkl  --threshold 0.98 `

---

## 作为一个库使用

您也可以在自己的项目中直接导入 `ImageDeduplicator` 类：

```python
from deduplicator import ImageDeduplicator

# 1. 初始化去重器
deduplicator = ImageDeduplicator(gpu_id=0)

# 2. 准备图像路径列表
image_paths = ["img1.jpg", "img2.jpg", "img3.png", ...]

# 3. 执行去重
unique_image_paths = deduplicator.deduplicate(image_paths, threshold=0.95)

# 或者分别进行特征提取和去重
features, valid_indices = deduplicator.extract_features(image_paths)
valid_paths = [image_paths[i] for i in valid_indices]
indices_to_keep = deduplicator.deduplicate_by_similarity(features, threshold=0.95)
unique_image_paths = [valid_paths[i] for i in indices_to_keep]

# 获取相似图片分组
similar_groups = deduplicator.find_similar_groups(features, threshold=0.95)
```


### 打包命令

```bash  --onefile --windows-disable-console
python -m nuitka --msvc=latest --standalone --deployment --show-memory --follow-imports --show-progress --enable-plugin=pyqt6 --include-package=PyQt6.QtCore --include-package=PyQt6.QtGui --include-package=PyQt6.QtWidgets --include-package=PyQt6.sip --output-dir=out --static-libpython=no --windows-product-name="deduplicator" --windows-file-version=1.0.0 --windows-product-version=1.0.0 --windows-file-description="deduplicator" --windows-company-name="CS" --windows-icon-from-ico=./logo.ico --output-filename=Image-Deduplicator-CS-V1.0.0.exe --lto=no main_gui.py
```

注意：打包命令中的 `--windows-file-version` 和 `--windows-product-version` 应与项目版本号保持一致。