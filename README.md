# 图像去重工具 (Image Deduplicator with GUI)

是一个基于[Image-Deduplicator](https://github.com/SeanWong17/Image-Deduplicator)深度学习特征和余弦相似度的高性能图像去重工具，能够快速、准确地从海量图像中找出并移除重复或高度相似的图片，同时提供可视化操作。

---

<p align="center">
  <img src="weight/GUI.jpg" alt="GUI" width="70%">
</p>

## ✨ 主要特性

- **🚀 深度学习驱动**：使用预训练的 ResNet50 模型提取图像深层特征，比传统哈希算法（如 pHash）更能识别经过缩放、裁剪、轻微色调变化的相似图像。
- **⚡ 高性能计算**：利用 PyTorch 和 GPU 加速特征提取；通过分批次的矩阵运算高效计算相似度，轻松处理数万张图片。
- **🔧 灵活可调**：可自由调整相似度阈值，控制去重的严格程度。
- **📁 多线程处理**：并行提取图像特征，充分利用多核 CPU 资源。
- **💾 特征缓存**：支持将图像特征保存到文件，避免重复计算，可在不同阈值下快速进行多次查询。
- **🔍 自动验证**：自动检测图像文件的更改，确保特征与图像的一致性。
- **📋 详细报告**：不仅输出去重后的图片列表，还能输出相似图片的分组信息。
- **🖥️ 图形界面**：提供直观易用的图形用户界面，方便操作。
- **⚡ ONNX 支持**：支持转 ONNX 模型，提供更好的跨平台兼容性。

---

## 📖 使用方法

### 命令行界面 (CLI)

#### 基本用法

```bash
python main.py --input-dir /path/to/your/images --output-file unique_images.txt
```

#### 参数说明

- `--input-dir` (必须): 包含待去重图像的文件夹路径。程序会自动扫描该目录下的所有子文件夹。
- `--output-file` (必须): 用于保存去重后唯一图片路径列表的文本文件名。
- `--threshold` (可选): 相似度阈值，介于 0 和 1 之间。值越高，去重越严格。默认为 `0.95`。
- `--gpu-id` (可选): 指定使用的 GPU ID。如果设置为 `-1` 或无可用 GPU，则自动使用 CPU。默认为 `0`。
- `--threads` (可选): 用于特征提取的线程数。默认为 `8`。

#### 高级用法（特征提取与相似度查询分离）

为了提高效率，特别是在需要尝试多个阈值的情况下，您可以先提取并保存图像特征，然后基于保存的特征进行多次查询：

1. **仅提取并保存特征**:

   ```bash
   # 对 'data/my_dataset' 文件夹下的图片去重，相似度阈值为0.98， 保留特征结果为test/features.pkl，最终结果保存到 results.txt
   python main.py --input-dir data/my_dataset --features-file test/features.pkl --output-file test/results.txt --threshold 0.98
   ```

当您对图像进行了增删改操作后，工具会自动检测到这些更改并重新提取特征，确保结果的准确性。

### 图形用户界面 (GUI)

运行图形界面：

```bash
python main_gui.py
```

GUI 界面特性：

- 直观的参数设置
- 相似图片组可视化
- 交互式结果查看（删除、保留，一键去重）

### 使用为库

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

---

## 🔬 工作流程

本工具的去重流程主要分为两步：

1. **特征提取 (Feature Extraction)**
    - 使用预训练的 ResNet50 模型（已移除最后的分类层）处理每一张输入图像。
    - 将每张图像转换为一个高维特征向量（2048维）。
    - 最终，所有图像的特征被整合成一个形状为 `(N, 2048)` 的特征矩阵，其中 `N` 是图像总数。

2. **相似度计算与去重 (Deduplication)**
    - 对特征矩阵进行L2范数归一化，使得后续的点积运算等价于计算 **余弦相似度**。
    - 遍历所有图像，将当前图像与尚未被标记为重复的图像进行比较。
    - 为优化性能，相似度计算采用**分批 (batch)** 方式进行。
    - 若两张图片的特征向量余弦相似度超过预设阈值（如 `0.95`），则将其中一张标记为重复。
    - 最终，输出所有未被标记的、独一无二的图像列表。

---

## 🏗️ 项目结构

``` tree
Image-Deduplicator/
├── deduplicator.py          # 核心去重逻辑实现
├── main.py                 # 命令行接口
├── main_gui.py             # 图形用户界面
├── onnx_converter.py       # ONNX模型转换工具
├── deduplicator_api.py     # 去重API接口
├── pyproject.toml          # 项目配置和依赖
├── README.md               # 项目说明文档
└── logo.ico                # 应用图标
```

---

## 📦 打包为可执行文件

> 打包的可执行程序采用ONNX模型推理，需要切换分支至`dev_onnx` 分支。

使用 Nuitka 将程序打包为独立的可执行文件：

```bash
python -m nuitka --msvc=latest --standalone --deployment --show-memory --follow-imports --show-progress --enable-plugin=pyqt6 --include-package=PyQt6.QtCore --include-package=PyQt6.QtGui --include-package=PyQt6.QtWidgets --include-package=PyQt6.sip --output-dir=out --static-libpython=no --windows-product-name="deduplicator" --windows-file-version=1.2.0 --windows-product-version=1.2.0 --windows-file-description="deduplicator" --windows-company-name="CS" --windows-icon-from-ico=./logo.ico --output-filename=Image-Deduplicator-CS-V1.2.0.exe --lto=no main_gui.py
```

> **注意**：打包命令中的 `--windows-file-version` 和 `--windows-product-version` 应与项目版本号保持一致。

---

## 🤝 贡献

欢迎提交 Issue 和 Pull Request 来帮助改进这个项目！

---

## 📄 许可证

本项目采用 MIT 许可证 - 详见 [LICENSE](LICENSE) 文件。

---

## 🆘 支持

如果您在使用过程中遇到问题，请创建 Issue 或联系项目维护者。
