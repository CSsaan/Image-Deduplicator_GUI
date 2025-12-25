import sys
import os
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QLabel, QPushButton, QLineEdit, QDoubleSpinBox, QFileDialog,
    QListWidget, QStackedWidget, QMessageBox, QProgressBar,
    QGroupBox, QGridLayout, QCheckBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage
from deduplicator_api import deduplicate_images
import shutil


class Worker(QThread):
    """工作线程，用于在后台执行去重任务"""
    finished = pyqtSignal(list, list, str, str)  # similar_groups, unique_paths, input_dir, error_message
    progress = pyqtSignal(str)  # 进度信息

    def __init__(self, input_dir, threshold, use_gpu=True):
        super().__init__()
        self.input_dir = input_dir
        self.threshold = threshold
        self.use_gpu = use_gpu

    def run(self):
        try:
            # 创建临时目录来存储结果
            temp_dir = "temp_results"
            if not os.path.exists(temp_dir):
                os.makedirs(temp_dir)
                
            unique_file = os.path.join(temp_dir, "unique_results.txt")
            groups_file = os.path.join(temp_dir, "similar_groups.txt")
            
            # 确定ONNX模型路径
            onnx_model_path = './weight/resnet50_features.onnx'
            
            # 执行去重
            deduplicate_images(
                input_dir=self.input_dir,
                threshold=self.threshold,
                output_file=unique_file,
                similar_groups_file=groups_file,
                use_gpu=self.use_gpu,
                onnx_model_path=onnx_model_path
            )
            
            # 读取结果
            unique_paths = []
            if os.path.exists(unique_file):
                with open(unique_file, 'r', encoding='utf-8') as f:
                    unique_paths = [line.strip() for line in f.readlines()]
            
            # 解析相似组文件
            similar_groups = self._parse_similar_groups(groups_file)
            
            self.finished.emit(similar_groups, unique_paths, self.input_dir, "")
        except Exception as e:
            self.finished.emit([], [], "", str(e))

    def _parse_similar_groups(self, groups_file):
        """解析相似图片组文件"""
        groups = []
        if not os.path.exists(groups_file):
            print(f"Groups file does not exist: {groups_file}")
            return groups
            
        with open(groups_file, 'r', encoding='utf-8') as f:
            content = f.read()
            
        # 调试输出文件内容
        print(f"Groups file content:\n{content}")
        
        # 按行分割内容
        lines = content.split('\n')
        current_group = []
        
        for i, line in enumerate(lines):
            line = line.rstrip()  # 只去除右边的空白字符
            print(f"Processing line {i}: '{line}'")
            
            # 检测是否是新的组标题
            if line.startswith('第') and '组' in line and ('张:' in line or '张)' in line or '张)' in line.replace(':', '）').replace('(', '（')):
                # 保存之前的组（如果有）
                if current_group:
                    groups.append(current_group)
                    print(f"Added group with {len(current_group)} items")
                    current_group = []
                print(f"Found new group header: '{line}'")
            # 检测是否是文件路径（以空格开头且包含路径分隔符）
            elif (line.startswith('  ') or line.startswith(' ')) and ('\\' in line or '/' in line):
                # 提取路径部分
                path = line.strip()
                print(f"Found potential path: '{path}'")
                # 检查路径是否真实存在
                if os.path.exists(path):
                    current_group.append(path)
                    print(f"Added path to current group: '{path}'")
                else:
                    print(f"Path does not exist: '{path}'")
            elif line.strip().startswith('\\') or line.strip().startswith('/'):
                # 处理可能没有前导空格但以路径分隔符开头的路径
                path = line.strip()
                if os.path.exists(path):
                    current_group.append(path)
                    print(f"Added path to current group: '{path}'")
                    
        # 添加最后一组
        if current_group:
            groups.append(current_group)
            print(f"Added final group with {len(current_group)} items")
            
        print(f"Total groups found: {len(groups)}")
        return groups


class ImageDeduplicatorGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("图像去重工具")
        self.setGeometry(100, 100, 900, 600)
        
        # 存储结果数据
        self.similar_groups = []
        self.unique_paths = []
        self.input_dir = ""
        self.current_group = []  # 保存当前组的图片路径
        
        self.init_ui()
        
    def init_ui(self):
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧控制面板
        left_panel = QVBoxLayout()
        
        # 输入目录选择
        dir_group = QGroupBox("图像目录")
        dir_layout = QVBoxLayout()
        self.dir_input = QLineEdit()
        self.dir_input.setPlaceholderText("请选择包含图像的目录...")
        self.browse_btn = QPushButton("浏览...")
        self.browse_btn.clicked.connect(self.browse_directory)
        dir_layout.addWidget(self.dir_input)
        dir_layout.addWidget(self.browse_btn)
        dir_group.setLayout(dir_layout)
        left_panel.addWidget(dir_group)
        
        # 参数设置
        params_group = QGroupBox("参数设置")
        params_layout = QVBoxLayout()
        params_layout.addWidget(QLabel("相似度阈值:"))
        self.threshold_spinbox = QDoubleSpinBox()
        self.threshold_spinbox.setRange(0.0, 1.0)
        self.threshold_spinbox.setSingleStep(0.01)
        self.threshold_spinbox.setValue(0.98)
        params_layout.addWidget(self.threshold_spinbox)
        
        # ONNX和GPU选项
        self.use_gpu_checkbox = QCheckBox("使用GPU加速")
        self.use_gpu_checkbox.setChecked(True)  # 默认勾选使用GPU
        params_layout.addWidget(self.use_gpu_checkbox)
        
        params_group.setLayout(params_layout)
        left_panel.addWidget(params_group)
        
        # 运行按钮
        self.run_btn = QPushButton("开始查找相似图像")
        self.run_btn.clicked.connect(self.start_deduplication)
        left_panel.addWidget(self.run_btn)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        left_panel.addWidget(self.progress_bar)
        
        # 结果显示
        results_group = QGroupBox("结果统计")
        results_layout = QVBoxLayout()
        self.results_label = QLabel("等待执行去重任务...")
        results_layout.addWidget(self.results_label)
        results_group.setLayout(results_layout)
        left_panel.addWidget(results_group)
        
        # 左侧占用空间
        left_panel.addStretch()
        
        # 右侧展示区域
        right_panel = QVBoxLayout()
        
        # 相似组列表
        groups_group = QGroupBox("相似图片组")
        groups_layout = QVBoxLayout()
        self.groups_list = QListWidget()
        self.groups_list.currentRowChanged.connect(self.on_group_selected)
        groups_layout.addWidget(self.groups_list)
        groups_group.setLayout(groups_layout)
        right_panel.addWidget(groups_group, 1)
        
        # 图片预览区域
        preview_group = QGroupBox("图片预览")
        preview_layout = QVBoxLayout()
        
        # 图片名称显示
        self.image_name_label = QLabel()
        self.image_name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_name_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        preview_layout.addWidget(self.image_name_label)
        
        # 图片展示区域
        self.image_stacked_widget = QStackedWidget()
        self.image_labels = []  # 存储图片标签
        preview_layout.addWidget(self.image_stacked_widget)

        # 图片信息显示
        self.image_info_label = QLabel()
        self.image_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(self.image_info_label)
        
        # 图片控制按钮
        image_controls_layout = QHBoxLayout()
        self.prev_btn = QPushButton("上一张(&D)")
        self.prev_btn.clicked.connect(self.show_prev_image)
        self.prev_btn.setShortcut("D")
        self.next_btn = QPushButton("下一张(&F)")
        self.next_btn.clicked.connect(self.show_next_image)
        self.next_btn.setShortcut("F")
        self.keep_btn = QPushButton("保留图片(&Insert)")
        self.keep_btn.clicked.connect(self.keep_current_image)
        self.keep_btn.setShortcut("Insert")
        self.delete_btn = QPushButton("删除图片(&Delete)")
        self.delete_btn.clicked.connect(self.delete_current_image)
        self.delete_btn.setShortcut("Delete")
        self.auto_dedup_btn = QPushButton("一键去重")
        self.auto_dedup_btn.clicked.connect(self.auto_deduplicate)
        # 设置按钮为黄色背景
        self.auto_dedup_btn.setStyleSheet("""
            QPushButton {
                background-color: #FFD700;  /* 金色 */
                border: none;
                padding: 8px;
                font-weight: bold;
            }
            QPushButton:disabled {
                background-color: #CCCCCC;  /* 禁用时的灰色 */
            }
            QPushButton:hover:!disabled {
                background-color: #FFA500;  /* 悬停时的橙色 */
            }
        """)
        left_panel.addWidget(self.auto_dedup_btn)
        
        image_controls_layout.addWidget(self.prev_btn)
        image_controls_layout.addWidget(self.next_btn)
        image_controls_layout.addWidget(self.keep_btn)
        image_controls_layout.addWidget(self.delete_btn)
        image_controls_layout.addWidget(self.auto_dedup_btn)
        preview_layout.addLayout(image_controls_layout)
        

        
        preview_group.setLayout(preview_layout)
        right_panel.addWidget(preview_group, 2)
        
        # 添加到主布局
        main_layout.addLayout(left_panel, 1)
        main_layout.addLayout(right_panel, 2)
        
        # 禁用部分控件直到有结果显示
        self.update_controls_state(False)
        
    def browse_directory(self):
        """浏览目录对话框"""
        directory = QFileDialog.getExistingDirectory(self, "选择图像目录")
        if directory:
            self.dir_input.setText(directory)
            
    def start_deduplication(self):
        """开始去重任务"""
        input_dir = self.dir_input.text().strip()
        if not input_dir or not os.path.isdir(input_dir):
            QMessageBox.warning(self, "警告", "请选择有效的图像目录！")
            return
            
        threshold = self.threshold_spinbox.value()
        
        # 获取ONNX和GPU选项
        use_gpu = self.use_gpu_checkbox.isChecked()
        
        # 禁用控件并显示进度条
        self.run_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # 设置为不确定模式
        
        # 启动工作线程
        self.worker = Worker(input_dir, threshold, use_gpu)
        self.worker.finished.connect(self.on_deduplication_finished)
        self.worker.progress.connect(self.on_progress_updated)
        self.worker.start()
        
    def on_progress_updated(self, message):
        """更新进度信息"""
        self.results_label.setText(message)
        
    def on_deduplication_finished(self, similar_groups, unique_paths, input_dir, error_message):
        """去重任务完成回调"""
        # 恢复控件状态
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        if error_message:
            QMessageBox.critical(self, "错误", f"去重过程中出现错误：{error_message}")
            return
            
        # 保存结果
        self.similar_groups = similar_groups
        self.unique_paths = unique_paths
        self.input_dir = input_dir
        
        # 更新UI
        self.update_results_display()
        self.update_controls_state(True)
        
        # 显示成功消息
        QMessageBox.information(
            self, 
            "查找完成", 
            f"找到 {len(similar_groups)} 组相似图片\n保留 {len(unique_paths)} 张唯一图片"
        )
        
    def update_results_display(self):
        """更新结果展示"""
        # 更新统计信息
        self.results_label.setText(
            f"找到 {len(self.similar_groups)} 组相似图片\n"
            f"保留 {len(self.unique_paths)} 张唯一图片"
        )
        
        # 更新组列表
        self.groups_list.clear()
        for i, group in enumerate(self.similar_groups):
            self.groups_list.addItem(f"第 {i+1} 组 ({len(group)} 张图片)")
            
        # 清空图片展示区域
        self.image_stacked_widget.setCurrentIndex(0)
        for i in range(self.image_stacked_widget.count()):
            widget = self.image_stacked_widget.widget(0)
            self.image_stacked_widget.removeWidget(widget)
            widget.deleteLater()
        self.image_labels.clear()
        
    def update_controls_state(self, has_results):
        """更新控件状态"""
        self.groups_list.setEnabled(has_results)
        self.prev_btn.setEnabled(has_results)
        self.next_btn.setEnabled(has_results)
        self.keep_btn.setEnabled(has_results)
        self.delete_btn.setEnabled(has_results)
        self.auto_dedup_btn.setEnabled(has_results)  # 一键去重按钮的状态控制
        # self.keep_btn.setEnabled(has_results)
        
    def on_group_selected(self, row):
        """选择组时的回调"""
        if row < 0 or row >= len(self.similar_groups):
            return
            
        # 保存当前组的路径
        self.current_group = self.similar_groups[row]
            
        # 清空现有的图片标签
        for i in range(self.image_stacked_widget.count()):
            widget = self.image_stacked_widget.widget(0)
            self.image_stacked_widget.removeWidget(widget)
            widget.deleteLater()
        self.image_labels.clear()
        
        # 为当前组的每张图片创建标签
        group = self.similar_groups[row]
        for image_path in group:
            label = QLabel()
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            # 移除固定大小限制，让图片自适应
            self.load_image_thumbnail(image_path, label)
            self.image_stacked_widget.addWidget(label)
            self.image_labels.append(label)
            
        # 设置第一个图片为当前显示
        if self.image_stacked_widget.count() > 0:
            self.image_stacked_widget.setCurrentIndex(0)
            self.update_image_info(0, len(self.current_group))
            # 显示第一张图片的名称
            self.update_image_name(0)

    def load_image_thumbnail(self, image_path, label):
        """加载图片缩略图"""
        try:
            pixmap = QPixmap(image_path)
            if not pixmap.isNull():
                # 获取预览区域的大小
                preview_size = self.image_stacked_widget.size()
                # 按照预览区域大小缩放图片，同时保持宽高比
                pixmap = pixmap.scaled(preview_size.width() - 20, preview_size.height() - 20, 
                                     Qt.AspectRatioMode.KeepAspectRatio, 
                                     Qt.TransformationMode.SmoothTransformation)
                label.setPixmap(pixmap)
            else:
                label.setText("无法加载图片")
        except Exception as e:
            label.setText(f"加载失败: {str(e)}")
            
    def update_image_info(self, current_index, total_count):
        """更新图片信息显示"""
        self.image_info_label.setText(f"图片 {current_index + 1} / {total_count}")
        
    def update_image_name(self, current_index):
        """更新图片名称显示"""
        if 0 <= current_index < len(self.current_group):
            image_path = self.current_group[current_index]
            image_name = os.path.basename(image_path)
            self.image_name_label.setText(image_name)
        else:
            self.image_name_label.setText("")
            
    def show_prev_image(self):
        """显示上一张图片"""
        current_index = self.image_stacked_widget.currentIndex()
        if current_index > 0:
            self.image_stacked_widget.setCurrentIndex(current_index - 1)
            # 更新当前组
            current_group_index = self.groups_list.currentRow()
            if current_group_index >= 0:
                total = len(self.similar_groups[current_group_index])
                self.update_image_info(current_index - 1, total)
                self.update_image_name(current_index - 1)
                
    def show_next_image(self):
        """显示下一张图片"""
        current_index = self.image_stacked_widget.currentIndex()
        count = self.image_stacked_widget.count()
        if current_index < count - 1:
            self.image_stacked_widget.setCurrentIndex(current_index + 1)
            # 更新当前组
            current_group_index = self.groups_list.currentRow()
            if current_group_index >= 0:
                total = len(self.similar_groups[current_group_index])
                self.update_image_info(current_index + 1, total)
                self.update_image_name(current_index + 1)
                
    def auto_deduplicate(self):
        """一键去重功能：自动删除所有组中的重复图片，每组只保留第一张"""
        reply = QMessageBox.question(
            self,
            "确认一键去重",
            f"确定要执行一键去重吗？\n此操作将删除所有组中的重复图片，每组只保留第一张。\n总共 {len(self.similar_groups)} 个组。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply != QMessageBox.StandardButton.Yes:
            return
            
        try:
            deleted_count = 0
            # 从后往前遍历所有组，以避免索引问题
            group_idx = len(self.similar_groups) - 1
            while group_idx >= 0:
                group = self.similar_groups[group_idx]
                # 从后往前删除图片，只保留第一张
                while len(group) > 1:
                    # 删除最后一张图片
                    image_path = group[-1]
                    try:
                        os.remove(image_path)
                    except FileNotFoundError:
                        # 如果文件已被删除，跳过
                        pass
                    group.pop()  # 从组中移除
                    deleted_count += 1
                
                # 如果组为空，则从列表中移除
                if len(group) == 0:
                    self.similar_groups.pop(group_idx)
                    self.groups_list.takeItem(group_idx)
                
                group_idx -= 1
            
            # 更新组列表的文本，重新显示剩余组的数量信息
            self.update_groups_list_display()
            
            # 更新显示
            if self.groups_list.count() > 0:
                # 如果当前还有组，更新当前选中的组
                current_row = self.groups_list.currentRow()
                if current_row >= 0 and current_row < len(self.similar_groups):
                    self.on_group_selected(current_row)
                    self.image_name_label.setText("")  # 重置图片名称，因为当前图片可能已更改
                elif self.groups_list.count() > 0:
                    # 如果当前选中的行超出范围，选择第一组
                    self.groups_list.setCurrentRow(0)
                    self.on_group_selected(0)
                    self.image_name_label.setText("")  # 重置图片名称
            else:
                # 如果没有剩余组，则清空图片显示区域
                self.image_stacked_widget.setCurrentIndex(0)
                for i in range(self.image_stacked_widget.count()):
                    widget = self.image_stacked_widget.widget(0)
                    self.image_stacked_widget.removeWidget(widget)
                    widget.deleteLater()
                self.image_labels.clear()
                self.image_name_label.setText("")  # 清空图片名称显示
                
            QMessageBox.information(
                self, 
                "一键去重完成", 
                f"一键去重完成！\n共删除 {deleted_count} 张重复图片。"
            )
            
        except Exception as e:
            QMessageBox.critical(self, "错误", f"一键去重过程中出现错误：{str(e)}")
    
    def delete_current_image(self):
        """删除当前图片"""
        current_group_index = self.groups_list.currentRow()
        if current_group_index < 0:
            return
            
        current_image_index = self.image_stacked_widget.currentIndex()
        if current_image_index < 0:
            return
            
        # 检查组内图片数量，如果只有一张则不允许删除
        if len(self.similar_groups[current_group_index]) <= 1:
            QMessageBox.warning(self, "无法删除", "这是组内最后一张图片，无法删除。")
            return
            
        # 获取图片路径
        image_path = self.similar_groups[current_group_index][current_image_index]
        
        # 确认删除
        reply = QMessageBox.question(
            self, 
            "确认删除", 
            f"确定要删除图片 {os.path.basename(image_path)} 吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            try:
                os.remove(image_path)
                # 从组中移除
                self.similar_groups[current_group_index].pop(current_image_index)
                
                # 检查组内图片数量，如果没有图片则移除这个组
                if len(self.similar_groups[current_group_index]) == 0:
                    self.similar_groups.pop(current_group_index)
                    # 更新组列表显示
                    self.groups_list.takeItem(current_group_index)
                    
                    # 更新组列表的文本，重新显示剩余组的数量信息
                    self.update_groups_list_display()
                    
                    # 如果还有其他组，选择下一个或上一个组
                    if self.groups_list.count() > 0:
                        # 选择当前索引，如果超出范围则选择前一个
                        new_index = min(current_group_index, self.groups_list.count() - 1)
                        if new_index >= 0:
                            self.groups_list.setCurrentRow(new_index)
                            self.on_group_selected(new_index)
                    else:
                        # 如果没有剩余组，则清空图片显示区域
                        self.image_stacked_widget.setCurrentIndex(0)
                        for i in range(self.image_stacked_widget.count()):
                            widget = self.image_stacked_widget.widget(0)
                            self.image_stacked_widget.removeWidget(widget)
                            widget.deleteLater()
                        self.image_labels.clear()
                        self.image_name_label.setText("")  # 清空图片名称显示
                else:
                    # 更新显示
                    self.on_group_selected(current_group_index)
                    # 更新组列表的文本
                    self.update_groups_list_display()
            except Exception as e:
                QMessageBox.critical(self, "错误", f"删除图片失败：{str(e)}")
                
    def keep_current_image(self):
        """保留当前图片，将其从相似组中移除"""
        current_group_index = self.groups_list.currentRow()
        if current_group_index < 0:
            return
            
        current_image_index = self.image_stacked_widget.currentIndex()
        if current_image_index < 0:
            return

        # 获取图片路径
        image_path = self.similar_groups[current_group_index][current_image_index]
        
        # 从相似组中移除该图片
        removed_image_path = self.similar_groups[current_group_index].pop(current_image_index)
        
        # 检查组内图片数量，如果没有图片则移除这个组
        if len(self.similar_groups[current_group_index]) == 0:
            self.similar_groups.pop(current_group_index)
            # 更新组列表显示
            self.groups_list.takeItem(current_group_index)
            
            # 更新组列表的文本，重新显示剩余组的数量信息
            self.update_groups_list_display()
            
            # 如果还有其他组，选择下一个或上一个组
            if self.groups_list.count() > 0:
                # 选择当前索引，如果超出范围则选择前一个
                new_index = min(current_group_index, self.groups_list.count() - 1)
                if new_index >= 0:
                    self.groups_list.setCurrentRow(new_index)
                    self.on_group_selected(new_index)
            else:
                # 如果没有剩余组，则清空图片显示区域
                self.image_stacked_widget.setCurrentIndex(0)
                for i in range(self.image_stacked_widget.count()):
                    widget = self.image_stacked_widget.widget(0)
                    self.image_stacked_widget.removeWidget(widget)
                    widget.deleteLater()
                self.image_labels.clear()
                self.image_name_label.setText("")  # 清空图片名称显示
        else:
            # 更新显示
            self.on_group_selected(current_group_index)
            # 更新组列表的文本
            self.update_groups_list_display()
        
        QMessageBox.information(self, "保留", f"图片 {os.path.basename(removed_image_path)} 已保留")
    
    def update_groups_list_display(self):
        """更新组列表的显示文本"""
        for i in range(self.groups_list.count()):
            if i < len(self.similar_groups):
                self.groups_list.item(i).setText(f"第 {i+1} 组 ({len(self.similar_groups[i])} 张图片)")


def main():
    app = QApplication(sys.argv)
    window = ImageDeduplicatorGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()