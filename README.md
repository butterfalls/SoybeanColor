# Soybean_color
大豆颜色识别任务

## 环境相关：
自行创建虚拟环境，在终端中运行：
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
注意，这里需要安装与自己电脑显卡适配的pytorch版本
python -m pip install -r requirements.txt

## 运行流程：
将照片放入到origin_images文件夹中，运行run_all.bat文件，程序会自动识别图片中的大豆的颜色并将结果输出到final_results文件中。
如果这种方式无法运行，依次运行run_pipeline_full_python.py和convert.py文件。

## 使用相关：
如果在运行过程中，因为电脑性能不足，请到run_pipeline_full_python.py文件中，调整NUM_WORKERS的值，减少并行进程数。
如果透明度过低，导致观看效果不佳，请到run_pipeline_full_python.py文件中，调整OVERLAY_ALPHA的值，提高阈值。