# 基于目标检测的手势操控

本工程是本人的深度学习实践课程的大作业，用摄像头识别张掌、握拳、拇指朝上和拇指朝下，控制光标移动、左键单击和双向滚动。检测网络、训练和评估使用 PyTorch 实现，从随机初始化开始训练。模型参考 YOLO11n 的多尺度融合和 FCOS 的无锚框预测，并加入可开关的 P2→P3 浅层细节融合分支。运行自建检测器使用 `--detector custom`。 [YOLO11 模型说明](https://docs.ultralytics.com/models/yolo11/) · [FCOS 论文](https://arxiv.org/abs/1904.01355)

| 文件 | 用途 |
| --- | --- |
| `prepare_data.py` | 转换 HaGRID 标签，按参与者划分数据 |
| `custom_detector.py` | 检测网络、样本匹配、损失与候选框解码 |
| `train_custom.py`、`custom_metrics.py` | 训练和消融评估 |
| `demo.py`、`gesture_control.py` | 摄像头推理与鼠标控制 |
| `demo_target.html` | 测试单击计数和页面滚动 |
| `data_stats/` | 基础与四类数据的划分统计，以及原始数据包和划分清单的校验值 |
| `runs/custom_detector/` | 开启细节分支的最优权重、训练记录、测试结果与离线回放统计 |
| `runs/custom_detector_ablation/` | 关闭细节分支的最优权重、训练记录与测试结果 |

## 在 Windows 上运行演示

解压后，在 PowerShell 中进入工程目录。已有 `gesture-demo` 环境时，先执行 `conda activate gesture-demo`。需要新建环境时，先执行 `conda create -n gesture-demo python=3.11`。

```powershell
conda activate gesture-demo
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python demo.py --detector custom --preview
```

程序在 CPU 上加载 `runs/custom_detector/best.pt`。确认预览正常后，退出并运行 `python demo.py --detector custom`。用浏览器打开 `demo_target.html`，把测试页和预览窗口并排放在主屏。预览窗口获得焦点后按 `A` 启用控制，按空格暂停，按 `Esc` 或 `Q` 退出。用实体鼠标把指针移至主屏左上角可紧急退出。 [PyTorch 2.7.1 安装说明](https://pytorch.org/get-started/previous-versions/#v271)

| 手势 | 动作 |
| --- | --- |
| 张开手掌并移动 | 光标随手移动 |
| 张掌后握拳 | 触发一次左键单击 |
| 保持拇指朝上 | 向上滚动 |
| 保持拇指朝下 | 向下滚动 |

手势默认需要稳定约 150 毫秒。可用 `--camera 1` 切换相机，用 `--scroll-rate 16 --scroll-steps 2` 调整滚动速度。需要录屏时，同时展示摄像头预览和测试页。

## 在 Linux 上复现实验

数据转换脚本使用 Linux 文件锁。原实验在 Ubuntu 22.04.5、NVIDIA A800、Python 3.10.20 和 PyTorch 2.7.1 CUDA 12.8 环境中训练。下面的命令在工程目录中运行。 [PyTorch 2.7.1 安装说明](https://pytorch.org/get-started/previous-versions/#v271)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

从数据集页面下载 `hagrid-sample-30k-384p.zip`，保存到 `data/raw/`。先生成基础参与者划分，再沿用该划分生成四类数据。脚本默认使用随机种子 42，输出目录中已有转换结果时可直接复用。四类数据包含训练图 6,480 张、验证图 733 张和独立测试图 859 张。转换后可用下面的校验命令确认原始压缩包和两份划分清单与原实验一致。 [HaGRID 子集数据集卡片](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p) · [数据集文件](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/blob/main/hagrid-sample-30k-384p.zip)

```bash
mkdir -p data/raw
python prepare_data.py
python prepare_data.py --profile directional
sha256sum -c data_stats/checksums.sha256
```

在新的输出目录分别训练两组，保留工程附带的权重和结果。每组使用 256 像素输入、批大小 64、种子 42，训练 8 轮，按验证集平均精度均值（50–95）选最优权重。

```bash
python train_custom.py --device cuda --epochs 8 --batch 64 --image-size 256 --seed 42 --run-dir runs/repro_detail
python train_custom.py --device cuda --epochs 8 --batch 64 --image-size 256 --seed 42 --no-detail --run-dir runs/repro_no_detail
python train_custom.py --device cpu --evaluate test --run-dir runs/repro_detail
python train_custom.py --device cpu --evaluate test --run-dir runs/repro_no_detail
```

只评估包内权重时，可以将评估命令的 `--run-dir` 改为 `runs/custom_detector` 或 `runs/custom_detector_ablation`。命令会把本次评估结果保存到该目录下的 `test_metrics.json`。如需续训，应使用新开训练所生成的 `last.pt`，并保持原命令的输出目录和训练配置，加上 `--resume`。

## 包内实验结果

以下指标来自同一批 859 张独立测试图。两组仅切换 P2→P3 浅层细节分支。测试时使用 CPU、256 像素输入和相同的后处理规则。

| 模型 | 参数量 | 精确率 | 召回率 | 平均精度均值（50） | 平均精度均值（50–95） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开启细节分支 | 276,009 | 54.44% | 78.05% | 75.39% | 43.31% |
| 关闭细节分支 | 271,257 | 56.43% | 78.18% | 76.38% | 42.65% |

`demo_replay.json` 记录了验证图像拼接序列的离线模拟结果。96 帧回放触发移动 10 次、单击 1 次、上滚 5 次和下滚 5 次。摄像头实操可在个人电脑上使用本节前面的演示命令录制。
