# 续训与协作指南

**最新训练状态**　[Plus3 终档](docs/plus3.md)的实际样本数为 5,440,000,000，最后一次更新只有 24,576 行。执行 `python scripts/download.py --steps 5440000000` 获取整对文件，执行 `python scripts/verify_plus3.py --resume downloads` 核对。下方 S36 命令仅用于 4M。

[English](TEAM_GUIDE.en.md)

本指南用于恢复训练。下方 4M S36 示例使用的**完整断点**位于 452,535,040 步。下载脚本不带参数时获取这对文件，`--kind resume` 只下载完整断点，`--kind policy` 只下载推荐的 38 亿步推理权重。恢复更早的版本可用 `python scripts/download.py --steps 331678208` 并替换示例中的步数。38 亿至 40 亿步的评测步骤见[新版记录](benchmarks/ironclad/README.md)。

## Linux 训练环境

使用 Linux x86-64、Python 3.10、venv、Python 开发头文件、g++ 和 OpenMP。以下命令用于新建训练环境。开始 GPU 训练前确认 PyTorch 构建与系统匹配，CPU 演示安装器使用 CPU 版 PyTorch。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-linux.txt
PYTHON=python JOBS=4 bash scripts/build_linux.sh
python scripts/download.py
python scripts/continue_run.py downloads/resume-452535040.pt --run smoke --updates 1
python -m unittest discover -s tests -q
```

一次 CPU 更新增加 128 个环境步。预期得到 452,535,168 步的 `checkpoints/smoke/latest.pt`。后续正式实验仍从下载的完整断点开始。双卡每次更新 77,824 步，默认模式为 `l`（小写字母 L），即 384 微批次、采样卡最多分担 35% 的训练样本。参考[实测数据](docs/async-452m.md)。

## 从可核对的结果开始

1. 按上节或下方 Windows 步骤安装依赖，编译原生环境，下载完整断点。Linux 使用 Python 3.10、NumPy 2.2.6、PyTorch 2.11.0，训练机上的 PyTorch 构建为 cu128。
2. 运行 `python scripts/verify_results.py`。它从提交的逐局数据重新统计通关和楼层，不加载模型。想看网络实际决策，再运行下方 CPU 评测。
3. 用新的 `--run` 名称做一次 CPU 续训。确认 `checkpoints/<run>/latest.pt`、`policy.pt` 和 `train.jsonl` 都已生成，核对步数和更新次数。CPU 检查主要验证模型与优化器可以恢复。
4. 训练服务会按新一段的起点重新创建游戏环境。断点保存网络、优化器、EMA、课程、PyTorch 随机状态和计数器，不保存所有正在进行的对局。跨设备、驱动、采样规模和精度的轨迹可能不同。

### 评测

使用固定的 512 个种子复算 A0、A10。两次输出分别写入自己的目录。开发时可把 `--n` 减小为 8。

```bash
python -m spire1.evaluate downloads/policy-452535040.pt --panel course --asc 0 --greedy --n 512 --batch 128 --threads 4 --out results/recheck-a0
python -m spire1.evaluate downloads/policy-452535040.pt --panel course --asc 10 --greedy --n 512 --batch 128 --threads 4 --out results/recheck-a10
```

`course` 的起始种子是 62,000,000。不要同时打开防僵持采样或第四幕。另选随机种子做外部复核时请记录种子范围，并与开发集结果分开报告。

### 单卡和双卡

```bash
python scripts/continue_run.py downloads/resume-452535040.pt --run one --gpus 0 --updates 4
python scripts/continue_run.py downloads/resume-452535040.pt --run two --gpus 0,1 --mode l --updates 4
```

这些编号只用于你被分配的空闲 GPU。公开入口仅选择显式指定的卡，最多两张，依赖 Linux、nvidia-smi、BF16 和 CUDA Graph。每张卡的 PyTorch 分配器限制为 4,096 MiB，驱动上下文另计。启动前检查可用显存至少 15,000 MiB、两次平均利用率低于 75% 且没有其他计算进程。发现新增计算进程或剩余显存低于 10 GiB 时退出让卡，返回码 75。请在资源可用后检查最近完整的 `latest.pt` 再续跑。公开脚本不携带原机器上的临时共享授权。

双卡方案的学习端负责唯一一次梯度裁剪、AdamW 与 EMA 更新。采样端使用冻结的策略快照。启用协助时按完整优化批次分母计算梯度，合并后再更新。按完整微批分配，因此实际分担比例可能小于配置上限。

| 模式 | 学习短序列微批 | 实体长度上限 | 采样卡分担上限 |
|---|---:|---|---:|
| e | 256 | 64、96 | 0% |
| h | 256 | 48、64、96、128 | 0% |
| i | 384 | 48、64、96、128 | 0% |
| j | 256 | 48、64、96、128 | 25% |
| k | 256 | 48、64、96、128 | 40% |
| l | 384 | 48、64、96、128 | 35% |
| m | 512 | 48、64、96、128 | 0% |
| n | 512 | 48、64、96、128 | 25% |

超过长度或合法动作数量上限的局面使用动态计算。各方案均使用 304 个环境、256 步轨迹、8,192 优化批量、种子 431 和相同的 BF16 策略。对照应使用相同的完整起点文件，为每个配置指定不同的输出目录，复测时反转顺序。保留训练时间、显存峰值、优化器步数、KL 和评测结果。共享负载会影响结果。

### Windows

安装 Python 3.12 和相应版本的虚拟环境。用 PowerShell 在仓库根目录执行以下命令。第一次构建会下载校验过的编译器和开源环境。训练和 CPU 评测均无需游戏本体。

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-windows.txt
& $py scripts/bootstrap.py --training-only --compiler
& $py scripts/build_windows.py
& $py scripts/download.py
& $py scripts/continue_run.py downloads/resume-452535040.pt --run smoke --updates 1
```

### 协作流程

- 从最新 `main` 创建个人分支。训练改动放在 `spire1/`，评测、安装和交接工具放在 `scripts/`，补充对应的 `tests/`。
- 代码提交之前运行 `python -m unittest discover -s tests -q` 和 `python scripts/verify_results.py`。没有外部塔二参考权重时，依赖它的测试会跳过。Windows 会跳过 Linux 文件锁和 GPU 调度测试。
- 向 `main` 提交 Pull Request，注明基线断点 SHA-256、改动、验证方式和未覆盖场景。不要提交模型文件、游戏、存档、访问凭证、个人路径、训练原始日志。发布权重放在 Releases，清单使用 `config/releases.json`。
- 训练同学可优先验证不同 GPU 上的分组策略。评测同学可准备独立保留种子。语义对照需要另建实验分支，4M 主线不使用可选文本表。
