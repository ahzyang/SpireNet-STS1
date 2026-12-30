# 19M Plus3 训练与复核

[English](plus3.en.md) · [项目首页](../README.md) · [8,192 局对照与训练曲线](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#plus3) · [校验清单](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SHA256SUMS.txt)

## 先试一局

没有游戏也能用。Windows x64 可直接解压[独立观战版](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-a10-20261229/SpireNet-STS1-Plus3-Windows-x64.zip)，在 `SpireNet.exe` 中选终档。要保存 JSON 或供其他 AI 调用，请按[快速开始](../README.md#quickstart)安装项目，然后在项目根目录用虚拟环境的 Python 执行以下命令。

```bash
python scripts/play.py --steps 5440000000 --download --asc 10 --seed 62000000 --json
```

Windows CPU 快速包已带教师和终档，双击 `SpireNet.cmd`，选 1，再选模型 4。模型 5 为 R12，6 为第 44 档。`--download` 允许按需下载并核对散列。记录中的 `samples` 应为 5440000000。`lost` 也是正常对局。想看真实游戏窗口请阅读[实机版说明](desktop.md)，其中 19M Ctrl 使用另一份权重。

| 文件 | 用途 | 参数量 | 约占磁盘 |
|---|---|---:|---:|
| [4M 教师](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220.1/policy-3800085888.pt) | 3,800,085,888 步，默认轻量策略 | 4,262,070 | 17 MB |
| [R12](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/policy-1442779136.pt) | 1,442,779,136 步，早期学生 | 19,446,902 | 78 MB |
| [Plus3 第 44 档](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/policy-4598775808.pt) | 4,598,775,808 步，模块消融 | 19,687,465 | 79 MB |
| [Plus3 终档](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/policy-5440000000.pt) | 5,440,000,000 步，EMA 推理 | 19,687,465 | 79 MB |
| [终档训练状态](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/resume-5440000000.pt) | 在线网络、EMA、AdamW、随机数和课程状态 | 同上 | 315 MB |

**重跑网页上的一局**　在展示页拖动滑块，复制结果下方的命令。例如 `python scripts/play.py --steps 5440000000 --download --paired 2 --json` 选择网页第 2 行，即 CSV 的 id 1。教师使用 `--steps 3800085888`。编号从 1 开始，JSON 的 `seed_decimal` 字符串可以避免 JavaScript 丢失种子精度。

## 在相同种子上比较

[逐局 CSV](../benchmarks/plus3/paired.csv) 的 `new`、`old`、`teacher` 分别是终档、R12、4M。评测在新抽取的 8,192 个种子上对三者各跑一次，共 24,576 局。用相同模拟器、FP32 EMA、合法动作掩码和贪心决策，每批 128 局。范围为铁甲战士 A10 前三幕。达到 4,096 步上限的截断局计负。没有测试第四幕、碎心或 Steam 胜率。此处用的是终点评估集，另行保留的盲测集未启用。

| 策略 | 通关 | 截断 | 胜率 |
|---|---:|---:|---:|
| Plus3 终档 | 6,954 | 15 | 84.888% |
| 4M 教师 | 6,927 | 11 | 84.558% |
| R12 | 6,575 | 22 | 80.261% |

- **对教师**　双方同胜 6,369、同负 680。只有学生赢 585 局，只有教师赢 558 局。净差 +27 局，即 +0.330 个百分点。95% 配对区间 [−0.476, +1.147]，Holm 校正后 p = 0.4419，尚不能确认学生胜率更高。
- **对 R12**　仅终档赢 871 局，仅 R12 赢 492 局。净差 +379 局，即 +4.626 个百分点。95% 配对区间 [+3.748, +5.505]，校正后 p 约 1.33 × 10⁻²⁴。模型改动和追加训练同时发生，不能把全部增益归给单一模块。
- **方法**　对两项主要比较做双侧精确 McNemar 检验与 Holm 校正。区间由 100,000 次配对自助重采样得到。[预设协议](../benchmarks/plus3/training/protocol.json) · [统计报告](../benchmarks/plus3/report.json)

## 从 R12 到精确终点

学生在第 42,108 次更新、3,277,012,992 个实际样本处扩展，继续训练 2,162,987,008 个样本。8 层、宽度 384 的骨干上增加了[战斗注意力](../spire1/turn.py)与[构筑、地图等选择模块](../spire1/expand.py)。战斗头共享同一组参数执行三次。参数比 19M 基线增加 240,563 个。训练使用 PPO、教师引导和 EMA。

[19 次开发评测](../benchmarks/plus3/training/curve.csv)复用了相同的 2,048 个种子。第 44 档通关 1,748 局，第 72 档通关 1,731 局。终点按实际训练量确定。第 44 档[开关战斗循环的 CPU 消融](../benchmarks/plus3/archive44/paired44.csv)分别通关 1,748 和 1,747 局，单凭这一局差距不能推断模块收益。[4,096 帧决策干预](../benchmarks/plus3/archive44/summary-paths-4096.json)统计了动作是否改变，和整局是否获胜是两个指标。[下载开发集与消融记录](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Plus3-development.zip)

第 72 档累计 5,439,897,600 个样本。最后两次更新分别使用 77,824 和 24,576 个真实样本，填充行未进入环境或训练。终点为更新 69,902，样本偏移 −53,248。继续实验时应从 `samples` 累加真实行数。用 `step × 77,824` 会高估进度。[尾段日志](../benchmarks/plus3/training/train.jsonl) · [终点审计](../benchmarks/plus3/training/terminal-audit.json)

## 复核和使用断点

第一行只需 Python 标准库。需要完整审计时，下载[原始动作记录](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Plus3-A10-raw.zip)到 `downloads/`，然后运行余下两行。额外需要约 410 MB 及项目的 NumPy 和 CPU PyTorch。此操作不会开始训练。

```bash
python scripts/verify_plus3.py
python scripts/download.py --steps 5440000000 --kind both
python scripts/verify_plus3.py --bootstrap --raw downloads/SpireNet-Plus3-A10-raw.zip --resume downloads
```

核验程序会重算种子顺序、截断数、配对统计与区间，逐条核对 192 个原始块的动作摘要，并加载在线网络、推理 EMA 和 224 组 AdamW 状态。原始评测种子大于 JavaScript 的安全整数，读取 CSV 时请保留字符串或 64 位整数。它们不适用于 Steam 种子输入框。CPU 与原 GPU 环境可能产生不同的近似并列决策，离线核验针对存档数据。

公开权重去掉了训练机路径，重新序列化后文件摘要发生变化。发布时已核对张量一致性。[对应表](../benchmarks/plus3/weights.json)中 `source_sha256` 对应原评测和训练记录，`sha256` 对应下载文件。请勿将不同摘要的旧文件直接覆盖到同名位置。

[训练核心](../spire1/train.py)与[四卡研究快照](../research/plus3/)提供模型、教师引导、采样、末批处理和评测实现。机器资源管理、私有路径和设备租约未发布。终档使用单组 AdamW，`scripts/continue_run.py` 只支持旧版 4M S36。原始 `tail.py` 仅用于一次性收尾，不能直接用来继续训练。需新建实验，保留随机数、优化器、课程、EMA 与真实样本计数。

## 此前发布的训练实验

[19M S49](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s49-19m-633487360) · [AMD 训练](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-1b-1000038400) · [Plus1](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-plus1-1134440448) · [三组对照与 Ctrl](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-triple-1082298368) · [CF19 R2](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-cf19-r2-1112338432) · [A1.2 交换实验](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-a12-swap-8192)。A1.2 是实验编号。不同实验采用的模型、种子与决策协议各异，请按各版报告解读。
