# 19M A10 · Windows ROCm 本机使用说明

> 本分支从完整 1B 断点扩展时使用 [Plus 说明](PLUS19.md) 和 [队友操作步骤](TEAMMATE_PLUS19.md)。以下命令仅用于未扩展的旧训练。

基于训练分支 633,487,360 步发布版 bfb15ae。下文以 RX 9070 XT 为例。新工作树需要单独准备 Python 环境、发布权重和运行目录。不同工作树各有训练锁，同一张显卡请只运行一个训练任务。

## 查看与继续

以下命令均在本目录的 PowerShell 运行。查看状态不会启动训练。

```powershell
.\amd19.cmd status --run a10_633m_10min
```

从本次暂停位置再训练约十分钟，到时间后等待当前轮保存。超时参数为紧急退出上限，未保存的轮次可能丢失。

```powershell
.\amd19.cmd train --run a10_633m_10min --resume-paused --seconds 600 --timeout 700
```

也可将时间参数换成 `--updates 2` 追加两轮。暂停标记存在时需要 `--resume-paused`。如果正常完成了指定轮数且没有暂停标记，直接用 `train --run a10_633m_10min --updates 2`。保持相同的运行名才能读取本次 `latest.pt`。换成新的运行名会从发布断点开始。

启动后可以在另一个 PowerShell 请求提前暂停，等终端输出 Saved、状态变为 running=false 再关闭。

```powershell
.\amd19.cmd pause --run a10_633m_10min
```

## 数据位置和限制

- `checkpoints/a10_633m_10min/` 下的 latest.pt 是续训断点，previous.pt 是上一轮备份，policy.pt 是 EMA 推理权重。恢复训练时保留下载目录下两份原始文件。
- amd.jsonl 每约半秒追加一条 AMD 驱动和 Windows 内存数据，train.jsonl 每轮追加一行，amd_sessions.jsonl 在正常结束时追加会话汇总。
- 使用 uv 的 .venv19 和支持本机显卡的 PyTorch ROCm。原版 setup19.py 针对 NVIDIA。示例显卡为 PCI 总线 4 的 RX 9070 XT，HIP 设备 0，其他配置请先核对 spire1/amd_windows.py 的设备检查。
- 采用微批 128、BF16 训练和 FP32 轨迹末端估值。仅在明确指定 --bf16-bootstrap 时切换末端估值精度，后续继承断点设置。独立 CPU 评测和教师衰减监控未开启，详见 TRAINING19.md。
- 时间预算涵盖图初始化，计时到期请求暂停。训练程序会完成当前更新、等待在途任务并落盘。显卡核心达到 84°C、热点达到 100°C、可用显存不足 850 MiB 或遥测失败时会紧急退出，请检查最新完整断点。

## RX 9070 XT 可选加速配置

本机 AMD 启动器的 PyTorch 显存上限已从 4 GiB 调整为 8 GiB。可用 `--allocator-mib 4096`、`6144`、`8192`、`10240` 指定 4、6、8、10 GiB。启动时检查剩余显存至少达到上限加 1650 MiB。上限不要求预分配，整卡占用还含桌面、驱动和其他进程。通用训练入口仍保留 4 GiB 上限。

从已有暂停断点开始，限定 4 轮，命令会更新这个运行名下的正式权重。

```powershell
.\amd19.cmd train --run a10_633m_10min --resume-paused --updates 4 --allocator-mib 8192 --micro 384 --bucket-actor --bf16-bootstrap
```

- `--micro 384` 调整每次反向传播处理的行数。PPO 仍然按 8192 批量做一次优化器更新，末批按实际数量。KL 保护、教师权重和每轮保存策略保持原样。
- `--bucket-actor` 按公开状态中的实体数及动作数对 304 局排序，分两组各 152 局复用同一套计算图。观察、合法动作和随机数一起排列，采样后还原顺序。任何一组超出最大布局都走动态路径，保留全部实体和合法动作。开启后日志中的 act_graphs 和 act_eager 计数单位为半批，启用 BF16 末端估值时还包括每轮末端推理。
- `--bf16-bootstrap` 复用采样图计算轨迹末端价值，会改变优势估计的数值。该选项从断点继承，微批和分组参数需要每次显式传入。分组和微批也可能因浮点计算顺序变化导致对局分叉。
- 微批 384 和 768 会随状态长度调整实际分块宽度。384 对应 384 / 320 / 224 / 160 / 32 行，768 对应 768 / 640 / 448 / 320 / 64 行，分别至少需要 6、8 GiB 配置。超长样本保留原有的动态路径。
- 恢复原配置时去掉分组选项，显式传入 `--micro 128 --allocator-mib 4096 --no-bf16-bootstrap`。按当前是否有暂停标记决定是否传 `--resume-paused`。

本机隔离对照见 [交互报告](results/speed656/report.html)、[测速表](results/speed656/comparison.csv) 和 [动作及价值检查](results/speed656/accuracy.json)。表中 sps 按图初始化至保存收尾的墙钟耗时统计，rows_s 只计实际用于更新的样本，inner_sps 去除首尾轮。不同进程的短测结果不可相加。短测没有评估 A10 胜率。

## 六项加速实验

对照见 [单卡实验报告](results/tune656/report.html)、[原始逐轮数据](results/tune656/details.json) 和 [同状态检查](results/tune656/paired.json)。新增选项均默认关闭或沿用原值，每次启动需重新指定。正式训练的权重、EMA、AdamW、PPO 批量、学习率、KL 保护与保存策略使用原格式。

| 选项 | 作用与限制 |
|---|---|
| `--publish-after 2` | 第 2 次优化器更新后发布权重并采集下一轮，默认值。可设为 0 或 1 提前发布，代价是下一轮用到的策略更旧。 |
| `--fine-buckets` | 在学习阶段按每条样本的实体数和动作上界动态选择 40、48、56、64、72、80、96 或 128 个实体的布局。微批必须为 384，显存上限至少 8192 MiB。每个 minibatch 的不足整块样本上移到更大布局，超限部分使用动态路径。 |
| `--amd-attention` | 手写 BF16 批量矩阵乘法与 FP32 softmax，保留掩码。本机对照更慢，仅供复核。 |
| `--amd-fusion` | 以 addcmul 合并 Transformer 中 FiLM 的逐元素乘加。LayerNorm 仍用原实现，BF16 舍入可能变化。 |
| `--teacher-cache` | 预计算冻结教师的卡牌、遗物和药水表，蒸馏时只取策略和价值，跳过辅助预测。 |
| `--bf16-cache` | 为采样模型和教师的线性层保留 BF16 权重副本。每次发布后在同一流原位刷新采样缓存。学习模型参数、优化器和 EMA 继续使用 FP32。 |

以下是四项组合的有限轮次运行示例。它会继续更新正式断点，只适用于已经暂停并决定恢复训练的情形。

```powershell
.\amd19.cmd train --run a10_633m_10min --resume-paused --updates 8 --allocator-mib 8192 --micro 384 --bucket-actor --bf16-bootstrap --fine-buckets --amd-fusion --teacher-cache --bf16-cache
```

如果希望保留原算子和策略发布时间，只在原有加速配置后增加 `--fine-buckets`。分桶会改变浮点梯度累加顺序，不能保证后续对局相同。比较学习效果应使用独立固定种子评测。

## A10 每 1000 万步评测

本机独立目录 `a10_670m_to_1b` 已从一小时结束时的 670,064,640 步完整断点创建。它保留模型、EMA、优化器和随机数状态，初始处于暂停状态。之前的一小时目录继续作为历史数据源。当前计划按环境步数统计，包含 33 个新增节点。训练启动和评测启动相互独立。

### 查看与复核

[交互曲线](results/a10_670m_to_1b/curve/index.html)　·　[节点计划](results/a10_670m_to_1b/curve/schedule.csv)　·　[逐轮指标](results/a10_670m_to_1b/curve/training.csv)　·　[评测指标](results/a10_670m_to_1b/curve/a10.csv)

以下命令只重建历史数据和网页。曲线页在生成时嵌入数据，更新后刷新页面即可。

```powershell
python scripts\a10_curve.py
.\amd19.cmd status --run a10_670m_to_1b
```

新建的暂停目录还没有训练日志，首次训练前 status 会显示空的 last_log。程序从 latest.pt 获取实际步数。若要重新从原来的 670M 复制另一个独立实验，可在 CPU 环境用 scripts\a10_curve.py --prepare --run 新名称，并在后续命令中使用同一名称。已有目录不会被覆盖。

### 仅在决定启动后执行

第一个终端用于训练。下方命令会让 GPU 持续训练约 25 小时。`--target-steps` 是累计目标，每次恢复会根据已保存的步数重新计算剩余轮数。每轮有 77,824 步，最后停在 1,000,038,400 步。提前暂停后继续使用同一命令。未带暂停标记的意外退出可去掉 `--resume-paused`。如果想先到 7 亿步，把目标改为 700000000，正常跑完该目标后续训无需暂停参数。

```powershell
.\amd19.cmd train --run a10_670m_to_1b --resume-paused --target-steps 1000000000 --a10-curve --allocator-mib 8192 --micro 384 --bucket-actor --bf16-bootstrap --fine-buckets --amd-fusion --teacher-cache --bf16-cache
```

待第一终端显示 Ready 后，在第二个终端启动 4 线程 CPU 评测。训练器按跨过每个整千万的第一轮保存 curve-*.pt，和原有半小时快照以及每亿步的权重分别保留。脚本按顺序评测已完成的快照，生成结果后自动更新页面。若训练器退出，评测进程会补完队列并自动结束。每次重新启动训练后也要重启评测。单独补评可把 --watch 换成 --drain。无参数仅生成图表，不启动评测。该队列不改动 KICK_RELEASE，教师衰减机制沿用上次试验设置。

```powershell
.\.venv19-cpu\Scripts\python.exe -X utf8 -u scripts\a10_curve.py --watch
```

如需主动暂停训练，运行下方命令并等待 Saved 输出。正在评测的 CPU 任务可以独立完成。

```powershell
.\amd19.cmd pause --run a10_670m_to_1b
```

铁甲战士 A10 三幕，固定种子 62,000,000 到 62,000,511，EMA、CPU FP32、贪心、每批 128 局，4,096 步截断算未通关。每个点对应 512 局。曲线的误差线为单点 Wilson 95% 区间。配对净变化以 670M 为基线，重复监控同一批种子仅用于开发，最终报告另用未参与挑选的种子复核。训练进程中采样的在线胜率另存于训练日志，不与 EMA 贪心通关率混用。持续比较时保留显卡 amd.jsonl、训练 train.jsonl、每轮评测的 summary.json 和逐局记录。
