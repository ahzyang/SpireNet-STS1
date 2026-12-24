# RX 9070 XT · 12 小时价值蒸馏对照实验

请在你之前成功运行 SpireNet-STS1 的 Windows ROCm 电脑上，**实际启动并跟进这一轮训练和评测**。仅用 RX 9070 XT 16 GB 单卡，两个实验串行。全轮共用 12 小时墙钟预算，从首次启动 run 计时，包含实机验收、训练、重启和评测。任务提前完成就结束，不追加实验。到时保留完整断点，允许当前轮或评测批次安全收尾。

## 取代码和准备

原仓库为 [ahzyang/SpireNet-STS1](https://github.com/ahzyang/SpireNet-STS1)，独立分支为 `experiments/amd19-value-lab`。在原 AMD 项目根目录打开 PowerShell，当前目录应有 amd19.py、.venv19 和 build。确保原训练已暂停、无其他 GPU 训练冲突、有足够系统内存和至少约 10 GiB 磁盘余量。保留原有环境、权重、锁和 DRAIN 标记，不改旧工作树或硬件设置。

先单独克隆到同级新目录。如果已有同名目录，先核对来源、提交及其已有运行状态。已有本轮进度则按下方恢复说明处理。不要覆盖或删除已有工作。所有命令遇错即停，核实后再继续。

```powershell
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PWD.Path) 'SpireNet-ValueLab'
if (Test-Path -LiteralPath $root) { throw '目标已存在，请先核对已有工作目录' }
git clone --depth 1 --single-branch --branch experiments/amd19-value-lab https://github.com/ahzyang/SpireNet-STS1.git $root
if ($LASTEXITCODE) { throw '克隆失败' }
git -C $root rev-parse HEAD
```

记录提交号。请先读新目录的 [VALUE19.md](VALUE19.md) 和 [离线研究报告](benchmarks/value19/README.md)。核对 89,620,000～89,622,047 未与本机未公开的训练、评测或预留盲测种子重叠。如有冲突，先报告。不要使用最终 4,096 局盲测集。

仍在原 AMD 项目目录执行以下命令。若本地 Release 下载目录不同，请把 $assets 改为存放 pt 文件的路径。prepare 可从已有下载或指定 Release 补齐文件并验证哈希。

```powershell
$py = (Resolve-Path .\.venv19\Scripts\python.exe).Path
$lab = Join-Path $root 'value19.py'
$assets = Join-Path $PWD.Path 'release-plus1'
& $py -B -X utf8 -u $lab preview --pair v0
if ($LASTEXITCODE) { throw '日程预览失败' }
& $py -B -X utf8 -u $lab prepare --pair v0 --release $assets
if ($LASTEXITCODE) { throw '准备或校验失败' }
```

## 确认配置后直接执行

- 唯一起点为 `resume-a-1050001408.pt`。两份副本均为原版 19m-ref、A10、1,050,001,408 步、131,696 次优化更新。保留原优化器、EMA 和随机状态。
- ctrl 固定 kick_pi=1.5、kick_v=0.5。v0 固定 kick_pi=1.5、kick_v=0。单独取消教师价值 MSE，保留学生价值学习和教师策略指导。两组均不开 delayed，不启用 KICK_RELEASE。
- 保留 8 GiB 分配上限、温度、系统内存、锁、KL 和暂停保护。每组 643 轮，到 1,100,042,240 步。先各跑两轮实机验收，已计入总量。保留 AMD 优化配置，禁止并行开第二个训练器。

在可持续运行的 PowerShell 7 终端中执行一次以下命令。保持原项目为工作目录，保存日志并跟进进程。若会话工具超时，检查已有进程与日志，不重复启动。若只有 Windows PowerShell 5.1，请去掉最后的 `2>&1 | Tee-Object -FilePath $log`，直接查看终端和程序生成的日志，避免 ROCm 警告中断管道。

```powershell
$log = Join-Path $root ("value19-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
Get-Date -Format o
& $py -B -X utf8 -u $lab run --pair v0 --hours 12 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE) { throw '控制器异常退出，请核对日志和断点' }
& $py -B -X utf8 -u $lab report --pair v0
```

两轮验收后检查两组真实设备、更新次数、被保留的教师系数、样本使用率、critic_audit、显存、温度及保存恢复。V0 仍会记录原始 kick_v_mse，它在总损失中的系数为零。异常时可在原目录另开终端，用相同 $py 和 $lab 执行 `& $py -B -X utf8 -u $lab pause`，等待安全退出。

保护触发、配置错配或显著退化时先停下并报告，不擅自解除保护。普通可恢复的中断先排除故障，再从原目录用同一实验名补剩余预算。在有 DRAIN 且确认可恢复时才加 --resume-paused。--hours 按每次调用重新计时，需自行扣掉自首次 run 以来的全部墙钟时间。不要再开一个完整 12 小时窗口。

## 评测与交付

所有新对局使用 GPU FP32 EMA、铁甲战士 A10 三幕、独立贪心、每批 128 局、上限 4,096 步、截断计未通关。关闭教师兜底、搜索和防停滞干预。按控制器顺序完成两组中点及终点 512 局开发评测，五个模型各 2,048 局同种子验证，最后做 Plus 最终模型全开、全关和逐条关闭四个模块的六组消融。

请在新目录 results/value19 下额外生成中文总结 SUMMARY.md，并向我汇报以下内容。

1. 代码提交、设备和环境、开始结束时间、实际训练步数、优化器更新、吞吐、KL 早停、样本使用率、峰值显存、温度及异常。
2. 主要比较为验证集 v0 减 ctrl，报告胜率、平均楼层、差值、独赢数、配对 95% 区间和双侧精确 McNemar p 值。另列与教师差距、两份同为 1.05B 的 A 与 Plus 对照，以及 Plus 推理消融结果。
3. 分幕损失、第二幕精英死亡、第三幕首领到达与胜率、截断。分幕报告标签覆盖率、胜例占比、平均通关预测、师生价值差、真实 GAE 目标与价值的差距、两项价值损失在输出层的梯度余弦与反向比例。
4. 记录实际完成和未完成的项目。配对区间跨零时说明不确定性。保存 report.json、逐局 JSON、两组 train.jsonl、amd_sessions.jsonl、最新完整断点及 SHA-256。可在本机打包不含权重的报告供我们复核。不要推送 GitHub、改主分支、发 Release 或向第三方传输文件。

到达终点、触发保护或时间用尽后结束本轮。不得用新种子验证成绩代替最终盲测结果。
