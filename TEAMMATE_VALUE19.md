# 给队友 Agent · RX 9070 XT 三组实验，合计 12 小时

请在你之前成功训练 SpireNet-STS1 的 Windows ROCm 电脑上，**实际启动并跟进本轮三组训练和 GPU 评测**。只用 RX 9070 XT 16 GB 单卡串行。三组共用首次 run 起的 12 小时墙钟预算，优先全部完成每组新增 3,000 万步及核心评测，余量充足再统一加到约 3,500 万步。只执行新版 triple19.py。不要运行上一版 value19.py 双组计划。

## 1. 取得代码并核对环境

使用原仓库 [ahzyang/SpireNet-STS1 的实验分支](https://github.com/ahzyang/SpireNet-STS1/tree/experiments/amd19-value-lab)。从原 AMD 项目根目录打开 PowerShell。应有 amd19.py、.venv19 和 build，原训练已暂停且没有其他训练竞争该卡。请预留至少 12 GiB 可用磁盘和充分系统内存。保留已有环境、权重、暂停标记和锁。不要改硬件设置、停别的作业或覆盖旧项目。

仅首次克隆执行下面这段。已有同名目录时先检查来源、提交、进程、日志和已有进度，已有本轮实验按第 4 节恢复。命令出错即停并查原因。

```powershell
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PWD.Path) 'SpireNet-Triple19'
if (Test-Path -LiteralPath $root) { throw '已有目标目录，请核对后按恢复流程处理' }
git clone --depth 1 --single-branch --branch experiments/amd19-value-lab https://github.com/ahzyang/SpireNet-STS1.git $root
if ($LASTEXITCODE) { throw '克隆失败' }
git -C $root rev-parse HEAD
```

记录提交号。阅读新目录里的 TRIPLE19.md、benchmarks/value19/README.md。核对 89,620,000 至 89,622,047 没有与本机未公开的训练、评测或保留盲测种子冲突，有冲突先报告。不要接触最终 4,096 局盲测集。

## 2. 准备三组副本

仍在原 AMD 项目根目录。若本地已有 Release，按实际情况调整 $assets 为存放 pt 文件的文件夹。程序也可从固定 Release 获取缺失文件并核验 SHA-256。以下变量初始化也适用于恢复时重新打开的终端。

```powershell
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PWD.Path) 'SpireNet-Triple19'
$py = (Resolve-Path .\.venv19\Scripts\python.exe).Path
$lab = (Resolve-Path (Join-Path $root 'triple19.py')).Path
$assets = Join-Path $PWD.Path 'release-plus1'
$out = Join-Path $root 'results\value19_triple'
& $py -B -X utf8 -u $lab preview
if ($LASTEXITCODE) { throw '预览失败' }
& $py -B -X utf8 -u $lab prepare --release $assets
if ($LASTEXITCODE) { throw '断点或依赖校验失败' }
```

确认三组都从原 A 的 resume-a-1050001408.pt 起步，1,050,001,408 步、131,696 次优化器更新。保留原模型、EMA、优化器和随机状态。三组均用原版 19m-ref、A10、固定 kick_pi=1.5。ctrl 保留 kick_v=0.5，v0 仅将 kick_v 设为 0，delayed 保留 kick_v=0.5 并使用跨片段终局监督。禁止 KICK_RELEASE。不得把某一组的训练结果接给另一组。

## 3. 开始并跟进

检查通过后直接执行一次。请使用能持续运行的 PowerShell 7 终端，避免工具默认超时杀掉长任务。只有 Windows PowerShell 5.1 时去掉 `2>&1 | Tee-Object -FilePath $log`，使用终端及程序自带日志。保持原 AMD 工作目录。若工具返回超时，先检查已有进程与日志，禁止重复启动。

```powershell
$log = Join-Path $root ("triple19-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
Get-Date -Format o
& $py -B -X utf8 -u $lab run 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE) { throw '控制器异常退出，请核对日志、保护原因与断点' }
& $py -B -X utf8 -u $lab report
if ($LASTEXITCODE) { throw '汇总失败' }
Get-Content -Raw -LiteralPath (Join-Path $out 'budget.json') | ConvertFrom-Json |
    Select-Object status,core_complete,final,optional
```

- 先跟进每组两轮实机验收，已计入总量。看 checkpoints/vlab_tri_ctrl、vlab_tri_v0、vlab_tri_delayed 下的 train.jsonl、amd_sessions.jsonl 和 amd.jsonl，确认设备、优化器、蒸馏系数、分幕诊断、显存、温度及断点正常。v0 仍记录原始 kick_v_mse。delayed 开局还没有完整对局时可暂时没有标签，后续请核实 episode_used 和 episode_acts 中的 cross_fragment 确实增加。
- 控制器在各组 193 轮时评测开发集 512 局。三组都达到 386 轮即各新增 30,040,064 步后，根据实际用时决定统一终点，最多 450 轮即各新增 35,020,800 步。不按胜率调整时长。加训中途降速时保留已训进度，用共同的 386 轮存档评测。以 budget.json 的 final 和对应 resume.pt 为准。
- 终点优先对三组及 4M 教师各做同种子 2,048 局验证，再做每组终点 512 局开发评测。全部新对局为 GPU FP32 EMA、铁甲战士 A10 前三幕、独立贪心，每批 128 局、最多 4,096 步、截断计负，禁用兜底、搜索和防停滞干预。仅让控制器按余量追加 A 与 P-dev 同步数对照、Plus 推理消融。不要手动追加训练。

## 4. 暂停和恢复

保留 8 GiB 分配上限和温度、内存、KL、暂停及排他锁保护。需要手动暂停时，从原目录另开终端，仅初始化上面第 2 节的变量，执行 `& $py -B -X utf8 -u $lab pause` 并等待安全保存。保护触发、严重回退或配置异常先报告，核实并获准后再恢复。不要删除 DRAIN、锁、budget.json 或已有结果。

普通中断先确认没有存活的控制器或子进程，核对同一工作树和截止时间。无 DRAIN 时用原 run 命令继续，有 DRAIN 且已确认可恢复时使用 `& $py -B -X utf8 -u $lab run --resume-paused`。不重置预算，不再另开 12 小时。计时包含暂停、重启和评测，提前 180 秒请求安全收尾。若时间用尽，保留现有断点和部分结果，逐项列出缺口。

## 5. 交付

请在 results/value19_triple 下写中文 SUMMARY.md，向我报告以下结果。控制器退出后核对 status、core_complete、final、逐局行数和 SHA-256，不能只看退出码。

1. 提交、设备、环境、开始结束时间、三组绝对与新增步数、共同评测点、每组墙钟吞吐、更新数、样本利用率、KL 早停率、显存峰值、温度及异常。
2. 同表列三组和教师的验证胜率、平均楼层、截断、各幕未通关、第二幕精英死亡、第三幕首领到达和条件胜率。两项主比较为 v0 减 ctrl、delayed 减 ctrl。报告百分点差、楼层差、双方独赢、配对 95% 区间、精确 McNemar p 和 Holm 校正 p。另列各组与教师差距，delayed 与 v0 只作探索。
3. 逐幕对照原片段标签覆盖率、胜例占比、平均通关预测、师生价值差、GAE 目标差和梯度冲突。单列 delayed 真正使用的标签数、跨片段数和占比。它还调整了辅助损失权重，不能将结果全归因于回填。区间跨零保留不确定性，验证集不替代盲测。
4. 保留 budget.json、report.json、逐局 JSON、训练和设备日志、各组共同终点断点、最新断点及哈希。明确哪些项目完成、跳过或仅部分完成。可在本机打包不含权重的报告。未经另行授权不要推送 GitHub、发布 Release 或外传文件。
