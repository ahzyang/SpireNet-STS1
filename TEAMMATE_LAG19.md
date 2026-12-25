# 给队友 Agent · 在 RX 9070 XT 上执行 19M 低滞后对照，合计 12 小时

请在之前成功完成三组实验的 Windows ROCm 电脑上，**实际启动、跟进并完成这轮训练和 GPU 评测**，最后用中文报告结果。只用一张 RX 9070 XT 16 GB，系统内存 16 GB。两组串行，整个实验共用首次 run 起的 12 小时。保留原有全部内存、显存、温度、KL 和锁保护。禁止使用 5090、其他显卡、CPU 代评或最终 4,096 个盲测种子。请勿修改、推送仓库或发布权重。

## 1. 确认环境和版本

在**原 AMD 项目根目录**打开 PowerShell，该目录应包含 amd19.py、.venv19 和 build 下原来的 sts_env*.pyd。全程保持这一工作目录。确认没有其他训练占用设备，其他实验已暂停。预留至少 14 GiB 磁盘和充足系统提交余量。不要关闭其他人的程序、删除锁、清理旧断点或改驱动与硬件设置。

只在首次执行以下克隆命令。[分支](https://github.com/ahzyang/SpireNet-STS1/tree/experiments/amd19-lag-lab)从上一轮结果提交 323f4f3afca4346a6e13fd61c4320418b4b7e705 派生。若已有新目录，检查 git 来源、分支、提交、进程和账本，按下方恢复流程处理，禁止重复开局。

```powershell
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PWD.Path) 'SpireNet-Lag19'
if (Test-Path -LiteralPath $root) { throw '已有实验目录，先核对运行状态' }
git clone --depth 1 --single-branch --branch experiments/amd19-lag-lab https://github.com/ahzyang/SpireNet-STS1.git $root
if ($LASTEXITCODE) { throw '克隆失败' }
git -C $root rev-parse HEAD
git -C $root status --short --branch
```

记录实际提交，先读新目录 LAG19.md。历史 PLAN_A.md、triple19.py 和 memory_watch.py.txt 都不用于本轮。核对私有台账中 91,720,000–91,722,047 未曾用于训练或评测且不属于预留范围。只核对范围，不打开盲测数据。若冲突，先暂停说明。不要自行换种子。

## 2. 准备并核验

以下变量初始化也适用于重开 PowerShell。务必在原 AMD 项目根目录执行。若 .venv19 路径不同，只调整解释器位置，使用先前跑通的 Python 3.12 ROCm 环境。

```powershell
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PWD.Path) 'SpireNet-Lag19'
$lab = Join-Path $root 'lag19.py'
$py = (Resolve-Path '.\.venv19\Scripts\python.exe').Path
$out = Join-Path $root 'results\lag19'
$assets = Join-Path $PWD.Path 'release-triple'
```

首次运行再执行下面命令。可把 $assets 改到本机存放 [上轮 ctrl 断点及策略](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-triple-1082298368) 的文件夹。缺失文件会按清单从官方项目 Release 下载并核验，教师沿用 teacher-3800085888.pt。任何检查失败都先停止排查。

```powershell
& $py -B -X utf8 -u $lab preview
if ($LASTEXITCODE) { throw '预览失败' }
& $py -B -X utf8 -u $lab prepare --release $assets
if ($LASTEXITCODE) { throw '准备或断点核验失败' }
Push-Location -LiteralPath $root
try {
    & $py -B -X utf8 -m unittest discover -s tests -p test_lag19.py -v
    if ($LASTEXITCODE) { throw '离线自检未通过' }
} finally { Pop-Location }
```

确认首次显示 p2 和 p6 均为 verified rounds 0，两组从 1,082,298,368 步、13,907 轮、135,842 次 AdamW 更新开始。不得改用 A、Plus、v0、delayed、仅策略文件或从头初始化。确认已有 9 GiB 以上剩余磁盘，GPU 满足原启动余量，系统提交余量建议 ≥13,312 MiB，物理可用 ≥4,608 MiB。

## 3. 实际运行

仅执行一次。使用可以持续运行的终端或受控后台进程，保存控制台输出，避免因短工具超时结束子进程。若改用 Start-Process 请保持同一工作目录、相同参数和解释器，用隐藏窗口并记录 PID，标准输出和错误分开保存。严禁再开第二个控制器。

```powershell
& $py -B -X utf8 -u $lab run --recover-memory
if ($LASTEXITCODE) { throw '控制器异常，保留日志并排查，勿循环重启' }
```

- 只改变在线策略发布时间。p2 在第 2 次更新后发布，p6 在第 6 次。保持 kick_pi=1.5、kick_v=0.5、原 PPO、原 KL 反馈和 8,192 MiB 分配上限。不可放宽保护、修改学习率、切换架构或添加 KICK_RELEASE。
- 先查看每组 2 轮实机验收是否正常，确认单卡、计数、实际发布点、显存与样本利用率。每组第 64 轮后，读取 budget.json 的 gate 和 plan。第 5–64 轮要求 p6 滞后中位数 ≤4、首批 KL 中位数至少降 25%、两组利用率各 ≥95%、p6 吞吐至少为 p2 的 70%。未通过就按计划结束并报告，不要补跑。
- 通过后按时间一次性选定每组总计 450 或 386 轮，前面的轮数已计入。第 193 轮和共同终点各做两组 512 局 GPU 开发检查。若较起点 410/512 净少至少 26 胜且双侧精确 p<0.05，停止审查。
- 最终让控制器在同一批 2,048 个验证种子上串行评测 p2、p6、起点 ctrl、4M 教师。统一 A10 铁甲战士三幕、GPU FP32 EMA、贪心、无搜索和规则兜底，单局 4,096 步截断计负。请勿另行跑旧的四模型面板。
- 系统提交余量连续 30 秒低于 1 GiB 会请求安全落盘。仅控制器确认的内存暂停可在资源恢复后自动继续，最多四次。KL 异常、手动暂停、温度、显存、磁盘、设备和非零退出均不得自动重启。所有停顿和重启计入原预算。到第 11 小时 57 分请求收尾。不要为了凑满 12 小时追加任务。

## 4. 状态、暂停和异常

另开 PowerShell 后先执行第 2 节变量初始化。正常监控只读文件，观察末行时间、steps、lag_steps、first_kl、trained_rows、kl_stop、GPU 及内存记录。不要持续加载权重。

```powershell
Get-Content (Join-Path $out 'budget.json') -Raw
foreach ($arm in @('p2','p6')) {
    $runDir = Join-Path $root "checkpoints\vlab_lag_$arm"
    foreach ($file in @('train.jsonl','amd.jsonl','amd_sessions.jsonl')) {
        $path = Join-Path $runDir $file
        if (Test-Path -LiteralPath $path) { Get-Content -LiteralPath $path -Tail 1 }
    }
}
```

仅需要安全暂停时执行 `& $py -B -X utf8 -u $lab pause`，等当前进程保存并退出。不要手删 DRAIN、checkpoint、锁、budget.json 或 partial 文件。不要中止仍在内存恢复等待中的控制器再开一份。

若进程已经退出，先读 status、错误、监控和会话日志。只有原预算尚未到期、确认原进程已退出、同一代码和目录、已明确解决中断原因并获得对应恢复许可时，才用 `& $py -B -X utf8 -u $lab run --resume-paused --recover-memory`。KL、温度、显存、手工暂停等须先报告等待确认。机制不达标、开发回退、时间不足、到期或完成都是本轮终点。禁止重新计时。

## 5. 交付结果

控制器退出后执行 `& $py -B -X utf8 -u $lab report`，查看 results/lag19/report.json 和 budget.json。保留目录、各阶段 resume.pt、两组训练与硬件 JSONL、所有评测 JSON、代码提交和 SHA-256。默认只保存在本机。报告中列出以下内容。

1. 实际起止、总墙钟、各阶段耗时、内存暂停和恢复次数、保护事件、峰值显存、系统提交余量最低值、最终进度与未完成项。
2. 机制检查四项实测、实际发布位置、KL 早停、有效裁剪率、实际 LR、每小时未被有效裁剪的多选行数和动作输出层梯度冲突。解释吞吐代价。
3. 若完整完成，给出四模型胜局数、胜率、平均楼层、截断、分幕失败与第三幕 Boss 表现。主比较只看 p6 减 p2，报告双方独赢、百分点差及配对 bootstrap 95% 区间、双侧精确 McNemar p、平均楼层差及区间。相对起点列出保留胜局、新胜、丢胜和教师失败局的净增。
4. 仅 status=complete、core_complete=true、完整报告校验通过，且 p<0.05、胜率差区间下界>0、p6 截断最多多 10 局时才建议采用。未完成评测就明确写出缺口。只有 KL 改善时不要宣称胜率提高。报告结果和本机路径后停止，等待下一步安排。
