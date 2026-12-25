# 给队友 Agent · 请在 RX 9070 XT 上执行 CF19 反事实动作排序对照

请在此前跑通 SpireNet-STS1 低滞后实验的 Windows ROCm 电脑上，**实际完成一次两组训练和 GPU 评测，持续跟进到正常结束或触发停止条件，最后用中文交付结果**。只用本机一张 RX 9070 XT 16 GB、16 GB 系统内存。全流程共用 12 小时，首次 run 即开始计时。禁止占用其他设备、切换 CPU 代评、接触最终 4,096 局盲测、修改实验代码和门槛、推送仓库或发布权重。

## 一、只在新目录准备

在**原 AMD 项目根目录**打开 PowerShell，全程保留这一工作目录。该目录应含 amd19.py、之前成功使用的 .venv19 和 build 下的 sts_env*.pyd。确保旧实验已暂停、没有抢占显卡的其他作业。不要关掉别人的进程、删锁、修改驱动或覆盖原文件。首次预留至少 14 GiB 磁盘。解释器路径可按此前成功的配置调整。

仅在第一次执行以下克隆命令。若目录存在则先查来源、提交、进程和预算，严禁再克隆一份重置计时。

```powershell
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PWD.Path) 'SpireNet-CF19'
if (Test-Path -LiteralPath $root) { throw '已有 CF19 目录，请核查运行或恢复状态' }
git clone --depth 1 --single-branch --branch experiments/amd19-cf-rank https://github.com/ahzyang/SpireNet-STS1.git $root
if ($LASTEXITCODE) { throw '克隆失败' }
git -C $root status --short --branch
git -C $root rev-parse HEAD
```

记录实际提交。先读新目录 [CF19.md](https://github.com/ahzyang/SpireNet-STS1/blob/experiments/amd19-cf-rank/CF19.md)。**本轮只用 cf19.py**。旧 lag19.py、triple19.py、PLAN_A.md 和任何旧自动守护程序不用于本轮。

以下变量在打开新 PowerShell 后也要重新设置。$assets 可改成本机已有 ctrl 完整断点和策略文件的目录，例如上次低滞后项目的 downloads。默认在原项目查找 release-triple 和 downloads。缺失资产会从正式 GitHub Release 按清单获取并校验。

```powershell
$ErrorActionPreference = 'Stop'
$root = Join-Path (Split-Path -Parent $PWD.Path) 'SpireNet-CF19'
$lab = Join-Path $root 'cf19.py'
$py = (Resolve-Path '.\.venv19\Scripts\python.exe').Path
$out = Join-Path $root 'results\cf19'
$assets = Join-Path $PWD.Path 'release-triple'
```

首次准备执行以下命令，已经存在 budget.json 时不要重做 prepare。

```powershell
& $py -B -X utf8 -u $lab preview
if ($LASTEXITCODE) { throw '预览失败' }
& $py -B -X utf8 -u $lab prepare --release $assets
if ($LASTEXITCODE) { throw '资产或断点验证失败' }
Push-Location -LiteralPath $root
try {
    & $py -B -X utf8 -m unittest discover -s tests -p test_cf19.py -v
    if ($LASTEXITCODE) { throw 'CF19 离线验证未通过' }
    & $py -B -X utf8 -m unittest discover -s tests -p test_lag19.py -q
    if ($LASTEXITCODE) { throw '原保护机制回归失败' }
} finally { Pop-Location }
```

必须看到 base、pair 两份 verified rounds 0，起点都是 [ctrl 完整断点](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-triple-1082298368)，1,082,298,368 步、13,907 轮、135,842 次更新。不要使用低滞后两组末尾权重、Plus、纯策略或另一组学生。确认安装与模拟器均未改动。

**启动前核对本机私有种子台账**。94,260,000–94,262,047 为训练专用采集和机制留出。91,720,000–91,722,047 为上次预登记但未实际评测的共同验证面板。两段均须未用于此前训练或评测，不能和其他任务、盲测预留范围重叠。只查范围记录，不能读取盲测集。历史开发集 62,000,000–62,000,511 按计划复用。发现冲突或没有依据确认时停止报告，不自动换种子。确认剩余磁盘 ≥9 GiB，建议系统提交余量 ≥13,312 MiB、可用 RAM ≥4,608 MiB。

## 二、实机执行与监控

前述检查通过才可带 --confirm-seeds。**仅启动一个控制器**。用能持续运行的终端，记录 stdout、stderr、PID 和起始时间，避免短工具超时。若必须改用 Start-Process，保持原工作目录和同一参数，隐藏窗口并分开重定向输出。

```powershell
& $py -B -X utf8 -u $lab run --confirm-seeds --recover-memory
if ($LASTEXITCODE) { throw '异常退出，请保留日志和现场，禁止循环重启' }
```

1. 采集最多 90 分钟。查看 results/cf19/blocks 下首个 128 局的耗时、候选、强弱偏好数、相同后继、截断和无效原因。最终 bank.json 至少要求训练 2,048 对、256 个母种子、256 强标签，留出 512 对、64 个母种子、64 强标签，留出两种偏好方向兼有。bank_failed 时按计划结束，不补造数据。
2. 两组均为原版 19M、p2、kick_pi=1.5、kick_v=0.5。仅 pair 按第 2、4、6、8、10 小批各 8 对，α 从首轮 0.005/32 爬升到 0.005。检查各组第 2 轮训练日志、排序曝光、动作头和最后 Transformer 块的梯度、参数位移、KL 和显存。不要运行第二套训练进程。
3. 64 轮后核对 budget.json 中 gate、plan 和 hold_*.json。仅达标且时间足够时，自动选 386 或 322 轮共同终点，前面的轮数已包括在内。每组新增约 3,004 万或 2,506 万步。严禁把两臂步数相加。第 193 轮及共同终点各做两组 512 局开发检查。相对 410/512 净少至少 26 胜且双侧精确 p<0.05 则停止。
4. 终点评测由控制器按 base、pair、起点 ctrl、4M 教师串行运行。每个模型同一套 2,048 局，GPU FP32 EMA 贪心、A10 铁甲战士前三幕，4,096 **步**截断计负，不用搜索、规则兜底或教师协助。不得再独立运行评测脚本。没有四组完整结果不得判断主比较获胜。
5. 只读跟踪 results/cf19/budget.json、amd.jsonl、blocks、checkpoints/vlab_cf_base 和 checkpoints/vlab_cf_pair 中的 train.jsonl、amd.jsonl、amd_sessions.jsonl。代码已保留 8,192 MiB PyTorch 上限、GPU 和训练锁、温度、空闲显存、内存、磁盘、KL 制动和连续双 25 轮保护。禁止降低阈值、手工删锁和 DRAIN、创建 KICK_RELEASE 或关闭保护。第 11 小时 57 分停止派发并请求安全收尾，不追加实验。

## 三、停止与交付

需要主动暂停时，在另一个 PowerShell 的原 AMD 目录初始化变量后执行以下命令，等待保存和进程退出。

```powershell
& $py -B -X utf8 -u $lab pause
```

只有本控制器核验的内存保护事件可自动恢复，最多四次。采集内存暂停、手动暂停、KL、非零退出、温度、磁盘、显存和其他异常均不得自动重启。保留现场并报告。仅在排查原因、明确获准、仍在原预算内且非 KL 停止时，才能用同一目录、同一提交和原账本执行下面的恢复命令。**正常运行或实验已结束时不要执行。**

```powershell
& $py -B -X utf8 -u $lab run --confirm-seeds --recover-memory --resume-paused
```

控制器退出后，检查状态和报告。正常返回码也可能表示按预设门槛提前结束。若有账本但未生成报告，可在原目录执行下面的只读复核及报告生成命令。

```powershell
& $py -B -X utf8 -u $lab report
Get-Content -LiteralPath (Join-Path $out 'budget.json') -Raw -Encoding UTF8
```

请用中文给出提交、起点与终点 SHA-256、两臂步数、训练和采集墙钟、SPS、峰值显存、最低系统余量、保护事件、强弱标签产率和分场景留出表现、梯度与曝光、KL/早停、开发结果和停止原因。完整验证后另列四组胜率、平均楼层、分幕死亡、二幕精英、三幕 Boss、截断、用药及训练开销。

唯一主比较为 **pair − base**。给出双方独赢、胜率差、平均楼层差、按种子配对 bootstrap 95% 区间及双侧精确 McNemar p 值。仅当 p<0.05、胜率差区间下界>0、截断最多多 10 局、pair 点估计高于起点时建议采用。另报相对起点和教师的结果。区分机制通过、主比较通过、是否有进一步验证价值。保留完整日志、断点、样本库、面板和报告，给出本机路径。不要把文件发布到 GitHub，不自动续跑。
