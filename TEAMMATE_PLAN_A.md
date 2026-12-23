请在之前训练 SpireNet 的 Windows RX 9070 XT 项目根目录，执行下面这套 A10 Plus 方案 A。先确认旧训练已停止、显卡可用、建议预留 8 GiB 磁盘空间（迁移后至少需 6 GiB）。保留旧工作树、原始权重和环境，不重新安装 PyTorch，不改 main。

**第一次使用这个分支**时，在原 AMD 项目根目录的 PowerShell 执行。已有 SpireNet-Plus 工作树时跳过创建，按下方更新。每条命令失败都先停止并检查原因。

```powershell
git fetch https://github.com/ahzyang/SpireNet-STS1.git refs/heads/experiments/amd19-1b-expand
git worktree add --detach ..\SpireNet-Plus FETCH_HEAD
```

**已经用上个版本准备了 SpireNet-Plus** 时，先用 `git -C ..\SpireNet-Plus status -sb` 检查工作区。确认是之前的实验分支且没有待提交修改后，在原 AMD 项目根目录执行以下命令，只做快进更新，保留已有的 a10_plus1 断点。

```powershell
git -C ..\SpireNet-Plus fetch https://github.com/ahzyang/SpireNet-STS1.git refs/heads/experiments/amd19-1b-expand
git -C ..\SpireNet-Plus merge --ff-only FETCH_HEAD
```

**启动**时仍在原 AMD 项目根目录执行。请先读新工作树里的 PLAN_A.md。使用下列命令即可自动准备或接续、两轮验收、分阶段解冻、训练、配对评测和归档。

```powershell
& .\.venv19\Scripts\python.exe -X utf8 -u ..\SpireNet-Plus\plan19.py run --budget 50
```

默认 19m-plus1 单次比较、四条新增路径、A10 固定教师指导，不跑 ABC。首次从 1,000,038,400 步完整断点开始，已有合规进度就继续。目标为累计 1,050,001,408 步，不要重复加 5,000 万步。保留温度、显存、锁和暂停保护。遇到报错或已有 DRAIN 请先反馈。不要自行改硬件设置、换卡、扩大预算或发布 Release。

请回传新工作树 `results/planA/a10_plus1/` 中的 report.md、scores.csv、progress.json，以及 `checkpoints/a10_plus1/amd_sessions.jsonl`。完整权重保存在本机，无需发到公开仓库。
