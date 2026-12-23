> **方案 A 已提供自动入口。** 使用[新版交接说明](TEAMMATE_PLAN_A.md)即可完成分阶段续训与评测。以下为旧版手动流程，请勿同时启动。

请在你之前跑 19M 的 Windows RX 9070 XT 电脑上，接手 SpireNet 的 A10 Plus 分支。保留原有 AMD 环境、1B 断点和所有旧实验。不要重装 PyTorch、切换或清理旧工作区，也不要改 main 或发布 Release。

从原 AMD 项目根目录打开 PowerShell。先检查旧训练是否已停止、同一 GPU 上是否有冲突。获取独立工作树，复用旧目录的 .venv19。已有工作树时先核对提交和运行目录，避免重复创建。每条命令失败都要停下来排查。

```powershell
git fetch https://github.com/ahzyang/SpireNet-STS1.git refs/heads/experiments/amd19-1b-expand
git worktree add --detach ..\SpireNet-Plus FETCH_HEAD
$py = (Resolve-Path .\.venv19\Scripts\python.exe).Path
$plus = (Resolve-Path ..\SpireNet-Plus\plus19.py).Path
Get-Content ..\SpireNet-Plus\PLUS19.md -Encoding UTF8
& $py -X utf8 -u $plus prepare
& $py -X utf8 -u $plus inspect
```

默认使用 a10_plus1、单次候选比较、四条新增路径和分阶段解冻。prepare 仅在首次迁移时执行。确认 samples=1000038400、rounds=12850、optimizer_steps=125315、adam_states=189、parameters=19687465，并核对 inheritance.json 两套权重的 96 个状态一致。若已经续训，直接 inspect 已有进度。

先按原 A10 单卡限制做两轮实机验收，不运行 ABC 对照。

```powershell
& $py -X utf8 -u $plus train --updates 2
& $py -X utf8 -u $plus inspect
& $py -X utf8 -u $plus status
& $py -X utf8 -u $plus audit
```

首次两轮后应为 1,000,194,048 步。检查 Saved、优化器步数增加、显存、温度、有效步速、梯度与暂停标记。保留所有安全保护。若有报错、DRAIN、数据异常或显存不足，先停止并反馈。验收通过后，按组内约定的剩余预算从同一个运行名续训，使用 PLUS19.md 的限步或限时操作。未确定预算时先回报验收情况。请反馈训练日志、阶段、实际步数与 A10 评测，并保留完整断点，无需再次 Fork。
