# SpireNet A10 Plus · 从 10 亿步扩展

> 采用分阶段解冻方案 A 时，按[队友启动说明](TEAMMATE_PLAN_A.md)运行 [plan19.py 训练与评测计划](PLAN_A.md)。下文保留底层工具说明，无需重复执行手动训练。

[发给队友的操作说明](TEAMMATE_PLUS19.md) · [公开 1B 断点和诊断轨迹](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-1b-1000038400) · [原 AMD 保护措施](AMD19.md)

本分支从 `experiments/amd19-abc` 的 f308a43 扩展。保持原铁甲战士 A10 三幕、S49、冻结 4M 教师、策略系数 1.5、价值系数 0.5。无需做 ABC 对照，无需从 633M 重新起步。已做 CPU 迁移、功能和更新测试。RX 9070 XT 的实际 ROCm 图捕获、显存、速度和通关率仍需在目标机器验证。

## Windows 交接

请用原项目的 PowerShell、已验证的 Python 3.12 ROCm 环境和本地模拟器。适用原训练机的 HIP 设备 0、RX 9070 XT、PCI 总线 4。不同设备不要直接照搬。请确保旧任务已停止且磁盘空间充足。新分支绑定自己的运行目录，所有命令从**原 AMD 工作树根目录**发起。

```powershell
git fetch https://github.com/ahzyang/SpireNet-STS1.git refs/heads/experiments/amd19-1b-expand
git worktree add --detach ..\SpireNet-Plus FETCH_HEAD
$py = (Resolve-Path .\.venv19\Scripts\python.exe).Path
$plus = (Resolve-Path ..\SpireNet-Plus\plus19.py).Path
& $py -X utf8 -u $plus prepare
& $py -X utf8 -u $plus inspect
```

首次准备时复制原工作树 build 下唯一的 sts_env 扩展，复用下载目录、release-1b 或原 a10_860a_to_1b 的完整断点。对教师、学生和回放包逐个核对 SHA-256，缺少的文件从官方 Release 下载。源文件不被覆盖。本分支在新工作树下创建 `checkpoints/a10_plus1/`。已有同名目录会拒绝再次准备。初次验收会将扩展后的 latest.pt 存盘再加载，核对所有旧参数、动量和固定面板输出，通过后生成 policy.pt 和 inheritance.json。准备时无需显卡。

| 选项 | 作用 |
|---|---|
| `prepare` | 默认单次比较、分阶段更新，推荐先试 |
| `--run a10_plus3 prepare --depth 3 --plan staged` | 另起同源实验，战斗比较层共享权重循环三次 |
| `--run a10_joint prepare --depth 1 --plan joint` | 另起同源实验，第一步起联合更新 |
| `verify` | 仅在尚未更新时复核与原 1B 权重逐项一致 |
| `inspect` | 读当前训练断点，校验结构、优化器和步数 |
| `audit` | CPU 上逐一关闭四条路径，输出 96 个固定状态中首选改变次数和平均总变差距离 |
| `status`、`pause` | 查状态或请求本轮完成后保存并暂停 |

所有非默认实验都把 `--run 名称` 放在子命令**前面**，之后继续使用同一名称。阶段方案写入断点。中途续训不会重置阶段。各组独立计步，任选一个即可。

### 实机验收和续训

每条命令都先检查退出码。仅 train 调用 AMD。首次用 128 微批、8 GiB PyTorch 分配上限、BF16 末端估值、actor 分桶、FiLM 融合及推理缓存。保留原驱动健康检查、显存与温度保护、旧工作树及新工作树的训练锁。首次准备与测试时不要同时在旧工作树启动训练。

```powershell
& $py -X utf8 -u $plus train --updates 2
& $py -X utf8 -u $plus inspect
& $py -X utf8 -u $plus status
& $py -X utf8 -u $plus audit
```

每轮 77,824 个环境步，最多 10 次优化器更新。首次两轮后预期 1,000,194,048 步，检查 Saved、ema_steps、trained_rows、gpu_peak_mib、训练日志和 amd_sessions.jsonl。首次审计的 4 路变化率应全部为零。训练后审计使用 EMA，前几轮可能仍没有首选翻转。expand_grad_* 是该轮最后一个优化批上输出投影的梯度范数，某个批次缺少对应界面时可以为零。跨多个批次结合 audit 的 mean_tv 判断。固定面板首选变化不代表通关率提高。

通过后按预算选择一条续训命令。以下目标仅为示例，target-steps 为绝对值并上取整到完整轮次，updates 为追加轮数。限时按墙钟秒数请求安全暂停，完成本轮后才会退出。

```powershell
& $py -X utf8 -u $plus train --updates 10
& $py -X utf8 -u $plus train --seconds 1800
& $py -X utf8 -u $plus train --target-steps 1010000000
```

希望测试原版 384 微批和细分桶时在 train 后添加 `--fast`，先用短测检查 8 GiB 下是否可行。不要因编译或显存失败提高上限。发生异常先查看 status 和 inspect。暂停后只有存在 DRAIN 才传 `--resume-paused`。从另一个 PowerShell 发起暂停时，先在原工作树重设 $py 与 $plus。

```powershell
& $py -X utf8 -u $plus pause
& $py -X utf8 -u $plus status
& $py -X utf8 -u $plus train --resume-paused --updates 10
```

训练结束后以新工作树的推理权重进行 CPU 开发集评测，输出路径请每次换新。默认约每一千万步保留曲线快照，注意磁盘空间。不要在同一张忙碌的卡上另起评测。

```powershell
Push-Location ..\SpireNet-Plus
try {
  & $py -X utf8 -m spire1.evaluate checkpoints/a10_plus1/policy.pt --device cpu --asc 10 --panel course --n 512 --batch 64 --threads 4 --greedy --cap 4096 --out results/plus1_dev_001
} finally { Pop-Location }
```

比较基线是原 1B 开发集 416/512、平均 47.86 层。独立集另为 1600/2048、平均 47.55 层，不能混用。严谨比较还需给未扩展版本同一追加训练预算。

## 结构与更新规则

原八层 384 维 Transformer 提供带上下文的实体表示和候选表示。原策略、价值和辅助预测全部保留。新增模块均为有界残差，分数输出层零初始化，保留原合法动作掩码。新参数共 240,563 个，参数总数 19,687,465。新增计算量和显存需另测。

| 路径 | 作用 |
|---|---|
| 战斗候选比较 | 复用原 A20 实验的 96 维、4 头候选注意力，在 A10 比较合法动作。可单次或三次共享循环，保留存活和战后生命辅助任务。 |
| 动作与目标配对 | 将动作来源和目标分别投影到 48 维，逐维相乘再打分。只对有目标的战斗动作生效。 |
| 构筑与商店 | 用候选查询压缩后的药水、牌组和遗物实体，结合全局及玩家信息。用于奖励、商店等非战斗选择。 |
| 路线与事件 | 事件、地图、宝箱及休息界面查询可见路线、全局与玩家信息。和构筑路径共享查询与键值投影，各用独立打分层。 |

分阶段方案按迁移后的实际优化器更新次数计数，不按环境步。前 100 次只更新新模块，第 101–500 次同时开放末两层和部分输出，之后全网联合训练。基础层、顶层、新模块的学习率倍数最终为 0.25、1、1.5。新模块前 500 次为 3 倍。joint 从第一次起开放所有层。KL 降速和提前停止仍生效。冻结期跳过旧参数 AdamW 更新及动量，旧 EMA 继续按原规则向在线权重平滑。为了复用固定形状计算图，冻结期间仍会计算主干梯度，优化器前屏蔽，因此不能据此承诺加速。

## 可复核结果

- 使用 SHA-256 为 `f7ae13f56c0824705580963e4d36999c6237fe92654dc3f5fa91c486d2378349` 的原版完整断点。迁移后仍为 1,000,038,400 步、12,850 轮、125,315 次优化更新。
- CPU 检查了单次 staged 和三次 joint。在线与 EMA 每套继承 191 个原状态条目，189 份旧 AdamW 状态按参数逐项相同，新增 35 个参数张量不继承动量。课程、随机状态、KL 上限和教师状态保留。
- 从 670M 公开轨迹按六类界面各 16 个局面回放，两种模型的在线与 EMA 在 CPU FP32 下均与各自原版输出相同。通过内存中的测试更新检查四条梯度路径与打包恢复。训练目标为模拟数据，测试结果未写入断点。
- 脚本 `tests/test_expand19.py` 覆盖双阶段边界、冻结、路由掩码、启动参数及缺失断点的拒绝。设置环境变量 PLUS_CPU_TEST 为刚准备的运行名可启用额外的真实权重测试。此测试应在新工作树运行，使用原工作树的 Python。
- Windows ROCm 实机和正式训练增益尚未验证。没有把 CPU 结果记为 GPU 实测。
