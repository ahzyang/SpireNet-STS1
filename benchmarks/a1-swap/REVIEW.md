# 给队友 Agent 的复核与研究设计任务

请独立审计 SpireNet-STS1 的 A1.2 冻结策略交换实验，判断 19M 学生与 4M 教师的战斗差距可能来自哪些具体决策，给出下一步战斗内部细分诊断与训练建议。只做已有数据的离线分析和方案设计，不启动训练或新对局，不改仓库、不推送、不访问最终盲测集，也不生成或占用新种子。

- 归档分支 https://github.com/ahzyang/SpireNet-STS1/tree/experiments/amd19-a12-swap/benchmarks/a1-swap
- 完整数据 https://github.com/ahzyang/SpireNet-STS1/releases/download/amd19-a12-swap-8192/a12-full.zip
- 校验清单 https://github.com/ahzyang/SpireNet-STS1/releases/download/amd19-a12-swap-8192/SHA256SUMS.txt
- 先前 CF19-R2 https://github.com/ahzyang/SpireNet-STS1/tree/experiments/amd19-cf-rank-r2/benchmarks/cf19-r2

## 先独立复核

阅读 protocol-A12.md、swap_eval_A12.py、panel_stats.py、results/locked_plan.json 和 results/budget.json。校验 ZIP 后在解压出的 a1-swap 目录使用 Python 3.12 和 NumPy 运行 python -B verify_public.py、python -B zones.py。不要运行控制器。独立复算后再对照 README、results/FINAL_REPORT.md 和 results/SUMMARY.md。缺少数据时列出无法核实的项目。

1. 第一字母代表战斗，第二字母代表战斗外。S 是 19M ctrl，T 是 4M 教师。审查两网掩码、动作路由、缓存、一致性、截断、A1.2 修复、暂停恢复和锁档。技术面板 3,072 局只作技术验证，正式面板为同一批 8,192 个母种子的 SS、TT、TS、ST。
2. 从 results/paired.csv 复算 TT−SS 前提、唯一主比较 TS−ST、简单效应、交互、Holm 校正和配对区间。检查循环块敏感性和阈值。解释混合策略和独立学生的区别，避免将平均贡献解释为可恢复上限。按母种子配对，避免对同一局的动作做独立样本检验。
3. 从 results/blocks 正式混合臂逐局 zones、各幕进入和未通关、首领、战斗 HP 净损、药水使用及丢弃、精英、休整升级、超时中找证据。分析师生原始和手牌语义分歧，区分每决策频率、每局覆盖率、实际改选和胜率效应。上游策略会改变后续轨迹，请标明选择偏差、不能识别的因果效应和需补采的信息。现有数据没有逐步完整 OBS 或 logits。
4. 对照此前 CF19-R2 局部排序的强弱标签、错误纠正与破坏、动作分差及梯度曝光，再检查 ABC、Plus、triple19、lag19。提出三个最有证据的解释、各自反例和可证伪预测。若发现实现问题，请给出具体文件、行号与影响范围。

## 新一轮战斗细分诊断草案

请独立比较至少两种设计，推荐一种。C 表示战斗中两网都不建议动药，P 表示至少一方首选使用或丢弃药水（槽 50–79），N 表示战斗外。P 包含决定不动药，不能等同于药效。请考虑固定 N 为学生、在相同新母种子上对 C/P 做 2×2 交换，与完整 C/P/N 三因素方案的取舍。明确要不要进一步拆分出牌、目标选择、结束回合、战斗内选牌、用药和丢药。检查各分区可否仅由当前公开输入与冻结模型决定。

给出唯一主问题、可计算的估计量、关键对照、单局记录字段、样本量与功效依据、交互和多重检验、预期墙钟及锁档规则、技术验收、停止和决策门槛。使用 A1.2 实测耗时拟定预算，预留长对局及异常余量。技术和正式样本隔离，全部另行预登记。历史面板只作探索。

## 从诊断到训练

按不同结果写决策表。若 C 主导、P 主导、两者交互或仍无法定位，分别建议什么训练对照或补充诊断？请给出最值得优先尝试的一项单变量训练方案，说明教师与学生分歧时如何判断优劣，如何平衡有效纠错与破坏、测量梯度冲突、控制曝光和比较独立学生胜率。允许建议暂缓训练。不要直接假设提高排序权重或模仿教师一定有益。

单张 RX 9070 XT 16 GB、系统 RAM 16 GB、Windows ROCm，每轮最多 12 小时，PyTorch 分配上限 8,192 MiB，保留原硬件、内存、锁和 KL 保护。正式模型评测使用 GPU FP32 EMA。不同轮次分开预算。不要复用已评测种子作为独立验证，不触碰最终盲测。

请用中文提交统计复核表、事实与假设清单、方案比较、首选方案、所需确认项和一份可供负责人审核的预登记草案。不要执行草案。
