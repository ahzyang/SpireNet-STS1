请独立复核 https://github.com/ahzyang/SpireNet-STS1/tree/experiments/amd19-cf-rank-r2/benchmarks/cf19-r2 。执行代码为 fafd19fe80852d34f27471937e2fcca42db6004e，配套样本、日志和终点模型见 https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-cf19-r2-1112338432 。

先读 CF19.md、cf19.py、cf19_collect.py、cf19_stats.py、spire1/cf_pairs.py 和 spire1/async_pair.py，独立分析原始数据，再与 README 和 FINAL_REPORT 交叉检查。研究问题是为什么 19M 学生仍落后于 4M 教师。

1. 校验资产摘要、母种子隔离和评测口径。复算 pair − base 的独赢、胜率与楼层差、配对区间和精确 McNemar p。区分机制门槛、采用标准和统计不确定性。
2. 用 hold.npy 和两组 64、386 轮的 margins 分析排序纠正与破坏，区分强弱标签、原学生首选与替代动作、教师分歧和战斗场景。区分逐对计数与母种子平均。检查候选选择偏差、反事实单次随机实现及局部标签与整局目标的偏差。
3. 结合曝光、梯度探针、学习率、KL、暂停恢复、开发与验证差异及历史 ABC、Plus、triple19、lag19，给出最可能的三个解释和反证。检查代码缺陷，标明文件和行号。考虑训练步数差距，避免将参数规模直接等同于能力。
4. 独立提出三个后续方向并推荐一个。写明最低成本的证伪方法、单变量对照、时间预算、样本量、GPU 评测、通过与停止条件、种子隔离及需确认事项。允许推荐先做冻结策略诊断。环境为单张 RX 9070 XT 16 GB、系统内存 16 GB、Windows ROCm，共 12 小时，保留 8 GiB 分配上限与全部保护。

只读分析，用中文区分事实、假设和未决问题。不执行训练或新对局，不改代码或阈值，不推送，不读取或分配最终盲测集。新实验只提交方案。
