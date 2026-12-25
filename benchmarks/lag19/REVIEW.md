请独立审计 https://github.com/ahzyang/SpireNet-STS1/tree/experiments/amd19-lag-results/benchmarks/lag19 ，并检查同一分支根目录的 lag19.py、lag19_stats.py 和 spire1/async_pair.py。结合 benchmarks/triple19 的历史 A10 结果，分析为什么 19M 学生仍落后于 4M 教师。

从 p2、p6 原始日志复算第 5–64 轮指标。核对 p6 首批 KL 中位数降幅 22.38%、滞后从 8 降至 4、有效裁剪减少但每小时未裁剪多选行下降 1.57% 的原因。定位 p6 唯一一次 KL 早停，量化它的影响，保留全样本主结论。检查发布与采样时序、实际学习率和分幕 PPO 与蒸馏的动作输出层梯度冲突，区分观察、假设和证据缺口。

本轮未达预设 25% 门槛，没有胜率评测。请给出可复算的证据和代码位置，提出一个 RX 9070 XT 16 GB 单卡、系统内存 16 GB、总计 12 小时内可证伪的单变量对照，明确 GPU 评测、停止条件及采用标准。只分析，不训练、不改门槛、不使用盲测集。
