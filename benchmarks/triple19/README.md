# Triple19 · 三组 19M 学生的价值学习实验

[中文结果报告](SUMMARY.md) · [独立评审提示词](REVIEW.md) · [下载权重、断点与日志](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-triple-1082298368) · [原始实验代码](https://github.com/ahzyang/SpireNet-STS1/tree/cbebb3068b84dba5a00ae1015ba652fd584ec86f)

**三组均完成，训练已结束。** 改动教师价值回归和跨片段终局监督，都没有在本次验证集上显示出相对 ctrl 的通关率优势。每组从同一份原版 A 完整断点独立开始，固定策略指导 kick_pi=1.5。每组训练 415 轮，新增 32,296,960 步，统一终点为 1,082,298,368 步。

| 模型 | 实际步数 | 2,048 局验证 | 通关率 | 截断 |
|---|---:|---:|---:|---:|
| T · 冻结 4M 教师 | 3,800,085,888 | 1,713 | 83.64% | 3 |
| A · 原版学生起点 | 1,050,001,408 | 1,601 | 78.17% | 5 |
| ctrl · 保持原配方 | 1,082,298,368 | 1,591 | 77.69% | 4 |
| v0 · 去掉教师价值回归 | 1,082,298,368 | 1,583 | 77.29% | 5 |
| delayed · 完整局回填与辅助权重调整 | 1,082,298,368 | 1,576 | 76.95% | 8 |
| P-dev · 同步数 Plus 参考 | 1,050,001,408 | 1,584 | 77.34% | 5 |

v0 减 ctrl 为 −0.39 个百分点，配对 95% 区间 [−1.95, +1.17]。delayed 减 ctrl 为 −0.73 个百分点，区间 [−2.25, +0.73]。两项 Holm 校正 p 值均为 0.750。每组只跑了一条训练轨迹，区间只衡量种子波动。已有数据无法单独识别参数量的因果效应。

## 离线复算

1. 直接阅读本目录，或从 Release 解压 triple19-review.zip。无需安装 GPU 环境即可复核数据。Python 3.12 与 NumPy 下运行 `python verify.py`，复核数据摘要、18 个面板、19 个配对检验与主比较校正。脚本不会加载模型或启动训练。
2. 可选下载 triple19-logs.zip，解压到 verify.py 所在目录，使 logs/ 与 verify.py 同级。重复验证命令可复核 1,245 行训练更新、分幕诊断和显卡采样。日志包仅含结构化实验日志。原始终端输出与机器环境文件未公开。
3. 若六份权重均已下载，可以运行 `python verify.py 下载目录` 同时核对本次权重。单文件校验参考 [weights.json](weights.json) 或 Release 中的 SHA256SUMS.txt。仅做评审时不需要权重。
4. [validation.csv](validation.csv) 和 [dev.csv](dev.csv) 以种子对齐。列名依次给出模型、样本步数和指标。won 为通关，truncated 为触及决策上限，act、floor 为结束幕与楼层，boss 表示实际进入第三幕首领战，elite2 表示在第二幕精英房未过。JSON 逐局数据为原始评测记录，不含完整动作序列。训练、评测、暂停和重启共计 11 小时 30 分 33 秒。验证集已用于选型，最终盲测未使用。

## 权重与来源

三组的 policy 文件仅用于 EMA 推理，resume 文件保留原始模型、EMA、AdamW、随机状态、课程与进度。评测使用 resume 中的 EMA，已与 policy 逐张量核对，二者序列化哈希不同。每组的 latest.pt 和共同终点 resume.pt 内容相同。早期存档保留在训练机，公开权重对应共同终点。恢复所需的运行环境、独立目录及账本不能由权重文件替代。勿将已完成的历史账本作为新实验启动器。

[来源模型清单](references.json) 指向先前发布的 T、A、P-dev、Plus 最终和 A 完整断点。完整代码在本分支根目录，实验协议见 [TRIPLE19.md](https://github.com/ahzyang/SpireNet-STS1/blob/cbebb3068b84dba5a00ae1015ba652fd584ec86f/TRIPLE19.md)。[守护程序存档](memory_watch.py.txt) 保留了本次内存保护判断，移除本机进程号并禁用入口，仅供审阅。报告所述本机时间为 UTC−05:00。

[预算账本](budget.json) · [控制器报告](report.json) · [独立复核及相对起点的探索性比较](audit.json) · [面板文件校验](data.json) · [日志校验](logs.json)
