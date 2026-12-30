# Plus3 四卡实验快照

[English](README.en.md) · [训练记录与可执行的核验步骤](../../docs/plus3.md) · [核心代码摘要](../../benchmarks/plus3/training/source.json)

此目录供阅读终档训练过程。推理和校验请使用仓库根目录的 `scripts/`。`spire1/` 的 35 个核心源文件与原训练清单对应，摘要按 UTF-8、LF 计算。

| 问题 | 代码 |
|---|---|
| 如何把 R12 扩展为 Plus3、保留原参数和状态 | `loop_bridge.py`、`loop_transfer.py` |
| 四卡如何划分采样和学习 | `share_r12.py`、`split_actor.py`、`train_continuous.py` |
| 如何处理序列长度、计划和评估 | `solo_lengths.cpp`、`continuous_plan.py`、`continuous_eval.py` |
| 最后一批如何只用 24,576 个新样本 | `terminal5440/tail.py` 与 `tail_audit.py` |
| 终点、种子、逐块推理与统计 | `terminal5440/exact_*.py` |

实验依赖原集群的 GPU 分配模块、受控工作区、原始文件名及原始摘要。`guard_shared` 和 `eval_guard_shared` 属于机器端管理代码，未随快照提供。不能直接执行这里的训练脚本或跳过其保护检查。原始设备编号仅用于解读当时的日志。`scripts/verify_plus3.py --resume downloads` 在本机 CPU 上校验训练状态，且不改变原文件。
