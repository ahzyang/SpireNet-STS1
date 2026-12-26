# A1.2 冻结策略交换 · 铁甲战士 A10 三幕

**战斗优先。** 同一组 8,192 个正式母种子上，只由教师接管战斗比只接管战斗外多赢 127 局。两种替换都能改善学生基线。此次冻结诊断没有产生新的学生权重。

[中文结论](results/FINAL_REPORT.md) · [完整统计](results/SUMMARY.md) · [逐种子宽表](results/paired.csv) · [预登记及修订](protocol-A12.md) · [队友复核提示词](REVIEW.md)

[完整评测数据和代码](https://github.com/ahzyang/SpireNet-STS1/releases/download/amd19-a12-swap-8192/a12-full.zip) · [轻量复核包](https://github.com/ahzyang/SpireNet-STS1/releases/download/amd19-a12-swap-8192/a12-review.zip) · [SHA-256](https://github.com/ahzyang/SpireNet-STS1/releases/download/amd19-a12-swap-8192/SHA256SUMS.txt)

## 已登记的核心结果

第一个字母表示战斗决策，第二个表示战斗外决策。S 是 19M ctrl，T 是 4M 教师。所有结果为单张 RX 9070 XT 上的 FP32 EMA 贪心决策，4,096 步截断计负。没有搜索或规则兜底。

|臂|战斗|战斗外|胜局 / 8,192|胜率|截断|
|---|---|---|---:|---:|---:|
|SS|学生|学生|6,446|78.687%|30|
|TS|教师|学生|6,687|81.628%|17|
|ST|学生|教师|6,560|80.078%|16|
|TT|教师|教师|6,887|84.070%|18|

前置比较 TT−SS 为 +5.383 个百分点。唯一主比较 TS−ST 为 +1.550 个百分点，按母种子配对的 20,000 次 bootstrap 95% 区间为 [0.647, 2.466]，块长 32 的循环块区间为 [0.623, 2.478]。独赢分别为 794 和 667，双侧精确 McNemar p=0.000973。1 个百分点门槛针对点估计。交互 +1.050 个百分点，校正后 p=0.0697，区间包含零。两种交换顺序平均分配的 3.467 和 1.917 个百分点不代表训练可收回的收益。

## 战斗内部的分歧有多常见

下表是归档时补做的描述性统计，取自正式混合臂逐局记录的 zones。可运行 `python -B zones.py` 复核。P 为战斗中至少一方首选槽位在 50–79（使用或丢弃药水），C 为其余战斗。TS 和 ST 的轨迹会随所选动作改变。

|轨迹|分区|决策数|原始分歧|分歧率|手牌语义分歧|至少有一次原始分歧的局数|
|---|---|---:|---:|---:|---:|---:|
|TS|P|64,539|22,516|34.89%|22,516|7,366|
|TS|C|4,436,636|527,746|11.90%|427,023|8,192|
|ST|P|67,537|24,506|36.29%|24,506|7,325|
|ST|C|4,448,657|538,568|12.11%|437,083|8,192|

P 中分歧率较高，C 中绝对分歧数量大得多。P 的定义依赖两网建议，包含教师接管后决定不用药的情况。正式面板没有独立交换 C 和 P，因此不能把这些频次、用药量或分组胜率当作两者的因果收益。技术局不用于推断。这里没有使用最终盲测数据。

## 复核说明

使用 Python 3.12 和 NumPy（本机 2.2.6）。在本目录或压缩包解压后的 a1-swap 目录运行下列命令。无需 GPU、模型文件或模拟器，不会启动评测。

```console
python -B verify_public.py
python -B zones.py
```

- Git 和轻量包包含控制器、统计代码、测试及其记录、历次协议、账本、锁档、8,192 行配对宽表和报告。复核脚本重算核心统计、配对区间与 Holm 校正。另用独立的二项式求和校验主比较。
- 完整包还包含 results/blocks 的 280 份原始 JSONL、results/chain 的 280 份摘要、实验源码快照和硬件、控制器日志。脚本会追加核对块链、种子与权重摘要、动作、缓存命中、技术包装器一致性、正式宽表及逐臂统计。每局 actions 为实际执行的原生动作 ID 序列，每字节一个槽位，以十六进制编码。还原方式为 `bytes.fromhex(row["actions"])`。数据不含每步完整 OBS 或每步两网 logits。方法和字段见 [控制器](swap_eval_A12.py)。
- [原机复核脚本](results/verify_final.py) 依赖完整私有目录。公开复核请使用 [verify_public.py](verify_public.py)。源代码和协议为当时版本，请勿把旧控制器用于新一轮实验。归档不含本机二进制扩展或重复权重。
- 公开副本对 manifest.json 的解释器路径、预检路径和运行日志的硬件 UUID 作了脱敏，省略进程 PID 文件。registration.json 中的 manifest 哈希仍指向原始私有清单，不能用来认证脱敏后的 manifest。各批原始字节、摘要链、登记记录、代码和结果未改写。压缩包内 FILES.sha256 校验公开文件。
- [执行源码 fafd19f](https://github.com/ahzyang/SpireNet-STS1/tree/fafd19fe80852d34f27471937e2fcca42db6004e) · [历史结果 5b9eb2f](https://github.com/ahzyang/SpireNet-STS1/tree/5b9eb2fea8a3f1262424669f3d0194c550ff3913/benchmarks/cf19-r2) · [模拟器提交](https://github.com/bpblakely/sts_lightspeed/tree/f45634933959aa2c8159cf4a7366190fbed3f8d2) · [冻结学生](https://github.com/ahzyang/SpireNet-STS1/releases/download/amd19-triple-1082298368/policy-ctrl-1082298368.pt) · [冻结教师](https://github.com/ahzyang/SpireNet-STS1/releases/download/s49-19m-633487360/teacher-3800085888.pt)

## 实验沿革

本机时间 2026-12-26 05:00:08 至 12:02:48，共 25,360.48 秒。A1.1 经授权用负责人确认加本地范围核对替代外部证明。第二批 allS 先于 SS，原包装器检查依赖尚未落盘的 SS。经授权在 21 个批次提交后安全暂停，A1.2 改为两项到齐时校验，锁档前再核对。保留原始时钟和已提交批次，只有一份未提交的 allS 重试。无自动内存恢复。

技术面板共 12 × 256 局。完整档预算估算 47,994 秒，超过锁档时余量 40,742 秒，选择核心档 4 × 8,192 局。六个附加臂只有技术记录。正式与技术合计 35,840 局。历史技术和正式种子不再作为新研究的独立验证或训练输入。
