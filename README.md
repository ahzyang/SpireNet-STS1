> **当前实验 · 19M 反事实动作排序对照**　[队友 Agent 操作单](TEAMMATE_CF19.md) · [12 小时实验方案](CF19.md)。本轮仅使用 cf19.py。下方为历史记录。

> **上轮实验 · 19M 低滞后策略对照**　[队友 Agent 操作单](TEAMMATE_LAG19.md) · [12 小时实验方案](LAG19.md)。下方为历史记录。

> **三组实验已经结束**　[结果与复核入口](benchmarks/triple19/README.md) · [队友评审提示词](benchmarks/triple19/REVIEW.md) · [三组权重与完整断点](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-triple-1082298368)。评审只需读取数据。下方启动说明保留用于复现，未安排新训练。

> **历史分支 · 19M 三组对照**　[队友 Agent 从这里开始](TEAMMATE_VALUE19.md) · [AMD 单卡 12 小时方案](TRIPLE19.md) · [离线研究结果](benchmarks/value19/README.md)。请使用 triple19.py。以下为历史实验说明。

> **19M A10 · Plus 12 小时与四模型评测**　[评审入口与数据](benchmarks/amd19-plus1/README.md) · [队友评审提示词](benchmarks/amd19-plus1/REVIEW.md) · [权重、断点和轨迹](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-plus1-1134440448)　训练已暂停。以下启动命令仅供后续明确安排训练时参考。

> **AMD 1B Plus · 方案 A**　[队友从这里开始](TEAMMATE_PLAN_A.md) · [训练时长、分阶段解冻与评测](PLAN_A.md) · [四条新增路径及迁移细节](PLUS19.md)
>
> 按交接说明创建或更新 SpireNet-Plus 工作树后，在原 AMD 项目根目录执行 `& .\.venv19\Scripts\python.exe -X utf8 -u ..\SpireNet-Plus\plan19.py run --budget 50`。从 10 亿步续训约 5,000 万步，自动评测和归档。以下 ABC 与 633M 入口保留给旧版。

> **19M A10 · 1B 实验分支**　[下载推理权重、完整断点、诊断轨迹与评测报告](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-1b-1000038400)　·　[ABC 实验说明](scripts/abc19/README.md)

> **19M 训练分支 · A10**　[从 633,487,360 步续训，含 Windows 和 Linux 命令](TRAINING19.md)　·　[下载完整断点和教师权重](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s49-19m-633487360)
>
> 接手续训请先用 Python 3.12 运行 `python setup19.py`。下方原版 4M 演示流程使用另外的环境和模型。

[![SpireNet · Slay the Spire I · Ironclad reinforcement learning](docs/assets/spire.png)](https://ahzyang.github.io/SpireNet-STS1/?lang=zh)

# SpireNet-STS1 · 杀戮尖塔一代 AI

> **没有游戏也能用。** 网页复盘、CPU 模拟（菜单 1）和数据核对（菜单 2）都无需安装游戏或 Steam。模拟结束后会显示文字结果并保存对局文件。
>
> **想看 AI 在游戏窗口里出牌？** 仅 Windows 实战（菜单 3 → 4）需要你已安装完整的 Steam《杀戮尖塔》一代 V2.3.4、ModTheSpire 和 BaseMod。下载包不含游戏或模组。[查看实战准备与快捷键](docs/windows.md#steam)

**[复制 AI 安装提示词](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#agent)　·　[在线查看对局](https://ahzyang.github.io/SpireNet-STS1/?lang=zh)　·　[手动下载](#quickstart)　·　[AI 助手指南](AGENTS.zh-CN.md)　·　[English](README.en.md)**

从第一层的路线到最后一战的出牌，**一个 426 万参数的模型**控制铁甲战士。它自己选牌、在商店购物、处理事件、在营火休息或升级。模拟推理在本机 CPU 上完成，无需 API 密钥、显卡或 Steam。

**一份策略权重约 17 MB。** [对照 512 个种子](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#compare)，[导出动作与路线](benchmarks/ironclad/README.md)，或用[早期训练断点](TEAM_GUIDE.md)恢复 PPO 训练。模型选定后，在另一组 A10 三幕模拟中通关 [109 / 128 局](benchmarks/ironclad/recheck-a10.json)。

**先看看它怎么打。** [打开这局 A10 实战](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#run)，拖到第 16 层。铁甲战士打完首领只剩 25 点生命，拿到了「岿然不动」。继续拖到第 50 层，可以看到它用 37 张牌的牌组通关，剩余 62 点生命。

| 想做什么 | 从这里开始 |
|---|---|
| 不安装，直接看结果 | [逐种子比较三份模型](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#compare) · [下载离线展示页](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220.1/SpireNet-explorer.html) |
| 交给 AI 助手安装 | [在 GitHub 复制提示词](#ai-setup) · 自动准备环境并验证一局 |
| 在电脑上模拟一局 | [快速开始](#quickstart) · Windows 双击 `SpireNet.cmd`，Linux 运行安装脚本 |
| 看 AI 操作 Steam 本体 | [Windows 实战配置](docs/windows.md#steam) · 自备游戏和模组，可选 A0–A20，F1–F4 调速、F5 暂停、F6 单步、F7 切换选牌暂停 |
| 评测、续训或开发 | [评测方法](benchmarks/ironclad/) · [续训指南](TEAM_GUIDE.md) · [同类项目调研](docs/related.md) |

<a id="ai-setup"></a>

## 让 AI 助手帮你安装

**[打开复制页](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#agent)**，点“复制安装提示词”，粘贴给能联网、读写本地文件和执行终端命令的 AI 助手。普通聊天助手只能给出操作步骤。第一次需要联网，模拟无需游戏、显卡或 API 密钥。

<details>
<summary><b>直接在 GitHub 复制</b>　下载、配置环境并验证一局</summary>

<!-- prompt:setup -->
```text
请在我的本机安装 https://github.com/ahzyang/SpireNet-STS1 并实际跑通一局 CPU 模拟。无需游戏。先检查系统、架构、可写目录和已有环境。不能操作我的电脑时，请明确说明并给我分步命令，不要声称已安装。
1. 从 https://github.com/ahzyang/SpireNet-STS1/releases/latest 确认最新稳定标签。在无空格的新目录安装，保留旧环境、模型和记录。已有同版且完好的环境可复用。阅读该版本 AGENTS.zh-CN.md。
2. Windows x64 下载同一版 SpireNet-Windows-x64.zip 和 SHA256SUMS.txt，比对 ZIP 的 SHA-256，通过后完整解压。检查 uv 或 64 位 Python 3.12。进入含 SpireNet.cmd 的目录，依次执行 .\setup-windows.cmd --no-pause 和 .\SpireNet.cmd --asc 10 --seed 62000000 --json。
3. Linux x86-64 改用该标签的源码，检查 g++、OpenMP、uv 或带开发头文件及 venv 的 Python 3.10。在根目录执行 bash setup-linux.sh，再执行 .venv/bin/python scripts/play.py --asc 10 --seed 62000000 --json。其他平台请说明限制并提供 https://ahzyang.github.io/SpireNet-STS1/?lang=zh 。
4. 只执行匹配的平台步骤。依赖装入项目 .venv，缺少 uv 时可从官方来源在项目内准备。不要改全局环境、启动训练或操作 Steam。遇到校验失败、命令出错或需要管理员权限就停下，报告原因。
5. 仅在命令成功后解析 JSON，检查 episode 指向的文件可读。告诉我版本、安装目录、status、floor、decisions、记录路径和下次随机模拟的命令。lost 也是有效对局，truncated 要注明截断。
```

</details>

<details>
<summary><b>可选第二步</b>　已跑通模拟且拥有 Steam 一代时，配置实战</summary>

<!-- prompt:steam -->
```text
我已在 Windows x64 安装 https://github.com/ahzyang/SpireNet-STS1 并跑通模拟。请在现有项目内按 docs/windows.md 为我配置可选的 Steam 实战，不启动游戏。若无法使用我的本地终端，请给出步骤。
先确认项目和解释器路径无空格，检查同一 Steam 库已安装完整《杀戮尖塔》一代 V2.3.4、ModTheSpire 和 BaseMod。找不到时请告诉我缺什么或询问 steamapps 路径。不要购买或下载游戏、代订阅、修改原游戏或个人存档。已有独立副本或配置冲突时保留原状并说明。
确认条件满足后，在项目根目录用 .\.venv\Scripts\python.exe scripts/bootstrap.py --bridge --game --steamapps "实际的 steamapps 完整路径" 创建独立测试副本。请替换路径占位符。成功后执行 .\SpireNet.cmd --protocol --seed 277343935992060 --asc 10 核对离线指令。遇错停止，报告结果和配置路径。最后告诉我如何用菜单 4 观战以及 F1 到 F7 的功能。离线验证不能代替实机验收。
```

</details>

首次验证完成后，`episode` 指向本次新生成的记录。想看游戏画面请看[实战准备](docs/windows.md#steam)和[快捷键演练](docs/windows.md#controls)。[AI 助手完整指南](AGENTS.zh-CN.md)

<a id="quickstart"></a>

## 快速开始

### Windows x64

1. 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 或 [64 位 Python 3.12](https://www.python.org/downloads/windows/)。已有其中之一即可。
2. [下载 Windows 快速包](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220.1/SpireNet-Windows-x64.zip)，完整解压到无空格目录，例如 `D:\SpireNet`。已包含模拟器、推荐权重和离线展示页。
3. 双击 **[SpireNet.cmd](SpireNet.cmd)**。输入 `5` 切换语言，`6` 查看快捷键与操作示例。首次运行自动建立 `.venv`、联网安装 Python 依赖并校验权重。菜单选 **1**，回车使用 38 亿步模型和 A10，随机跑一局。使用源码 ZIP 或 `git clone` 时安装器还会下载编译器并构建模拟器。

[下载本版源码 ZIP](https://github.com/ahzyang/SpireNet-STS1/archive/refs/tags/ironclad-4m-20261220.1.zip) · [完整下载列表和校验值](https://github.com/ahzyang/SpireNet-STS1/releases/tag/ironclad-4m-20261220.1)

要在 PowerShell 中跑固定种子或交给 AI 调用，进入已解压的目录后执行以下命令。详情见 [CMD 参数、菜单与故障处理](docs/windows.md)。

```powershell
.\setup-windows.cmd --no-pause
.\SpireNet.cmd --asc 10 --seed 62000000 --json
```

### Linux x86-64

准备 Git、g++、OpenMP，以及 uv 或含开发头文件和 venv 的 Python 3.10。安装脚本使用 CPU 版 PyTorch。准备 GPU 训练时请按[续训指南](TEAM_GUIDE.md)选择匹配的 PyTorch。

```bash
git clone https://github.com/ahzyang/SpireNet-STS1.git
cd SpireNet-STS1
bash setup-linux.sh
.venv/bin/python scripts/play.py --asc 10 --seed 62000000 --json
```

本次 Windows 测试在第 51 层通关，做了 666 次决策。`--json` 输出一行结果，`episode` 指向 `results/demo/` 下的本局 JSON。去掉 `--json` 可读战斗、血量与选牌记录。`--seed random` 换一局。不同平台的浮点计算可能改变后续动作。

## 模型表现

**38 亿步模型在 A10 固定评测中通关 442 / 512 局（86.33%）。** 选好模型后，我们换了另外 128 个种子，通关 [109 局（85.16%）](benchmarks/ironclad/recheck-a10.json)。以下都是模拟器三幕通关率。实战示例单独记录，第四幕碎心不在评测范围内。

| 铁甲战士 4M | A0 通关 | A10 通关 | A10 平均楼层 | 用途 |
|---|---:|---:|---:|---|
| [3,800,085,888 步](benchmarks/ironclad/3800085888.json) | 487 / 512 · 95.12% | **442 / 512 · 86.33%** | **48.56** | [默认推理](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220.1/policy-3800085888.pt) |
| [3,900,011,904 步](benchmarks/ironclad/3900011904.json) | 481 / 512 · 93.95% | 435 / 512 · 84.96% | 47.89 | [中间对照](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220.1/policy-3900011904.pt) |
| [4,000,093,568 步](benchmarks/ironclad/4000093568.json) | **489 / 512 · 95.51%** | 441 / 512 · 86.13% | 48.38 | [后期对照](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220.1/policy-4000093568.pt) |

同一训练轨迹，各档复用 62,000,000–62,000,511，贪心选择最高分合法动作，最多 4,096 步，截断计入总局数。这组种子参与了选模。两版 A10 只差 1 局，无法据此判定哪版在新种子上更强。

[![512 个 A10 种子中，38 亿与 40 亿步模型共同通关 402 局，仅前者通关 40 局，仅后者通关 39 局，均未通关 31 局。](docs/assets/paired.png)](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#compare)

[点开对照图](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#compare)可以从种子 `62000004` 开始，查看三版各自停在哪一层。只想核对表格，用系统 Python 运行 `python scripts/verify_results.py` 即可，无需安装 PyTorch。[复跑评测和导出动作](benchmarks/ironclad/README.md)

## 下载、评测与续训

> [!IMPORTANT]
> 本次三份 `policy-*.pt` 各约 17 MB，只含推理所需的 EMA 权重和配置。恢复优化器请使用[早期的完整断点](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s36-452535040)。38 亿至 40 亿步的完整训练状态未随本次发布提供。

在项目虚拟环境中运行。Windows 可把 `python` 换为 `.\.venv\Scripts\python.exe`。

```bash
# 默认推理权重，下载后自动核对大小与 SHA-256
python scripts/download.py --kind policy

# 40 亿步对照，跑 8 局固定种子
python scripts/download.py --kind policy --steps 4000093568
python -m spire1.evaluate downloads/policy-4000093568.pt --panel course --asc 10 --greedy --n 8 --out results/a10-40

# 从 452,535,040 步的完整断点在 CPU 上恢复一次更新
python scripts/download.py --kind resume
python scripts/continue_run.py downloads/resume-452535040.pt --run smoke --updates 1
```

下载脚本不带参数时仍取最新一对可续训文件。每次新实验请换一个 `--run` 名称。详见[清单与摘要](config/releases.json)、[单卡与异步双卡训练](TEAM_GUIDE.md)、[早期 4.53 亿步实验](docs/async-452m.md)。

## 模型怎样选动作

| 环节 | 具体实现 |
|---|---|
| 观察 | [模拟器接口](spire1/env.py)提供 1,761 个可见数值和 146 个候选动作的合法性掩码。 |
| 决策 | [实体编码](spire1/structured.py)与 [Transformer](spire1/model.py)将手牌、怪物、遗物、路径等编码到同一网络，给合法动作评分。主线评测不做树搜索。 |
| 学习 | [PPO 与 EMA](spire1/train.py)、[分阶段课程](spire1/course.py)和[异步采样](spire1/async_pair.py)。4M 共 4,262,070 个参数，另有 19M 学生模型的实验代码。 |
| 实战 | [桥接脚本](scripts/live.py)按本体回执与模拟器对齐，对局或战斗字段不一致时停止。[实战摘要](benchmarks/ironclad/steam-a10.json)保留逐层变化。 |

本项目参考 [YuuLuo/SpireNet](https://github.com/YuuLuo/spirenet) 的网络模块，在一代环境重新训练。模拟器来自 [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed)，实战使用[配套工具](https://github.com/bpblakely/sts-lightspeed-toolkit)与 [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod)。仓库不包含游戏本体、模组 JAR 或个人存档。非官方研究项目，详见[第三方来源与许可](NOTICE.md)。
