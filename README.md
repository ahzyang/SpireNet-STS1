[![SpireNet · Slay the Spire I · Ironclad reinforcement learning](docs/assets/spire.png)](https://ahzyang.github.io/SpireNet-STS1/?lang=zh)

# SpireNet-STS1 · 杀戮尖塔一代 AI

> **没有游戏也能用。** 网页复盘、CPU 模拟（菜单 1）和数据核对（菜单 2）都无需安装游戏或 Steam。模拟结束后会显示文字结果并保存对局文件。
>
> **实机观战需要自备游戏。** 请先安装完整 Steam《杀戮尖塔》一代 V2.3.4、ModTheSpire 和 BaseMod。可选 [Windows 图形版和 Mac 预览版](docs/desktop.md) 或 [Windows CMD 实战](docs/windows.md#steam)。

**[复制 AI 安装提示词](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#agent)　·　[在线查看对局](https://ahzyang.github.io/SpireNet-STS1/?lang=zh)　·　[手动下载](#quickstart)　·　[AI 助手指南](AGENTS.zh-CN.md)　·　[English](README.en.md)**

## 19M Plus3 · 54.4 亿步

**从选路到出牌，在本机看铁甲战士打完三幕。** [直接看 8,192 个配对种子](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#plus3) · [下载 Plus3 权重](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/policy-5440000000.pt) · [训练、消融与数据核验](docs/plus3.md)

| 你想怎么用 | 下载与启动 | 需要游戏 |
|---|---|---|
| 不装 Python，直接看 AI 打牌 | [Windows 独立观战版](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-a10-20261229/SpireNet-STS1-Plus3-Windows-x64.zip) · 解压打开 `SpireNet.exe`，用相同种子对照教师、第 44 档与终档 | 否 |
| 用最新终档模拟，或交给 AI 操作 | [Windows CPU 快速包](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Windows-x64.zip) · `SpireNet.cmd` 选 **1 → 4**，默认回车仍用 4M 教师 | 否 |
| 在原版游戏里暂停、单步和调速 | [Windows v1.3.1](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-Windows-x64-v1.3.1.zip) · [按键和 Mac 预览版](docs/desktop.md) · Windows 内置 4M 和 19M Ctrl 学生 | **是** |

**A10 三幕模拟**　相同 8,192 个新种子，Plus3 终档通关 **6,954 局（84.888%）**，4M 教师 6,927 局（84.558%），19M R12 早期学生 6,575 局（80.261%）。相比 R12 提高 4.626 个百分点。相比教师多赢 27 局，95% 配对区间为 −0.476 至 +1.147 个百分点，尚不能确认领先。评测不含第四幕碎心。[逐局表](benchmarks/plus3/paired.csv) · [完整报告](benchmarks/plus3/report.json)

### 4M 轻量版与历史记录

4M 教师共 4,262,070 个参数，Plus3 学生共 19,687,465 个参数。两者都能在 CPU 上选路、打牌、购物和处理事件，无需显卡和 API 密钥。

**4M 策略约 17 MB，Plus3 策略约 79 MB。** [对照 512 个种子](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#compare)，[导出动作与路线](benchmarks/ironclad/README.md)，或用[早期训练断点](TEAM_GUIDE.md)恢复 PPO 训练。模型选定后，在另一组 A10 三幕模拟中通关 [109 / 128 局](benchmarks/ironclad/recheck-a10.json)。

**先看看它怎么打。** [打开这局 A10 实战](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#run)，拖到第 16 层。铁甲战士打完首领只剩 25 点生命，拿到了「岿然不动」。继续拖到第 50 层，可以看到它用 37 张牌的牌组通关，剩余 62 点生命。

| 想做什么 | 从这里开始 |
|---|---|
| 不安装，直接看结果 | [逐种子比较三份模型](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#compare) · [下载离线展示页](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-explorer.html) |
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
2. Windows x64 下载同一版 SpireNet-Windows-x64.zip 和 SHA256SUMS.txt，比对 ZIP 的 SHA-256，通过后完整解压。检查 uv 或 64 位 Python 3.12。进入含 SpireNet.cmd 的目录，依次执行 .\setup-windows.cmd --no-pause 和 .\SpireNet.cmd --steps 5440000000 --asc 10 --seed 62000000 --json。
3. Linux x86-64 改用该标签的源码，检查 g++、OpenMP、uv 或带开发头文件及 venv 的 Python 3.10。在根目录执行 bash setup-linux.sh，再执行 .venv/bin/python scripts/play.py --steps 5440000000 --download --asc 10 --seed 62000000 --json。其他平台请说明限制并提供 https://ahzyang.github.io/SpireNet-STS1/?lang=zh 。
4. 只执行匹配的平台步骤。依赖装入项目 .venv，缺少 uv 时可从官方来源在项目内准备。不要改全局环境、启动训练或操作 Steam。遇到校验失败、命令出错或需要管理员权限就停下，报告原因。
5. 本次演示使用 Plus3 终档。仅在命令成功后解析 JSON，确认 samples 为 5440000000，检查 episode 指向的文件可读。告诉我版本、安装目录、status、floor、decisions、记录路径和下次随机模拟的命令。lost 也是有效对局，truncated 要注明截断。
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
2. [下载 Windows 快速包](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Windows-x64.zip)，完整解压到无空格目录，例如 `D:\SpireNet`。内含模拟器、4M 教师、Plus3 终档和离线展示页。
3. 双击 **[SpireNet.cmd](SpireNet.cmd)**。输入 `5` 切换语言，`6` 查看快捷键与操作示例。首次运行自动建立 `.venv`、联网安装 Python 依赖并校验权重。菜单选 **1**，然后选 **4** 运行 Plus3，或按回车用 38 亿步教师。进阶默认 A10。使用源码 ZIP 或 `git clone` 时安装器还会下载编译器并构建模拟器。

[下载本版源码 ZIP](https://github.com/ahzyang/SpireNet-STS1/archive/refs/tags/plus3-5440-20261230.zip) · [完整下载列表和校验值](https://github.com/ahzyang/SpireNet-STS1/releases/tag/plus3-5440-20261230)

要在 PowerShell 中跑固定种子或交给 AI 调用，进入已解压的目录后执行以下命令。详情见 [CMD 参数、菜单与故障处理](docs/windows.md)。

```powershell
.\setup-windows.cmd --no-pause
.\SpireNet.cmd --steps 5440000000 --asc 10 --seed 62000000 --json
```

### Linux x86-64

准备 Git、g++、OpenMP，以及 uv 或含开发头文件和 venv 的 Python 3.10。安装脚本使用 CPU 版 PyTorch。准备 GPU 训练时请按[续训指南](TEAM_GUIDE.md)选择匹配的 PyTorch。

```bash
git clone https://github.com/ahzyang/SpireNet-STS1.git
cd SpireNet-STS1
bash setup-linux.sh
.venv/bin/python scripts/play.py --steps 5440000000 --download --asc 10 --seed 62000000 --json
```

本次 Windows 测试在第 51 层通关，做了 666 次决策。`--json` 输出一行结果，`episode` 指向 `results/demo/` 下的本局 JSON。去掉 `--json` 可读战斗、血量与选牌记录。`--seed random` 换一局。不同平台的浮点计算可能改变后续动作。

## 4M 历史评测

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
> 上述三份 4M 策略各约 17 MB。需要训练状态可下载 [Plus3 终档](docs/plus3.md) 或[早期的完整断点](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s36-452535040)。38 亿至 40 亿步的完整训练状态未随本次发布提供。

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

下载脚本不带参数时仍取 452,535,040 步的 4M 训练对。终档使用 `python scripts/download.py --steps 5440000000`，请按 [Plus3 说明](docs/plus3.md) 核对断点。每次新实验请换一个 `--run` 名称。详见[清单与摘要](config/releases.json)、[单卡与异步双卡训练](TEAM_GUIDE.md)、[早期 4.53 亿步实验](docs/async-452m.md)。

## 模型怎样选动作

| 环节 | 具体实现 |
|---|---|
| 观察 | [模拟器接口](spire1/env.py)提供 1,761 个可见数值和 146 个候选动作的合法性掩码。 |
| 决策 | [实体编码](spire1/structured.py)与 [Transformer](spire1/model.py)将手牌、怪物、遗物、路径等编码到同一网络，给合法动作评分。主线评测不做树搜索。 |
| 学习 | [PPO 与 EMA](spire1/train.py)、[分阶段课程](spire1/course.py)和[异步采样](spire1/async_pair.py)。Plus3 使用[三次共享战斗注意力计算](spire1/turn.py)和[扩展决策头](spire1/expand.py)。 |
| 实战 | [桥接脚本](scripts/live.py)按本体回执与模拟器对齐，对局或战斗字段不一致时停止。[实战摘要](benchmarks/ironclad/steam-a10.json)保留逐层变化。 |

本项目参考 [YuuLuo/SpireNet](https://github.com/YuuLuo/spirenet) 的网络模块，在一代环境重新训练。模拟器来自 [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed)，实战使用[配套工具](https://github.com/bpblakely/sts-lightspeed-toolkit)与 [CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod)。仓库不包含游戏本体、模组 JAR 或个人存档。非官方研究项目，详见[第三方来源与许可](NOTICE.md)。
