> **当前实验 · 19M 反事实动作排序对照**　[队友 Agent 操作单](TEAMMATE_CF19.md) · [12 小时实验方案](CF19.md)。本轮仅使用 cf19.py。下方为历史记录。

> **上轮实验 · 19M 低滞后策略对照**　[队友 Agent 操作单](TEAMMATE_LAG19.md) · [12 小时实验方案](LAG19.md)。下方为历史记录。

> **历史分支 · 19M 三组对照**　请先读[队友交接](TEAMMATE_VALUE19.md)和[实验方案](TRIPLE19.md)。获得训练授权后按说明在原 AMD 项目中调用新目录的 triple19.py。以下为历史实验。

> **AMD 1B Plus**　[方案 A 队友交接](TEAMMATE_PLAN_A.md) · [分阶段解冻与评测](PLAN_A.md) · [迁移细节](PLUS19.md)。请使用 plan19.py 统一调用 plus19.py，以下 633M 入口仅适用于旧版。

> **19M 训练分支 · A10**　[从 633,487,360 步续训，含 Windows 和 Linux 命令](TRAINING19.md)　·　[下载完整断点和教师权重](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s49-19m-633487360)
>
> 接手续训请先用 Python 3.12 运行 `python setup19.py`。下方原版 4M 演示流程使用另外的环境和模型。

# SpireNet-STS1 给 AI 助手的运行指南

[English](AGENTS.md) · [中文首页](README.md) · [评测记录](benchmarks/ironclad/README.md) · [Windows 实战](docs/windows.md#steam)

请在项目根目录执行命令。默认任务是在 CPU 上模拟《杀戮尖塔》一代的铁甲战士三幕对局，无需游戏本体、Steam、API 密钥、GPU 或服务器。先看任务目标，再选择入口。

## 从下载开始

[网页一键复制](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#agent) · [在 README 复制两段提示词](README.md#ai-setup)。第一段负责 CPU 模拟。只有用户明确需要配置 Steam 实战，才使用第二段。仅有聊天能力时，告知无法直接操作用户电脑，并给出具体命令。

1. 确认系统、处理器架构和本地权限。从[最新稳定版](https://github.com/ahzyang/SpireNet-STS1/releases/latest)确定本次使用的标签。复用已核验的同版环境，或选择无空格、可写的新目录，保留旧环境与结果。
2. Windows x64 下载同一标签的 `SpireNet-Windows-x64.zip` 和 `SHA256SUMS.txt`，将 `(Get-FileHash .\SpireNet-Windows-x64.zip -Algorithm SHA256).Hash` 与清单中**完整文件名匹配**的那一行比对。条目缺失、重复或摘要不一致时停止。通过后完整解压，进入含 `SpireNet.cmd` 和 `REVISION.txt` 的目录。Linux x86-64 解压该标签的源码或克隆该标签。
3. 依赖只装入项目环境。若需准备便携 uv，仅为当前进程临时添加其目录到 PATH。缺系统组件时说明情况，不擅自改全局环境。其他平台提供[浏览器复盘](https://ahzyang.github.io/SpireNet-STS1/?lang=zh#run)。
4. 按下方对应平台的命令执行。检查退出码和 JSON，实际读取 `results/demo/` 下 `episode` 指向的文件，核对种子及模型。报告安装路径、版本、状态、楼层、决策数和记录路径，并给出 `--seed random` 的复用命令。

CPU 模拟没有游戏画面。仅 [Windows 实战](docs/windows.md#steam)需要完整 Steam 游戏和两个创意工坊模组。输入菜单 `6` 可查看[快捷键演练](docs/windows.md#controls)，不会启动游戏。

## 只看结果或构建网页

- **核对公开结果**　执行 `python scripts/verify_results.py`。Python 3.10 及以上的标准库即可。脚本从逐局记录重新统计结果，不加载模型。
- **生成中英双语展示页**　执行 `python scripts/build_showcase.py`，打开 `build/site/index.html`。数据和图像均内嵌。网页源文件在 `showcase/` 和 `docs/assets/`，可用 `?lang=en#run` 或 `?lang=zh#compare` 直达指定语言和位置。
- **实际运行策略**　使用下面的非交互流程。首次安装需要联网，之后复用项目虚拟环境和已校验的模型。若环境、原生组件和所需文件均已就绪，可跳过安装。

## 非交互运行

Windows x64 准备 uv 或 Python 3.12。在 PowerShell 中执行下列命令。双击 `SpireNet.cmd` 会进入交互菜单，自动化时请带参数。

```powershell
.\setup-windows.cmd --no-pause
if ($LASTEXITCODE -ne 0) { throw "安装失败" }
.\SpireNet.cmd --asc 10 --seed 62000000 --json
```

Linux x86-64 准备 g++、OpenMP 和 uv，或带开发头文件和 venv 的 Python 3.10。

```bash
bash setup-linux.sh && .venv/bin/python scripts/play.py --asc 10 --seed 62000000 --json
```

Linux 演示安装器使用 CPU 版 PyTorch。训练时另建匹配 GPU 的环境。下文涉及模型的 `python` 均指 Linux 的 `.venv/bin/python` 或 Windows 的 `.\.venv\Scripts\python.exe`。

## 读取输出

交互菜单输入 `5` 切换语言。命令行追加 `--lang en` 可显示英文模拟摘要。JSON 字段保持不变。

`python scripts/play.py --json` 成功时在标准输出写入一个 JSON 对象。仅在退出码为 0 时解析，出错则读取标准错误。失败的对局也能正常结束。

| 字段 | 含义 |
|---|---|
| `status` | `won` 通关，`lost` 未通关，`truncated` 触及上限 |
| `samples`、`asc`、`seed` | 权重训练步数、进阶等级、十进制种子 |
| `floor`、`decisions`、`hp` | 到达楼层、决策次数、剩余生命值 |
| `episode` | 相对项目根目录的 UTF-8 JSON 文件名。每次运行独立保存，读取 `path`、`actions`、`card_offers`、`sha256` 查看过程 |

## 其他任务

- **换模型**　追加 `--steps 4000093568 --download` 可下载缺失的 40 亿步模型。省略 `--download` 时只读本地文件。对照[清单](config/releases.json)核对文件名、大小和 SHA-256。摘要出错时先检查本地文件。
- **批量评测**　执行 `python -m spire1.evaluate downloads/policy-3800085888.pt --panel course --asc 10 --greedy --n 8 --out results/agent-a10`。为每次评测选择新目录，报告角色、难度、目标、种子段、决策方式、样本量与截断数。[完整评测方法](benchmarks/ironclad/README.md)
- **续训**　38、39、40 亿步的权重仅供推理。用户要求训练时，运行 `python scripts/download.py --kind resume` 下载 `resume-452535040.pt`，按[续训指南](TEAM_GUIDE.md)使用新任务名。GPU 入口用于已分配的 Linux 设备。
- **实战**　仅在用户要求时使用 `--watch` 启动独立 Steam 副本。Windows 上可先执行 `python scripts/bootstrap.py --bridge`，再执行 `python scripts/play.py --protocol --seed 277343935992060`，离线核对指令，全程不启动游戏。实战中按 F5 暂停会等待人操作，勿把它当成卡死。[安装与快捷键](docs/windows.md#steam)

## 修改和验证

模型和训练代码在 `spire1/`，入口和数据核对工具在 `scripts/`。相关改动后运行 `python -m unittest discover -s tests -q` 和 `python scripts/verify_results.py`。部分测试依赖 Linux、游戏副本或外部参考权重。请勿提交游戏文件、原始实战轨迹、个人路径、密钥和存档。模型文件放在 GitHub Releases。
