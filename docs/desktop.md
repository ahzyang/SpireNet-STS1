# Steam 实机演示

[English](desktop.en.md) · [项目首页](https://github.com/ahzyang/SpireNet-STS1) · [下载](https://github.com/ahzyang/SpireNet-STS1/releases/tag/plus3-5440-20261230)

**下载前先看**　实机需要自己安装 Steam 正版《杀戮尖塔 1》、[ModTheSpire](https://steamcommunity.com/sharedfiles/filedetails/?id=1605060445) 和 [BaseMod](https://steamcommunity.com/sharedfiles/filedetails/?id=1605833019)。启动一次原版后退出，保持 Steam 已登录。请保留个人存档，勿把它移进演示目录。没有游戏也可以[看公开对局](https://ahzyang.github.io/SpireNet-STS1/?lang=zh)或用首页的 CPU 包。

## Windows x64 · v1.3.1

[完整包](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-Windows-x64-v1.3.1.zip)内含中文界面、运行环境、4M 教师和 19M Ctrl 学生（1,082,298,368 步）。要试 **Plus3 终档**，请用 [CPU 命令或独立观战版](https://github.com/ahzyang/SpireNet-STS1/blob/main/docs/plus3.md)。请勿替换实机包内层文件。

1. 解压外层 ZIP 到新的可写目录。保留 `程序` 里的两个 ZIP。先开 `换机检查.exe`，五项通过再关闭检查器。
2. 打开 `演示中心.exe`，选教师或学生，点“启动 AI 实战”。也可用 `一键实战.exe`。展示用默认种子 `Q1MLQL`（十进制 `1315517371`）经过挑选，单局胜负不能推断胜率。
3. 在“设置”输入游戏种子或十进制编号，两栏自动换算。结算页的种子即使全是数字也填左栏，日志中的编号填右栏。双模型离线对照用同一种子。
4. 开场会停在四项奖励前。在游戏窗口按 F5 或点击“开始演示”，不要手动选择。战后会短暂停留，结算明细保留到手动关闭。`运行记录` 中分别保存教师与学生记录。

| 游戏窗口 | 操作 |
|---|---|
| F1–F4 / F8 | 直达 1–4 倍 / 20 倍 |
| − / = 或小键盘 − / + | 在 1–20 倍间逐档调整，默认 3 倍 |
| F5 / F6 | 开始、暂停或继续 / 单步决策 |
| F7 | 切换奖励选牌时自动暂停 |

笔记本可能需要 Fn。若快捷键无响应，请先聚焦游戏窗口。v1.3.1 改善了最大化窗口下受击时画面缩小和高速略过战后奖励的问题。此前更新还修正了临时零费卡的能量处理，加入模型选择、自定义种子与保留结算。公开包省去了课程幻灯片和讲稿，可忽略课件入口。

**老用户**　[补丁](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-Patch-v1.3.1.zip)仅供已有 Windows 实机试用包 v1.0.0 至 v1.3.0 使用。退出程序，备份原目录，按 `0 更新必读.txt` 替换五个同名文件并重跑检查。CMD 版与独立观战版请下载各自的完整包。

## Apple 芯片 Mac · v1.0.0 预览

[预览包](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-macOS-arm64-preview-v1.0.0.zip)仅含 4M 教师。需要 macOS 14 以上、约 1.5 GB 可用空间，游戏自带的 Java 可能需要 Rosetta。请直接在 Mac 上用归档实用工具解压，准备游戏与工坊模组后打开 `SpireNet 一键实战.app`。应用为交叉构建，仅有临时签名，未经 Apple 公证，也未经真实 Mac 实机验证。遵循设备安全提示，不要关闭系统安全保护。

**验证范围**　Windows 开发机此前用默认种子在 A10 分别完成了两个模型的三幕实战。本次公开打包核对程序与资源完整性，未重跑 Steam。遇到问题请提供系统版本、最后一步和隐去个人路径的错误信息。

[Windows 与 Mac 源码](../desktop/README.md) · [WPF 编译包](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-source.zip)
