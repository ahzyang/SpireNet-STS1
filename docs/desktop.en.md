# Steam desktop playback

[简体中文](desktop.md) · [Project](https://github.com/ahzyang/SpireNet-STS1) · [Downloads](https://github.com/ahzyang/SpireNet-STS1/releases/tag/plus3-5440-20261230)

**Before downloading** you need your own Steam installation of Slay the Spire 1, [ModTheSpire](https://steamcommunity.com/sharedfiles/filedetails/?id=1605060445) and [BaseMod](https://steamcommunity.com/sharedfiles/filedetails/?id=1605833019). Launch the base game once, exit and stay signed in to Steam. Keep personal saves outside the demo directory. Without the game, use the [browser explorer](https://ahzyang.github.io/SpireNet-STS1/?lang=en) or the CPU quick start.

## Windows x64 · v1.3.1

The [full desktop bundle](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-Windows-x64-v1.3.1.zip) has a Chinese interface, its own runtime, the 4M teacher and the 19M Ctrl student at 1,082,298,368 samples. For the **final Plus3** use [CPU inference or the standalone viewer](https://github.com/ahzyang/SpireNet-STS1/blob/main/docs/plus3.en.md). Keep the inner archives intact.

1. Extract the outer ZIP to a new writable folder. Leave both ZIPs under `程序` intact. Run `换机检查.exe` and close it after five checks pass.
2. Open `演示中心.exe`, select the teacher (教师) or student (学生), and click 启动 AI 实战. The direct launcher is `一键实战.exe`. The showcase seed `Q1MLQL` (decimal `1315517371`) was selected for demonstration. A single game does not estimate a win rate.
3. In 设置 enter the in-game seed on the left, even if entirely numeric, or its decimal log ID on the right. The fields convert automatically. The offline comparison runs both policies on the same seed.
4. At the opening rewards press F5 in the game or click 开始演示 to start. Leave selections to the AI. Combat rewards pause briefly for readability. The score stays visible until you close it. Separate model logs are in `运行记录`.

| In-game shortcut | Action |
|---|---|
| F1–F4 / F8 | Jump to 1–4× / 20× |
| − / = or keypad − / + | Step through 1–20×, starting at 3× |
| F5 / F6 | Start, pause or resume / advance a decision |
| F7 | Toggle automatic pauses at card rewards |

Focus the game window. Some keyboards require Fn. This build fixes scaling during hits in maximized windows and holds rewards longer at high speed. Previous updates added model selection, custom seeds, persistent results and a fix for temporarily free cards. Course slides and notes are omitted. You can ignore the presentation shortcut.

**Existing users** may apply the [patch](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-Patch-v1.3.1.zip) to Windows desktop trial v1.0.0 through v1.3.0 only. Close the apps, back up your folder, replace the three matching executables and two guides in its root and rerun the checker. CMD and standalone viewers use separate packages.

## Apple silicon · v1.0.0 preview

The [Mac preview](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-macOS-arm64-preview-v1.0.0.zip) has the 4M teacher only. Allow 1.5 GB on macOS 14 or newer. The game's Java may require Rosetta. Extract on the Mac with Archive Utility, install the game and Workshop mods, then open `SpireNet 一键实战.app`. This cross-build is ad hoc signed, unnotarized and untested on real Mac hardware. Follow device policy and keep system protections on.

**Validation** covers earlier three-act A10 runs of both policies on the Windows development PC with the showcase seed. This packaging pass checked file integrity without rerunning Steam. In bug reports include your OS, last successful step and error with private paths removed.

[Windows and Mac source](../desktop/README.en.md) · [WPF build archive](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-source.zip)
