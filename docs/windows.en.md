# Windows setup and live playback

This guide covers the CMD package. For the separate desktop apps and 20× controls see [Windows v1.3.1 and the Mac preview](desktop.en.md). To run the final Plus3 choose **1 → 4** or run `.\SpireNet.cmd --steps 5440000000 --asc 10 --seed 62000000 --json`. [Model and data](plus3.en.md).

**Before you download** · Use the [browser replay](https://ahzyang.github.io/SpireNet-STS1/?lang=en#run), CPU simulation or results audit without owning the game. Only live playback requires your full Steam installation of Slay the Spire 1 V2.3.4, ModTheSpire and BaseMod. Downloads exclude the game and mods.

[Copy the setup prompt](https://ahzyang.github.io/SpireNet-STS1/?lang=en#agent) · [Read both prompts](../README.en.md#ai-setup) · [Steam prerequisites](#steam) · [F1–F7 walkthrough](#controls)

[中文](windows.md) · [Overview](../README.en.md) · [Release](https://github.com/ahzyang/SpireNet-STS1/releases/tag/plus3-5440-20261230) · [Benchmark protocol](../benchmarks/ironclad/README.en.md)

## First run

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) or 64-bit CPython 3.12 on Windows x64. Extract the [Windows bundle](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Windows-x64.zip) into a new folder such as `D:\SpireNet`. Open the folder that contains `SpireNet.cmd`, `scripts` and `config`. For a browser-only tour, open the included `SpireNet-explorer.html` and choose English.

Double-click `SpireNet.cmd`. On first run, `setup-windows.cmd` creates `.venv`, installs pinned NumPy, PyTorch and pybind11 with uv or pip, audits the published scores and checks the featured policy. Internet access is required for setup. The quick bundle includes three native components, the 3.8B teacher policy and the 5.44B Plus3 policy. Source distributions also need the pinned simulator, build inputs and portable compiler (about 191 MB for the compiler archive). As each file compiles, its name appears in the terminal.

Compare `Get-FileHash .\SpireNet-Windows-x64.zip -Algorithm SHA256` with `SHA256SUMS.txt` from the same release. `BUNDLE-SHA256.txt` in the extracted folder lists the extra components. `REVISION.txt` identifies the source commit.

| Option | Action | Result |
|---|---|---|
| 5 | Switch the current menu between Chinese and English. | Enter 5 once for English. The Steam overlay is in Chinese. |
| 1 | Simulate one run. Models 1–3 are the 4M checkpoints. Pick 4 for final Plus3, 5 for R12 or 6 for Plus3 archive 44. Enter `17` or `A17` for Ascension 17. | Uses a random seed, downloads the selected policy if absent and writes to `results/demo/`. |
| 2 | Audit the published results. | To bypass setup, run `python scripts/verify_results.py` with Python 3.10 or newer. |
| 3 | Configure optional Steam playback. | Reads your Steam library and builds `steam/sandbox/`. |
| 4 | Watch the agent in Steam. | Complete option 3 first. Select a policy, ascension and initial speed. |
| 6 | Show the [keyboard walkthrough](#controls). | Return to the menu without running a game. |
| 0 | Exit. | No run starts. |

### What should I see?

- **CPU simulation** · Press Enter three times at the main menu, policy and ascension prompts. The 3.8B model runs a random A10 game. The terminal shows events, HP and card picks, then a result and file path. Open the JSON under `results/demo/` for `path`, `card_offers` and `actions`. There is no game window. A loss still produces a valid record.
- **Browser replay** · Open `SpireNet-explorer.html` without installing Python. In Compare, select A0 or A10 and a square. Use arrow keys to move between seeds or choose **Next difference**. In Replay, drag the slider, select an HP point or jump to a boss. Switching languages preserves your selection. This viewer shows the bundled examples only.
- **Live playback** · Follow [Steam setup](#steam). The launcher handles one task per invocation. Open `SpireNet.cmd` again after option 3 to choose 4. Have the agent set up the separate copy with the optional second prompt only if you own the game.

## PowerShell and automation

Run these commands from the project root. With arguments the launcher runs without waiting for input. A nonzero exit code indicates an error.

```powershell
.\setup-windows.cmd --no-pause
.\SpireNet.cmd --seed 62000000 --asc 10 --lang en
.\SpireNet.cmd --seed random --asc 17 --json
.\SpireNet.cmd --steps 4000093568 --download --asc 0 --seed 62000001 --json
.\SpireNet.cmd --help
```

`--seed` accepts a decimal integer from 1 through 281474976710655 or `random`. The CLI default is 62000000. `--download` permits a missing policy to be fetched. `--json` is for simulation. Read the single JSON object on success. `status` is `won`, `lost` or `truncated` and `episode` points to a fresh file for each run. See the [agent guide](../AGENTS.md).

### Check the command protocol offline

The first command needs the network once to fetch the pinned toolkit. The second checks the conversion from policy decisions to game commands between two local simulators. It works without Steam.

```powershell
.\.venv\Scripts\python.exe scripts/bootstrap.py --bridge
.\SpireNet.cmd --protocol --seed 277343935992060 --asc 10
```

The reference run with seed `3I5MLEF4R0` took 836 decisions and 894 commands. Check weights, hashes and dependency versions if your result differs. The output is saved in `results/offline-*.json`. Report protocol checks separately from greedy benchmark games.

<a id="steam"></a>

## Steam playback

1. Install Slay the Spire 1 V2.3.4, [ModTheSpire](https://steamcommunity.com/sharedfiles/filedetails/?id=1605060445) and [BaseMod](https://steamcommunity.com/sharedfiles/filedetails/?id=1605833019) in the same Steam library. Setup checks the versions.
2. Keep spaces out of the project and interpreter paths. CommunicationMod splits the command on whitespace. The Steam library path may contain spaces.
3. Choose 3. Press Enter for `C:\Program Files (x86)\Steam\steamapps` or supply the folder ending in `steamapps`. The first command below is an alternative. It fetches pinned CommunicationMod and ECJ and creates a private game copy, recorder and test profile.
4. Leave Steam running, close the ordinary game and choose 4, or run the second command. The defaults are A10 and 3× speed. The test window closes at the end.

```powershell
.\.venv\Scripts\python.exe scripts/bootstrap.py --bridge --game --steamapps "D:\SteamLibrary\steamapps"
.\SpireNet.cmd --watch --seed random --asc 10 --speed 3
```

<a id="controls"></a>

### Controls

Focus the game window. It starts with a 1600 × 900 canvas, adjusts frame pacing to refresh rate and load, and remembers size and position in `results/4M-window.properties`. Drag the border or double-click the title bar. The agent uses a separate pointer.

| Key | Action |
|---|---|
| F1 to F4 | Choose target speed from 1× through 4×. Rendering, inference and communication affect actual speed. |
| F5 | Pause or resume. When a command is pending you can inspect the next move. |
| F6 | Advance one command and pause after the reply. This may be a target selection or confirmation. |
| F7 | Toggle automatic pauses at card rewards. Press F5 to continue. |

#### Try it at the next card reward

1. Start option 4 and wait for gameplay. Focus the game by clicking its title bar. Press **F1** to slow down. Press **F7** once to turn on automatic pauses. The title shows `选牌暂停开`. It starts off each run.
2. At the next card reward screen, wait for `已暂停`. The title bar and terminal show `AI 下一步` when the next command is ready. Read the planned pick or skip. This mode is for observation. Leave the choice to the AI.
3. Tap **F6** once. The AI sends one command and pauses again after the reply. Press **F5** to resume. F7 stays on until toggled off. To finish without more stops, turn F7 off, resume with F5 if still paused and press **F3** for 3×.

**Keys unresponsive?** Use the focused game window during play. The browser, terminal and title screen do not take these shortcuts. Release each key between taps. Some keyboards require Fn. If the title is clipped, widen the window or read the terminal. The title and preview use Chinese. A pause waits for you and can lower the frame cap to 30 FPS. To reset the remembered position, close the demo and rename `results/4M-window.properties` to a fresh backup name.

When upgrading, extract into a new folder and repeat option 3. After a Git update with an existing sandbox, refresh the toolkit with `python scripts/bootstrap.py --bridge` in the project environment before option 4.

After 12 turns with no new low for enemy HP the live driver may sample an action to break a stall. It stops on a state mismatch and caps each fight at 100 turns and each run at 4,096 decisions. **The sandbox profile resets.** Keep saves outside `steam/sandbox/` and never link it to the original game. See `results/4M实战记录.csv` and `results/online-*.audit.json`. Incomplete audits are marked separately. Keep raw logs and configuration local.

## Troubleshooting

| Symptom | What to check |
|---|---|
| No Python 3.12 | Install uv and reopen the terminal, or verify `py -3.12 --version`. Extract to a fresh folder if an incompatible environment exists. |
| Download or hash error | Retry. Keep a copy of an incorrect file and move it aside for inspection. Place manual downloads under `downloads/` with unchanged names and rerun verification. See [models](../config/releases.json) and [sources](../config/sources.json). |
| Missing `sts_env` or `sts_replay.exe` | Run `.\setup-windows.cmd --no-pause --rebuild`. Use the project interpreter. Set `$env:JOBS = '1'` first if memory is low. |
| Steam library or version error | Check both `common\SlayTheSpire` and `workshop\content\646570`. See `vendor/toolkit/sts.config.json`. Configure a fresh directory when changing libraries. |
| A live run reports DIFF | Keep the log. Run `--protocol` with the same model and decimal seed. Share the version, seed, first mismatch and a redacted summary. Keep private files local. |
| No local setup available | Open the [online explorer](https://ahzyang.github.io/SpireNet-STS1/?lang=en) or download the [standalone HTML](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-explorer.html). |
