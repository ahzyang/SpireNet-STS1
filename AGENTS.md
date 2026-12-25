> **Current experiment · 19M counterfactual action ranking**  [Teammate instructions](TEAMMATE_CF19.md) · [12-hour protocol](CF19.md). Use only cf19.py for this study. Entries below are historical.

> **Previous experiment · 19M policy lag**  [Teammate instructions](TEAMMATE_LAG19.md) · [12-hour protocol](LAG19.md). Entries below are historical.

> **Previous branch · Three-arm 19M comparison** See [handoff](TEAMMATE_VALUE19.md) and [12-hour protocol](TRIPLE19.md). Use triple19.py from the existing AMD project as described there when authorized to train. The following entries are historical.

> **19M A10 · Plus 12 小时与四模型评测**　[评审入口与数据](benchmarks/amd19-plus1/README.md) · [队友评审提示词](benchmarks/amd19-plus1/REVIEW.md) · [权重、断点和轨迹](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-plus1-1134440448)　训练已暂停。以下启动命令仅供后续明确安排训练时参考。

> **AMD 1B Plus**  Use [Plan A](PLAN_A.md) and [teammate handoff](TEAMMATE_PLAN_A.md) for staged runs with plan19.py. It invokes plus19.py for [migration and training](PLUS19.md). The 633M instructions below are for legacy models only.

> **Training branch · 19M A10**  [Resume from 633,487,360 steps](TRAINING19.md) · [Release assets](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s49-19m-633487360). Use Python 3.12 and `python setup19.py` in a fresh checkout of this branch. Then run `.venv19/bin/python training19.py train --gpu 0 --updates 2` on Linux or `.\.venv19\Scripts\python.exe training19.py train --gpu 0 --updates 2` on Windows, replacing 0 with the assigned physical GPU. For continuous training omit `--updates 2` and run `training19.py watch` separately with the same interpreter. The 4M instructions below are for the original demo.

# SpireNet-STS1 for automation

[简体中文](AGENTS.zh-CN.md)

Run commands from the repository root. The default task is a local CPU simulation of the Ironclad in Slay the Spire 1. No API keys, game installation, Steam, GPU allocation or server access are needed.

## Before downloading

[Copy the setup prompt](https://ahzyang.github.io/SpireNet-STS1/?lang=en#agent) or [open both prompts in the README](README.en.md#ai-setup). The first runs a CPU simulation. Only use the second when the user asks to configure Steam playback. A chat-only assistant should give instructions and disclose that it cannot install anything locally.

1. Check OS, architecture and access to the user's machine. [Resolve one stable release](https://github.com/ahzyang/SpireNet-STS1/releases/latest) for the entire install. Keep previous files intact. If the version is already installed and verified, reuse it. Otherwise choose a new writable directory without spaces.
2. On Windows x64 download `SpireNet-Windows-x64.zip` and `SHA256SUMS.txt` from that tag. Compare `(Get-FileHash .\SpireNet-Windows-x64.zip -Algorithm SHA256).Hash` with the **exact ZIP filename** in the manifest. Stop if the entry is missing, duplicated or mismatched. Extract and enter the folder with `SpireNet.cmd` and `REVISION.txt`. On Linux x86-64 extract that tag's source or clone that tag.
3. Keep dependencies in the project environment. If a local uv executable is needed, put its directory on PATH for this process only. Report missing system tools before system-wide changes. On unsupported platforms offer the [browser replay](https://ahzyang.github.io/SpireNet-STS1/?lang=en#run).
4. Run the matching commands below. Check exit codes, parse the result, then open the new `episode` under `results/demo/`. Check the seed and policy against the request. Report the installation path, version, status, floor, decisions and file path. Give a repeat command with `--seed random`.

The CPU run has no game window. The optional [Windows game mode](docs/windows.en.md#steam) requires the full Steam game and two Workshop mods. Option 6 shows a [keyboard walkthrough](docs/windows.en.md#controls) without opening the game.

## Pick the smallest entry point

- **Inspect results only** with `python scripts/verify_results.py`. Python 3.10+ standard library is sufficient. This recomputes aggregate metrics from the published rows without loading any model.
- **Build the static viewer** with `python scripts/build_showcase.py`. Open `build/site/index.html` locally. Use `?lang=en#run` or `?lang=zh#compare` to select the language and section. All chart data and art are embedded. Edit `showcase/` and `docs/assets/` to change the source.
- **Run a model** using the non-interactive commands below. Initial setup needs network access. Reuse the project virtual environment on subsequent calls. Skip setup if a compatible build and the requested file are already present.

Windows x64 with uv or Python 3.12, in PowerShell

```powershell
.\setup-windows.cmd --no-pause
if ($LASTEXITCODE -ne 0) { throw "Setup failed" }
.\SpireNet.cmd --asc 10 --seed 62000000 --json
```

Linux x86-64 with g++, OpenMP and uv or Python 3.10 with development headers and venv

```bash
bash setup-linux.sh && .venv/bin/python scripts/play.py --asc 10 --seed 62000000 --json
```

The Linux installer selects CPU PyTorch. Use a separate checkout for a GPU training environment. For direct CLI calls below, `python` means `.venv/bin/python` on Linux or `.\.venv\Scripts\python.exe` on Windows.

## Machine-readable output

Use `--lang en` for an English text summary or enter `5` in the Windows menu to switch languages. `python scripts/play.py --json` prints a single JSON object to stdout. Parse it only on exit code 0. Keys are `status` (won, lost, truncated), `samples` (training steps), `asc`, `seed`, `floor`, `decisions`, `hp` and `episode` (UTF-8 JSON path relative to the root). Inspect `path`, `actions`, `card_offers` and `sha256` inside that file. Each simulation gets a fresh filename. On error, read stderr. A loss is a valid completed simulation.

- For another policy add `--steps 4000093568 --download`. This permits downloading a missing model. Without `--download` the demo stays offline. The versioned [manifest](config/releases.json) contains asset names, byte sizes and SHA-256 values. A corrupt existing file is never silently replaced.
- For batch evaluation use `python -m spire1.evaluate downloads/policy-3800085888.pt --panel course --asc 10 --greedy --n 8 --out results/agent-a10`. Choose a fresh output directory to keep prior results. Report the mode, seed block, sample count and truncations. [Protocol and full panels](benchmarks/ironclad/README.en.md).
- The published 3.8B, 3.9B and 4.0B policies are inference exports. For an explicitly requested training run, `python scripts/download.py --kind resume` selects `resume-452535040.pt`. Follow [TEAM_GUIDE.en.md](TEAM_GUIDE.en.md) and use a new run name. The GPU runner expects assigned Linux devices.
- Steam playback is optional and user-initiated. F5 can intentionally pause playback until human input. Only `--watch` in the demo CLI launches a game. For a Windows protocol check without opening the game, install the bridge with `python scripts/bootstrap.py --bridge` and use `python scripts/play.py --protocol --seed 277343935992060`. [Windows instructions](docs/windows.en.md#steam).

## Changes and verification

The model and training code live in `spire1/`. Entry points and data verification live in `scripts/`. Run `python -m unittest discover -s tests -q` and `python scripts/verify_results.py` after relevant changes. Some tests need Linux, an optional Steam sandbox or reference assets. Keep private game files, raw traces, local paths and credentials out of commits. Model files belong in GitHub Releases.
