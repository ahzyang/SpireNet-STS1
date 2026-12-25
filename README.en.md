> **Current experiment · 19M counterfactual action ranking**  [Teammate instructions](TEAMMATE_CF19.md) · [12-hour protocol](CF19.md). Use only cf19.py for this study. Entries below are historical.

> **Previous experiment · 19M policy lag**  [Teammate instructions](TEAMMATE_LAG19.md) · [12-hour protocol](LAG19.md). Entries below are historical.

> **Previous branch · Three-arm 19M comparison** [Teammate handoff](TEAMMATE_VALUE19.md) · [12-hour AMD protocol](TRIPLE19.md) · [Offline diagnostics](benchmarks/value19/README.md). Use triple19.py. The following entries describe earlier experiments.

> **AMD 1B Plus**  See [Plan A](PLAN_A.md) and [teammate handoff](TEAMMATE_PLAN_A.md) for staged runs with plan19.py. It invokes plus19.py for [migration and training](PLUS19.md). The 633M instructions below are for legacy models only.

> **Training branch · 19M A10**  [Resume from 633,487,360 steps](TRAINING19.md) · [Release assets](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s49-19m-633487360). Use Python 3.12 and `python setup19.py` in a fresh checkout of this branch. Then run `.venv19/bin/python training19.py train --gpu 0 --updates 2` on Linux or `.\.venv19\Scripts\python.exe training19.py train --gpu 0 --updates 2` on Windows, replacing 0 with the assigned physical GPU. For continuous training omit `--updates 2` and run `training19.py watch` separately with the same interpreter. The 4M instructions below are for the original demo.

[![SpireNet · Ironclad](docs/assets/spire.png)](https://ahzyang.github.io/SpireNet-STS1/?lang=en)

# SpireNet-STS1 · Slay the Spire AI

> **You can use SpireNet without the game.** The browser replay, CPU simulation (option 1) and results audit (option 2) need neither the game nor Steam. Simulation produces a text summary and a file.
>
> **Want to see the agent play in a game window?** Only Windows live playback (3 → 4) requires your own full Steam installation of Slay the Spire 1 V2.3.4, ModTheSpire and BaseMod. Downloads exclude the game and mods. [Prerequisites and controls](docs/windows.en.md#steam)

**[Copy the AI setup prompt](https://ahzyang.github.io/SpireNet-STS1/?lang=en#agent) · [Interactive results](https://ahzyang.github.io/SpireNet-STS1/?lang=en) · [Manual setup](#quickstart) · [Agent guide](AGENTS.md) · [中文](README.md)**

One 4.26M-parameter Transformer plays the Ironclad in the **original Slay the Spire**. It picks routes, handles events, shops and campfires, drafts cards and plays combat. The default demo uses a local CPU. No Steam installation, API key or GPU is needed for simulation.

Download a 17 MB policy, [inspect paired seeds](https://ahzyang.github.io/SpireNet-STS1/?lang=en#compare), [export moves](benchmarks/ironclad/README.en.md) or [resume PPO training from an earlier checkpoint](TEAM_GUIDE.en.md). After checkpoint selection, the policy won **109 of 128** three-act A10 simulations on a separate set of seeds.

<a id="ai-setup"></a>

## Set up with an AI assistant

**[Open the setup page](https://ahzyang.github.io/SpireNet-STS1/?lang=en#agent)**, click **Copy setup prompt** and paste it into an agent with internet, local file and terminal access. A chat-only assistant can walk you through the steps. Setup needs internet. Simulation needs no game, GPU or API key.

<details>
<summary><b>Copy on GitHub</b> · Download, prepare the environment and verify one run</summary>

<!-- prompt:setup -->
```text
Install https://github.com/ahzyang/SpireNet-STS1 on my computer and run one CPU simulation. No game is required. Check my OS, architecture, writable location and existing environment. If you lack access to my local terminal, say so and give me commands instead of claiming success.
1. Resolve the latest stable tag at https://github.com/ahzyang/SpireNet-STS1/releases/latest. Use a fresh path without spaces. Keep old environments, models and results intact. Reuse a verified working installation of the same version if available. Read AGENTS.md for that version.
2. On Windows x64 download SpireNet-Windows-x64.zip and SHA256SUMS.txt from that same release. Match the ZIP's SHA-256 before extracting all files. Check for uv or 64-bit Python 3.12. From the folder containing SpireNet.cmd run .\setup-windows.cmd --no-pause then .\SpireNet.cmd --asc 10 --seed 62000000 --json.
3. On Linux x86-64 use that tag's source archive. Check for g++, OpenMP and either uv or Python 3.10 with development headers and venv. From the root run bash setup-linux.sh then .venv/bin/python scripts/play.py --asc 10 --seed 62000000 --json. On other systems explain the limits and link to https://ahzyang.github.io/SpireNet-STS1/?lang=en instead.
4. Follow only the matching platform steps. Use the project .venv for dependencies. If needed, get a project-local copy of uv from its official source. Leave global settings and Steam alone. Do not train. Stop and explain failed checks, command errors or any need for administrator access.
5. Parse JSON only on success and verify the file named by episode is readable. Report version, install folder, status, floor, decisions, record path and the command to run another random seed. A loss is valid. Flag truncated runs.
```

</details>

<details>
<summary><b>Optional follow-up</b> · Configure the game after a successful simulation</summary>

<!-- prompt:steam -->
```text
I have run a CPU simulation of https://github.com/ahzyang/SpireNet-STS1 on Windows x64. Follow docs/windows.en.md in my existing project to set up optional Steam playback without launching the game. If you lack access to my local terminal, give me steps.
Check that the project and Python paths have no spaces. Verify that the full Steam version of Slay the Spire 1 V2.3.4, ModTheSpire and BaseMod are installed in the same library. Report missing items or ask for the steamapps path if needed. Do not buy or download the game, subscribe to mods, or change my original game or saves. Preserve any existing sandbox or conflicting configuration and explain what you found.
Once ready, from the project root run .\.venv\Scripts\python.exe scripts/bootstrap.py --bridge --game --steamapps "full path to steamapps" with the actual path to create a separate test copy. On success run .\SpireNet.cmd --protocol --seed 277343935992060 --asc 10 to check offline commands. Stop on error. Report the result and configuration path. Explain menu option 4 and F1 through F7. An offline check does not establish that the live game works.
```

</details>

After verification, `episode` points to your new run record. See [Steam setup](docs/windows.en.md#steam), [the keyboard walkthrough](docs/windows.en.md#controls) and [the full agent guide](AGENTS.md).

<a id="quickstart"></a>

## Try one run

[Download and extract the ZIP](https://github.com/ahzyang/SpireNet-STS1/archive/refs/tags/ironclad-4m-20261220.1.zip) or clone the repository. Run the following from the project root. Setup needs network access to install pinned dependencies, compile the simulator and verify the policy.

**Windows x64** with [uv](https://docs.astral.sh/uv/getting-started/installation/) or CPython 3.12. The [Windows bundle](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220.1/SpireNet-Windows-x64.zip) includes the compiled simulator and featured policy, so only the Python environment needs setup. Double-click `SpireNet.cmd` for the Chinese menu, or use PowerShell for a non-interactive run.

```powershell
.\setup-windows.cmd --no-pause
.\SpireNet.cmd --asc 10 --seed 62000000 --json
```

**Linux x86-64** with g++, OpenMP and either uv or CPython 3.10 with development headers and venv.

```bash
bash setup-linux.sh
.venv/bin/python scripts/play.py --asc 10 --seed 62000000 --json
```

The JSON field `episode` points to the route, card choices and action history in `results/demo/`. Use `--seed random` for another game. Exit code 0 means the simulation finished. The `status` field reports `won`, `lost` or `truncated`.

To use the interactive Windows menu, double-click `SpireNet.cmd` and enter `5` to switch to English. Press `6` for the keyboard walkthrough. For optional Steam playback, choose 3 to set up a separate copy, then 4 to play. With the game focused, F1–F4 change speed, F5 pauses or resumes, F6 advances a single command and F7 toggles a pause at card rewards. The game overlay uses Simplified Chinese. [Windows setup and troubleshooting](docs/windows.en.md)

## Results and limits

| Training steps | A0 wins | A10 wins | Mean floor on A10 |
|---:|---:|---:|---:|
| [3,800,085,888](benchmarks/ironclad/3800085888.json) | 487 / 512 | **442 / 512 (86.33%)** | 48.56 |
| [3,900,011,904](benchmarks/ironclad/3900011904.json) | 481 / 512 | 435 / 512 (84.96%) | 47.89 |
| [4,000,093,568](benchmarks/ironclad/4000093568.json) | 489 / 512 | 441 / 512 (86.13%) | 48.38 |

Same training run, greedy actions, Acts I–III, no Heart, 4,096 decisions per game. These are simulator results. Seeds 62,000,000–62,000,511 were used during development and checkpoint selection. On a [separate block of 128 A10 seeds](benchmarks/ironclad/recheck-a10.json), the featured policy won 109 games (85.16%). Use `python scripts/verify_results.py` to audit the published rows with the standard library.

The three new checkpoints are inference policies. For the previous resumable checkpoint, use the project interpreter and a fresh run name.

```bash
python scripts/download.py --kind resume
python scripts/continue_run.py downloads/resume-452535040.pt --run smoke --updates 1
```

The optional [Windows Steam bridge](docs/windows.en.md#steam) requires your own Steam copy of V2.3.4, ModTheSpire and BaseMod. It uses a private sandbox. The [interactive page](https://ahzyang.github.io/SpireNet-STS1/?lang=en#run) includes one recorded game. It does not launch Steam.

## How it works

[The simulator](spire1/env.py) supplies 1,761 observable values and a 146-action legality mask. The [entity encoder](spire1/structured.py) and [Transformer](spire1/model.py) score actions with one network. Benchmark games use greedy selection without tree search. Training uses [PPO and EMA](spire1/train.py), a [curriculum](spire1/course.py) and [asynchronous sampling](spire1/async_pair.py). The 4M policy has 4,262,070 parameters. Experimental 19M student code is separate. The [Steam bridge](scripts/live.py) stops on a mismatch in checked run or combat fields.

See the [evaluation protocol](benchmarks/ironclad/README.en.md), [early 452M experiment](docs/async-452m.en.md) and [release manifest](config/releases.json). The three featured policies exclude optimizer state. Use `python scripts/download.py --kind policy --steps 4000093568` for the 4.0B comparison.

This independent project adapts modules from [SpireNet for the sequel](https://github.com/YuuLuo/spirenet) and trains a new policy on [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed). See [attribution](NOTICE.en.md), [training notes](TEAM_GUIDE.en.md) and the [survey of other agents](docs/related.en.md).
