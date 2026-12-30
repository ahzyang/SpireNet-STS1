[![SpireNet · Ironclad](docs/assets/spire.png)](https://ahzyang.github.io/SpireNet-STS1/?lang=en)

# SpireNet-STS1 · Slay the Spire AI

> **You can use SpireNet without the game.** The browser replay, CPU simulation (option 1) and results audit (option 2) need neither the game nor Steam. Simulation produces a text summary and a file.
>
> **Live playback requires the game.** Install your own full Steam copy of Slay the Spire 1 V2.3.4, ModTheSpire and BaseMod first. See the [Windows app and Mac preview](docs/desktop.en.md) or [Windows CMD controls](docs/windows.en.md#steam).

**[Copy the AI setup prompt](https://ahzyang.github.io/SpireNet-STS1/?lang=en#agent) · [Interactive results](https://ahzyang.github.io/SpireNet-STS1/?lang=en) · [Manual setup](#quickstart) · [Agent guide](AGENTS.md) · [中文](README.md)**

## 19M Plus3 · 5.44 billion samples

**Watch the Ironclad play three acts locally.** [Explore 8,192 paired seeds](https://ahzyang.github.io/SpireNet-STS1/?lang=en#plus3) · [Get the final policy](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/policy-5440000000.pt) · [Training, ablations and verification](docs/plus3.en.md)

| Goal | Download and start | Game required |
|---|---|---|
| Watch without installing Python | [Standalone Windows viewer](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-a10-20261229/SpireNet-STS1-Plus3-Windows-x64.zip) · Open `SpireNet.exe` to compare the teacher, archive 44 and the final student | No |
| Run the latest policy or automate setup | [Windows CPU bundle](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Windows-x64.zip) · Choose **1 → 4** in `SpireNet.cmd`. Enter still selects the 4M teacher | No |
| Pause, step and adjust speed in the game | [Windows v1.3.1](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Live-Windows-x64-v1.3.1.zip) · [Controls and Mac preview](docs/desktop.en.md) · Windows includes 4M and 19M Ctrl | **Yes** |

**A10, three simulated acts** · On the same 8,192 fresh seeds the final Plus3 policy won **6,954 (84.888%)**, the 4M teacher 6,927 (84.558%) and the R12 student 6,575 (80.261%). Plus3 gained 4.626 percentage points over R12. It won 27 more runs than the teacher, with a 95% paired interval of −0.476 to +1.147 points. A lead over the teacher remains unconfirmed. Act IV and the Heart are excluded. [Per-seed data](benchmarks/plus3/paired.csv) · [Report](benchmarks/plus3/report.json)

### Lightweight teacher and previous runs

The 4,262,070-parameter teacher and the 19,687,465-parameter student handle routing, combat, shops and events on CPU without a GPU or API key. Their policy files are about 17 MB and 79 MB respectively.

For the 4M teacher, [inspect paired seeds](https://ahzyang.github.io/SpireNet-STS1/?lang=en#compare), [export moves](benchmarks/ironclad/README.en.md) or [resume PPO training from an earlier checkpoint](TEAM_GUIDE.en.md). After checkpoint selection, the policy won **109 of 128** three-act A10 simulations on a separate set of seeds.

<a id="ai-setup"></a>

## Set up with an AI assistant

**[Open the setup page](https://ahzyang.github.io/SpireNet-STS1/?lang=en#agent)**, click **Copy setup prompt** and paste it into an agent with internet, local file and terminal access. A chat-only assistant can walk you through the steps. Setup needs internet. Simulation needs no game, GPU or API key.

<details>
<summary><b>Copy on GitHub</b> · Download, prepare the environment and verify one run</summary>

<!-- prompt:setup -->
```text
Install https://github.com/ahzyang/SpireNet-STS1 on my computer and run one CPU simulation. No game is required. Check my OS, architecture, writable location and existing environment. If you lack access to my local terminal, say so and give me commands instead of claiming success.
1. Resolve the latest stable tag at https://github.com/ahzyang/SpireNet-STS1/releases/latest. Use a fresh path without spaces. Keep old environments, models and results intact. Reuse a verified working installation of the same version if available. Read AGENTS.md for that version.
2. On Windows x64 download SpireNet-Windows-x64.zip and SHA256SUMS.txt from that same release. Match the ZIP's SHA-256 before extracting all files. Check for uv or 64-bit Python 3.12. From the folder containing SpireNet.cmd run .\setup-windows.cmd --no-pause then .\SpireNet.cmd --steps 5440000000 --asc 10 --seed 62000000 --json.
3. On Linux x86-64 use that tag's source archive. Check for g++, OpenMP and either uv or Python 3.10 with development headers and venv. From the root run bash setup-linux.sh then .venv/bin/python scripts/play.py --steps 5440000000 --download --asc 10 --seed 62000000 --json. On other systems explain the limits and link to https://ahzyang.github.io/SpireNet-STS1/?lang=en instead.
4. Follow only the matching platform steps. Use the project .venv for dependencies. If needed, get a project-local copy of uv from its official source. Leave global settings and Steam alone. Do not train. Stop and explain failed checks, command errors or any need for administrator access.
5. Verify that samples equals 5440000000 after a successful Plus3 run. Parse JSON only on success and verify the file named by episode is readable. Report version, install folder, status, floor, decisions, record path and the command to run another random seed. A loss is valid. Flag truncated runs.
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

[Download and extract the ZIP](https://github.com/ahzyang/SpireNet-STS1/archive/refs/tags/plus3-5440-20261230.zip) or clone the repository. Run the following from the project root. Setup needs network access to install pinned dependencies, compile the simulator and verify the policy.

**Windows x64** with [uv](https://docs.astral.sh/uv/getting-started/installation/) or CPython 3.12. The [Windows bundle](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Windows-x64.zip) includes the compiled simulator, the teacher and the final Plus3 policy, so only the Python environment needs setup. Double-click `SpireNet.cmd` for the Chinese menu, or use PowerShell for a non-interactive run.

```powershell
.\setup-windows.cmd --no-pause
.\SpireNet.cmd --steps 5440000000 --asc 10 --seed 62000000 --json
```

**Linux x86-64** with g++, OpenMP and either uv or CPython 3.10 with development headers and venv.

```bash
bash setup-linux.sh
.venv/bin/python scripts/play.py --steps 5440000000 --download --asc 10 --seed 62000000 --json
```

The JSON field `episode` points to the route, card choices and action history in `results/demo/`. Use `--seed random` for another game. Exit code 0 means the simulation finished. The `status` field reports `won`, `lost` or `truncated`.

To use the interactive Windows menu, double-click `SpireNet.cmd` and enter `5` to switch to English. Press `6` for the keyboard walkthrough. For optional Steam playback, choose 3 to set up a separate copy, then 4 to play. With the game focused, F1–F4 change speed, F5 pauses or resumes, F6 advances a single command and F7 toggles a pause at card rewards. The game overlay uses Simplified Chinese. [Windows setup and troubleshooting](docs/windows.en.md)

## Previous 4M results and limits

| Training steps | A0 wins | A10 wins | Mean floor on A10 |
|---:|---:|---:|---:|
| [3,800,085,888](benchmarks/ironclad/3800085888.json) | 487 / 512 | **442 / 512 (86.33%)** | 48.56 |
| [3,900,011,904](benchmarks/ironclad/3900011904.json) | 481 / 512 | 435 / 512 (84.96%) | 47.89 |
| [4,000,093,568](benchmarks/ironclad/4000093568.json) | 489 / 512 | 441 / 512 (86.13%) | 48.38 |

Same training run, greedy actions, Acts I–III, no Heart, 4,096 decisions per game. These are simulator results. Seeds 62,000,000–62,000,511 were used during development and checkpoint selection. On a [separate block of 128 A10 seeds](benchmarks/ironclad/recheck-a10.json), the featured policy won 109 games (85.16%). Use `python scripts/verify_results.py` to audit the published rows with the standard library.

The three 4M exports above are inference policies. For [Plus3 training state](docs/plus3.en.md) specify `--steps 5440000000`. For the original S36 checkpoint, use the project interpreter and a fresh run name.

```bash
python scripts/download.py --kind resume
python scripts/continue_run.py downloads/resume-452535040.pt --run smoke --updates 1
```

The optional [Windows Steam bridge](docs/windows.en.md#steam) requires your own Steam copy of V2.3.4, ModTheSpire and BaseMod. It uses a private sandbox. The [interactive page](https://ahzyang.github.io/SpireNet-STS1/?lang=en#run) includes one recorded game. It does not launch Steam.

## How it works

[The simulator](spire1/env.py) supplies 1,761 observable values and a 146-action legality mask. The [entity encoder](spire1/structured.py) and [Transformer](spire1/model.py) score actions with one network. Benchmark games use greedy selection without tree search. Training uses [PPO and EMA](spire1/train.py), a [curriculum](spire1/course.py) and [asynchronous sampling](spire1/async_pair.py). The 4M policy has 4,262,070 parameters. Plus3 adds a [shared three-pass combat head](spire1/turn.py) and [additional action pathways](spire1/expand.py). The [Steam bridge](scripts/live.py) stops on a mismatch in checked run or combat fields.

See the [evaluation protocol](benchmarks/ironclad/README.en.md), [early 452M experiment](docs/async-452m.en.md) and [release manifest](config/releases.json). Only `resume-*.pt` files include optimizer state. Use `python scripts/download.py --kind policy --steps 4000093568` for the 4.0B comparison.

This independent project adapts modules from [SpireNet for the sequel](https://github.com/YuuLuo/spirenet) and trains a new policy on [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed). See [attribution](NOTICE.en.md), [training notes](TEAM_GUIDE.en.md) and the [survey of other agents](docs/related.en.md).
