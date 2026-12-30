# 19M Plus3 training and verification

[简体中文](plus3.md) · [Project](../README.en.md) · [8,192 paired runs and training curve](https://ahzyang.github.io/SpireNet-STS1/?lang=en#plus3) · [Checksums](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SHA256SUMS.txt)

## Try a run

No game is required. On Windows x64 extract the [standalone viewer](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-a10-20261229/SpireNet-STS1-Plus3-Windows-x64.zip) and select the final policy in `SpireNet.exe`. For JSON output or automation, follow the [quick start](../README.en.md#quickstart) and run this from the root with the project's Python interpreter.

```bash
python scripts/play.py --steps 5440000000 --download --asc 10 --seed 62000000 --json
```

The Windows CPU bundle includes both teacher and final student. Open `SpireNet.cmd`, choose 1, then pick model 4. Models 5 and 6 are R12 and archive 44. The `--download` flag allows fetching and verifying a missing file. Expect `samples` to be 5440000000. A loss is a valid result. For the game window see [Steam playback](desktop.en.md). That app includes a different 19M Ctrl student.

| Asset | Purpose | Parameters | Disk |
|---|---|---:|---:|
| [4M teacher](https://github.com/ahzyang/SpireNet-STS1/releases/download/ironclad-4m-20261220.1/policy-3800085888.pt) | 3,800,085,888 samples, lightweight default | 4,262,070 | 17 MB |
| [R12](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/policy-1442779136.pt) | 1,442,779,136 samples, early student | 19,446,902 | 78 MB |
| [Plus3 archive 44](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/policy-4598775808.pt) | 4,598,775,808 samples, ablations | 19,687,465 | 79 MB |
| [Final policy](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/policy-5440000000.pt) | 5,440,000,000 samples, EMA inference | 19,687,465 | 79 MB |
| [Full final checkpoint](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/resume-5440000000.pt) | Online network, EMA, AdamW, RNG and curriculum state | Same | 315 MB |

**Replay one row locally** · In the explorer, select a run, then copy the command under it. For example, `python scripts/play.py --steps 5440000000 --download --paired 2 --json` selects row 2, CSV id 1. The index starts at 1. Use `--steps 3800085888` for the teacher. The `seed_decimal` string preserves the full seed in JavaScript.

## Matched evaluation

The [paired CSV](../benchmarks/plus3/paired.csv) uses `new` for the final student, `old` for R12 and `teacher` for 4M. Each policy played once on each of 8,192 fresh seeds, for 24,576 simulations in total. The same engine, FP32 EMA inference, legal masks and greedy actions were used in blocks of 128. We measured Ironclad A10, Acts I–III. Runs capped at 4,096 decisions count as losses. This comparison excludes Act IV, the Heart and Steam win rates. A separate blind set remains unused.

| Policy | Wins | Caps | Win rate |
|---|---:|---:|---:|
| Final Plus3 | 6,954 | 15 | 84.888% |
| 4M teacher | 6,927 | 11 | 84.558% |
| R12 | 6,575 | 22 | 80.261% |

- **Against the teacher**, both won 6,369 and both lost 680. Only Plus3 won 585, only the teacher 558. This gives 27 more wins, a difference of +0.330 percentage points. The 95% paired interval is [−0.476, +1.147] points with Holm p = 0.4419. We cannot conclude that Plus3 wins more often.
- **Against R12**, Plus3 alone won 871 and R12 alone 492, for 379 additional wins. The difference is +4.626 points, 95% interval [+3.748, +5.505], adjusted p ≈ 1.33 × 10⁻²⁴. Architecture and training duration both changed, so this cannot isolate one component's effect.
- **Methods** include two-sided exact McNemar tests with Holm adjustment for the two primary comparisons and paired percentile intervals from 100,000 bootstrap replicates. [Protocol](../benchmarks/plus3/training/protocol.json) · [Full results](../benchmarks/plus3/report.json)

## From R12 to the exact endpoint

The student expanded at update 42,108 after 3,277,012,992 actual samples and trained for a further 2,162,987,008 samples. The eight-layer, width-384 backbone gained a [combat attention head](../spire1/turn.py) and [additional build and map choices](../spire1/expand.py). Three combat passes share parameters. The expansion adds 240,563 parameters over the 19M baseline. Training uses PPO, teacher guidance and EMA.

The [19 development checks](../benchmarks/plus3/training/curve.csv) reused the same 2,048 seeds. Archive 44 won 1,748 and archive 72 won 1,731. The endpoint was set by actual sample count. In the [archive 44 CPU ablation](../benchmarks/plus3/archive44/paired44.csv), enabling the combat loop yielded 1,748 wins and bypassing it yielded 1,747. That one win cannot establish a benefit. The [4,096-frame intervention study](../benchmarks/plus3/archive44/summary-paths-4096.json) measures decision changes, a different outcome from game wins. [Development records and ablations](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Plus3-development.zip)

Archive 72 reached 5,439,897,600 samples. The last two updates consumed 77,824 and 24,576 real rows. Padding was excluded from play and learning. Update 69,902 therefore has offset −53,248. For continuation, increment `samples` by actual rows. Using `step × 77,824` would overcount. [Training log](../benchmarks/plus3/training/train.jsonl) · [Audit](../benchmarks/plus3/training/terminal-audit.json)

## Verify the data and load the checkpoint

The first command uses only the standard library. For a full audit, download [the raw action blocks](https://github.com/ahzyang/SpireNet-STS1/releases/download/plus3-5440-20261230/SpireNet-Plus3-A10-raw.zip) to `downloads/` and run the remaining two commands. Allow about 410 MB, plus NumPy and CPU PyTorch. The checks do not start training.

```bash
python scripts/verify_plus3.py
python scripts/download.py --steps 5440000000 --kind both
python scripts/verify_plus3.py --bootstrap --raw downloads/SpireNet-Plus3-A10-raw.zip --resume downloads
```

This recalculates seed order, outcomes, paired statistics and intervals, checks the action digests in 192 blocks, and loads the online network, policy EMA and 224 AdamW states. Keep simulator seeds as strings or 64-bit integers. They exceed JavaScript's safe integer range and do not fit the Steam seed field. CPU and GPU results may diverge for nearly tied actions. The offline audit verifies the recorded data.

Machine-specific path metadata was removed before serialization. Tensor contents were checked for equality before release. In the [digest map](../benchmarks/plus3/weights.json), `source_sha256` identifies the original experiment files and `sha256` identifies the public files. Keep differently hashed copies separate.

The [training core](../spire1/train.py) and [four-GPU research snapshot](../research/plus3/) document the model, teacher guidance, rollout, partial update and evaluation. Host resource management, personal paths and device leases are excluded. The final run used a single AdamW group. `scripts/continue_run.py` only supports the older S36 4M model. The original `tail.py` was a one-off completion script. Use a new run, preserving RNG, optimizer, curriculum, EMA and actual sample accounting.

## Other training releases

[19M S49](https://github.com/ahzyang/SpireNet-STS1/releases/tag/s49-19m-633487360) · [AMD training](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-1b-1000038400) · [Plus1](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-plus1-1134440448) · [Three-way study and Ctrl](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-triple-1082298368) · [CF19 R2](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-cf19-r2-1112338432) · [A1.2 swap](https://github.com/ahzyang/SpireNet-STS1/releases/tag/amd19-a12-swap-8192). A1.2 is an experiment name. Consult the individual protocols, as models, seeds and decision rules vary.
