# Resuming training and contributing

**Latest training state** · [Plus3 at 5,440,000,000 samples](docs/plus3.en.md) uses one AdamW group and a partial last update. Download the pair with `python scripts/download.py --steps 5440000000` and inspect it with `python scripts/verify_plus3.py --resume downloads`. The S36 commands below are for 4M only.

[中文](TEAM_GUIDE.md) · [Overview](README.en.md) · [Evaluation of 3.8B–4.0B](benchmarks/ironclad/README.en.md)

The 4M S36 **resume example** below uses 452,535,040 steps. With no arguments, `scripts/download.py` fetches that resume file and matching policy. Use `--kind resume` for the full checkpoint, `--kind policy` for the featured 3.8B inference policy or `--steps 331678208` for the earlier pair. Adjust the paths below for a different checkpoint.

## Linux training environment

Use Linux x86-64, Python 3.10, venv, development headers, g++ and OpenMP. Choose a PyTorch build compatible with the GPU host for training. The demo installer selects CPU PyTorch.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-linux.txt
PYTHON=python JOBS=4 bash scripts/build_linux.sh
python scripts/download.py
python scripts/continue_run.py downloads/resume-452535040.pt --run smoke --updates 1
python -m unittest discover -s tests -q
```

The CPU smoke test adds 128 environment steps. Expect `checkpoints/smoke/latest.pt` at 452,535,168 steps. Start real experiments from the downloaded full checkpoint. A normal two-GPU update collects 77,824 steps. Default mode `l` uses microbatches of 384 and allows the sampler to handle up to 35% of training examples. See the [timing study](docs/async-452m.en.md).

## Validate the baseline

1. Install the native build and download the pair. The Linux reference used Python 3.10, NumPy 2.2.6 and PyTorch 2.11.0 with cu128 on the training host.
2. Run `python scripts/verify_results.py` to recompute wins and mean floors from published rows. This requires no model. To test inference, use the commands below.
3. Pick a fresh `--run` name. After a CPU update, check `latest.pt`, `policy.pt` and `train.jsonl` under `checkpoints/<run>/`. Verify step and update counts. This checks model and optimizer restoration.
4. Each segment starts fresh environments. A checkpoint stores the network, optimizer, EMA, curriculum, PyTorch RNG state and counters. In-progress games are omitted. Devices, drivers, rollout sizes and precision can change the subsequent trajectory.

### Evaluation

Use separate output directories. Reduce `--n` to 8 for development.

```bash
python -m spire1.evaluate downloads/policy-452535040.pt --panel course --asc 0 --greedy --n 512 --batch 128 --threads 4 --out results/recheck-a0
python -m spire1.evaluate downloads/policy-452535040.pt --panel course --asc 10 --greedy --n 512 --batch 128 --threads 4 --out results/recheck-a10
```

The course panel begins at 62,000,000. Use three acts with stall sampling disabled. Record the seed range for independent checks and report them separately.

### One or two GPUs

```bash
python scripts/continue_run.py downloads/resume-452535040.pt --run one --gpus 0 --updates 4
python scripts/continue_run.py downloads/resume-452535040.pt --run two --gpus 0,1 --mode l --updates 4
```

Replace the sample IDs with idle GPUs assigned to you. The public runner selects up to two named devices. It requires Linux, nvidia-smi, BF16 and CUDA Graphs. The PyTorch allocator is capped at 4,096 MiB per device plus driver overhead. Startup checks require at least 15,000 MiB free memory, mean utilization below 75% across two samples and no competing compute process. If another compute process arrives or free memory falls below 10 GiB, the runner yields with exit code 75. Check the last complete `latest.pt` before resuming when capacity returns. Sharing permissions are specific to each host.

The learner clips gradients and applies AdamW and EMA once per optimizer step. The sampler holds a frozen snapshot. When it helps with backpropagation, gradients use the full batch denominator and are added before the update. Only whole microbatches are assigned, so the actual share can be smaller than the cap.

| Mode | Short microbatch | Entity limits | Max sampler share |
|---|---:|---|---:|
| e | 256 | 64, 96 | 0% |
| h | 256 | 48, 64, 96, 128 | 0% |
| i | 384 | 48, 64, 96, 128 | 0% |
| j | 256 | 48, 64, 96, 128 | 25% |
| k | 256 | 48, 64, 96, 128 | 40% |
| l | 384 | 48, 64, 96, 128 | 35% |
| m | 512 | 48, 64, 96, 128 | 0% |
| n | 512 | 48, 64, 96, 128 | 25% |

Large entity or action counts fall back to dynamic execution. Each test used 304 environments, 256 rollout steps, optimizer batches of 8,192, seed 431 and the same BF16 policy. Compare from the same full checkpoint in separate directories and reverse the order on repeat trials. Record wall time, peak reserved memory, optimizer steps, KL and evaluation results. Shared workloads affect throughput.

### Windows

Use Python 3.12 and PowerShell in the repository root. The initial build downloads and verifies a compiler and the open simulator. CPU training and evaluation work without Steam.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-windows.txt
& $py scripts/bootstrap.py --training-only --compiler
& $py scripts/build_windows.py
& $py scripts/download.py
& $py scripts/continue_run.py downloads/resume-452535040.pt --run smoke --updates 1
```

### Collaboration

- Branch from current `main`. Put training code in `spire1/`, utilities in `scripts/` and tests in `tests/`.
- Run `python -m unittest discover -s tests -q` and `python scripts/verify_results.py`. Some tests skip without the optional sequel reference. Windows skips Linux locks and GPU scheduling.
- Submit a pull request with the baseline SHA-256, changes, checks and gaps. Keep models, game files, personal paths, credentials and raw logs out of commits. Publish weights through Releases and update `config/releases.json`.
- Useful follow-ups include bucket sizes across GPUs and independent evaluation seeds. Keep semantic ablations separate. The 4M main run does not use the optional text table.
