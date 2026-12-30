# Four-GPU Plus3 experiment snapshot

[简体中文](README.md) · [Training record and runnable checks](../../docs/plus3.en.md) · [Core source hashes](../../benchmarks/plus3/training/source.json)

This snapshot documents the final training run. Use the top-level `scripts/` for inference and verification. The 35 core files in `spire1/` correspond to the training manifest with UTF-8 and LF hashing.

| Topic | Source |
|---|---|
| Expanding R12 to Plus3 while preserving parameters and state | `loop_bridge.py` and `loop_transfer.py` |
| Sharing rollout and learning across four devices | `share_r12.py`, `split_actor.py` and `train_continuous.py` |
| Sequence lengths, planning and evaluation | `solo_lengths.cpp`, `continuous_plan.py` and `continuous_eval.py` |
| Finishing with exactly 24,576 new rows | `terminal5440/tail.py` and `tail_audit.py` |
| Endpoint, seeds, inference blocks and statistics | `terminal5440/exact_*.py` |

These historical scripts depend on the original cluster's device allocator, controlled workspace, filenames and original digests. The host management modules `guard_shared` and `eval_guard_shared` are excluded. Do not launch these archival scripts directly or bypass their resource checks. Physical device IDs only explain the original logs. For a read-only CPU check use `scripts/verify_plus3.py --resume downloads`.
