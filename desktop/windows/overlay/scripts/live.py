"""On-demand decision bridge. Defaults to a non-GUI protocol check. --watch opts in to the local game."""

import argparse
import csv
import json
import os
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from replay import ROOT, SANDBOX

sys.path.insert(0, str(ROOT))
from verify import env_replay as er
from verify.replay import diff

from spire1.stalls import CombatProgress
from spire1.train import restore


class UntilCommand:
    """Feed the converter just enough model decisions to produce one CM transaction.
    Multi-pick and card removal can consume several Env steps per transaction."""

    def __init__(self, agent):
        self.agent = agent

    def __len__(self):
        return 32

    def __iter__(self):
        a = self.agent
        n = len(a.c.commands)
        while len(a.c.commands) == n and not a.c.module.done:
            if a.c.module.steps >= 4096:
                raise RuntimeError("4096 decision limit")
            yield a.decide()


class Online:
    def __init__(self, model, seed, hero, asc, greedy=False, standalone=False):
        self.model = model
        self.greedy = greedy
        self.rng = np.random.default_rng(seed)
        self.c = er.Converter(
            {"seed": seed, "character": hero, "ascension": asc, "actions": [], "final_act": False},
            True,
            offline_three_acts=standalone,
        )
        if self.c.module is None:
            raise ImportError("sts_env module required")
        self.c.actions = UntilCommand(self)
        self.i = 0
        self.guards = 0
        self.progress = CombatProgress()

    @torch.inference_mode()
    def decide(self):
        e = self.c.module
        x = e.observe()
        m = e.mask()
        # Only the visible, aligned public frame enters the network.
        if x[7] and x[902] > 100:
            raise RuntimeError("100-turn limit in one combat")
        out = self.model(torch.tensor(x)[None], torch.tensor(m)[None])
        self.guards += int(out["legal"].sum() < int(m.sum()))
        logits = out["logits"][0]
        if self.progress.stalled(x):
            return self.progress.sample(logits.numpy(), self.rng)
        if self.greedy:
            return int(logits.argmax())
        cdf = logits.double().softmax(-1).cumsum(-1).numpy()
        return int(np.searchsorted(cdf, cdf[-1] * self.rng.random(), side="right"))

    def __call__(self, state):
        c = self.c
        if self.i == 0 and not state.get("_proj"):
            gs = state.get("game_state") or {}
            if (
                gs.get("ascension_level") != c.asc
                or gs.get("seed") != (c.seed if c.seed < 2**63 else c.seed - 2**64)
                or gs.get("class") != c.character
            ):
                raise RuntimeError("本体与模型的种子、进阶或角色不一致，已停止。")
        got = c.cm.project(state)
        if not state.get("_proj"):
            print(f"@frame {self.i} {got.get('floor')} {got.get('hp')}", flush=True)
        want = c.cm.project(c.proj[self.i])
        mismatched = diff(got, want)
        if mismatched:
            raise RuntimeError(f"DIFF after command {self.i}, stopped: {mismatched[:2]}")
        self.i += 1
        if self.i == len(c.commands):
            if c.module.done:
                return None
            status = c.run()
            if status not in ("actions_exhausted", "env_done") or self.i >= len(c.commands):
                raise RuntimeError(f"conversion stopped at decision {c.module.steps}: {status}")
        cmd = c.commands[self.i]
        if not state.get("_proj"):
            print(f"{self.i:4d}  F{got.get('floor')}  HP {got.get('hp')}  {cmd}", flush=True)
        return cmd

    def offline(self):
        # An independent copy receives only CM commands, never the policy observation.
        peer = er.CMAdapter(sections=er.SECTIONS)
        try:
            peer.reset(
                {
                    "seed": self.c.seed_str,
                    "character": self.c.character,
                    "ascension": self.c.asc,
                    "profile": self.c.profile,
                    "game_tips": "reset_33",
                    "playtime": "frozen_1000",
                    "offline_three_acts": self.c.profile is None,
                }
            )
            cmd = self.c.commands[0]
            while cmd is not None:
                cmd = self(peer.step(cmd))
        finally:
            peer.close()
        if not self.c.module.done:
            raise RuntimeError("unfinished trace")


def save_game(folder, seed, asc, samples, speed, trace, status, episode, elapsed, model_id):
    """Only real, completed and audited runs contribute a win/loss. Preserve failed attempts separately."""
    path = folder / {"T": "4M实战记录.csv", "S": "19M实战记录.csv"}[model_id]
    fields = [
        "本机时间",
        "游戏种子",
        "进阶",
        "训练步数",
        "倍速",
        "结果",
        "楼层",
        "决策数",
        "用时秒",
        "实战日志",
    ]
    with path.open("a", encoding="utf-8-sig", newline="") as f:
        log = csv.writer(f)
        if f.tell() == 0:
            log.writerow(fields)
        log.writerow(
            [
                datetime.now().astimezone().isoformat(timespec="seconds"),
                seed,
                f"A{asc}",
                samples,
                speed,
                status,
                episode["floor"] if episode else "",
                episode["steps"] if episode else "",
                round(elapsed, 1),
                trace.name,
            ]
        )
    print("本局记录已保存到", path, flush=True)


def main(model_id="T", label="4M 教师"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, required=True, help="A verified Ironclad policy export")
    p.add_argument("--seed", type=int, default=73000005)
    p.add_argument("--asc", type=int, choices=range(21), help="Demo ascension override")
    p.add_argument("--speed", type=int, choices=range(1, 21), help="Initial speed for interactive playback")
    p.add_argument("--watch", action="store_true")
    p.add_argument(
        "--greedy",
        action="store_true",
        help="Take the highest-scoring legal action outside of stalled fights.",
    )
    p.add_argument("--delay", type=float, default=None)
    args = p.parse_args()
    (Path(os.environ["SPIRE_OUTPUT"])).mkdir(exist_ok=True)
    if args.speed and (args.asc is None or not args.watch):
        p.error("--speed 需要同时指定 --watch 和 --asc")
    if args.watch:
        from oracle import launch, run_trace

        if launch.TRUTH_ROOT.resolve() != SANDBOX.resolve() or SANDBOX.is_symlink():
            raise RuntimeError("private game path mismatch")
        launch.verify_target()
    torch.set_num_threads(2)
    spec = json.loads((ROOT / "models.json").read_text("utf8"))[model_id]
    if args.policy.resolve() != (ROOT / "weights" / spec["file"]).resolve():
        raise ValueError("所选模型与实战权重文件不匹配。")
    model, ck = restore(args.policy)
    cfg = ck["args"]
    params = sum(p.numel() for p in model.parameters())
    if (cfg["size"] != spec["size"] or cfg["hero"] != "ironclad" or not cfg.get("s36")
            or bool(cfg.get("s49")) != (model_id == "S") or ck["samples"] != spec["samples"]
            or params != spec["parameters"]):
        raise ValueError(f"{label}模型配置与课程版本不匹配。")
    asc = cfg["asc"] if args.asc is None else args.asc
    tag = model_id + "-" + cfg["run"]
    if args.asc is not None:
        tag += f"-{ck['samples']}-A{asc}"
        print(f"已在本机 CPU 加载 {label}模型，参数 {params:,}，训练步数 {ck['samples']:,}，铁甲战士 A{asc}。", flush=True)
    agent = Online(model, args.seed, cfg["hero"], asc, args.greedy, standalone=not args.watch)
    c = agent.c
    if args.asc is not None:
        print(f"游戏种子 {c.seed_str}，编号 {args.seed}，难度 A{asc}。", flush=True)
    started = time.monotonic()
    out = finished = ended = None
    saved = False
    def save_once():
        nonlocal saved
        if saved:
            return
        if args.speed and out is not None:
            saved = True
            status = ("通关" if finished["won"] else "未通关") if finished else "未完成核验"
            try:
                save_game(
                    Path(os.environ["SPIRE_OUTPUT"]),
                    c.seed_str,
                    asc,
                    ck["samples"],
                    args.speed if len(agent.demo_controls.rates) == 1 else f"动态（起始{args.speed}）",
                    out,
                    status,
                    finished,
                    max(0.0,(ended or time.monotonic()) - agent.demo_controls.play_started)
                    if agent.demo_controls.play_started is not None else 0.0,
                    model_id,
                )
            except OSError as exc:
                print("暂时无法追加实战记录。请关闭占用 CSV 的程序，原始日志仍保留。", exc, flush=True)
    try:
        if args.watch:
            from demo_runtime import DELAYS, DemoControls, enable

            os.environ["STS_RECORDER_PLAYTIME"] = "1000"
            delay = args.delay if args.delay is not None else DELAYS[args.speed or 1]
            out = Path(os.environ["SPIRE_OUTPUT"]) / f"online-{time.time_ns()}.jsonl"
            runtime = nullcontext(c.profile)
            if args.speed:
                agent.demo_controls = DemoControls(out.with_suffix(".logs"), args.speed, args.delay)
                print("@controls", agent.demo_controls.folder.name, flush=True)
                runtime = enable(launch, args.speed, agent.demo_controls)
                tag += f"-{args.speed}x"
                print(f"简体中文，自动恢复窗口，帧率随屏幕和负载调整，{args.speed} 倍速。", flush=True)
                print("聚焦游戏窗口，减号和加号逐档调速（1–20 倍），F1–F4 直选 1–4 倍，F8 直达 20 倍，F5 暂停或继续，F6 单步，F7 切换奖励选牌暂停。", flush=True)
            print("Trace", out, flush=True)
            print("@status 正在打开游戏，首次加载模组需要一点时间…",flush=True)
            def after_trace(session, final_state):
                nonlocal finished, ended
                ended = time.monotonic()
                try:
                    print("@status 正在逐步核对实战记录…",flush=True)
                    _, _, footer = run_trace.read_trace(out)
                    if (
                        not footer
                        or not c.module.done
                        or footer.get("stop_reason") not in ("policy_stopped", "left_game")
                    ):
                        raise RuntimeError(f"incomplete game: {footer}")
                    if footer["stop_reason"] == "left_game":
                        print("Game exited before the final snapshot could be checked.")
                    from audit_game import audit

                    result = audit(out)
                    result.update(model_id=model_id, model_sha256=spec["sha256"], model_parameters=params)
                    dest = out.with_suffix(".audit.json")
                    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
                    print("实战结束。已比对", result["compared"], "个状态，差异", result["differing_steps"], "个。")
                    print("核对报告", dest)
                    if result["status"] != "exact":
                        raise RuntimeError("DIFF during independent audit")
                    if footer["stop_reason"] == "policy_stopped":
                        finished = c.module.episode()
                finally:
                    if args.speed and c.module.done and final_state.get("in_game"):
                        from settlement import show
                        save_once()
                        show(session, final_state, c.module.episode(), out, finished is not None, label)
            agent.after_trace = after_trace
            with runtime as profile:
                run_trace.record(
                    c.seed_str,
                    c.character,
                    c.asc,
                    "online:" + tag,
                    6000,
                    profile,
                    out,
                    policy=agent,
                    delay_s=delay,
                )
        else:
            agent.offline()
            print("Offline protocol test. No game was started.")
        ep = c.module.episode()
        if args.asc is not None:
            kind = "本体实战" if args.watch else "离线模拟"
            result_label = "通关" if ep["won"] else "未通关"
            if args.watch and finished is None:
                result_label = "本体最后一帧未确认"
            print(f"@done {label}模型{kind}结束，A{asc}，第 {ep['floor']} 层，{result_label}，共 {ep['steps']} 次决策。")
        print(
            "Seed",
            ep["seed"],
            "floor",
            ep["floor"],
            "won",
            ep["won"],
            "actions",
            ep["steps"],
            "commands",
            len(c.commands),
            "cycle guards",
            agent.guards,
            "stall interventions",
            agent.progress.triggers,
        )
        if not args.watch:
            suffix = "-greedy" if args.greedy else ""
            result = Path(os.environ["SPIRE_OUTPUT"]) / f"offline-{tag}-{args.seed}{suffix}-{time.time_ns()}.json"
            result.write_text(
                json.dumps({"episode": ep, "commands": c.commands, "guard_count": agent.guards}),
                encoding="utf8",
            )
    finally:
        c.close()
        save_once()


if __name__ == "__main__":
    main()
