"""Record one scripted truth trace as JSONL, or compare two traces.

    python -m oracle.run_trace record --seed 1 --character IRONCLAD --ascension 0 --policy play_first_else_end \
        --max-commands 50 --profile unlocked [--instance K]
    python -m oracle.run_trace compare runs/a.jsonl runs/b.jsonl

Trace format (``runs/`` is git-ignored): line 1 is the header object (``"type":"header"``: schema, seed, character,
ascension, policy, max_commands, TARGET hashes, profile name + sha256, recorder jar / recorder sites / oracle code
(+ git HEAD) hashes, utc timestamp, relay encoding, loaded mods); then one object per command
``{"seq":k,"command":...,"snapshot":{canonical}}`` (``seq`` 0 is the main-menu state, command null); last line is the
footer (``"type":"footer"``: stop reason, game messages, commands).  A trace whose last line is not a footer is
truncated.  ``<trace>.raw.jsonl`` next to it holds the unmodified CommunicationMod replies for debugging; it is not part
of the comparison.

``compare`` exit codes: 0 identical, 1 different, 3 REFUSED (a pinned header field differs between the traces, or the
trace's target/profile hashes differ from the files in use now), 4 truncated (no footer), 5 identical but both
runs stopped early (error reply / policy stop).  ``record`` exit codes: 0 ok, 2 protocol error, 3 refused.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import canon, launch
from .driver import ProtocolError, TruthSession
from .scripted import POLICIES, make_policy

PINNED_FIELDS = ("schema", "seed", "character", "ascension", "policy", "profile", "profile_sha256", "target_sha256",
                 "max_commands", "recorder_jar_sha256", "recorder_sites_sha256", "oracle_code_sha256")
# Stop reasons that make a run complete: the step budget was used up, or the game ended (death / victory).
COMPLETE_STOPS = ("max_commands", "left_game")


def record(seed: str, character: str, ascension: int, policy_name: str, max_commands: int, profile: str,
           out: Path, instance: int = 0, policy=None, delay_s: float = 0.0) -> Path:
    """Record one trace on truth copy ``instance`` (0 = <truth_dir>/game).  The instance applies to every launch call
    made from this thread for the duration (``launch.instance_scope``)."""
    with launch.instance_scope(instance):
        return _record(seed, character, ascension, policy_name, max_commands, profile, out, instance, policy, delay_s)


def _record(seed, character, ascension, policy_name, max_commands, profile, out, instance, policy=None,
            delay_s=0.0) -> Path:
    """``policy``: a callable state -> command (None stops) used instead of ``make_policy(policy_name)``; the header
    still records ``policy_name``.  ``delay_s``: pause before each command, so a person can watch the run."""
    policy = policy or make_policy(policy_name)
    cz = canon.Canonicalizer()
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out.with_suffix(".raw.jsonl")
    stop_reason = "max_commands"
    sess = TruthSession(profile=profile, run_dir=out.parent / (out.stem + ".logs"))
    sess.demo_controls = getattr(policy, "demo_controls", None)
    try:
        sess.launch()
        header = {
            "type": "header", "schema": canon.SCHEMA, "seed": seed, "character": character, "ascension": ascension,
            "policy": policy_name, "max_commands": max_commands, "profile": profile,
            "profile_sha256": sess.profile_sha256, "target_sha256": launch.target_hashes(sess.verified),
            "utc": datetime.now(timezone.utc).isoformat(), "relay_encoding": sess.relay_encoding,
            "mods_loaded": sess.game.mods_loaded if sess.game else None,
            "workshop_items_seen_by_mts": sess.game.workshop_items if sess.game else None,
            "game_tips": "reset_33",
            # CommunicationMod play / potion commands turn a Surrounded player toward the target like the mouse does
            # (recorder Patches.PlayFacesTarget / PotionFacesTarget).
            "surrounded": "mouse",
            "playtime": "frozen_" + os.environ.get("STS_RECORDER_PLAYTIME", "0"),
            "instance": instance,
        }
        header.update(launch.provenance(sess.verified))
        with open(out, "w", encoding="utf-8", newline="\n") as f, open(raw_path, "w", encoding="utf-8", newline="\n") as rf:
            def emit(seq: int, command, raw: dict) -> None:
                f.write(json.dumps({"seq": seq, "command": command, "snapshot": cz.canonicalize(raw)},
                                   sort_keys=True, separators=(",", ":")) + "\n")
                rf.write(json.dumps({"seq": seq, "command": command, "raw": raw}, sort_keys=True,
                                    separators=(",", ":")) + "\n")
            f.write(json.dumps(header, sort_keys=True, separators=(",", ":")) + "\n")
            emit(0, None, sess.menu_state)
            cmd = f"start {character} {ascension} {seed}"
            state = sess.step(cmd)
            emit(sess.seq, cmd, state)
            while sess.commands_sent < max_commands:
                if "error" in state:
                    stop_reason = "error_reply"
                    break
                if not state.get("in_game"):
                    stop_reason = "left_game"
                    break
                if sess.demo_controls is not None:
                    sess.demo_controls.wait_for_neow(sess,state)
                cmd = policy(state)
                if cmd is None:
                    stop_reason = "policy_stopped"
                    break
                if sess.demo_controls is not None:
                    sess.demo_controls.before_send(sess, state, cmd)
                elif delay_s:
                    time.sleep(delay_s)
                state = sess.step(cmd)
                emit(sess.seq, cmd, state)
            sess.check_totals()
            footer = {"type": "footer", "stop_reason": stop_reason, "commands": sess.commands_sent,
                      "game_messages": sess.game_messages}
            f.write(json.dumps(footer, sort_keys=True, separators=(",", ":")) + "\n")
        after_trace = getattr(policy, "after_trace", None)
        if after_trace is not None:
            after_trace(sess, state)
    finally:
        rc = sess.close()
        print(f"game stopped (rc={rc}); pid was {sess.game.pid if sess.game else None}", file=sys.stderr)
    return out


def read_trace(path: Path) -> Tuple[Optional[dict], List[dict], Optional[dict]]:
    """(header, records, footer).  footer is None when the last line is not a footer (truncated trace); header is None
    when the file has no valid header line.  An unparseable line (a write cut short) ends the trace there."""
    lines = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if not raw:
            continue
        try:
            lines.append(json.loads(raw))
        except json.JSONDecodeError:
            break
    if not lines or lines[0].get("type") != "header":
        return None, [], None
    if len(lines) > 1 and lines[-1].get("type") == "footer":
        return lines[0], lines[1:-1], lines[-1]
    return lines[0], lines[1:], None


_current_lock = threading.Lock()
_current: Dict[str, object] = {}


def current_pins(profile: str) -> Dict[str, object]:
    """target_sha256 and profile_sha256 of the files in use right now (instance 0; cached for the process)."""
    with _current_lock:
        if "target" not in _current:
            _current["target"] = launch.target_hashes(launch.verify_target(0))
        if profile not in _current:
            _current[profile] = launch.profile_hash(profile)
        return {"target_sha256": _current["target"], "profile_sha256": _current[profile]}


def pin_problems(ha: dict, hb: dict, check_current: bool = True) -> List[str]:
    """Reasons two traces may not be compared; empty when they may."""
    probs = []
    for k in PINNED_FIELDS:
        if k not in ha or k not in hb:
            probs.append(f"header field {k} missing ({'first' if k not in ha else 'second'} trace)")
        elif ha[k] != hb[k]:
            probs.append(f"header differs: {k}: {ha[k]!r} vs {hb[k]!r}")
    if check_current and not probs:
        try:
            now = current_pins(ha["profile"])
        except launch.LaunchError as e:
            return [f"cannot verify the files in use now: {e}"]
        for k, v in now.items():
            if ha[k] != v:
                probs.append(f"{k} of the traces differs from the files in use now: {ha[k]!r} vs {v!r}")
    return probs


def analyze(a: Path, b: Path, max_diffs: int = 40, out=print, check_current: bool = True) -> dict:
    """Compare two traces.  Returns {status, records, stop, floor_reached, ...}; status is one of refused, truncated,
    different, identical, identical_early_stop.  ``out`` receives the human-readable lines."""
    (ha, ra, fa), (hb, rb, fb) = read_trace(a), read_trace(b)
    res = {"records": [len(ra), len(rb)],
           "stop": [fa.get("stop_reason") if fa else None, fb.get("stop_reason") if fb else None],
           "floor_reached": [(r[-1]["snapshot"].get("game_state") or {}).get("floor") if r else None
                             for r in (ra, rb)]}
    if ha is None or hb is None:
        res.update(status="truncated", problems=["no header line"])
        out(f"TRUNCATED: no valid header in {a.name if ha is None else b.name}")
        return res
    probs = pin_problems(ha, hb, check_current)
    if probs:
        res.update(status="refused", problems=probs)
        out("REFUSED: traces are not comparable")
        for p in probs:
            out(f"  {p}")
        return res
    if fa is None or fb is None:
        res.update(status="truncated")
        out(f"TRUNCATED: no footer in {', '.join(n.name for n, f in ((a, fa), (b, fb)) if f is None)} "
            "(recording did not finish)")
        return res
    ndiff = 0
    first_bad = None
    if len(ra) != len(rb):
        out(f"length differs: {len(ra)} vs {len(rb)} records")
        ndiff += 1
        first_bad = min(len(ra), len(rb))
    if fa.get("stop_reason") != fb.get("stop_reason"):
        out(f"stop reason differs: {fa.get('stop_reason')} vs {fb.get('stop_reason')}")
        ndiff += 1
    for x, y in zip(ra, rb):
        if x["command"] != y["command"]:
            out(f"seq {x['seq']}: command differs {x['command']!r} vs {y['command']!r}")
            if first_bad is None or x["seq"] < first_bad:
                first_bad = x["seq"]
            ndiff += 1
        if canon.dumps(x["snapshot"]) != canon.dumps(y["snapshot"]):
            if first_bad is None or x["seq"] < first_bad:
                first_bad = x["seq"]
            ds = canon.diff(x["snapshot"], y["snapshot"])
            out(f"seq {x['seq']} ({x['command']!r}): {len(ds)} differing fields")
            for p, va, vb in ds[:max_diffs]:
                out(f"    {p}: {json.dumps(va)[:120]} vs {json.dumps(vb)[:120]}")
            if "diff" not in res:
                res["diff"] = [[p, str(va)[:200], str(vb)[:200]] for p, va, vb in ds[:20]]
            ndiff += 1
    if ndiff:
        res.update(status="different", first_diff_seq=first_bad)
        out(f"DIFFERENT: first differing seq = {first_bad}")
    elif fa["stop_reason"] in COMPLETE_STOPS:
        res["status"] = "identical"
        out(f"IDENTICAL: {len(ra)} canonical snapshots match ({a.name} vs {b.name}); stop {fa['stop_reason']}")
    else:
        res["status"] = "identical_early_stop"
        out(f"IDENTICAL_EARLY_STOP: {len(ra)} snapshots match but both runs stopped early: {fa['stop_reason']}")
    return res


EXIT_CODES = {"identical": 0, "different": 1, "refused": 3, "truncated": 4, "identical_early_stop": 5}


def compare(a: Path, b: Path, max_diffs: int = 40) -> int:
    return EXIT_CODES[analyze(a, b, max_diffs)["status"]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="oracle.run_trace")
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("record")
    r.add_argument("--seed", required=True)
    r.add_argument("--character", default="IRONCLAD")
    r.add_argument("--ascension", type=int, default=0)
    r.add_argument("--policy", default="play_first_else_end", choices=sorted(POLICIES))
    r.add_argument("--max-commands", type=int, default=50)
    r.add_argument("--profile", default="unlocked")
    r.add_argument("--out", type=Path)
    r.add_argument("--instance", type=int, default=0, help="truth copy: 0 = <truth_dir>/game, k = game-k")
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    a = ap.parse_args(argv)
    if a.mode == "compare":
        return compare(a.a, a.b)
    out = a.out
    if out is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out = launch.REPO / "runs" / f"trace-{a.character}-A{a.ascension}-{a.seed}-{a.policy}-{stamp}.jsonl"
    try:
        p = record(a.seed, a.character, a.ascension, a.policy, a.max_commands, a.profile, out, a.instance)
    except launch.LaunchError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    except ProtocolError as e:
        print(f"PROTOCOL ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
