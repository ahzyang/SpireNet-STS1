"""Finish a live game without advancing past the actual result or delaying the CSV write."""
import ctypes
import json
import os
import time
from pathlib import Path


def stopped():
    return bool(os.getenv("SPIRE_STOP") and Path(os.environ["SPIRE_STOP"]).is_file())


def track_window(session, folder):
    """Keep the game's own handle separate from the mod loader's window in the same JVM."""
    try:
        hwnd = int((folder / "game.window").read_text("ascii"))
        query = ctypes.WinDLL("user32").GetWindowThreadProcessId
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        query.restype = ctypes.c_ulong
        def exists():
            pid = ctypes.c_ulong()
            thread = query(hwnd, ctypes.byref(pid))
            return thread != 0 and pid.value == session.game.pid
        if hwnd and exists():
            print("[Result] tracking game window", flush=True)
            return exists
    except (OSError, ValueError, AttributeError):
        pass
    return session.game.alive


def mark(folder, name):
    temp = folder / "result.tmp"
    temp.write_text(name, encoding="ascii")
    temp.replace(folder / "result.phase")


def screen(state):
    g = state.get("game_state") or {}
    ss = g.get("screen_state") or {}
    return dict(screen=g.get("screen_type"), name=g.get("screen_name"), floor=g.get("floor"),
                act=g.get("act"), score=ss.get("score"), victory=ss.get("victory"),
                choices=len(g.get("choice_list") or []), commands=state.get("available_commands") or [])


def to_result(sess, state, won, seen):
    """A three-act win finishes on the boss floor. Only advance its linear victory epilogue."""
    # A20 adds a second boss floor. The policy must already have reported a win.
    boss_floor = screen(state)["floor"]
    for i in range(6):
        s = screen(state)
        seen.append(s)
        print("[Result] " + json.dumps(s, ensure_ascii=False), flush=True)
        if s["screen"] == "GAME_OVER" or s["name"] in ("DEATH", "VICTORY"):
            return True
        if not won or stopped() or not sess.game.alive() or s["act"] != 3:
            return False
        if i == 0 and s["screen"] == "COMPLETE" and boss_floor in (50, 51) and "proceed" in s["commands"]:
            cmd = "proceed"
        elif 1 <= i <= 4 and s["floor"] == boss_floor + 1 and s["screen"] == "EVENT" and s["choices"] == 1 and "choose" in s["commands"]:
            cmd = "choose 0"
        else:
            return False
        s["navigation"] = cmd
        state = sess.step(cmd)
    return False


def show(session, state, episode, trace, verified, model_label=""):
    # This is reached after the gameplay trace was closed and its counters checked.
    # The ending navigations have their own receipt and aren't gameplay decisions.
    if stopped() or not session.game.alive():
        return
    folder = trace.with_suffix(".logs")
    window_open = track_window(session, folder)
    won = bool(episode["won"])
    outcome = "通关" if won else "挑战失败"
    seen = []
    at_score = False
    note = ""
    try:
        mark(folder, "advance")
        if won:
            print("@status 已击败第三幕首领，正在进入结算页…", flush=True)
        at_score = to_result(session, state, won, seen)
        if any("navigation" in row for row in seen):
            session.check_totals()
    except Exception as exc:
        note = str(exc)
        print("[Result] navigation stopped", repr(exc), flush=True)
    if stopped() or not session.game.alive():
        return
    phase = ("win" if won else "loss") if at_score else "hold"
    receipt = dict(model=model_label, outcome=outcome, floor=episode["floor"], gameplay_verified=verified,
                   game_over=at_score, pages=seen, note=note)
    try:
        mark(folder, phase)
        trace.with_suffix(".result.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), "utf8")
    except OSError as exc:
        print("[Result] cannot write display state", repr(exc), flush=True)
    summary = f"{outcome}　·　第 {episode['floor']} 层" if verified else "本局结束　·　核验未通过"
    if model_label:
        summary = model_label + "　·　" + summary
    label = "正在展开得分明细…" if at_score else "已停在最后画面，未确认计分页"
    print(f"@result {summary}　·　{label}",flush=True)
    # Wait for the mod to confirm all native rows have animated in. Never send another command.
    ready = folder / "details.ready"
    shown = False
    while not stopped() and session.game.alive() and window_open():
        if not shown and ready.is_file():
            try:
                points, visible, total = map(int, ready.read_text("ascii").split())
                if visible == total and total > 0:
                    shown = True
                    receipt.update(details=True, points=points, visible_rows=visible, total_rows=total)
                    print(f"@result {summary}　·　{points} 分　·　已暂停在得分明细，看完后点「关闭结算」",flush=True)
                    trace.with_suffix(".result.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), "utf8")
            except (OSError, ValueError) as exc:
                print("[Result] score display report", repr(exc), flush=True)
        time.sleep(0.12)
    print("[Result] dismissed by " + ("launcher" if stopped() else "game window"), flush=True)
