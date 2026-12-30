"""Private demonstration profile and ModTheSpire extension for the local game."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import zipfile
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scripts/demo/SpireNetSpeed.java"
SUPPORT = [SOURCE.with_name(name) for name in ("DemoWindow.java", "FramePacer.java", "Playback.java")]
# Keep the same game window position across model changes, including older installs.
WINDOW_FILE = Path(os.environ["SPIRE_OUTPUT"]) / "4M-window.properties"
BUILD = ROOT / "build/demo"
PROFILE = "spirenet-zh-window"
# Safe startup canvas and fallback cap. The demo mod takes over after the
# graphics context exists and can read the actual monitor refresh rate.
DISPLAY_CONFIG = "1600\n900\n60\nfalse\nfalse\ntrue\n"
DELAYS = {1: 0.30, 2: 0.09, **dict.fromkeys(range(3, 21), 0.0)}
ECJ_SHA = "ac0ba5876eaf7ebb47749a0d1be179c51f194b9dd0b875d1c09e1b530f5a2db5"


def describe_command(state, command):
    """Describe the actual pending command using the game's visible, localized labels."""
    gs = state.get("game_state") or {}
    combat = gs.get("combat_state") or {}
    parts = command.split()
    try:
        if parts[0] == "play":
            slot = int(parts[1])
            hand = combat["hand"]
            index = (slot or 10) - 1
            text = f"打出第 {index + 1} 张 {hand[index]['name']}"
            if len(parts) > 2:
                target = int(parts[2])
                text += f" → {target + 1} 号 {combat['monsters'][target]['name']}"
            return text
        if parts[0] == "choose":
            index = int(parts[1])
            choice = str(gs["choice_list"][index]).replace("\n", " ").strip()
            if gs.get("screen_type") == "COMBAT_REWARD":
                choice = {"gold": "金币", "card": "卡牌", "potion": "药水", "relic": "遗物"}.get(
                    choice.lower(), choice
                )
            return f"选择第 {index + 1} 项 {choice[:32]}"
    except (IndexError, KeyError, ValueError, TypeError):
        return command
    return {"end": "结束回合", "skip": "跳过", "proceed": "继续", "confirm": "确认", "cancel": "取消"}.get(
        command, command
    )


class DemoControls:
    """Per-trace spectator controls. The game owns playback.state, Python owns next.txt."""

    PAUSE, STEP = 1, 2

    def __init__(self, folder, rate, delay=None):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / "playback.state"
        self.last = (rate, 0, 0, 0)
        self.delay = delay
        self.rates = {rate}
        self.play_started = None
        self.displayed = None

    def page_hold(self, state):
        """Allow one brief view of each reward page, not a delay per inventory item."""
        g = state.get("game_state") or {}
        screen = g.get("screen_type")
        previous = self.displayed
        self.displayed = (g.get("floor"), screen)
        if previous == self.displayed:
            return 0.0
        last = previous[1] if previous and previous[0] == self.displayed[0] else None
        if screen == "CARD_REWARD":
            return 0.42
        if screen == "COMBAT_REWARD":
            return 0.22 if last == "CARD_REWARD" else 0.18
        if screen == "MAP" and last in ("CARD_REWARD", "COMBAT_REWARD"):
            return 0.16
        return 0.0

    def wait_for_neow(self,session,state):
        """Block before the first reward decision, including when the game runs at 20x."""
        if self.play_started is not None:
            return
        g = state.get("game_state") or {}
        event = g.get("screen_state") or {}
        choices = g.get("choice_list") or []
        if (g.get("floor") != 0 or g.get("screen_type") != "EVENT"
                or event.get("event_id") != "Neow Event"
                or "choose" not in (state.get("available_commands") or [])):
            raise RuntimeError("没有找到涅奥的初始奖励选择页，已停止本局。")
        if len(choices)==1 and session.seq==1:
            return  # The only possible input is the opening conversation.
        if len(choices)<2:
            raise RuntimeError("涅奥选项未就绪，未发送选择。")
        from settlement import track_window
        window_open=track_window(session,self.folder)
        (self.folder/"opening.wait").write_text(str(len(choices)),encoding="ascii")
        ready=self.folder/"opening.ready"
        go=self.folder/"opening.started"
        deadline=time.monotonic()+25
        waiting=False
        while True:
            self.read()  # honours the launcher's stop request
            if not session.game.alive() or not window_open():
                raise RuntimeError("演示窗口已关闭。")
            if not waiting and ready.is_file():
                waiting=True
                print(f"[Neow] waiting seq={session.seq} choices={len(choices)}",flush=True)
                print("@opening ready",flush=True)
            if waiting and go.is_file():
                self.play_started=time.monotonic()
                print(f"[Neow] started seq={session.seq} via={go.read_text('ascii')}",flush=True)
                print("@opening started",flush=True)
                return
            # This covers the display handshake only. There is no timeout for the presenter.
            if not waiting and time.monotonic()>deadline:
                raise RuntimeError("未收到开场界面的确认，已停止本局。")
            session._expect_quiet(0.04,"waiting for presenter")

    def read(self):
        if os.environ.get("SPIRE_STOP") and Path(os.environ["SPIRE_STOP"]).is_file():
            raise InterruptedError("操作已取消")
        try:
            rate, phase, frozen, revision = map(int, self.path.read_bytes().split())
        except (FileNotFoundError, PermissionError):
            return self.last
        if rate not in DELAYS or phase not in (0, self.PAUSE, self.STEP) or frozen < 0:
            raise RuntimeError("演示控制状态无效，已停止发送指令。")
        self.rates.add(rate)
        self.last = rate, phase, frozen, revision
        return self.last

    def reply_deadline(self, timeout):
        """Count only unpaused time, including across multiple pauses during one command."""
        base = self.read()[2]
        end = time.monotonic() + timeout

        def remaining():
            _, phase, frozen, _ = self.read()
            if phase == self.PAUSE:
                return 1.0
            return end - time.monotonic() + (frozen - base) / 1e9

        return remaining

    def before_send(self, session, state, command):
        started = time.monotonic()
        hold = self.page_hold(state)
        previewed = None
        while True:
            rate, phase, _, revision = self.read()
            if phase == self.STEP:
                return
            if phase == self.PAUSE:
                if previewed != revision:
                    label = describe_command(state, command)
                    print(f"已暂停 · AI 下一步  {label}   [F5 继续 / F6 单步]", flush=True)
                    tmp = self.folder / "next.tmp"
                    try:
                        tmp.write_text(f"{revision} {label}", encoding="utf8")
                        tmp.replace(self.folder / "next.txt")
                        previewed = revision
                    except PermissionError:
                        pass
                wait = 0.04
            else:
                # Nothing sleeps on the render thread. Pause/step/stop remain
                # responsive, and one step always releases this one command.
                delay = max(DELAYS[rate],hold) if self.delay is None else self.delay
                left = delay - (time.monotonic() - started)
                if left <= 0:
                    return
                wait = min(0.025, left)
            # Retain EOF, duplicate and unsolicited-message detection during
            # the human's pause. No extra state requests or policy calls.
            session._expect_quiet(wait, "waiting for demo playback")
            if not session.game.alive():
                raise RuntimeError("演示窗口已关闭。")


def build(launch):
    """Augment a private copy of the recorder. Leave the original build intact."""
    compiler = launch.REPO / "vendor/dl/ecj-3.26.0.jar"
    if launch.sha256_file(compiler) != ECJ_SHA:
        raise RuntimeError("演示编译器与本机已验证版本不一致。")
    original = launch.RECORDER_BUILD
    sources = [SOURCE, *SUPPORT]
    digest = hashlib.sha256(original.read_bytes())
    for source in sources:
        digest.update(hashlib.sha256(source.read_bytes()).digest())
    key = digest.hexdigest()
    BUILD.mkdir(exist_ok=True, parents=True)
    dest = BUILD / f"stsrecorder-demo-{key[:16]}.jar"
    receipt = dest.with_suffix(".sha256")
    if dest.is_file() and receipt.is_file() and launch.sha256_file(dest) == receipt.read_text("ascii"):
        return dest
    raise RuntimeError("演示组件校验失败，请重新解压演示包。")


def prepare_profile(launch):
    """Derive a display-only variant from the same unlocked, three-act profile."""
    base = launch.profile_dir("unlocked")
    demo = launch.profile_dir(PROFILE)
    prefs = Path("preferences/STSGameplaySettings")
    gameplay = json.loads((base / prefs).read_text(encoding="utf8"))
    gameplay.update(
        {"LANGUAGE": "ZHS", "Fast Mode": "true", "Screen Shake": "false", "Upload Data": "false"}
    )
    if not demo.exists():
        with tempfile.TemporaryDirectory(dir=base.parent) as temp:
            folder = Path(temp) / "profile"
            shutil.copytree(base, folder)
            (folder / prefs).write_text(json.dumps(gameplay, ensure_ascii=True, indent=2), encoding="ascii")
            (folder / "info.displayconfig").write_text(DISPLAY_CONFIG, encoding="ascii")
            folder.rename(demo)
    if (
        demo.is_symlink()
        or json.loads((demo / prefs).read_text(encoding="utf8")) != gameplay
        or (demo / "info.displayconfig").read_text("ascii") != DISPLAY_CONFIG
    ):
        raise RuntimeError("演示配置已变化，请检查独立中文测试档。")
    return PROFILE


@contextmanager
def enable(launch, rate, controls=None):
    """Scope the speed extension and child environment to a single demo."""
    if (
        rate not in DELAYS
        or launch.current_instance() != 0
        or launch.TRUTH_ROOT.resolve() != Path(os.environ["SPIRE_SESSION"]).resolve()
        or launch.TRUTH_ROOT.is_symlink()
        or launch.GAME_DIR.is_symlink()
        or launch.GAME_DIR.resolve().parent != launch.TRUTH_ROOT.resolve()
    ):
        raise RuntimeError("演示仅允许使用项目中的独立游戏副本。")
    launch.verify_target()
    demo_jar = build(launch)
    profile = prepare_profile(launch)
    original = launch.RECORDER_BUILD
    WINDOW_FILE.parent.mkdir(exist_ok=True, parents=True)
    env = {"SPIRENET_DEMO_RATE": str(rate), "SPIRENET_DEMO_WINDOW": str(WINDOW_FILE)}
    if controls is not None:
        env["SPIRENET_DEMO_CONTROL"] = str(controls.folder.resolve())
    previous = {key: os.environ.get(key) for key in env}
    try:
        os.environ.update(env)
        launch.RECORDER_BUILD = demo_jar
        verified = launch.verify_target()
        if verified["stsrecorder@truth"]["sha256"] != launch.sha256_file(demo_jar):
            raise RuntimeError("测试副本未加载预期的演示扩展。")
        yield profile
    finally:
        launch.RECORDER_BUILD = original
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        launch.install_recorder()
