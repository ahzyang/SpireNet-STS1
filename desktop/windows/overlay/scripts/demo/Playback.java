package spirenet.demo;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

/** Render thread owns these controls. Python reads one complete snapshot per change. */
final class Playback {
    static final int RUN = 0, PAUSE = 1, STEP = 2;
    static final int MIN = 1, MAX = 20;
    static final int FAST = 1 << 7, SLOWER = 1 << 8, FASTER = 1 << 9;
    private final Path folder;
    private long nextRequest;
    private long nextEndPoll, holdAt;
    private String ending = "";
    private int points, visibleRows, totalRows;
    private int held, revision;
    private long frozenSince, frozenNanos, nextPreview;
    private String preview = "";
    private boolean initialized;
    int rate, phase;
    boolean rewards;
    private enum Opening { INACTIVE, DIALOGUE, REVEAL, WAITING }
    private Opening opening;
    private long nextOpeningPoll, freezeOpeningAt;

    Playback(int initial, Path folder) {
        this(initial,folder,false);
    }
    Playback(int initial, Path folder, boolean waitForPresenter) {
        this.folder = folder;
        opening = waitForPresenter && folder != null ? Opening.DIALOGUE : Opening.INACTIVE;
        if (initial < MIN || initial > MAX) throw new IllegalArgumentException("Invalid demo speed");
        rate = initial;
    }

    boolean paused() { return phase == PAUSE; }

    private boolean markOpening(String name, String value) {
        Path tmp=folder.resolve("opening.tmp");
        try {
            Files.write(tmp,value.getBytes(StandardCharsets.US_ASCII));
            Files.move(tmp, folder.resolve(name), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            return true;
        } catch(IOException retry) {
            return false;
        }
    }

    // Python has already stopped dispatching. Show all choices before freezing
    // the game, and require a fresh key edge (never carry a held F5 through loading).
    private void openingKeys(int pressed, boolean playing, long now) {
        if (!playing) return;
        if (opening == Opening.DIALOGUE && now >= nextOpeningPoll) {
            nextOpeningPoll=now+40_000_000L;
            if (Files.isRegularFile(folder.resolve("opening.wait"))) {
                opening=Opening.REVEAL;
                freezeOpeningAt=now+700_000_000L;
            }
        }
        if (opening == Opening.REVEAL && now >= freezeOpeningAt) {
            phase=PAUSE;
            if (markOpening("opening.ready","Neow")) {
                opening=Opening.WAITING;
                System.out.println("[SpireNetOpening] Neow held, waiting for F5");
            }
        } else if (opening == Opening.WAITING) {
            phase=PAUSE;
            boolean key=(pressed & 16)!=0;
            if (key || Files.isRegularFile(folder.resolve("opening.start"))) {
                if (markOpening("opening.started",key?"F5":"launcher")) {
                    opening=Opening.INACTIVE;
                    phase=RUN;
                    System.out.println("[SpireNetOpening] playing");
                }
            }
        }
    }

    boolean needsDetails() {
        return !paused() && ("win".equals(ending) || "loss".equals(ending));
    }

    void scoresReady(long now, int score, int visible, int count) {
        if (!needsDetails() || holdAt != 0 || visible == 0) return;
        points = score;
        visibleRows = visible;
        totalRows = count;
        holdAt = now;
    }

    // Let the original result screen finish its fade and score count before freezing updates.
    // All play controls stay disabled until the user closes the window or ends the session.
    private boolean result(long now) {
        if (folder == null) return false;
        if (holdAt == 0 && now >= nextEndPoll) {
            nextEndPoll = now + 80_000_000L;
            Path path = folder.resolve("result.phase");
            if (Files.isRegularFile(path)) {
                try {
                    String s = new String(Files.readAllBytes(path), StandardCharsets.US_ASCII);
                    if (!s.equals(ending) && ("advance".equals(s) || "win".equals(s) || "loss".equals(s) || "hold".equals(s))) {
                        int before = phase;
                        ending = s;
                        phase = RUN;
                        rewards = false;
                        rate = 4;
                        if (s.equals("hold")) holdAt = now;
                        publish(before, now);
                        System.out.println("[SpireNetResult] " + s);
                    }
                } catch (IOException retry) { /* retry on next poll */ }
            }
        }
        if (ending.isEmpty()) return false;
        if (holdAt != 0 && now >= holdAt && !paused()) {
            phase = PAUSE;
            publish(RUN, now);
            if (visibleRows > 0) {
                try {
                    Path file = folder.resolve("details.tmp");
                    String info = points + " " + visibleRows + " " + totalRows;
                    Files.write(file, info.getBytes(StandardCharsets.US_ASCII));
                    Files.move(file, folder.resolve("details.ready"),
                        StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
                } catch (IOException e) {
                    System.out.println("[SpireNetResult] detail acknowledgement failed " + e);
                }
            }
            System.out.println("[SpireNetResult] held " + ending);
        }
        return true;
    }

    // Bits 0..7 are F1..F8. A held key, including a key held across a focus
    // change, must not generate repeated commands.
    void keys(int mask, boolean active, boolean playing, long now) {
        if (result(now)) return;
        int pressed = mask & ~held;
        held = mask;
        if (!active || !playing) pressed = 0;
        int before = phase;
        if (!playing) phase = RUN;
        int oldRate = rate;
        // Unlike game shortcuts, the launcher's own control works with the game in the background.
        readRequest(now);
        for (int i = 0; i < 4; i++) if ((pressed & (1 << i)) != 0) rate = i + 1;
        if ((pressed & FAST) != 0) rate = MAX;
        int step = ((pressed & FASTER) != 0 ? 1 : 0) - ((pressed & SLOWER) != 0 ? 1 : 0);
        rate = Math.max(MIN, Math.min(MAX, rate + step));
        if (opening!=Opening.INACTIVE) {
            openingKeys(pressed,playing,now);
        } else {
            if ((pressed & 16) != 0) phase = paused() ? RUN : PAUSE;
            else if ((pressed & 32) != 0) phase = STEP;
            if ((pressed & 64) != 0) rewards = !rewards;
        }
        if (oldRate == rate && initialized && before == phase && (pressed & 64) == 0) return;
        publish(before, now);
    }

    // The launcher writes one integer by atomic rename. Consume that exact file once.
    // Subsequent keyboard changes must not be undone by an old launcher selection.
    private void readRequest(long now) {
        if (folder == null || now < nextRequest) return;
        nextRequest = now + 60_000_000L;
        Path request = folder.resolve("rate.request");
        if (!Files.isRegularFile(request)) return;
        Path selected = folder.resolve("rate.accepted");
        try {
            Files.move(request, selected, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            if (Files.size(selected) > 2) return;
            int value = Integer.parseInt(new String(Files.readAllBytes(selected), StandardCharsets.US_ASCII));
            if (value >= MIN && value <= MAX) rate = value;
        } catch (IOException | NumberFormatException ignored) {
            // A racing request is picked up on the next poll. Never affect game progress.
        }
    }

    // CommunicationMod publishes one stable state after an accepted command.
    // Stop immediately, even if the current draw budget contains more ticks.
    void reply(boolean cardReward, long now) {
        if (paused() || !(phase == STEP || (rewards && cardReward))) return;
        int before = phase;
        phase = PAUSE;
        publish(before, now);
    }

    private void publish(int before, long now) {
        if (before == PAUSE && !paused()) frozenNanos += Math.max(0, now - frozenSince);
        if (before != PAUSE && paused()) frozenSince = now;
        initialized = true;
        preview = "";
        nextPreview = 0;
        String state = rate + " " + phase + " " + frozenNanos + " " + (++revision);
        if (folder != null) {
            Path tmp = folder.resolve("playback.tmp");
            try {
                Files.write(tmp, state.getBytes(StandardCharsets.US_ASCII));
                Files.move(tmp, folder.resolve("playback.state"),
                    StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } catch (IOException e) {
                // Retry on the next draw if Windows held the old file open.
                initialized = false;
                if (revision == 1 || revision % 120 == 0)
                    System.out.println("[SpireNetControl] write failed " + e);
                return;
            }
        }
        System.out.println("[SpireNetControl] rate=" + rate + " phase=" + phase
            + " autoReward=" + rewards + " revision=" + revision + " pausedMs=" + frozenNanos / 1000000);
    }

    private static final String PREFIX = "Slay the Spire  |  SpireNet  "
        + ("S".equals(System.getenv("SPIRENET_DEMO_MODEL")) ? "19M 学生" : "4M 教师") + "  ·  ";

    String title(long now) {
        if (opening==Opening.WAITING)
            return PREFIX + "涅奥的初始奖励  |  按 F5 开始演示  ·  " + rate + "×";
        if (opening!=Opening.INACTIVE)
            return PREFIX + "正在打开涅奥的初始奖励…";
        if (!ending.isEmpty()) {
            String label = ending.equals("win") ? "已通关" : ending.equals("loss") ? "挑战失败" : "本局结束";
            return PREFIX + label
                + (!paused() ? "  ·  正在展开得分明细" :
                (visibleRows > 0 ? "  ·  " + points + " 分" : "") + "  |  关闭本窗口，或在演示中心点「关闭结算」");
        }
        if (paused() && folder != null && preview.isEmpty() && now >= nextPreview) {
            nextPreview = now + 100_000_000L;
            Path file = folder.resolve("next.txt");
            try {
                if (Files.isRegularFile(file)) {
                    String text = new String(Files.readAllBytes(file), StandardCharsets.UTF_8);
                    String prefix = revision + " ";
                    if (text.startsWith(prefix)) preview = text.substring(prefix.length());
                }
            } catch (IOException retryOnNextPoll) { /* A preview is optional. */ }
        }
        String mode = paused() ? "已暂停" : phase == STEP ? "单步中" : "播放中";
        return PREFIX + rate + "×  " + mode
            + (preview.isEmpty() ? "" : "  |  AI 下一步  " + preview)
            + "  |  −/+ 调速   F1–F4 低速   F8 20×   F5 " + (paused() ? "继续" : "暂停")
            + "   F6 单步   F7 选牌暂停" + (rewards ? "开" : "关");
    }
}
