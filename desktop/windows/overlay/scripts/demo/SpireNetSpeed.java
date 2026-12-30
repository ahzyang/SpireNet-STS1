package spirenet.demo;

import com.badlogic.gdx.Gdx;
import com.badlogic.gdx.backends.lwjgl.LwjglApplicationConfiguration;
import com.badlogic.gdx.backends.lwjgl.LwjglGraphics;
import com.evacipated.cardcrawl.modthespire.lib.SpireInstrumentPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePostfixPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpirePrefixPatch;
import com.evacipated.cardcrawl.modthespire.lib.SpireReturn;
import com.megacrit.cardcrawl.core.CardCrawlGame;
import com.megacrit.cardcrawl.core.Settings;
import com.megacrit.cardcrawl.dungeons.AbstractDungeon;
import com.megacrit.cardcrawl.rooms.AbstractRoom;
import com.megacrit.cardcrawl.screens.GameOverScreen;
import com.megacrit.cardcrawl.screens.GameOverStat;
import com.megacrit.cardcrawl.ui.buttons.ReturnToMenuButton;
import java.lang.management.ManagementFactory;
import java.lang.management.ThreadMXBean;
import java.lang.reflect.Field;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Locale;
import javassist.CannotCompileException;
import javassist.expr.ExprEditor;
import javassist.expr.MethodCall;
import org.lwjgl.opengl.Display;
import org.lwjgl.input.Keyboard;

/**
 * Demo extension of stsrecorder. Keep the recorder's fixed 1/60 s ticks and
 * all update hooks. Pace logic by elapsed time, independently of the display.
 */
@SpirePatch(clz = CardCrawlGame.class, method = "render")
public final class SpireNetSpeed {
    private static final int RATE = Integer.parseInt(
        System.getenv().getOrDefault("SPIRENET_DEMO_RATE", "1"));
    private static final FramePacer pacer = new FramePacer(RATE);
    private static final String CONTROL_DIR = System.getenv("SPIRENET_DEMO_CONTROL");
    private static final Playback playback = new Playback(RATE,
        CONTROL_DIR == null ? null : Paths.get(CONTROL_DIR), true);
    private static String title = "";
    private static long nextTitle;
    private static final ThreadMXBean threads = ManagementFactory.getThreadMXBean();
    private static LwjglApplicationConfiguration config;
    private static DemoWindow window;
    private static int startup, cap, combatFrames, combatSlow;
    private static long frameStart, interval, lastWork;
    private static boolean playing, combat;
    private static int sceneW, sceneH, windowW, windowH, x, y, w, h;
    private static final long[] frames = new long[300];
    private static int count, slow;
    private static long previous, elapsed;

    private static void configure() {
        try {
            Field field = LwjglGraphics.class.getDeclaredField("config");
            field.setAccessible(true);
            config = (LwjglApplicationConfiguration) field.get(Gdx.graphics);
            pacer.refresh(Display.getDesktopDisplayMode().getFrequency());
        } catch (ReflectiveOperationException | RuntimeException e) {
            System.out.println("[SpireNetPace] Using launch cap: " + e);
        }
    }

    private static void updateWindow(long now) {
        // Wait for the camera and BaseMod's backing texture to be initialized.
        try {
            if (++startup == 4 && !Display.isFullscreen()) window = new DemoWindow();
            if (window != null) {
                int hz = window.poll(now);
                if (config != null) pacer.refresh(hz);
            }
        } catch (Exception | LinkageError e) {
            System.out.println("[SpireNetWindow] Persistence unavailable: " + e);
            window = null;
        }
        int wanted = playback.paused() ? Math.min(30, pacer.cap()) : pacer.cap();
        if (config != null && cap != wanted) {
            cap = wanted;
            config.foregroundFPS = config.backgroundFPS = cap;
            System.out.printf(Locale.ROOT, "[SpireNetPace] hz=%d cap=%d thread_ms=%.2f work_ms=%.2f%n",
                pacer.hz(), cap, pacer.cpuMs, pacer.workMs);
        }
    }

    private static void controls(long now) {
        if (CONTROL_DIR == null) return;
        int mask = 0;
        if (Keyboard.isCreated()) {
            for (int i = 0; i < 8; i++)
                if (Keyboard.isKeyDown(Keyboard.KEY_F1 + i)) mask |= 1 << i;
            if (Keyboard.isKeyDown(Keyboard.KEY_MINUS) || Keyboard.isKeyDown(Keyboard.KEY_SUBTRACT))
                mask |= Playback.SLOWER;
            if (Keyboard.isKeyDown(Keyboard.KEY_EQUALS) || Keyboard.isKeyDown(Keyboard.KEY_ADD))
                mask |= Playback.FASTER;
        }
        boolean wasPaused = playback.paused();
        if (playback.needsDetails()) ScorePage.observe(now);
        playback.keys(mask, Display.isActive(), playing, now);
        if (!wasPaused && playback.paused()) {
            System.out.println("[SpireNetPause] screen=" + AbstractDungeon.screen + " mode=" + CardCrawlGame.mode);
        }
        pacer.speed(playback.rate);
        if (playing && now >= nextTitle) {
            String wanted = playback.title(now);
            if (!wanted.equals(title)) Display.setTitle(title = wanted);
            nextTitle = now + 100_000_000L;
        }
    }

    // Only the native end screen can own the Continue button. Advance it once,
    // then wait until the game itself has drawn all the animated score rows.
    private static final class ScorePage {
        static boolean opened, warning, reported;
        static int lastVisible = -1;
        static int drawCount;
        static long changedAt;
        static Field button, stats, showing, score;
        static GameOverScreen screen() {
            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.DEATH)
                return AbstractDungeon.deathScreen;
            if (AbstractDungeon.screen == AbstractDungeon.CurrentScreen.VICTORY)
                return AbstractDungeon.victoryScreen;
            return null;
        }
        static Field field(String key) throws NoSuchFieldException {
            Field f = GameOverScreen.class.getDeclaredField(key);
            f.setAccessible(true);
            return f;
        }
        static void init() throws NoSuchFieldException {
            if (showing != null) return;
            button = field("returnButton");
            stats = field("stats");
            score = field("score");
            showing = field("showingStats");
        }
        static void warn(Exception ex) {
            if (!warning) System.out.println("[SpireNetResult] score display error " + ex);
            warning = true;
        }
        static void observe(long now) {
            GameOverScreen result = screen();
            if (result == null) {
                if (!reported) System.out.println("[SpireNetScore] waiting for native screen: " + AbstractDungeon.screen);
                reported = true;
                return;
            }
            try {
                init();
                if (!showing.getBoolean(result)) {
                    ReturnToMenuButton next = (ReturnToMenuButton) button.get(result);
                    if (!opened && next != null && next.show && next.hb != null) {
                        opened = true;
                        next.hb.clicked = true;
                        System.out.println("[SpireNetResult] opened score details once");
                    }
                    return;
                }
                opened = true;
                java.util.List<?> rows = (java.util.List<?>) stats.get(result);
                if (rows == null || rows.isEmpty()) return;
                int visible = 0;
                for (Object row : rows) if (!((GameOverStat)row).hidden) visible++;
                int points = score.getInt(result);
                if (visible != lastVisible) {
                    changedAt = now;
                    lastVisible = visible;
                    drawCount = 0;
                    System.out.println("[SpireNetScore] rows=" + visible + "/" + rows.size() + " points=" + points);
                }
                if (visible == rows.size() && drawCount >= 2 && now - changedAt >= 750_000_000L) {
                    System.out.println("[SpireNetScore] detailed draws=" + drawCount + " active=" + AbstractDungeon.screen);
                    playback.scoresReady(now, points, visible, rows.size());
                }
            } catch (ReflectiveOperationException | RuntimeException e) { warn(e); }
        }
    }

    @SpirePatch(clz = GameOverScreen.class, method = "renderStatsScreen")
    public static class ScoreDrawn {
        @SpirePostfixPatch
        public static void Postfix(GameOverScreen __instance) {
            if (playback.needsDetails() && __instance == ScorePage.screen()) ScorePage.drawCount++;
        }
    }

    @SpirePatch(cls = "communicationmod.CommunicationMod", method = "sendGameState")
    public static class Decision {
        @SpirePostfixPatch
        public static void Postfix() {
            if (CONTROL_DIR != null && CardCrawlGame.mode == CardCrawlGame.GameMode.GAMEPLAY) {
                playback.reply(AbstractDungeon.screen == AbstractDungeon.CurrentScreen.CARD_REWARD,
                    System.nanoTime());
            }
        }
    }

    // The game creates its camera and BaseMod render target once. Only scale
    // the final viewport, never recreate gameplay objects during a resize.
    @SpirePrefixPatch
    public static void beforeRender() {
        frameStart = System.nanoTime();
        playing = CardCrawlGame.mode == CardCrawlGame.GameMode.GAMEPLAY;
        int width = Gdx.graphics.getBackBufferWidth();
        int height = Gdx.graphics.getBackBufferHeight();
        if (width <= 0 || height <= 0) {
            playing = false;
            pacer.begin(frameStart, false);
            return;
        }
        if (sceneW == 0) {
            sceneW = width;
            sceneH = height;
            if (!Display.isFullscreen()) Display.setResizable(true);
            configure();
            System.out.println("[SpireNetSpeed] rate=" + RATE
                + " canvas=" + sceneW + "x" + sceneH
                + " resizable=" + Display.isResizable()
                + " language=" + Settings.language
                + " delta=" + Gdx.graphics.getDeltaTime());
        }
        controls(frameStart);
        updateWindow(frameStart);
        if (playback.paused()) pacer.freeze();
        else pacer.begin(frameStart, playing);
        if (width != windowW || height != windowH) {
            fit(width, height);
        }
        Gdx.gl.glViewport(x, y, w, h);
        recordFrame(frameStart);
        combat = playing && AbstractDungeon.currMapNode != null
            && AbstractDungeon.currMapNode.room != null
            && AbstractDungeon.currMapNode.room.phase == AbstractRoom.RoomPhase.COMBAT;
    }

    @SpirePostfixPatch
    public static void afterRender() {
        if (!playing || playback.paused() || config == null) return;
        long end = System.nanoTime();
        lastWork = end - frameStart;
        long cpu = threads.isCurrentThreadCpuTimeSupported() ? threads.getCurrentThreadCpuTime() : -1L;
        pacer.observe(end, cpu, lastWork, interval);
    }

    static void fit(int width, int height) {
        windowW = width;
        windowH = height;
        double scale = Math.min((double) width / sceneW, (double) height / sceneH);
        w = Math.max(1, (int) Math.round(sceneW * scale));
        h = Math.max(1, (int) Math.round(sceneH * scale));
        x = (width - w) / 2;
        y = (height - h) / 2;
    }

    // ScreenShake.update() sometimes reapplies the logical 1600x900 viewport
    // inside a tick, after beforeRender(). Restore the fitted client viewport
    // once after the whole batch, before the game starts drawing this frame.
    public static void restoreView() {
        if (w > 0 && h > 0 && (windowW != sceneW || windowH != sceneH))
            Gdx.gl.glViewport(x, y, w, h);
    }

    // CommunicationMod moves the cursor and reads it back via InputHelper.
    // Keep both operations in the logical canvas, never warp the desktop mouse.
    private static final String INPUT = "com.badlogic.gdx.backends.lwjgl.LwjglInput";
    private static int virtualX = 10, virtualY = 450;
    private static int moves;

    @SpirePatch(cls = INPUT, method = "setCursorPosition")
    public static class Move {
        @SpirePrefixPatch
        public static SpireReturn<Void> Prefix(Object __instance, int px, int py) {
            virtualX = px;
            virtualY = py;
            moves++;
            return SpireReturn.Return();
        }
    }

    @SpirePatch(cls = INPUT, method = "getX", paramtypez = {})
    public static class ReadX {
        @SpirePrefixPatch
        public static SpireReturn<Integer> Prefix(Object __instance) {
            return SpireReturn.Return(virtualX);
        }
    }

    @SpirePatch(cls = INPUT, method = "getY", paramtypez = {})
    public static class ReadY {
        @SpirePrefixPatch
        public static SpireReturn<Integer> Prefix(Object __instance) {
            return SpireReturn.Return(virtualY);
        }
    }

    @SpirePatch(cls = INPUT, method = "setCursorCatched")
    public static class NoCapture {
        @SpirePrefixPatch
        public static SpireReturn<Void> Prefix(Object __instance, boolean grab) {
            return grab ? SpireReturn.Return() : SpireReturn.Continue();
        }
    }

    @SpirePatch(cls = "com.badlogic.gdx.backends.lwjgl.LwjglGraphics", method = "setCursor")
    public static class KeepSystemPointer {
        @SpirePrefixPatch
        public static SpireReturn<Void> Prefix(Object __instance) {
            return SpireReturn.Return();
        }
    }

    @SpirePatch(cls = "com.megacrit.cardcrawl.core.GameCursor", method = "render")
    public static class HideGamePointer {
        @SpirePrefixPatch
        public static SpireReturn<Void> Prefix(Object __instance) {
            return SpireReturn.Return();
        }
    }

    // Spine runs during drawing, not on every logic update. Keep the fixed
    // delta for gameplay, recording, RNG and CommunicationMod.
    public static float animationDelta(float original) {
        if (playback.paused()) return 0f;
        return playing ? pacer.animation : original;
    }

    private static ExprEditor spine() {
        return new ExprEditor() {
            @Override
            public void edit(MethodCall call) throws CannotCompileException {
                if (call.getClassName().equals("com.esotericsoftware.spine.AnimationState")
                        && call.getMethodName().equals("update") && call.getSignature().equals("(F)V")) {
                    call.replace("{ $proceed(spirenet.demo.SpireNetSpeed.animationDelta($1)); }");
                }
            }
        };
    }

    @SpirePatch(cls = "com.megacrit.cardcrawl.characters.AbstractPlayer", method = "renderPlayerImage")
    public static class HeroAnimation {
        @SpireInstrumentPatch
        public static ExprEditor Instrument() { return spine(); }
    }

    @SpirePatch(cls = "com.megacrit.cardcrawl.monsters.AbstractMonster", method = "render")
    public static class EnemyAnimation {
        @SpireInstrumentPatch
        public static ExprEditor Instrument() { return spine(); }
    }

    private static void recordFrame(long now) {
        interval = 0;
        if (!playing || playback.paused()) {
            previous = elapsed = 0;
            count = slow = combatFrames = combatSlow = 0;
            return;
        }
        if (previous == 0) {
            previous = now;
            return;
        }
        long dt = now - previous;
        interval = dt;
        previous = now;
        frames[count++] = dt;
        elapsed += dt;
        if (dt > 33333333L) slow++;
        if (combat) {
            combatFrames++;
            if (dt > 33333333L) combatSlow++;
        }
        if (dt > 50000000L) {
            System.out.printf(Locale.ROOT,
                "[SpireNetStall] floor=%d combat=%s interval_ms=%.1f previous_work_ms=%.1f active=%s%n",
                AbstractDungeon.floorNum, combat, dt / 1e6, lastWork / 1e6, Display.isActive());
        }
        if (count < frames.length) return;
        Arrays.sort(frames);
        System.out.printf(Locale.ROOT,
            "[SpireNetFrames] window=%dx%d viewport=%dx%d active=%s fps=%.1f p95_ms=%.1f max_ms=%.1f over33ms=%d/%d"
            + " combat_over33ms=%d/%d hz=%d cap=%d thread_ms=%.2f work_ms=%.2f virtual_moves=%d%n",
            windowW, windowH, w, h, Display.isActive(), count * 1e9 / elapsed,
            frames[count * 95 / 100 - 1] / 1e6, frames[count - 1] / 1e6, slow, count,
            combatSlow, combatFrames, pacer.hz(), cap, pacer.cpuMs, pacer.workMs, moves);
        count = slow = combatFrames = combatSlow = 0;
        elapsed = 0;
    }

    public static int ticks() {
        if (playback.paused()) return 0;
        return CardCrawlGame.mode == CardCrawlGame.GameMode.GAMEPLAY ? pacer.ticks : 1;
    }

    @SpireInstrumentPatch
    public static ExprEditor Instrument() {
        return new ExprEditor() {
            @Override
            public void edit(MethodCall call) throws CannotCompileException {
                if (call.getClassName().equals("com.megacrit.cardcrawl.core.CardCrawlGame")
                        && call.getMethodName().equals("update") && call.getSignature().equals("()V")) {
                    call.replace("{ int n = spirenet.demo.SpireNetSpeed.ticks();"
                        + " if (n > 0) { $proceed($$); }"
                        + " for (int i = 1; i < n && spirenet.demo.SpireNetSpeed.ticks() > 1; i++)"
                        + " { $proceed($$); }"
                        + " if (n > 0) spirenet.demo.SpireNetSpeed.restoreView(); }");
                }
            }
        };
    }
}
