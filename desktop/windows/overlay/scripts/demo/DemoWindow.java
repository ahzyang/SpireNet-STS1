package spirenet.demo;

import com.sun.jna.Memory;
import com.sun.jna.Native;
import com.sun.jna.Pointer;
import com.sun.jna.WString;
import com.sun.jna.win32.StdCallLibrary;
import java.io.IOException;
import java.io.InputStream;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;
import java.util.Properties;
import org.lwjgl.opengl.Display;

/** Access only this JVM's LWJGL window. Keep settings outside the resettable game profile. */
final class DemoWindow {
    interface User32 extends StdCallLibrary {
        int GetWindowRect(Pointer window, int[] out);
        int GetClientRect(Pointer window, int[] out);
        int IsZoomed(Pointer window);
        int IsIconic(Pointer window);
        int SetWindowPos(Pointer window, Pointer after, int x, int y, int w, int h, int flags);
        int ShowWindow(Pointer window, int cmd);
        Pointer MonitorFromRect(int[] rect, int flags);
        int GetMonitorInfoW(Pointer monitor, Pointer info);
        int EnumDisplaySettingsW(WString name, int mode, Pointer settings);
    }

    private final User32 api;
    private final Pointer window;
    private final Path path;
    private final int[] rect = new int[4], client = new int[4];
    private final Memory info = new Memory(104);  // MONITORINFOEXW
    private final Memory mode = new Memory(220);  // DEVMODEW
    private int x, y, w, h, hz;
    private boolean maximized;
    private long nextPoll, nextRefresh;
    private String last;

    private static Object field(Class<?> type, Object obj, String name) throws ReflectiveOperationException {
        Field f = type.getDeclaredField(name);
        f.setAccessible(true);
        return f.get(obj);
    }

    DemoWindow() throws Exception {
        Object display = field(Display.class, null, "display_impl");
        long handle = (Long) field(display.getClass(), display, "hwnd");
        if (handle == 0) throw new IOException("LWJGL window unavailable");
        window = Pointer.createConstant(handle);
        // ModTheSpire can outlive the LWJGL window after the user closes it.
        // Report this game's own handle once, without changing its activation.
        String control = System.getenv("SPIRENET_DEMO_CONTROL");
        if (control != null) {
            try {
                Files.write(Paths.get(control, "game.window"),
                    Long.toString(handle).getBytes(StandardCharsets.US_ASCII));
            } catch (IOException e) {
                System.out.println("[SpireNetWindow] handle report unavailable " + e);
            }
        }
        api = (User32) Native.loadLibrary("user32", User32.class);
        path = Paths.get(System.getenv("SPIRENET_DEMO_WINDOW"));
        hz = Display.getDesktopDisplayMode().getFrequency();
        if (!readBounds()) throw new IOException("No client area");
        remember();
        restore();
        nextPoll = System.nanoTime() + 300_000_000L;
    }

    private boolean readBounds() {
        return api.IsIconic(window) == 0 && api.GetWindowRect(window, rect) != 0
            && api.GetClientRect(window, client) != 0 && client[2] > 0 && client[3] > 0;
    }

    private void remember() {
        maximized = api.IsZoomed(window) != 0;
        if (!maximized) {
            x = rect[0];
            y = rect[1];
            w = client[2];
            h = client[3];
        }
    }

    private boolean monitor(int[] bounds) {
        Pointer target = api.MonitorFromRect(bounds, 2); // nearest if the previous screen was unplugged
        info.setInt(0, (int) info.size());
        return target != null && api.GetMonitorInfoW(target, info) != 0;
    }

    private void restore() {
        if (!Files.isRegularFile(path)) return;
        try (InputStream in = Files.newInputStream(path)) {
            Properties p = new Properties();
            p.load(in);
            int left = Integer.parseInt(p.getProperty("x"));
            int top = Integer.parseInt(p.getProperty("y"));
            int width = Integer.parseInt(p.getProperty("width"));
            int height = Integer.parseInt(p.getProperty("height"));
            if (width < 1 || height < 1 || width > 65535 || height > 65535
                    || Math.abs((long) left) > 100000 || Math.abs((long) top) > 100000) return;
            int dw = rect[2] - rect[0] - client[2], dh = rect[3] - rect[1] - client[3];
            if (!monitor(new int[]{left, top, left + width + dw, top + height + dh})) return;
            int minX = info.getInt(20), minY = info.getInt(24);
            int maxX = info.getInt(28), maxY = info.getInt(32);
            width = Math.min(width + dw, maxX - minX);
            height = Math.min(height + dh, maxY - minY);
            left = Math.max(minX, Math.min(left, maxX - width));
            top = Math.max(minY, Math.min(top, maxY - height));
            if (api.SetWindowPos(window, null, left, top, width, height, 0x14) == 0) return;
            if (readBounds()) remember();
            if (Boolean.parseBoolean(p.getProperty("maximized"))) api.ShowWindow(window, 3);
        } catch (IOException | IllegalArgumentException e) {
            System.out.println("[SpireNetWindow] Using default bounds: " + e);
        }
    }

    private void save() throws IOException {
        String value = "x=" + x + "\ny=" + y + "\nwidth=" + w + "\nheight=" + h
            + "\nmaximized=" + maximized + "\n";
        if (value.equals(last)) return;
        Path tmp = Files.createTempFile(path.getParent(), "demo-window-", ".tmp");
        try {
            Files.write(tmp, value.getBytes(StandardCharsets.US_ASCII));
            Files.move(tmp, path, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            last = value;
            System.out.println("[SpireNetWindow] " + value.trim().replace('\n', ' '));
        } finally {
            Files.deleteIfExists(tmp);
        }
    }

    int poll(long now) throws IOException {
        if (now < nextPoll) return hz;
        nextPoll = now + 250_000_000L;
        if (!readBounds()) return hz;
        remember();
        if (now >= nextRefresh && monitor(rect)) {
            nextRefresh = now + 2_000_000_000L;
            mode.clear();
            mode.setShort(68, (short) mode.size());
            WString device = new WString(info.getWideString(40));
            if (api.EnumDisplaySettingsW(device, -1, mode) != 0) {
                int frequency = mode.getInt(184);
                if (frequency >= 24 && frequency <= 1000) hz = frequency;
            }
        }
        save();
        return hz;
    }
}
