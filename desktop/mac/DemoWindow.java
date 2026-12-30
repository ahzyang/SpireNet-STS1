package spirenet.demo;

/** LWJGL owns the Mac window. Keep all Win32 and JNA calls out of this build. */
final class DemoWindow {
    private final int hz;
    DemoWindow() {
        int value = 60;
        try {
            Class<?> screen = Class.forName("org.lwjgl.opengl.Display");
            Object mode = screen.getMethod("getDesktopDisplayMode").invoke(null);
            int n = (Integer)mode.getClass().getMethod("getFrequency").invoke(mode);
            if (n >= 24 && n <= 240) value = n;
        } catch (ReflectiveOperationException | RuntimeException ignored) {
            // On variable-refresh displays the conservative default is 60 Hz.
        }
        hz = value;
    }
    int poll(long now) { return hz; }
}
