# Steam launcher sources

[简体中文](README.md) · [Setup and shortcuts](https://github.com/ahzyang/SpireNet-STS1/blob/plus3-5440-20261230/docs/desktop.en.md)

The Windows v1.3.1 WPF entry point is `windows/Launcher.cs`. See the XAML views, `CheckPC.cs` and `SeedUI.cs` for the dashboard, readiness checks and seed entry. The shipped Python and Java updates are in `overlay/`, where `toolkit` represents the original `vendor/toolkit` directory. The `mac/` snapshot covers the Apple silicon preview launcher, configuration checks and control window.

## Build the Windows front end

1. Download and verify `SpireNet-Live-source.zip` from the [release](https://github.com/ahzyang/SpireNet-STS1/releases/tag/plus3-5440-20261230). It includes these sources plus `windows/resources/Speed.zip` and `CheckLibrary.class`. The Git checkout omits binary resources.
2. On Windows x64 with .NET Framework 4.x, WPF and the C# compiler, run `.\build.ps1` from the extracted `windows` folder. The script checks the two resource digests, then writes three executables to `build`.
3. Test in a **copy** of the complete Windows desktop package. Replace all three executables together. Keep the original download for rollback. The full package supplies the application and runtime archives.

The build reuses the verified native components and Java overlay. Edits to the overlay sources alone will not rebuild these binaries. The Mac cross-build snapshot omits the signing and packaging environment. Both platforms require a separate game installation for live play.
