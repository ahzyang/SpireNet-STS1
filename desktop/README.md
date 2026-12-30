# 实机启动器源码

[English](README.en.md) · [安装与快捷键](https://github.com/ahzyang/SpireNet-STS1/blob/plus3-5440-20261230/docs/desktop.md)

Windows v1.3.1 的 WPF 入口在 `windows/Launcher.cs`，控制面板、运行前检查和输入处理分别见 XAML、`CheckPC.cs` 和 `SeedUI.cs`。`overlay/` 保存实际打包的 Python 和 Java 更新代码，原内层路径 `vendor/toolkit` 在此缩写成 `toolkit`。`mac/` 记录 Apple 芯片预览版的启动、配置检查与控制窗口代码。

## 编译 Windows 前端

1. 在 [Release](https://github.com/ahzyang/SpireNet-STS1/releases/tag/plus3-5440-20261230) 下载并校验 `SpireNet-Live-source.zip`。其中有同版源码，以及构建需要的 `windows/resources/Speed.zip` 与 `CheckLibrary.class`。仓库源码不带二进制资源。
2. 在 Windows x64，使用带 WPF 和 C# 编译器的 .NET Framework 4.x，在解压目录下的 `windows` 中运行 `.\build.ps1`。脚本先核验两份资源，再在 `build` 中生成实战、演示中心和检查器三个程序。
3. 如需测试编译结果，在实机完整包的**副本**中一起替换三个程序。内层程序与运行环境需要完整包提供。保留原始下载以便还原。

构建复用经过验证的原生组件和 Java 补丁。仅改动 `overlay/` 中的源文件不会重制这些组件。Mac 部分是交叉构建的源码快照，没有附带可直接复现完整应用的签名及环境。两个平台的运行包都不含游戏。
