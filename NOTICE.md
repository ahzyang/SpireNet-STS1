# 项目范围与来源

[English](NOTICE.en.md)

这是独立研究项目，供下载、评测和接续训练。仓库仅提供研究代码、实验记录及带来源说明的数值特征。模型由本项目在一代模拟环境训练，未混入塔二预训练权重。Steam 游戏、本体资源、用户存档、Workshop 模组、第三方预训练模型和本地登录配置均不随仓库发布。

- 模型参考 [YuuLuo/SpireNet](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13)。Transformer 模块和 HL-Gauss 函数位于 [blocks.py](spire1/blocks.py)，课程与训练方式有适配。保留 [上游 MIT 声明](LICENSE.spirenet)。
- 原生训练环境使用 [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed/tree/f45634933959aa2c8159cf4a7366190fbed3f8d2)，见 [MIT 声明](LICENSE.engine)。安装脚本会下载固定提交并验证 SHA-256。
- 可选本地实战接口依赖 [sts-lightspeed-toolkit](https://github.com/bpblakely/sts-lightspeed-toolkit/tree/f46fed59175646254b284c27e677a9b32ca5b748)，见 [MIT 声明](LICENSE.toolkit)。需要使用者自行安装合法持有的游戏及模组，公开的续训流程不启动游戏。
- 构建使用 [pybind11](https://github.com/pybind/pybind11/tree/787d2c88cafa4d07fb38c9519c485a86323cfcf4) 和 [nlohmann/json](https://github.com/nlohmann/json/tree/0b345b20c888f7dc8888485768e4bf9a6be29de0)。保留 [pybind11 声明](LICENSE.pybind11)。相关源文件及工具在构建时下载，各自许可见上游。
- 可选卡牌数值向量来自 t22000t 的英文卡牌嵌入数据集，按 CC BY 4.0 提供。项目按模拟器枚举重新排序，缺失项填零。见[完整出处、变更和哈希](data/来源.md)及[映射表](data/catalog.json)。

Windows 快速包额外包含使用 LLVM-MinGW 编译的模拟器扩展、回放和环境检查程序，以及本项目推理权重和静态展示页。包内的 `licenses/` 目录附带构建所用 pybind11、nlohmann/json、LLVM 和 MinGW-w64 相关声明。可用源码仓库的 `setup-windows.cmd --rebuild` 重新构建原生组件。Python、PyTorch 和游戏不随包分发。

以上声明分别适用于对应的第三方材料，项目与游戏开发商无从属关系。

[独立实机版](docs/desktop.md)随包提供运行环境、权重、辅助程序及桥接组件。Windows 完整包的组件声明位于 `程序/许可与来源`。游戏和工坊依赖由用户通过 Steam 安装。公开评测原始动作来自模拟器，实机演示包内另有示例复盘摘要。
