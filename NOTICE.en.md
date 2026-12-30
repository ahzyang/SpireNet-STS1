# Scope and attribution

[中文](NOTICE.md) · [Project overview](README.en.md)

SpireNet-STS1 is an independent research project. It distributes code, experiment records, and documented numeric features. We trained these policies on the original game's simulator without importing pretrained weights from the sequel. The game and its assets, player saves, Workshop mods, third-party pretrained weights, and local accounts are excluded.

- [YuuLuo/SpireNet](https://github.com/YuuLuo/spirenet/tree/192d5c650e8156481db515c67fc5fa182e6c7a13) contributed the Transformer components and HL-Gauss functions used in [blocks.py](spire1/blocks.py). We adapted the curriculum and training procedure. [Upstream MIT notice](LICENSE.spirenet)
- [sts_lightspeed](https://github.com/bpblakely/sts_lightspeed/tree/f45634933959aa2c8159cf4a7366190fbed3f8d2) supplies the native training environment. The build verifies the SHA-256 of a pinned revision. [MIT notice](LICENSE.engine)
- The optional live bridge uses [sts-lightspeed-toolkit](https://github.com/bpblakely/sts-lightspeed-toolkit/tree/f46fed59175646254b284c27e677a9b32ca5b748). Live play requires your own installed copy of the game and the required mods. The training path runs independently. [MIT notice](LICENSE.toolkit)
- Build inputs include [pybind11](https://github.com/pybind/pybind11/tree/787d2c88cafa4d07fb38c9519c485a86323cfcf4) and [nlohmann/json](https://github.com/nlohmann/json/tree/0b345b20c888f7dc8888485768e4bf9a6be29de0). Source builds download the necessary tools. See the [pybind11 notice](LICENSE.pybind11) and upstream licenses.
- Optional English card vectors by t22000t are marked CC BY 4.0. We reordered entries by simulator ID and zero-filled missing entries. [Source, changes and hashes](data/SOURCES.md) and [mapping](data/catalog.json)

The Windows bundle also contains the simulator extension, replay executable and environment checker compiled with LLVM-MinGW, our inference weights and a standalone web page. The `licenses/` directory includes relevant notices for pybind11, nlohmann/json, LLVM and MinGW-w64. To rebuild native components, use `setup-windows.cmd --rebuild` from source. Python, PyTorch and the game are separate installations.

Each upstream notice applies to its respective materials. This project is unaffiliated with the game's developers.

The [separate desktop builds](docs/desktop.en.md) bundle their runtime, model weights, helper programs and bridge components. The Windows package includes component notices under `程序/许可与来源`. You must supply the Steam game and Workshop dependencies. The public evaluation records are numerical simulations. The desktop viewers include derived demonstration summaries.
