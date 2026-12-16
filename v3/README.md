# AOI 智能复判系统 V3

本目录可以单独复制。程序入口为 `main.py`，打包入口为 `build.py`。原版仍在仓库根目录。V3 使用自己的配置、历史、日志和 Windows 开机自启项。两版保留同一单实例限制，切换前请退出旧版，开机自启只选其中一个版本。

## Windows 打包

在 V3 目录使用现有的 Windows 打包环境执行以下命令。使用完整设备依赖时，请沿用现场可用的 Python、PyTorch 和 Paddle 版本。依赖清单没有锁定版本，尚未验证 Windows 7 兼容性。

```bat
cd v3
python -m pip install -r requirements-all.txt
python build.py --resources "D:\AI-Repair"
```

将示例路径换为已有安装目录。脚本只从这里读取 `model/`、`temp/` 和 `img/click.jpg`。如果资源已放在 V3 对应目录中，直接执行 `python build.py`。仅打包奔创 SMT、SMTv2 的 ONNX 功能可用 `requirements.txt`，V4 的异物检测需要额外安装 ultralytics 和 PyTorch 等依赖。

生成目录为 `v3/dist/AOI智能复判系统V3.月.日/`。首次部署复制整个目录到可写位置。重复构建会重建同日输出目录，请将现场运行目录与打包目录分开。打包不会复制旧版的配置、历史、日志或处理进度。首次启动在系统设置中指定设备与输入输出路径。

## 现场资源

本仓库没有训练权重和现场专用模板。缺少权重时仍可生成程序，不能据此判定模型已可用。请按实际设备准备可信来源的文件。打包结束会提示当前奔创规则所缺的模型及缺少的可选依赖。

| 设备 | 需要的资源，默认位于 model/ |
| --- | --- |
| 奔创 SMTv2 | benchuang_obb.onnx，以及 benchuangV2.xlsx 中启用的分类模型，默认包括 benchuang_cls_RC.onnx、benchuang_cls_ic.onnx、benchuang_cls_diode.onnx |
| 奔创 SMT | benchuang_obb.onnx，以及 benchuangV4.xlsx 中启用的模型，使用异物规则时还需要 feiliao.pt |
| 奔创 | benchuang.pth |
| 神州 | vgg16-397923af.pth、shenzhou.pth |
| 神州 SMT | shenzhou_rc.pth |
| Saki | saki.pt，另需程序目录下的 temp/ 模板和 img/click.jpg |
| KY | ky.pt、PP-LCNet_x1_0_doc_ori/ 完整目录 |
| 智能电动异物检测 | yw.pth、yw.pkl |

## 规则和数据

- `benchuangV2.xlsx` 和 `benchuangV4.xlsx` 仍分别对应 XML 的 Type 和 CSV 的 NG_NAME。两张表放在 EXE 旁，软件版本号 V3 不影响规则表名称。
- 复判记录写入 `history.csv`，统计使用可重建的 `history.sqlite3` 索引。运行日志为 `check.log`，每份约 1 MiB，保留 5 份轮转备份。
- 现场模型、模板、配置、运行数据及构建产物不提交到 Git。
