# 0bug · MuJoCo 推理

## 从本仓库生成本地包

Git 分支提供代码和训练配置。运行前需生成网格和 MJCF，并把训练得到的 ONNX 放在 `weights/mimicnow_best.onnx`。已拿到本地交付包时，请直接使用包内的 `start.bat`。

在训练项目根目录用训练环境运行以下命令，将导出的 ONNX 复制到 Windows 本机对应目录。

```bash
python -m wheel_legged_gym.scripts.export_mimicnow_onnx logs/mimicnow/quality/final.pt mujoco_test/weights/mimicnow_best.onnx --verify
```

在 Windows 的 `mujoco_test` 目录执行以下命令。模型生成读取上级目录的 `assets/0bug`。使用 64 位 Python 3.13。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt fast-simplification==0.2.0
.\.venv\Scripts\python.exe build.py
.\start.bat
```

## 手动驾驶

解压后双击 **start.bat**。Windows 需要 64 位 Python 3.13，首次运行需联网安装依赖。程序在 `%LOCALAPPDATA%\0bug-mujoco\py313-v1` 建立独立环境。打开窗口即为手动模式，默认在平地上静止。

| 按键 | 操作 |
| --- | --- |
| W / S | 按住前进 / 后退，松开减速 |
| A / D | 按住左转 / 右转，松开回正 |
| 空格 | 立即清零速度和转向指令 |
| Q / E | 降低 / 提高目标速度，每次 0.2 m/s |
| F | 在 12、16、20 cm 三档高度间切换 |
| 1 / 2 / 3 / 4 / 5 | 平地 / 坡道 / 台阶 / 起伏路 / 综合路线 |
| R / P / M | 复位 / 暂停或继续 / 自动演示或返回手动 |
| 鼠标左键拖动 / 滚轮 | 转动视角 / 缩放 |
| Esc | 退出 |

切换地形会重置车辆。按住 W 即沿车头方向进入障碍。窗口左上角显示目标值和实际值。模拟器使用 100 Hz 控制，策略由 ONNX Runtime 在 CPU 上运行。仅供仿真。


## 可选的开发测试

有多份权重时按 Tab 轮换。可选文件名为 `mimicnow_5min.onnx`、`mimicnow_early.onnx`、`mimicnow_fast.onnx`、`mimicnow_terrain.onnx` 与本项目按机体 −X 方向训练的原版学生 `model_15000.onnx`。仓库自带的第 50,000 轮策略方向相反。

`start.bat --check --track mixed` 可无界面测试综合路线。省略地形默认测试平地的前进、转向、变高与倒车。脚本 `compare.py` 可同时回放原版和新版并录制视频，需另在开发环境安装 `pillow`、`imageio-ffmpeg` 和 `mujoco==4.2.0`。

网格作了轻量化处理，车轮用半径 0.06 m 的圆柱碰撞。URDF 的车轮主惯量略微违反三角不等式，构建时将 Izz 从 0.00068188 调整为 0.000681 kg·m²。车身初始高度设为 0.19 m 避免穿地。
