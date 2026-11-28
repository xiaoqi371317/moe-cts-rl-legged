# 0bug 本地推理包

- `0bug_student.onnx`：第 50,000 轮的学生策略和共享 Actor；只需 CPU，无需 CUDA 或 Isaac Gym。
- `model_50000.pt`：完整训练检查点，用于复现或继续训练；只做推理不用它。
- `assets/0bug/urdf/0bug.urdf`、`assets/0bug/meshes/`：机器人 URDF 和网格。请保持相对路径不变。
- `infer.py`：运行一次策略推理。仿真地形、传感器反馈和闭环控制不包含在这个脚本里；原 Isaac Gym 环境与地形生成器仍在同级的 `../moectswheel/`。

## 运行一次

```bash
cd ~/桌面/moe/0bug_local_inference
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python infer.py
```

默认使用一组静止姿态示例观测，打印六个动作，不驱动机器人。已有归一化观测时，可用 `python infer.py --input observations.npz`，NPZ 中提供 `obs` 和 `obs_history`。

## 接入闭环仿真

输入为 `float32`：`obs[N,25]`、`obs_history[N,125]`；输出 `actions[N,6]`，不是力矩。关节顺序：`lf0_Joint, lf1_Joint, l_wheel_Joint, rf0_Joint, rf1_Joint, r_wheel_Joint`。默认关节角依次为 `[0.2, 0.4, 0, -0.2, -0.4, 0]` rad。

| `obs` 索引（从 0 开始） | 字段 | 预处理 |
| --- | --- | --- |
| `0:3` | 机身坐标系角速度 XYZ | ×0.25 |
| `3:6` | 单位重力方向在机身坐标系的投影 | 无 |
| `6:9` | 机身 X 速度指令、偏航角速度指令、车身目标高度 | 分别 ×2、×0.25、×5 |
| `9:13` | 四个腿关节位置偏差（左髋、左膝、右髋、右膝） | 减各自默认角 |
| `13:19` | 六个关节的速度 | ×0.05 |
| `19:25` | 上一次实际送给环境的六个动作 | 无 |

- **车头是机身 `−X`**：实车方向前进 `0.75 m/s` 应给策略 `cmd_x = -0.75`，不要再翻转关节输出。训练高度指令范围为 `0.10–0.20 m`，表示车身目标高度，不是跳跃。
- `obs_history` 每次策略更新追加一帧，按从旧到新拼接五帧；重置时用初始观测填满。策略周期为 `0.01 s`（100 Hz），仿真步长 `0.005 s`；原环境当前帧 `obs` 裁剪至 `[-100,100]`，历史拼接发生于该裁剪之前。
- 原环境将动作裁剪至 `[-100,100]`，四个腿关节的位置目标为默认角加 `0.5 × 动作`，目标角速度为 0，`Kp=20`、`Kd=1`；两个轮关节用 `10 × 动作` 作角速度目标，`Kp=0`、`Kd=0.2`。仿真 URDF 各关节的 effort 上限为 50 N·m。这是仿真参数，不是实车安全限值。
