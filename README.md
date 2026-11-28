# moectswheel

![0bug 的 base_link 正 X 方向，含俯视和斜视](base_link_x_direction.png)

当前训练入口以车头方向（`base_link -X`）为正速度。随仓库提供的旧权重以 `base_link +X` 为正速度，实车前进时应给旧策略负的纵向速度指令。

交付给他人复现时，先阅读 `REPRODUCTION.md`：其中给出本次训练的完整命令、依赖和实车/URDF 正方向相反的接口约定。

Fudan Isaac Gym `plane` 环境上的 `0bug` 混合地形 MoE-CTS。整个目录可单独复制到服务器，包含 URDF 和所需 STL；不依赖同级的原始仓库或现有 ONNX。环境来自 `fudan_rl_wheel_leg/plane`，网络和更新逻辑参考 `legbot_lab` 的 `WF-CTS-MOE` 分支（参考提交 `9b79442`）。

## 在服务器启动

使用服务器上已能运行 Isaac Gym Preview 4 的 Python 环境（Fudan 原项目使用 Python 3.8）。需要 CUDA PyTorch 和 Isaac Gym 本身；导出 ONNX 时另需 `onnx`。建议在独立环境中安装，避免和原项目同名的 `wheel_legged_gym` 导入冲突。

从 **moectswheel 目录**执行：

```bash
python -m pip install -e . scipy tensorboard GitPython

# GPU 冒烟：检查资产、地形、采样、两个优化器和保存路径
python -m wheel_legged_gym.scripts.train --task=wheel_legged_moe_cts --headless --num_envs=80 --max_iterations=2 --run_name=smoke

# 正式训练：默认 4096 个环境；显存不够时降低 --num_envs
python -m wheel_legged_gym.scripts.train --task=wheel_legged_moe_cts --headless --run_name=0bug

# 断点继续训练：--max_iterations 为本次额外迭代数
python -m wheel_legged_gym.scripts.train --task=wheel_legged_moe_cts --headless --resume --load_run=训练目录名 --checkpoint=-1

tensorboard --logdir logs/wheel_legged_moe_cts
```

训练入口支持单 GPU。启动时输出各地形的 teacher/student 数量；TensorBoard 记录 PPO 损失、latent 蒸馏误差、专家使用率、分地形 student 奖励和难度。checkpoint 同时保存两个优化器。

## 地形和观测

- 默认地形：平地、缓坡、粗糙坡面、下台阶、上台阶，各占 20%。`terrain_proportions` 顺序是 `[平地, 缓坡, 粗糙坡面, 下台阶, 上台阶, 离散障碍]`。固定列内只增加难度，地形类型来自实际生成器。每类约 75% teacher / 25% student。
- Teacher 编码 141 维特权观测。Student 用 125 维本体历史和 8 个软路由专家，不接收地形 ID。Actor 接当前 25 维观测和 32 维 latent，输出 6 维动作。
- 环境沿用 Fudan `plane` 的奖励和 PD；六个关节的 URDF 力矩上限均为 50 N·m。直接从头训练，不加载原 PPO checkpoint。

## 导出学生策略

```bash
python -m wheel_legged_gym.scripts.export_moe_cts_onnx logs/wheel_legged_moe_cts/训练目录名/model_50.pt exports/0bug_moe_cts.onnx
```

ONNX 输入为 `obs` 和 `obs_history`，输出 `actions`；导出产物不含 teacher、critic 或优化器。部署需按本项目的归一化、关节顺序、PD 和限矩解释动作，不要直接用原来的 `infantry_V2` MuJoCo 环境作 `0bug` 验收。

## 网页驾驶台

从本机运行以下命令，在同一条 SSH 会话里运行服务和建立隧道，再访问 `http://127.0.0.1:18765/`。将主机、项目路径和检查点替换成自己的；关闭 SSH 会话即可退出驾驶台。

```bash
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:18765:127.0.0.1:18765 root@10.1.41.17 \
  'cd /mnt/workspace/rlgym && export PATH="$PWD/.conda/bin:$PATH" LD_LIBRARY_PATH="$PWD/.conda/lib:${LD_LIBRARY_PATH:-}" PYTHONDONTWRITEBYTECODE=1 && exec python -u -m wheel_legged_gym.scripts.web_teleop logs/wheel_legged_moe_cts/Nov27_12-42-52_0bug_8expert/model_50000.pt'
```

点击画面后，`W/S` 前进/后退，`A/D` 左/右转，`F` 在 0.12 / 0.16 / 0.20 米目标高度之间循环。向前按实车车头定义，映射到策略的机身 `−X`；高度指令不是跳跃。支持切换五类地形及难度 0–9，切换后从新地形的起点开始。页面用简化三维模型显示实时仿真，服务仅监听回环地址，不控制实车。
