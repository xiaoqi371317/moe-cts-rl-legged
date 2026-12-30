# moectswheel

## 0bug 快速训练

本地仿真见 [MuJoCo 推理与键盘控制](mujoco_test/README.md)。训练与评测使用 Isaac Gym，本地回放只需 CPU 和 ONNX Runtime。

新增 [MimicNow 世界模型训练](MIMICNOW.md)，可独立从零训练、断点续训、评测和导出。下方命令使用世界模型、起步校准和配对 PhysX 校正。原版 MoE-CTS 入口和仓库自带的 5 万轮权重均保留。

登录本次训练服务器后，运行以下命令。每次训练用一个新目录。其他服务器的安装方法见[环境说明](MIMICNOW.md#运行环境)。

```bash
cd /mnt/workspace/0bug_mimicnow_1229
source env.sh
cd src
python -u -m wheel_legged_gym.scripts.train_mimicnow \
  @configs/mimicnow/fast.txt --run-dir logs/mimicnow/fast_seed1
```

将 `fast.txt` 换为 `best.txt` 可用当前推荐模型的完整训练参数，`terrain.txt` 加强坡面和台阶练习，`world.txt` 只做世界模型训练和起步校准。也可以用[一条命令完成训练、计时和评测](MIMICNOW.md#一次完成训练计时与全曲线评测)。

本分支提供源代码和配方。新训练的权重及试验记录在本地单独保存。文档中的 `results/` 指实验输出示例，克隆后可用自己的权重路径替换。训练完成后使用 `--run-dir` 目录中的 `final.pt`，或选择其中的 `policy_N.pt`。

新模型的正向指令对应车头 `base_link -X`，可直接交给本文的网页驾驶台。新模型使用 `scripts.export_mimicnow_onnx` 导出。下文中关于教师、学生和原训练命令的说明仅适用于原版。

## 原版 MoE-CTS

![0bug 的 base_link 正 X 方向，含俯视和斜视](base_link_x_direction.png)

当前训练入口以车头方向（`base_link -X`）为正速度。随仓库提供的旧权重以 `base_link +X` 为正速度，实车前进时应给旧策略负的纵向速度指令。

交付给他人复现时，先阅读 `REPRODUCTION.md`：其中给出本次训练的完整命令、依赖和实车/URDF 正方向相反的接口约定。

Fudan Isaac Gym `plane` 环境上的 `0bug` 混合地形 MoE-CTS。整个目录可单独复制到服务器，包含 URDF 和所需 STL；不依赖同级的原始仓库或现有 ONNX。环境来自 `fudan_rl_wheel_leg/plane`，网络和更新逻辑参考`WF-CTS-MOE` 分支（参考提交 `9b79442`）。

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

从本机运行以下命令，在同一条 SSH 会话里运行服务和建立隧道，再访问 `http://127.0.0.1:18765/`。关闭 SSH 会话即可退出驾驶台。

```bash
ssh -p 22 -t -o ExitOnForwardFailure=yes -L 127.0.0.1:18765:127.0.0.1:18765 user@server 'cd /mnt/workspace/0bug_mimicnow_1229 && source env.sh && cd src && exec python -u -m wheel_legged_gym.scripts.web_teleop results/weights/mimicnow_best.pt'
```

要查看本次原版 15,000 轮模型，将命令末尾的 `results/weights/mimicnow_best.pt` 换为 `results/weights/model_15000.pt --current-cts`。如需查看随仓库提供的旧模型，换为 `model_50000.pt`，省略方向标志。

点击画面后，`W/S` 前进/后退，`A/D` 左/右转，`F` 在 0.12 / 0.16 / 0.20 米目标高度之间循环。向前按实车车头定义，映射到策略的机身 `−X`；高度指令不是跳跃。支持切换五类地形及难度 0–9，切换后从新地形的起点开始。页面用简化三维模型显示实时仿真，服务仅监听回环地址，不控制实车。
