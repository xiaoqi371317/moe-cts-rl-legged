# 0bug MoE-CTS 复现说明

## 坐标约定：务必先读

当前 `train.py` 以实车车头 `base_link -X` 为纵向速度指令正方向。速度跟踪奖励将纵向指令取反，再与 URDF 机身坐标下的实测 X 速度比较。

仓库提供的 `model_50000.pt` 和 `0bug_student.onnx` 来自原实验，采用 `base_link +X` 为指令正方向。用这些权重推理时，实车前进速度 `v_vehicle` 对应 `v_policy = -v_vehicle`。下文训练命令使用当前的方向约定。实车偏航 `wz` 的正负需要根据操控界面的方向定义另行确认。

## 环境与依赖

需自行安装 NVIDIA Isaac Gym Preview 4、Python 3.8、CUDA PyTorch、`scipy`、`tensorboard`、`GitPython`。本次训练服务器使用 PyTorch `2.4.1+cu124`。Isaac Gym 和系统驱动不包含在 ZIP 内。

从本项目根目录执行：

```bash
python -m pip install -e . scipy tensorboard GitPython
python -c "import wheel_legged_gym; print(wheel_legged_gym.__file__)"
```

确保最后命令输出的是这个项目中的模块，不是别的同名包。

## GPU 冒烟

```bash
python -m wheel_legged_gym.scripts.train --task=wheel_legged_moe_cts \
  --headless --num_envs=80 --max_iterations=2 --run_name=smoke
```

## 从头训练：本次实验的参数

```bash
python -u -m wheel_legged_gym.scripts.train --task=wheel_legged_moe_cts \
  --headless --sim_device=cuda:0 --rl_device=cuda:0 \
  --num_envs=4096 --max_iterations=50000 --run_name=0bug_8expert
```

配置见 `wheel_legged_gym/envs/wheel_legged/wheel_legged_moe_cts_config.py`，包括 8 个软路由专家、5 类地形及课程学习。训练日志写到 `logs/wheel_legged_moe_cts/`。另一台机器的最终权重不保证逐位相同；随机种子、PhysX、显卡和依赖版本均会影响结果。

## 已训练模型和导出

交付包根目录的 `model_50000.pt` 是本次训练的完整检查点。不要把它误当成能直接加载到原版 Fudan PPO 的权重。可在本项目根目录导出只含 Student 和 Actor 的 ONNX：

```bash
python -m wheel_legged_gym.scripts.export_moe_cts_onnx model_50000.pt exports/0bug_student.onnx
```

如仅需 CPU 推理，交付包中已有 `0bug_student.onnx`；输入为 `obs[N,25]`、`obs_history[N,125]`（从旧到新 5 帧），输出 `actions[N,6]`。关节顺序和观测缩放请参考同包 `LOCAL_INFERENCE.md`。

**包内含**训练代码、URDF/STL、完整 checkpoint、学生策略 ONNX 与文档；**不含** Isaac Gym 安装包、训练日志和本机的临时测试产物。网页驾驶台是可选回放工具，不参与训练复现。
