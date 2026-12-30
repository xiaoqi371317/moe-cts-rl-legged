# 0bug 本地 MuJoCo 仿真

Windows 本地包已包含环境时，双击 **demo.bat** 自动演示，或双击 **start.bat** 手动驾驶。窗口左上角显示目标值和实际值。无需管理员权限、CUDA、PyTorch、Isaac Gym 或 SSH。仿真不连接实车。

| 启动文件 | 策略 | 训练存档 | ONNX 文件名 |
| --- | --- | --- | --- |
| start.bat 或 demo.bat | 综合表现优先 | extended1 / 8600 | mimicnow_best.onnx |
| early.bat | 快速版早期权重 | snap1 / 2300 | mimicnow_early.onnx |
| fast.bat | 短训练 | snap1 / 3200 | mimicnow_fast.onnx |
| terrain.bat | 加强越障训练 | terrain1 / 5800 | mimicnow_terrain.onnx |
| original.bat | 原版学生策略 | 15000 | model_15000.onnx |

双击 **ramp.bat** 或 **stairs.bat**，默认模型会以 0.6 m/s 自动通过 10% 坡道或每级 2.5 cm 的四级台阶。每段 14 秒，自动复位。命令行可组合 `--model original --track stairs --demo` 等参数。

点击仿真窗口后用 **W / S** 增减前进速度，**A / D** 增减偏航速率，每次改变 0.25，松开后保持。**X** 将两项清零，**F** 切换高度，**R** 重置，**P** 暂停或继续，**M** 切换循环演示。演示时按驾驶键可接管。向前为机身 −X，输入正车速即可。这五份模型均为本次训练的方向约定，请勿直接换成仓库附带的 50,000 轮旧版。

## 新环境或从 GitHub 获取代码

在 Windows PowerShell 中进入本目录。在新电脑上需要重新创建虚拟环境。已配置的本地包可跳过安装和模型生成两步。仓库只提供脚本，需自行提供训练所得的 ONNX 文件。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build.py
```

生成脚本优先读取本目录的 `assets/0bug`，也支持上级项目目录的资产。把 ONNX 放进本目录的 `weights`。默认只需 `mimicnow_best.onnx`。在训练仓库根目录可以这样导出自训策略。

```bash
python -m wheel_legged_gym.scripts.export_mimicnow_onnx logs/mimicnow/quality/final.pt mujoco_test/weights/mimicnow_best.onnx --verify
```

```powershell
.\.venv\Scripts\python.exe run.py --check
.\.venv\Scripts\python.exe run.py --model best --demo
.\.venv\Scripts\python.exe run.py --model terrain
.\.venv\Scripts\python.exe compare.py
```

`--check` 在无窗口模式运行 12 秒仿真，检查直立、正反向速度、偏航响应和高度变化。任一项未过阈值返回非零。加 `--all` 可检查五个模型。原版在这套平地环境中可能无法跟上从静止突变至 0.8 m/s 的指令。对比脚本需要原版和默认模型，生成 16 秒 `comparison.mp4` 和 100 Hz 原始 `comparison.csv`，会替换同名文件。前 12 秒复现标准检查，后 4 秒重置后改用 0.6 m/s 指令。左右相机各自跟随车身，累计路程是机身纵向速度绝对值的时间积分。

坡道与台阶检查使用 14 秒时长，要求前进超过 5.4 米、保持直立并限制侧向偏移。给对比脚本追加 `--track ramp`、`--track stairs` 或 `--model early` 可以分别生成坡道、台阶或早期模型视频。若有本地 `weights/manifest.json`，脚本只在 ONNX 校验和匹配时显示训练时间。界面高度按机身原点正下方的地面计算。

## 物理模型与接口

`robot.xml` 用原 URDF 的关节、质量、质心与惯量生成。两轮原始惯量略微违反三角不等式，生成时将各自 Izz 从 0.00068188 调到 0.000681 kg·m²。网格简化以满足 MuJoCo 的 STL 限制，轮地碰撞用半径 0.06 m 的圆柱，车身和腿使用凸包。禁用车体自碰撞。初始高度 0.19 m，避免深度穿地。平地无随机扰动，不能用视频单次结果推断 Isaac Gym 混合地形的胜率。

每秒进行 100 次策略推理，每次执行两个 5 ms 的关节 PD 步。五帧历史从旧到新排列，含当前帧，重置后重复首帧。每帧 25 维，推理输出六个动作，按左髋、左膝、左轮、右髋、右膝、右轮的顺序转换为仿真力矩。
