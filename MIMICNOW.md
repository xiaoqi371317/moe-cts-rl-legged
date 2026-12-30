# 0bug 世界模型训练

新版直接训练一个 100 Hz 的轮腿控制器。它使用当前 25 维观测、125 维五帧历史，输出六个动作。训练从随机网络开始，默认叠加一个按轮径、腿长和静态载荷估算的初始动作。它不读取仓库的 `model_50000.pt`、旧 ONNX、G1 权重或人体动作库。保留原来的 `scripts.train` 和 MoE-CTS 权重格式，方便单独复现实验。

**方向约定**　新策略的正前进指令对应实车车头，即 `base_link -X`。旧版随附的 `model_50000.pt`、`0bug_student.onnx` 正方向相反。不要给新策略重复翻转速度。偏航为机身 Z 轴角速度，第三个指令为高度，单位米。当前验证仅限仿真。

## 运行环境

使用 Linux、Python 3.8、与 CUDA 兼容的驱动和 [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym/download)。从本项目根目录运行，确保导入的是本目录中的 `wheel_legged_gym`。服务器已经配置好独立环境。

```bash
cd /mnt/workspace/0bug_mimicnow_1229
source env.sh
cd src
```

在另一台机器上，可以在独立的 Python 3.8 环境中安装 `python -m pip install -r requirements-mimicnow.txt`，并将解压后的 `isaacgym/python` 加入 `PYTHONPATH`。Isaac Gym 需要先于 torch 导入。若找不到 `libpython3.8.so`，将 Python 环境的 lib 加到 `LD_LIBRARY_PATH`。首次运行会编译 gymtorch，需要 C++ 编译器和 Ninja。版本参考 `requirements-mimicnow.txt`，不需要另外安装上游 G1 工程的 Newton 环境。

## 操作

先用小批量检查资产、动力学拟合、策略更新、课程筛查和存档。每次指定一个新的运行目录，已有参数文件会阻止覆盖。

```bash
python -m wheel_legged_gym.scripts.train_mimicnow \
  --run-dir logs/mimicnow/smoke --num-envs 80 --capacity 80 \
  --warmup 12 --iterations 80 --screen-every 25 --log-every 10 --save-every 40 \
  --model-batch 128 --policy-batch 64 --horizon 10 --window 4
```

复现本次混合方案时，使用 `configs/mimicnow/fast.txt` 或 `configs/mimicnow/best.txt`。它们分别对应计时实验和录像最佳模型所属的训练。若手动更改环境数、并行模式或更新总数，学习进度和最终表现都会变化。

```bash
python -u -m wheel_legged_gym.scripts.train_mimicnow \
  @configs/mimicnow/fast.txt --run-dir logs/mimicnow/quick
python -u -m wheel_legged_gym.scripts.train_mimicnow \
  @configs/mimicnow/best.txt --run-dir logs/mimicnow/quality
```

以下示例只做世界模型训练和起步校准，便于单独调整时间预算。到达预算或迭代上限就结束，最后一次整轮更新与存档可能略超预算。所有入口默认无界面、单卡。可用 `--device cpu` 做小规模排错。

```bash
python -u -m wheel_legged_gym.scripts.train_mimicnow \
  --run-dir logs/mimicnow/seed1 --seed 1 --num-envs 4096 --max-wall-seconds 900 \
  --contact-at 1500 --smooth
```

- `args.json` 记录参数，`metrics.jsonl` 每行一组指标。训练日志的 `track` 依次是车速、偏航、高度跟踪分，随抽样难度变化，不能直接当作验收成绩。`phys` 只计算真实 PhysX 环境步。一次环境步为两个物理子步，想象轨迹不计入吞吐量。
- `world` 是多步状态和轮心误差，`critic` 是价值回归损失。`screened` 和 `flagged` 分别是筛查覆盖和标记占全部格子的比例。`carried` 是区间内恢复历史状态的次数。
- `policy_N.pt` 和 `final.pt` 含在线策略及 EMA 平均策略，评测、驾驶台和导出默认选择 EMA。世界模型阶段的 `latest.pt` 额外包含世界模型、双价值网络、目标网络、三个优化器和课程统计。续训时重新创建仿真和回放，重新计算本次学习率日程，不能逐步重放原轨迹。指定与原训练相同的网络、批量和图设置。
- `--max-wall-seconds 0 --iterations 5000` 表示只按本次新增的 5000 轮训练。显存不足时优先减小 `--capacity` 和 `--num-envs`。`--no-graphs` 用于排查 CUDA 图兼容性，`--amp` 可在支持 BF16 的卡上测试混合精度。
- 无界面训练默认通过临时 URDF 省去 `visual` 部分的重复加载，碰撞、惯量、关节和 STL 保持原样。仅在 Linux 临时目录创建符号链接。加 `--full-asset` 可恢复完整装载。评测、录像和网页驾驶台都用原始 URDF。
- `--reference-share` 控制新回合中以逆运动学和轮速构造滚动起点的概率，其他起点混合原始位置与减少轮地穿透的位置。`--carry-share` 控制有缓存时从失败前的真实状态恢复的概率。评测不使用这些训练重置。
- `--startup-share` 指定用于练习站立起步的回放比例。开启时，站立复位后先执行一次零动作，让机器人和地面接触，再将首帧填满历史。对后续最多 32 步做额外采样。若近期没有可用起点，仍从正常回放取样。`--recovery-weight` 可对想象中轮子深入地面的程度附加惩罚，允许少量局部地形起伏。两项默认均为 0。
- `--archive-share 0.15` 从旧经验中抽取 15% 的模型窗口和想象起点。最早一批数据即将被覆盖时，保留连续片段和各帧完整历史。分六层各保留四段，更早一层每隔一段保留一次。片段长度一般为 16 步，至少覆盖模型训练窗口，最多为回放容量。默认关闭。开启后按 4096 个环境、16 步估算，额外占用约 1.3 GB。该比例与 `--startup-share` 之和不能超过 1。
- 可选迁移模式加 `--guide legacy:model_50000.pt --warmup 200`。预热阶段使用旧学生策略采样并拟合其动作，之后用世界模型提升策略，同时在真实回放的起点加入逐渐减弱的旧策略动作约束。若权重来自目前的 `scripts.train`，指定 `--guide cts:路径`。续训时保留相同的 `--guide`。迁移结果使用现有权重，应与从零实验分列。

```bash
python -m wheel_legged_gym.scripts.train_mimicnow \
  --resume logs/mimicnow/seed1/latest.pt --run-dir logs/mimicnow/continued \
  --max-wall-seconds 300 --smooth

python -m wheel_legged_gym.scripts.export_mimicnow_onnx \
  logs/mimicnow/seed1/final.pt exports/0bug_mimicnow.onnx --verify

python -m wheel_legged_gym.scripts.web_teleop logs/mimicnow/seed1/final.pt
```

导出后的接口为 FP32 `obs[N,25]`、`obs_history[N,125]` → `actions[N,6]`，按旧到新的顺序堆叠五帧，含当前帧。重置时重复第一帧，上一动作清零。观测缩放和关节顺序见 [本地推理说明](LOCAL_INFERENCE.md)，注意其方向描述针对旧模型。网页驾驶台只连接仿真。通过 SSH 本地端口转发访问，见 [README](README.md)。

## 起步校准

原配置把机身原点放在地上方 0.10 m。按默认关节角计算，轮心比原点低约 0.119 m，轮半径约 0.06 m。三角网格可能从错误的一侧推出车轮。世界模型难以从连续梯度推断这次离散接触。原始高度仍用于主评测。

- `--contact-at 1500` 在第 1500 轮使用真实 PhysX 练习起步。在各地形列中打乱候选动作的分配，用交叉熵方法寻找左右共享的十个反馈参数。接着用仿真轮心高度给五帧历史打标签，训练识别车轮卡住的网络。随训练将几何标签对动作的影响降为零，让网络见到自己判断失误后的状态。整个过程不用旧策略。设为 0 则跳过。
- `--contact-search` 和 `--contact-fit` 分别指定搜索和拟合轮数。每轮每台车先执行一次零动作，再运行 88 个控制步。`--contact-limit` 是训练标签的轮心高度阈值，`--contact-threshold` 是部署时网络输出的 logit 阈值。几何高度基于车身附近的地面均值，坡面和台阶处有近似误差。
- 这些步数和时间写入 `contact.json`，计入 `physical_steps` 和 `elapsed`。校准期间的短轨迹单独使用，主回放在重置处截断。校准前的存档不含恢复网络。之后的存档随时可以单独部署，续训会保留已学到的参数。若需再次校准，指定后续绝对轮数。时间预算在整轮边界检查，若在校准期间到期会做完这一轮。
- `--smooth` 在想象中加强速度、偏航、高度同时跟准的奖励，对动作二阶差分和关节加速度施加有界的平滑约束。`--balanced` 加强直立姿态和角速度稳定性。`--upright` 在平滑目标上进一步约束直立附近的小角度误差及车速跟踪。三者互斥，续训时保留之前的选项。
- `--smooth-critic` 沿用上游双价值网络的平滑方法。对每个分支单独约束输出相对于输入的梯度，系数为 0.001。TD(λ) 的自举目标取两者均值，策略的终点价值仍取较小值。默认关闭时两处都取较小值。
- `--state-loss-weight` 控制额外的状态估计损失。在真实回放起点对策略的中间层进行监督，使其能从五帧历史推断机身速度、车身高度和左右轮心高度。训练标签来自仿真，辅助预测头只保存在可续训的 `latest.pt` 里。
- `--response-gain` 可取 0 至 1，0 关闭。存档时挑选没有加动作探索噪声、指令持续不变、地面近似平坦且车身稳定的回放。用带正则的二次回归估计稳态跟踪偏差，策略内部做有界补偿。没有额外仿真步，评测环境始终按原始指令计分。训练数据不足时不拟合，日志的 `response_samples` 记录用于最近一次拟合的窗口数。
- `--wheel-feedback train` 在训练与推理中加入有界的轮速反馈。它根据最近两帧的陀螺仪信息修正转向，并用五帧中首尾的速度指令差减缓突然加减速时的驱动冲击。两项反馈分别采用固定增益 0.4 和 1.6，经过限幅后加到轮子动作上。指定 `deploy` 只在加载训练好的控制器时开启，包括评测、驾驶台和 ONNX。默认 `off`。
- `--stop-after N` 可以在前 N 轮完成后提前结束，同时保留原先的学习率和探索噪声进度。比较同一个训练过程的早期存档时，保留原来的 `--iterations` 和 `--max-wall-seconds` 参数。

## 可选的配对 PhysX 校正

0bug 的车轮在台阶边缘和低位起步时会突然改变接触状态。世界模型能预测整体运动，接触切换附近的梯度仍可能不准。为此增加了 [配对校正](wheel_legged_gym/mimicnow/refinement.py)。这是针对本项目添加的混合训练步骤。默认 `--refine-updates 0` 仅运行世界模型阶段。

1. 从本次训练的 EMA 开始，固定指令修正和初始策略副本，默认也固定起步恢复。每台训练机器人从同一记录状态执行两条 20 步轨迹，使用相同传感器噪声、指令和符号相反的动作扰动。PhysX 内部接触缓存不能完整复位，轨迹仍有随机性。
2. 用两条轨迹分别计算 GAE。到任意一方第一次重置为止，策略更新再减去另一条轨迹优势的 0.92 倍，价值网络独立回归各自的目标。PPO 对动作概率比做截断，根据 KL 调整步长。价值网络在训练时能看到地形等信息，控制器部署接口保持不变。
3. 默认每次校正更新计入 `40 × 环境数` 个物理控制步，两条轨迹都计数。开始时还有一个全批量的零动作接触步。前 6 次只训练价值网络。之后每次做 3 个周期，每周期 3 个小批次。`--refine-motion` 在 0 到 1 之间调整运动跟踪项，`--refine-speed` 调节其中的车速权重，`--refine-balance` 调节姿态和垂向稳定权重。独立评测始终使用原环境的奖励函数。

加 `--parallel-pairs` 会为每个随机车体创建两个碰撞组隔离的副本，同时运行两条分支。`--num-envs` 计入两个副本，需要偶数。4096 台并行车对应 2048 对，和 2048 台车串行跑两次一样，每次更新产生 81,920 个控制步。日志按 `20 × 环境数` 计数。配对会从仿真器初始化时生效，所以世界模型阶段也只有一半数量的独立车体参数，两台车此时仍可采集不同轨迹。评测始终使用独立随机车体。可用 `python -m wheel_legged_gym.tests.check_mimicnow_sim --device cuda:0 --num-envs 1000 --parallel-pairs` 逐对核对实际质量、质心、惯量、接触参数和执行器配置。

`--refine-travel` 将完整校正回合从 4 秒延长到 5.6 秒，每 2 秒有 38% 的概率更换指令。复位时先随机挑选地形列，其中 24% 改用粗糙坡面列。对有纵向速度指令的机器人，18% 直接在离中心 1.1 至 3.4 m 的位置起步，按该点真实地面高度放置。随机化车体参数和推理输入不变。

`--refine-obstacles` 启用长回合，并用另一组分布加强越障和换向。随机地形中有 14% 改为上台阶，另有 16% 改为粗糙坡。移动时 36% 的复位靠近地块边缘，相对起点地面的机身高度在 0.10–0.206 m 间，其中约三分之一用静止初速度。指令切换概率增至 58%，车速与转向指令分别有 18%、39% 的概率置零。校正增加大倾角、快速倾倒、失败与沿指令方向前进不足的代价，达到目标速度后没有额外的加速奖励。

`--refine-noise` 调节所有关节的探索，`--refine-leg-noise` 只再乘到髋和膝的动作标准差。例如两者分别为 1.3 和 2 时，单腿髋、膝、轮的初始标准差分别约为 0.234、0.299、0.390。随校正进度线性衰减到初始值的 72%。评测和导出均使用无探索扰动的动作均值。

动作范围可以分开设置。`--wheel-range` 与 `--leg-range` 分别约束轮子和腿相对于静态前馈的修正量，默认都是 2.5。校正阶段沿用这两个值，也可以单独用 `--refine-wheel-range` 与 `--refine-leg-range` 覆盖。每个分量按 `范围 × tanh(预测量 / 范围)` 平滑限幅，轮子一个控制单位对应 10 rad/s 的目标速度，腿对应 0.5 rad 的目标位置。含反馈的动作总限幅为 `max(6, 轮速修正范围 + 2.5)`。原始 PD 和电机力矩上限不变。启用轮速反馈时可用 `--refine-drive-bias` 额外调节前馈增益，默认 0。校正后的策略存档和 ONNX 都包含这些设置。

以上回合时长以默认的 `--refine-length 20` 计算。把轨迹段设为 L 步时，普通回合长 20L 步，每 8L 步尝试换指令。启用 `--refine-travel` 后分别为 28L 和 10L。每次更新计入 L × 环境数个控制步，串行配对时再乘以 2。`--refine-kl` 是调整学习率用的平均 KL 目标值，默认 0.01。

指定 `--iterations 9000 --stop-after 3300 --refine-updates 1500 --refine-every 100 --max-wall-seconds 0` 会按 9000 轮的学习率计划运行前 3300 轮世界模型训练，再做 1500 次校正，最后的编号为 4800。`--refine-stop-after` 可以同样提前结束校正并保留原探索噪声日程。设定非零墙钟预算时，两阶段共用这个预算。

第二阶段开始前保存 `world_latest.pt`。此后 `latest.pt` 记录校正阶段的在线策略、平均策略、冻结的初始策略、价值网络和两个优化器。恢复校正需要 `--resume 目录/latest.pt`、相同校正参数和本次新增的 `--refine-updates` 数量。计时比较只使用从零连续运行的训练。`timing.json` 的 `elapsed` 包含程序启动、加载、训练、起步校准和存档。校正阶段的 `world_seconds` 截至世界模型最后一个策略存档，后续时间全部计入 `refine_seconds`。

要测量世界模型训练本身的贡献，可在同一份参数文件后追加 `--warmup 1 --stop-after 1 --contact-at 1 --response-gain 0 --screen-every 0`。这会用一轮预热初始化采样器，记录 `updates=0` 的策略，保留起步校准、解析前馈、随机初始化的残差网络和完整的配对校正。预热只拟合动力学，控制器从未沿想象轨迹更新。校正阶段不使用拟合得到的动力学参数。该对照同时移除了基于世界模型阶段回放的指令偏差修正，比较时会把这部分收益算在第一阶段内。

`--refine-batch-resets` 在每段最后才批量复位。若机器人在段内摔倒，首次失败照常受到惩罚，之后的中性控制步计入墙钟和物理步数，对策略、价值损失的权重均为零，GAE 在失败当步截断。可用样本数可能略低。GPU 上还会分别捕获第一个 PD 子步前、两个子步之间、第二个子步之后的张量计算。仿真器调用均在 CUDA 图之外。`--no-graphs` 保留相同的复位规则，逐步执行张量操作。

在校正奖励中，`--refine-acceleration` 为关节加速度代价的权重，默认 0.88。代价使用与原环境相同尺度的速度变化平方和，按步截断在 1。`--refine-vertical` 在通用平衡项上额外惩罚机身坐标 Z 轴速度平方，`--refine-level` 对接近水平时的倾角误差施加更强约束，默认两者均为 0。这些权重只参与训练，复测仍调用原环境。

启用 `--refine-contact` 后，配对校正也训练起步恢复网络和十个反馈增益。此时用混合后的完整动作均值计算 PPO 概率比，同时更新恢复网络和反馈增益的 EMA。分类器学习率为残差网络的 0.24 倍，增益学习率为 0.001。需要先用 `--contact-at` 完成一次起步校准。校准日志里的增益是校正之前的起始值，实际部署以策略中的 `contact` 为准。不开启时恢复参数保持冻结。

## 独立评测

原始 `LeggedRobot.step` 对各策略使用相同地形生成、随机参数、初始状态分布、传感噪声和指令表。每个检查点重新设定相同的评测种子。GPU PhysX 存在非确定性，重复跑会有波动。

```bash
python -m wheel_legged_gym.scripts.evaluate_mimicnow \
  logs/mimicnow/seed1/final.pt legacy:model_50000.pt \
  --output logs/mimicnow/constant.json

python -m wheel_legged_gym.scripts.evaluate_mimicnow \
  logs/mimicnow/seed1/final.pt legacy:model_50000.pt \
  --steps 1000 --switch 200 --output logs/mimicnow/switch.json

python -m wheel_legged_gym.scripts.evaluate_mimicnow \
  logs/mimicnow/seed1/final.pt legacy:model_50000.pt \
  --random-commands --seed 732 --steps 1000 --switch 200 \
  --output logs/mimicnow/random.json

python -m wheel_legged_gym.scripts.evaluate_mimicnow \
  logs/mimicnow/seed1/final.pt legacy:model_50000.pt \
  --course --steps 500 --output logs/mimicnow/course.json
```

- 不带前缀选择新策略 EMA，`live:` 选择在线策略，`prior` 只运行初始姿态与速度前馈。`cts:` 用于当前训练脚本生成的 MoE-CTS，`legacy:` 专用于旧的相反方向约定。
- 默认在零动作接触后重复首帧填满历史，原始复位高度 0.10 m。另可加 `--cold-history` 模拟原训练环境冷启动，在零动作前按静止机身与指定指令填好历史，控制器首次看到四帧接触前的观测和一帧接触后的观测。`--start-height 0.19` 单独用于排查初始穿透的影响。以上敏感性测试单独统计，不能混入主结果。
- 默认 20 列地形、难度 0/2/5/9、每列每级 10 种指令、重复 2 次，即 1600 个并行试验，各 500 步。固定指令包含静止、倒车、原地转向和弯道。变指令模式每隔指定步数切换一次，按首次指令分组。
- `--random-commands` 用单独的随机流对每台车独立抽取指令，车速在 ±2 m/s、偏航角速度在 ±2 rad/s、高度在 0.10–0.20 m 之间均匀分布。相同种子、步数和并行环境数下，各模型收到的指令相同。该模式不按指令分组。
- `success` 要求全程倾角低于 60°，没有触发重置，观测有效，机身相对地面高度保持在 −0.2 至 1 m 内。最后一项用于检出穿地或飞离地形的异常，另报 `outside_height`。直立不等于跟踪良好。`score` 是车速、偏航和高度三个指数跟踪分的等权均值，分别为 `exp(-4·Δv²)`、`exp(-4·Δω²)`、`exp(-1000·Δh²)`。首次失败当步起记零。另报存活期间的三项绝对误差、原环境每秒奖励和沿指令方向的速度。跟踪分不含原训练中的其他惩罚。
- `--course` 从距离中心 3.2 m 的边缘起步，车头朝向中心，给定 0.6 或 1.0 m/s 的前进指令和五种高度。`reached_2m_upright` 要求沿指令方向的全局位移曾达 2 m 且全程未倒。它能排除在中央平台原地不动的情况。地形名称沿用生成器定义。
- `on_target_fraction` 在每步同时检查存活、车速误差不超过 0.25 m/s、偏航误差不超过 0.35 rad/s、高度误差不超过 3 cm，分母包含失败后的剩余时间。`torque_rms_alive`、`action_delta_rms_alive` 是存活时六关节末子步仿真力矩和每步动作变化的均方根，`low_fraction_alive` 表示存活时机身高度低于 8 cm 的比例。
- 用三项辅助指标检查机身稳定性。`mean_tilt_deg_alive` 为平均倾角，取重力与机身向下方向夹角的度数。`roll_pitch_rate_rms_alive` 为机身横滚和俯仰角速度合量的均方根，单位 rad/s。`vertical_speed_rms_alive` 为机身坐标 Z 轴速度的均方根，单位 m/s。三项均只统计首次失败前的控制步，与主判据分开。

## 如何判断超过原版

比较当前仓库训练的 MoE-CTS 时，用 `cts:` 路径前缀，并在驾驶台给该权重加 `--current-cts`。原始训练脚本输出的权重不记录方向。两种路线都用确定性部署动作，使用相同的物理初态、随机参数和指令。传感器噪声使用独立随机流，其他环境触发重置不会改变本车的噪声。地形标签指初始地块，行驶距离较长时可能进入相邻地块。

### 一次完成训练、计时与全曲线评测

在项目根目录运行。下列命令中的 `--baseline` 只供评测进程读取，训练进程只接收参数文件、设备与输出目录。每次指定新的输出目录。两个开发集种子为 730 和 731。

```bash
python tools/benchmark_mimicnow.py --baseline results/weights/model_15000.pt \
  --recipe configs/mimicnow/fast.txt --output logs/benchmark_fresh
```

已有训练目录和外部计时记录时，用 `--run 原目录` 替代 `--recipe 参数文件`，跳过训练。可加 `--through N` 只评测从第一份至第 N 轮保存的全部权重。先检查文件与计时表的 SHA-256，再以两次配对测试生成 `curve_stats.json`。若仅需训练，直接运行 `scripts.train_mimicnow`，可节省评测用时。

选定权重后，以下命令可独立重测。每项测试的每个种子都会重新创建仿真器。仅复测固定指令时加 `--fixed-only`，不加则还会测试变指令、随机指令、越障、长时运行、冷启动与原生接触。若不同模型有各自的训练计时文件，重复传入 `--timing`。

```bash
python tools/benchmark_mimicnow.py --baseline results/weights/model_15000.pt \
  --policies results/weights/mimicnow_first.pt results/weights/mimicnow_best.pt \
  --output logs/benchmark_selected
```

### 分步比较指定模型

```bash
# 第一个检查点为基准。后面按实际训练时间排列，避免按文件名排序。
python -m wheel_legged_gym.scripts.evaluate_mimicnow \
  cts:path/to/model_15000.pt logs/mimicnow/seed1/policy_{1500,2000,2500,3000}.pt \
  --seed 730 --paired --output logs/mimicnow/curve730.json
python tools/compare_mimicnow.py logs/mimicnow/curve730.json \
  --output logs/mimicnow/comparison.json
python tools/time_mimicnow.py logs/mimicnow/seed1 --output logs/mimicnow/timing.json
```

`--paired` 额外保存同名 NPZ，逐项核对初始状态、地形、质量、质心、摩擦系数、回弹系数、PD 参数、关节初始偏置和力矩缩放。还会保存零动作后真正输入控制器的观测和每台车的结果。`neutral_step_difference` 为首帧相对基准的最大观测差及差值超过 0.0001 的样本占比，旧模型会先统一车速符号。`phases` 单独记录前 0.25 秒、0.25 至 1 秒、1 至 2 秒和后续跟踪的表现。

GPU 上即使接地前的物理状态完全相同，深度穿透后的接触求解也可能不同。`--paired` 和录像会保存第一遍零动作接地后的状态，断开上一轮的接触，再给每个控制器重载同一份状态、五帧历史和传感器噪声流，基准也同样重载。控制开始后照常运行原版 `LeggedRobot.step`。会检查 `post_contact` 和首帧观测完全一致。此后求解器仍可能产生非确定性误差。

可用 `--paired --native-contact` 复测对初次接触的敏感性。它在两轮之间断开接触，保持接地前的初始条件相同，随后每台车独立完成零动作接地并直接控制，不重载接触后的状态。此时 `neutral_step_difference` 可以非零。用 `--native` 将这项复测加入查看页。

`compare_mimicnow.py` 接受多个种子的 JSON，各文件需包含相同模型和测试条件。默认按地形类别和评测种子分层，对同一列同一级的地块成组重采样 5000 次，始终保留机器人和指令的配对。95% 区间反映给定权重在这些评测条件中的差异，不能表示训练种子间的不确定性。

主时间取跟踪均分与原版每秒奖励均领先、且连续三份存档都满足条件的第一份。另给出首次单点超过、连续三份的逐项 95% 配对区间下限都大于零，以及更保守的全曲线置信带结果。计算置信带时，每次重采样先对各存档和两项指标的差值减去观测差值，除以各自的重采样标准差，再取全部绝对值的最大值。用这些最大值的 95% 分位数作为共同倍数。该近似置信带覆盖同一次评测的全部存档和两项主指标。它不覆盖调参时试过的其他方法。

锁定训练配置和录像权重后，可换用 1830、1930、2030、2130、2230 五个评测种子重测整条训练曲线。使用与开发集一致的存档列表和外部计时文件。

```bash
python tools/benchmark_mimicnow.py --baseline results/weights/model_15000.pt \
  --run logs/benchmark_fresh/train --confirm-curve --output logs/check_full_curve
```

生成查看页时可加 `--confirmation logs/check_full_curve/confirmation_stats.json`，在两组配对测试间切换。独立复测不改变开发集选模结果。存档间没有测量，上一份和达标存档之间的具体时刻未知。

可在同一次 `--paired` 评测里先放入多份独立训练的原版模型，每份路径前加 `cts:`，再放入新模型的全部存档。给 `compare_mimicnow.py` 传入 `--cts-reference` 和一份原版权重的完整 SHA-256，就能从同一批试验重算相对该权重的结果。它会保留所有新版存档，并按外部计时表检查顺序和缺失项。不同原版训练的结果分别列出，主基准保持不变。

每个控制器的 `terrain` 字段用同一批抽样分别统计五类初始地形的得分、奖励和成功率。在离线查看页的“独立复测”里展开地形表，可切换指标。在“越障”测试中选“前进达 2 米”，可区分原地站稳与实际通过。分组区间未对多重比较进行调整，首次超越只看全部试验的两项主指标。

同名 NPZ 同时保存每台车的有效控制步数、逐项绝对误差和、动作增量及力矩平方和、低于 8 cm 的步数。每次重采样先加总这些量，再除以对应的有效步数，并对平方项开根号。提前失败的车辆只贡献失败前的运动量。应与全时段跟踪分及成功率一起看。

- `first_mean` 记录跟踪分和原环境每秒奖励首次同时较高的存档。`first_sustained` 取连续三个存档都较高的第一个。`first_sustained_interval` 还要求两项差值的区间下界均大于零。时间分辨率受保存频率限制。另用独立种子、变指令和越障测试检查泛化。
- 计算用时曲线时，从第一份开始，按训练顺序评测每一个保存点。指定外部计时文件后，如果中间跳过了存档，`missing_iterations` 会列出缺失轮次，此时不计算首次超过时间。混合不同训练的模型仅用于横向比较。
- 原版计时从启动 Python 前到第 15000 轮权重落盘。复现时，在日志首行写入 `echo "start=$(date +%s.%N)"`，随后将原始训练输出追加至同一日志。在服务器原始日志目录执行 `python tools/time_mimicnow.py path/to/run --cts-log path/to/log --output baseline_time.json`。脚本依赖原始文件时间戳，拷贝到其他机器前先统计。
- 新版默认使用进程内记录的训练秒数。需要外部计时时，以同样方式记录日志首行，在 `time_mimicnow.py` 增加 `--training-log 训练日志路径`，然后在 `compare_mimicnow.py` 增加 `--timing timing.json`。比较工具先核对每份策略的 SHA-256、训练轮数和实际仿真步数，再按启动到权重文件写入完成的时间计算。仅比较从头开始的完整训练，禁止使用拷贝后的修改时间。

## 复现训练参数

对一次已完成的独立训练，用 `time_mimicnow.py` 的 `--recipe` 导出参数文件。每行是一个命令行参数，可以把需要覆盖的设置写在参数文件之后。文件只保存训练设置，不包含运行目录、计算设备、策略权重或优化器状态。

```bash
python tools/time_mimicnow.py logs/mimicnow/seed1 --output logs/mimicnow/seed1/timing.json \
    --recipe logs/mimicnow/seed1/recipe.txt
python -u -m wheel_legged_gym.scripts.train_mimicnow @logs/mimicnow/seed1/recipe.txt \
    --seed 7 --run-dir logs/mimicnow/seed7
```

## 选择录像用模型

主曲线只比较固定指令下的跟踪分与每秒奖励。录像还包括变指令和越障，因此另用开发集选择综合表现最好的候选。候选均从头训练，未读取旧策略，取 EMA 权重。对相同候选、评测种子和地形，分别运行固定指令、`--random-commands --steps 1000 --switch 200`、`--course`，均加 `--paired`。每一项用 `compare_mimicnow.py` 汇总，原版放第一位。最后运行

```bash
python tools/rank_mimicnow.py fixed.json random.json course.json --output selection.json
```

每项取跟踪分与原环境每秒奖励除以 3 后的平均值。3 对应原环境中车速、转向、高度三项的正奖励上限，保留所有惩罚。三项测试依次占 50%、30%、20%。综合分完全相同时选择耗时更短的候选。确定权重后再使用其他随机种子复测，复测数据不参与选择。

锁定训练曲线和录像模型后，可在独立测试前写出 `results/selection_lock.json`。随附记录保存了所选权重、开发集结果、训练计时表的 SHA-256 和保留的测试种子。离线校验时会重新比对它们。

## 录像与回放

先在服务器的项目根目录用 Isaac Gym 记录真实仿真轨迹。两台车用同一随机化实例、地面、初态和指令，平地 9 秒，另外四段各 5.6 秒。每个场景选择两种策略得分最接近各自中位数的配对样本，排除中途重置的片段。记录文件含每一帧的七个刚体位姿、遥测、实际地形顶点、样本数和所选编号。视频展示单个样本，原始统计保留全部失败。

```bash
python -m wheel_legged_gym.scripts.record_mimicnow \
  cts:path/to/model_15000.pt logs/mimicnow/seed1/final.pt \
  --seed 720 --repeats 20 --save-controls --save-population --output logs/mimicnow/comparison.npz

python -m wheel_legged_gym.scripts.export_mimicnow_onnx \
  logs/mimicnow/seed1/final.pt exports/0bug_mimicnow.onnx \
  --verify --recording logs/mimicnow/comparison.npz
```

`--save-controls` 同时保存所选片段每个 100 Hz 控制周期实际传入的观测、历史和输出动作。`--recording` 会按权重文件 SHA-256 找到对应一侧，逐步对比 ONNX、CPU PyTorch 与录像时的动作。该检查使用记录的输入，不重新运行闭环物理仿真。

另可用独立整条曲线上首次持续达标的权重，再录一次相同场景并命名为 `early.npz`。离线工具会检查这份录像使用的早期权重是否正确。各录像独立选择接近中位数的配对，跨录像的机器人编号可能不同。

`--save-population` 保留每个候选样本的原始遥测和环境编号。生成查看页时复核中位数和选片距离。视频右上角为本段开始至当前时刻的平均跟踪分，使用未经平滑的 100 Hz 记录计算。该分数只描述片中这一组样本。

在有图形驱动、OpenGL 3.3 和中文字体的桌面电脑，将 NPZ 放到本地相同路径。从项目根目录运行以下命令。渲染器复用本项目的 STL 网格，Windows 下用微软雅黑，Linux 下用 Noto Sans CJK。画面每 4 个控制步取一帧，25 fps 原速播放。车体位姿不做插值或平滑，只有相机和显示曲线经过平滑。白线表示指令，俯视路径由纵向速度和偏航指令积分得到。剖面取地块中心线，彩点表示纵向位置。

```bash
python -m pip install numpy scipy glfw PyOpenGL "Pillow>=10" imageio imageio-ffmpeg
python tools/render_mimicnow.py logs/mimicnow/comparison.npz logs/mimicnow/comparison.mp4 \
  --left 'MoE-CTS / 15,000 轮' --right 'MimicNow'
```

`--scene 0` 至 `--scene 4` 可单独渲染场景。输出名改为 PNG 即可用 `--tick` 预览某个控制步。可用 `python tools/plot_mimicnow.py comparison.json validation.json baseline_time.json summary.png` 从训练曲线、独立复测和原版计时生成总览图。两份比较文件由 `tools/compare_mimicnow.py` 生成，复测文件最后一个控制器默认为选出的最佳模型。渲染 MP4 时加 `--closing-card summary.png` 可将总览图放在片尾。

五个标准场景和片尾可以配合离线查看页。用 `python tools/report_mimicnow.py comparison.json validation.json baseline_time.json comparison.mp4 index.html --poster preview.png` 生成，直接在浏览器中打开。视频和预览图使用相对路径，移动时保留目录结构。可用 `--switch`、`--random`、`--course`、`--long`、`--cold` 分别传入相应复测的比较文件。对应条件为 10 秒每 2 秒切换、10 秒每 2 秒随机切换、5 秒越障、20 秒每 5 秒随机切换，以及 5 秒冷启动。每份文件的第一个和最后一个模型必须与固定指令复测相同。

给 `plot_mimicnow.py` 增加 `--confirmation confirmation_stats.json` 会先核对所有存档和时间，再用独立复测曲线计算片尾的超越时间。另加 `--detail` 可放大校正阶段。图上横轴仍从训练进程启动计时，判定仍使用整个训练过程。右侧最佳模型的成绩来自另一批不同的复测场景。

复测时把首次持续超过原版的权重放在基准和最佳权重之间，各测试使用相同文件。查看页支持在两份新权重间切换。生成时可加 `--trajectory comparison.npz --selection selection.json`，核对录像、开发集选模、独立复测的文件哈希及模型对应关系，并从逐帧记录重新计算画面中的跟踪分。

传入 `--confirmation` 时，首页的时间和训练曲线默认使用独立复测。若该曲线中首次持续超过的存档与开发集选出的不同，可以把它也放在基准与最佳权重之间，用另一批测试种子比较。此时记录曲线复测的首次持续达标权重为 `mimicnow_confirmed.pt`，开发集的首次持续达标权重仍为 `mimicnow_first.pt`。

提供轨迹文件后，展开播放器下方的逐帧面板即可点选曲线定位，或切到 0.25 倍速和 2 秒局部视图。每张视频帧取 4 个控制步中最后一个时刻的刚体姿态。面板保留 100 Hz 模拟器的原始读数，片中实时读数则做了标准差 40 ms 的高斯平滑。累计跟踪分从本场景的第一个控制步开始计算。

可另录一套高速测试。平地包含 1.5 m/s 快速前进和倒车切换、原地转向和弯道。坡道难度均为 9，下台阶难度 5，上台阶难度 2。每段越障从静止起步，0.5 秒时给出 1.5 m/s 指令，2.9 秒时停车。两个策略使用同一台随机化机器人，沿用常规版的中位数选片规则。高难度下可能打滑、卡住或无法越障，这些情况也进入总体统计。

```bash
python -m wheel_legged_gym.scripts.record_mimicnow \
  cts:path/to/model_15000.pt logs/mimicnow/seed1/final.pt \
  --stress --seed 721 --repeats 40 --save-controls --save-population --output stress.npz
python tools/render_mimicnow.py stress.npz stress.mp4 --closing-card summary.png \
  --left 'MoE-CTS / 15,000 轮' --right 'MimicNow'
```

给 `report_mimicnow.py` 同时传入 `--trajectory comparison.npz --stress-trajectory stress.npz --stress-video stress.mp4` 即可在同一页切换录像，保留当前播放时间和速度。将两份 NPZ 放在结果目录可同时校验全部 6,280 个控制时刻。

加上 `--confirmation confirmation_stats.json --early-trajectory early.npz --early-video early.mp4`，可在相同的时间轴上再切换到首次持续达标的模型。下方指标表会一起切换至对应权重。三份录像共有 9,420 个控制时刻，每个时刻核对新旧两侧各 6 个动作。

要展示原版完整学习过程，在相同开发集上另测一组原版中间存档，将第 15,000 轮排第一。用 `compare_mimicnow.py` 得到 `original_stats.json`。运行 `plot_mimicnow.py` 时增加 `--originals original_stats.json --paths-output learning_paths.png`，工具会根据原版计时表核对每个存档的哈希。再用 `report_mimicnow.py --paths learning_paths.png` 配合上面的报告参数生成页面。

在随附结果目录上运行 `python tools/verify_mimicnow.py results` 可以离线重算开发集、选模、独立复测和两项同时超过的时刻。这个步骤只需要 NumPy。它还会检查训练日志和计时表中的控制步数、存档与录像的哈希对应关系、原始遥测的跟踪分和中位样本选取。完整复现物理仿真仍需 Isaac Gym。

如已安装 PyTorch，可在项目根目录运行 `python -m tools.verify_mimicnow results --verify-actions`。它会用双方权重对录制时保存的全部观测和历史重新推理，并将六维动作与当时的控制输出比较。装有 ONNX Runtime 时可改用 `--verify-onnx` 同时验证两个 ONNX 文件。录制时需带上 `--save-controls`。

多种子复跑可用 `tools/repeats_mimicnow.py`。参数为结果目录以及各次完整曲线的文件名前缀。工具会核对各次配置、基准权重和评测条件，再列出前一份存档、达标存档及确认整段连续达标的时间。某次未达标时，对应时间留空。只有所有训练都达标时才打印该项中位数。

例如，三次训练的开发集评测前缀分别为 `curve`、`repeat7`、`repeat42` 时，运行 `python tools/repeats_mimicnow.py results curve repeat7 repeat42 --output results/times.csv`。生成查看页时加 `--repeats curve repeat7 repeat42` 会从原始记录重算训练时间表。训练种子决定网络初始化和采样过程，评测种子控制闭环试验，两种种子分开记录。

若有三个训练种子 1、7、42 对应的原版 15,000 轮权重，可在同一组配对测试中先列出三个 `cts:` 权重，再按时间列出新策略的每个存档。汇总时向 `compare_mimicnow.py` 分别传入 `--cts-reference 原版文件的SHA256` 指定基准。每次保留同一批新版轨迹，独立计算对三份原版的差值。整条曲线用 `stock` 为前缀，单独复测早期权重和录像模型用 `stockbest` 为前缀。给查看页生成命令加 `--original-repeats` 会核对全部原版计时和配对数据。报告同时计算新策略连续三个存档均超过所有三份原版的时间，要求同一段存档每一份的两项均值都超过所有原版。

如果在同一结果目录放入跳过世界模型策略更新的完整对照曲线 `ablation_stats.json`，对应的 `data/ablation<种子>.json`、NPZ 及训练计时记录可由 `report_mimicnow.py --ablation` 自动核对。查看页分别列出两组开始物理校正前、完成相同校正轮数后的表现，以及各自的持续超过时间。

为其他训练种子做相同对照时，增加 `ablation7_stats.json`、`ablation42_stats.json` 等文件，配套记录也在 `ablation` 之后加上训练种子。若同时指定 `--repeats`，工具会根据实际训练种子匹配每一对，检查校正参数、迭代数和完整的存档顺序。查看页会另外列出逐对达标时间以及完成相同校正轮数后保留第一阶段所带来的分数变化。相同的训练种子可以控制初始随机性，跳过第一阶段会改变之后的随机数序列和机器人轨迹。

`report_mimicnow.py --world` 可加入一条从零训练、使用起步校准且不做 PPO 的独立实验曲线。文件名使用 `worldcurve_stats.json` 和 `data/worldcurve<种子>.json` 及对应 NPZ。查看页同时核对该次训练的参数、原始计时和完整存档顺序。图中的“不做 PPO”使用开发集，独立复测始终对应事先锁定的主训练。

录像最佳模型若来自另一条训练，在锁定选择后对该训练的所有存档也用同一组独立曲线种子复测。将结果命名为 `bestpath_stats.json`，并把这次训练首次持续达标的策略也加入各项独立测试。给查看页生成命令加 `--video-curve results/bestpath_stats.json`，可在“录像模型”页签查看这次训练的达标时间、定位实际录像的存档。最佳存档与首次持续达标存档可能相差很多轮。

给渲染命令加 `--verify`，编码结束后会重新解码整个 MP4，核对分辨率、帧率、总帧数及每帧相隔 12 像素的 14,400 个采样点。每一帧和原始 RGB 对照的采样点平均绝对误差须小于等于 8 个灰度级。随片的 `.checks.json` 保存误差及片子、轨迹和片尾图的哈希。交付版离线核验会检查这些文件和记录的对应关系。

## 方法与实现位置

参考 [MimicNow 论文](https://arxiv.org/html/2612.39768v1) 及 [上游代码 303c03e](https://github.com/wangyenjen/MimicNow/tree/303c03ed3221466244ab07a3e6554f46e61a85db)。原论文在 G1 上跟踪动作库，本项目在 0bug 上跟踪车速、偏航和高度。两者硬件、仿真器、控制频率与通过标准不同。

### 从动作跟踪迁移到轮腿控制

- [上游动力学学习](https://github.com/wangyenjen/MimicNow/blob/303c03ed3221466244ab07a3e6554f46e61a85db/mimicnow/world_learner.py) 用连续多帧拟合运动。0bug 用最近的真实闭环样本预测机体速度、重力方向、关节状态和离地高度。以轮心位置约束两条腿的几何关系。默认训练窗口 5 步，预测网络为三层 384 单元。
- [上游策略更新](https://github.com/wangyenjen/MimicNow/blob/303c03ed3221466244ab07a3e6554f46e61a85db/mimicnow/actor_critic.py) 从回放状态出发，对策略和模型组成的闭环求导。0bug 默认展开 24 步，约 0.24 秒。跨步梯度在动作和状态处按批内中位范数的 3 倍限幅。双价值网络使用折扣 0.99、λ 为 0.95 的回报。世界模型阶段策略的 EMA 半衰期逐步增至 100 次更新。学习率按预算用量做余弦衰减，预算由时间和轮数中先达到上限的一项决定。
- [上游筛查](https://github.com/wangyenjen/MimicNow/blob/303c03ed3221466244ab07a3e6554f46e61a85db/mimicnow/wm_screen.py) 对动作片段判断风险。这里没有动作片段编号。每次筛查为当前采到的每种地形及难度选一个物理状态，分别想象 45 组指令，检查倾角、高度和末步速度误差。近期高风险组合与仿真失败组合进入复习池。每 25 轮更新分布，随策略更新次数增加，复习的占比从 0 增至最多 55%。短训练可能在开放到最高难度前已进入下一阶段。起步校准和物理校正从全部 10 级难度取样。
- [上游局部搜索](https://github.com/wangyenjen/MimicNow/blob/303c03ed3221466244ab07a3e6554f46e61a85db/mimicnow/local_search.py) 在相同起点施加不同动作扰动，用这些轨迹充实世界模型的回放。0bug 使用起步反馈参数搜索、历史观测分类和基于配对回报的 PPO，以直接处理车轮接触。后者的全部采样、优化和保存时间都进入训练时钟。复测种子与录像轨迹只在训练后使用。

### 代码入口

| 模块 | 0bug 实现 |
| --- | --- |
| `mimicnow/sim.py` | 沿用原 PhysX、五类地形、URDF 限矩、PD 及域随机化。真实采样有一半环境加探索噪声。失败时可从同一机器近期的闭环状态、关节速度和五帧历史恢复。 |
| `mimicnow/replay.py` | GPU 环形回放保存物理步和重置前的终态。跨越重置的多步窗口从下一步起屏蔽。参考上游 `replay_archive.py`，可按指数间隔保留旧片段，转入更早一层只移动槽号。 |
| `mimicnow/dynamics.py` | 以机体坐标和局部地形为条件的残差动力学，半隐式积分并监督轮心位置。短时想象固定地形上下文，对陡变台阶的预测存在局限。 |
| `mimicnow/learner.py` | 冻结世界模型参数，沿闭环想象轨迹反向传播更新策略。双价值网络使用 TD(λ) 和慢更新目标。保留梯度限幅、EMA、CUDA Graph，采用 Adam。 |
| `mimicnow/curriculum.py` | 将 5 类地形、10 级难度、5×3×3 个指令分箱组合成 2250 个格子。世界模型筛查已有状态的组合。只用真实仿真结局更新 Beta 计数，Thompson 抽样与基础分布混合，保留覆盖。 |
| `mimicnow/policy.py` | 直接优化可部署的历史策略，使用左右镜像等变约束替代原来的特权教师蒸馏。世界模型、价值网络、地形与随机化参数均不进入导出文件。 |
| `mimicnow/contact.py` | 处理本车低位复位带来的轮地穿透。物理搜索和轮心标签仅在训练时使用，部署时由同一个历史输入预测恢复动作的混合比例。 |
| `mimicnow/response.py` | 从常规训练回放估计稳态偏差，按左右对称约束拟合映射。部署只变换控制器接收的指令，不读仿真状态。 |
| `mimicnow/refinement.py` | 用相反探索方向的轨迹做配对 PhysX 校正，固定指令修正，更新策略残差和训练用价值网络。可选同步更新起步恢复。 |

原车配置禁用自碰撞，因此训练中的几何惩罚针对膝关节边界和底盘离地余量。底盘余量由网格包围盒近似，仅用于策略优化。保留原仿真接触设置。该惩罚不进入价值目标或独立评测，也不能作为实车安全保证。

## 测试

```bash
python -m pytest -q wheel_legged_gym/tests/test_mimicnow*.py wheel_legged_gym/tests/test_moe_cts.py
python -m wheel_legged_gym.tests.check_mimicnow_sim --device cuda:0
python -m wheel_legged_gym.tests.check_mimicnow_sim --device cpu --num-envs 1000
python -m wheel_legged_gym.tests.check_mimicnow_teleop results/weights/mimicnow_best.pt
python -m wheel_legged_gym.tests.check_mimicnow_teleop results/weights/model_15000.pt --current-cts
```

驾驶台检查在仿真里依次发送两秒前进、两秒原地转向、两秒倒车，对每段最后 65 步的平均响应检查方向，然后重新进入五类地形，核对首帧历史和静止指令。它不启动 HTTP 服务，也不连接实车。

仿真检查会将采样器输出与原 PD、观测、地形高度逐项比较，并检查状态恢复和实际地面接触。当前地图有 545 万个三角形。在本服务器的 Preview 4 CPU 管线上，整块加载时高难度区域存在穿地。CPU 对超过 400 万个三角形的网格按行切块，边界只共享顶点，三角形不重叠。GPU 仍使用原始整块网格。

训练采样器会合并同一物理步内的复位和配对操作，在仿真前各提交一次根状态和关节状态。在 Preview 4 GPU 管线上，连续两批索引写入可能只应用最后一批。集成测试让机器人在空中完成分组、重叠、回合结束紧接配对三种复位，再推进一个控制步，检查求解器实际接收的位置与关节角。
