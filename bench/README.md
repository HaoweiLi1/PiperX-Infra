# Fine-tuning and serving

## 作用

从[导出的训练集](../data_collection/README.md#接口)微调 π0.5 或 LaWAM，用 checkpoint 和对应的动作契约
启动本机推理服务。训练和模型实现来自 LeRobot 0.6.2。接入自定义模型见[策略接口](../README.md#extension-points)。

| 路径 | 内容 |
| --- | --- |
| `recipe.py` | 两个模型的配方：步数安排、训练命令、运行记录、checkpoint 契约。不启动任何进程 |
| `sampling.py` | 挑训练起点：运动和运动前的一段全留，静止段抽稀 |
| `trainer.py` | 训练进程：LeRobot 的训练程序，加上相对动作的统计、起点列表、指令方式、LaWAM 的相对动作处理 |
| `run.py` | 启动一次微调：建运行目录、写记录、起训练进程、已知的两种崩溃后续跑、给每个 checkpoint 写契约 |
| `server.py` | LeRobot checkpoint 的策略服务（`piperx-infra-policy`），只监听本机 |
| `scripts/bench/{sample,finetune,serve,run_policy}.py` | 四个命令行入口 |

把服务的应答变成机械臂动作的那一层在 `src/policy/`（[说明](../src/README.md)）。

## 配方

参数都在 `config/bench.yaml`，取自 2026-12-05 实际运行的六次微调；`data`、`budget`、`run` 两个模型共用。

| | π0.5 | LaWAM |
| --- | --- | --- |
| 基座 | `lerobot/pi05_base` | `jialei02/lawam-libero-sft-lerobot`（主干 Qwen3-VL-2B） |
| 训练的部分 | 语言模型的注意力和 FFN 加 LoRA（秩 16）；视觉塔、动作专家、动作投影、时间 MLP 全量训练 | 官方的冻结方式不变；流模型额外读机械臂状态 |
| 读的视角 | 三路全读 | `primary_views`（`fixed`、`alternate`）和 `wrist_views`（`wrist`）；预测第一路主视角的未来 |
| 每次预测 | 10 步（1 秒），按前 4 步的时间窗再预测 | 8 步（0.8 秒），按前 4 步的时间窗再预测 |
| 学习率 | 1e-4 余弦降到 1e-5，预热 3.3% | 1e-4 余弦降到 5e-7，预热 6%，AdamW（0.9, 0.95） |
| 多卡 | Accelerate 数据并行 | FSDP2（`dp_shard`），LAM 的 VQ 保持 float32 |

两个模型相同的：

- **动作**：模型学的是关节相对这一段第一帧实测关节的偏移，夹爪开度保持绝对值；偏移按训练集的 q01 到 q99 归一化
  （统计在训练开始时从训练集现算）。服务时处理步骤把偏移加回实测关节，对外仍是 `absolute_joint_jaw_m`。
- **预算**：每次更新 64 帧，4,000 次更新。本机两张 RTX 5090：每张 8 帧，累积 4 步，所以 LeRobot 的步数是 16,000；
  预热、衰减、保存都按累积的整数倍对齐。保存中点和终点两个 checkpoint。
- **精度**：bf16。不固定种子。画面增强是亮度、对比度、饱和度、色调、锐度的抖动。
- **训练起点**（可选，`scripts.bench.sample`）：关节或夹爪在动的帧、每次开始动之前的 2 秒全留，其余静止帧每 5 帧留 1 帧；
  只改从哪些帧开始取样，不改回合。不给 `--sample-indices` 时每一帧都是起点。
- **指令**：`scenario` 用每个回合自己的指令文字；`neutral` 训练和服务时都换成同一句 `Respond appropriately.`。

## 接口

- 训练集：`scripts.data_collection.export` 的 `train/`。帧率不是 `data.fps`，视角不是配方里的那几路，或状态和动作的七个名字
  和顺序不是 `src/utils/dataset.py` 的 `joint1` 到 `joint6`、`gripper`，就拒绝。
  采样和微调只接受导出目录里的 `train/`（旁边有 `manifest.json`）。`scripts.bench.sample` 的起点文件记下这个
  划分的清单和元数据的摘要，换一个训练集就拒绝。
- `scripts.bench.finetune` 在建运行目录之前检查输入，`--dry-run` 查的相同：训练集如上，且至少一个回合装得下一整段预测
  （π0.5 10 帧，LaWAM 8 帧；相对动作的统计只取完整的段）；基座目录里 `config.json` 的 `type` 是所选的模型；起点文件存在并属于这个训练集。
  `--dry-run` 不加载模型，不读权重，也不检查分词器，所以通过不等于能训练。
- 运行目录 `weights/finetuned/<模型>/<MMDD_HHMM>/`：`run/`（LeRobot 的输出，`run/checkpoints/<步数>/pretrained_model`，
  `last` 指向最后一个）、`provenance.json`（命令、预算、训练集和基座的摘要、每次尝试）、`train.log`、π0.5 还有
  `base/`（基座的设置加本地分词器的路径，权重是链接）。训练集的摘要 `split_sha256` 和起点文件里的是同一个，覆盖
  `manifest.json` 和 `meta/info.json`：来源、回合对应、动作来源或步长不同就不同，大小一样也分得开。它不读数据和视频文件，
  导出之后改动那些文件查不出来。基座的摘要只覆盖 `config.json`，不覆盖权重。
- 每个 checkpoint 里的 `policy_contract.json`：`action_contract`、`action_source`（[动作来源](../data_collection/README.md#仿真数据接入)）、`inference`（`chunk`）、`fps`、`views`、`robot_type`、
  `instruction_mode`、`neutral_instruction`、`dataset`。主训练进程在每次更新 `last` 指针前写入契约。
  `action_source` 原样保留导出时的声明，导出和 `--dry-run` 都不能证明声明是对的；清单或 checkpoint 缺少合法声明时拒绝使用。
  服务读它，客户端 `src/policy/model.py` 不认就拒绝连接。
- π0.5 的 checkpoint 是 LoRA 适配器，服务时加载到它记下的基座上（运行目录的 `base/`），所以运行目录和
  `weights/pi05_base` 都要在。
- 服务加载 checkpoint 后，在推理线程用三路录制尺寸的黑帧和零状态预热一次，再开放端口和 `/healthz`。
  预热输出丢弃，首次连接照常重置模型队列。预热不读取相机、不连接机械臂，也不计入回合的推理耗时。
- 策略服务的请求：`observation.images.<视角>`（uint8 RGB，高×宽×3）、`observation.state`、`task`，可选 `sampling_seed`。
  应答：`actions`，形状（步数, 7）。连接时发元数据：契约加 `protocol`、`model`、`chunk_size`、`n_action_steps`。
- `chunk` 推理：一次应答是一段，`chunk_size` 是它的步数，客户端执行前 `n_action_steps` 步，最后一步到点时再取观测做下一次预测。
  调度时把观测那一拍发出的关节和夹爪指令放在轨迹起点，只用来插值，不计入模型步数或下一次推理时间。
  路点按观测时刻计时，第一步在观测之后一个动作周期（10 Hz 时 0.1 秒）到期。`servo_command` 的第 0 步是观测那一刻已经下发的
  指令，所以服务去掉它，从第 1 步开始应答：π0.5 预测 10 步、应答 9 步，LaWAM 预测 8 步、应答 7 步。这项对齐只在 `server.py`
  做一次，客户端和别的策略服务不用再移。`policy_target` 从第 0 步开始应答。
- `select_action` 推理：一次应答只有一步，取自模型自己的队列，不做上面的对齐。这时 `chunk_size` 是模型一次预测的步数，
  `n_action_steps` 是队列每次装入的步数，都不是应答的步数。客户端只能用 `predict(row)` 逐次调用，实时运行要求 `chunk`。
- `n_action_steps` 是 checkpoint 训练时的设置，`serve --execute-steps` 可以换；小于 1 或大于 `chunk_size` 时，加载就报错。
- 模型的动作先裁到关节限位和夹爪量程内再交给机械臂。
  `run_policy` 通过 `follow` 调用 `ModelPolicy.act`。到期后用第一条满足时间要求的反馈做预测，推理期间由独立控制进程继续执行当前动作。
  收到回复时若本次要执行的路点已全部到期，丢弃这一段并用新观测再预测。保持时间只用于已经下发的动作。
  推理或控制出错时向调用方抛出异常，退出时报告平均推理耗时。
  一个连接是一个回合，连接时模型状态清零。同一模型一次只接一个回合，防止相对动作引用另一条连接的关节状态。传输用 OpenPI 的 WebSocket 客户端和 msgpack。
- 训练进程遇到两种见过的偶发崩溃（CUDA illegal memory access、SIGSEGV）时，从最后保存的步数起一个新进程续跑；
  没有新进展就停。其他错误直接失败。

## 怎么运行

```bash
python -m install.weights                                        # 基座权重和 π0.5 的分词器，一次
python -m scripts.bench.sample datasets/refined/<名字>/train     # 可选：写 train_starts.npz
python -m scripts.bench.finetune pi05 datasets/refined/<名字>/train --dry-run      # 检查输入，打印步数安排和命令；要先有基座
python -m scripts.bench.finetune pi05 datasets/refined/<名字>/train --smoke        # 200 步，只存推理权重
python -m scripts.bench.finetune lawam datasets/refined/<名字>/train --sample-indices datasets/refined/<名字>/train_starts.npz
python -m scripts.bench.serve weights/finetuned/pi05/<时间>/run/checkpoints/last/pretrained_model
# Requires a running policy server. For a local model without a server see the root README.
MUJOCO_GL=egl python -m scripts.bench.run_policy --arm mock --images mujoco --task "指令文字"
```

`--images` 可选 `black`（默认，协议测试）、`mujoco`（模拟臂实测位姿渲染）、`cameras`（读取工位缓存）。模拟臂可用这三种输入。

显卡数是 `run.gpus`；换显卡数或每卡批量时，`global_batch` 要是两者乘积的整数倍。检查：`MUJOCO_GL=egl python -m pytest tests/test_bench.py`。

## Station entry

The following command can enable and move the arm.
Use only after station commissioning, with an operator, an unobstructed workspace and a hardware stop.
Start the camera workers and a trusted local checkpoint server separately. Test with the mock arm first.

```bash
python -m scripts.bench.run_policy --arm real --images cameras --confirm-clear --task "Hold position."
```

The task text is model input, never a stop command. The client checks the three camera caches, chunk mode,
`piper_x` robot type, view names, action source, units and rate before opening CAN. A simulated checkpoint
is refused. After enable, the policy observes actual encoder angles in radians and jaw width in metres.
There is no automatic move to the mock ready pose. Stale observations end the run. A latched fault ends
the model session on the next control read. Ctrl-C exits the application.

## 已经验证的

2026-12-31，两张 RTX 5090，离线合成样本。用 MuJoCo 渲染 96 帧三路 RGB，10 Hz 写入和导出，
`action_source=policy_target`。两个模型依次运行 `--smoke --steps 4`，每个模型进行一次 64 帧的优化器更新。
分别检查了 checkpoint 中的相对关节角、绝对夹爪和动作还原顺序，重新加载权重后通过本机 WebSocket 连接模拟臂。
每个模型连发 6 次请求，检查输出有限、后续实测状态和三路渲染均变化。耗时见[测量记录](../docs/MEASUREMENTS.md)。
这项测试只验证接口连通性。训练器在梯度累积期间给出学习率调度顺序警告，短跑不用于评价收敛。

2026-12-12，本机：

- 基座权重和分词器下载完成（`weights/pi05_base` 14 GB、`weights/lawam_libero` 6.7 GB、Qwen3-VL 在下载缓存里）；
  分词器由公开的 SentencePiece 模型转换，逐条核对了和 SentencePiece 的编码一致。
- 两条训练命令用 LeRobot 自己的参数解析器解析通过，各参数落在预期的字段上。
- 合成录制上导出、挑起点、两个模型的 `--dry-run` 跑通。
- 检查（不起训练、不用显卡）：步数安排、学习率在最后一步到达下限、两条命令、训练集准入、起点选择和续跑顺序、
  相对动作存盘再读回、崩溃续跑、契约被 `ModelPolicy` 接受。

2026-12-22，本机，模拟臂（一阶滞后 50 毫秒），合成动作，用返回训练标签的假网络代替模型，每次执行 4 步，回复 50 毫秒：

- `servo_command` 去掉第 0 步后，实测轨迹比示范晚 56 毫秒，均方根误差 1.67 度；不去掉时是 155 毫秒和 4.23 度
  （六种动作的平均）。
- 最后一个导出帧录于 1.70 秒，它的路点在 1.71 秒到期，不去掉第 0 步时是 1.81 秒；多出的 0.01 秒是几次再预测各晚一拍取到观测。
  该测量使用当时的首路点直达方式。当前首段插值的结果见控制测试。
- `policy_target` 不能同样处理：请求指当下时去掉第 0 步误差变小，指 0.1 秒的一步结束时误差从 1.19 度变成 1.99 度。

这份配方以前的结果（2026-12-05，另一套仿真数据和评测，单张 B200）不是这个仓库现在的代码跑出来的，不在这里引用。

## 验证范围

- 没有跑完整训练预算，也没有在真实录制上训练或评测任务成功率。
- 真机入口使用替身测试了启动条件、观测和故障退出。相机帧龄、实际跟踪、制动距离和端到端时延取决于部署工位。
- `policy_target` 的到期时刻由数据来源决定，需要由提供者确认。
