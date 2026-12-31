# PiperX-Infra

面向一条 PiPER-X 机械臂和三台相机的工位基础设施。可用模拟臂和 MuJoCo 三视角验证策略闭环，接入仿真数据，或在工位采集真实数据。
用这条机械臂的项目在它上面加自己的 policy、任务和评测。三个部分：

| 部分 | 做什么 | 代码 |
| --- | --- | --- |
| 底层运控 | 控制进程、200 Hz servo、限值和防护、规划、相机；主臂、quest3、模型都经同一个接口控制机械臂 | [`src/`](src/README.md) 的 `robot`、`teleop`、`policy`、`camera`、`utils` |
| 数据采集 | 遥操作时把三路相机和机械臂录成 LeRobot 数据集；把录制导出成训练集 | [`data_collection/`](data_collection/README.md)、`scripts/data_collection/` |
| bench | 在训练集上微调 π0.5（VLA）和 LaWAM（WAM），把 checkpoint 起成策略服务 | [`bench/`](bench/README.md)、`scripts/bench/` |

## 现状和路线

目标是 PiPER-X 的数据采集和 VLA 等策略的接入。通用底座看接口本身是否成立，不取决于某个下游项目、某个模型训练过没有，
也不取决于上没上真机。三个接口各有一项不需要设备的检查，2026-12-22 在本机通过（[命令](#在模拟臂上接入新实现)）：

| 接口 | 成立的标准 | 检查 |
| --- | --- | --- |
| 分段策略 | 只提供 `metadata` 和 `infer`，不改 `src/`，就能用渲染的三路画面在模拟臂上闭环 | `rendered_policy` |
| 数据 | 仿真按自己的帧率写入，导出后帧的对应和动作来源不变，并通过训练集的准入检查 | `simulation_round_trip` |
| 相机缓存 | 录制和策略从同一份缓存得到相同的观测 | `camera_cache_feeds` |

下面几项用到时再做，互不排队，结果单独报告（[各自能证明什么](#各项检查能证明什么)）：

- **模型**：π0.5 和 LaWAM 有训练命令、`--dry-run` 和服务代码，还没有实际训练和加载过。
- **真实相机**：采集和录制的代码都有，还没有用真实相机录过。
- **真机**：入口、限值和防护的代码都有，**暂不部署**，[缺口](src/README.md#没有验证过的)要在真机上测。

不在这里做：具体任务、任务仿真、评测、API 模型的接入。它们属于使用这个底座的项目，通过策略协议或 LeRobot 数据集对接。

## 三层架构

```text
 上层 应用          scripts.data_collection.collect │ scripts.bench.run_policy
                    每个应用只做一件事：让某个 policy 控制某条机械臂

 中间 policy 层     把“谁来决定”统一成一个接口：Policy.act(state, now_s) -> Action | None
                    主臂 can1          quest3            策略服务里的模型      规划好的路径
                    src/teleop         src/teleop        src/policy            src/robot/planner
                    每 5 ms 一个       每 20 ms 一个     一段，按数据集帧率    一整段，每 5 ms 一个
                         \                 |                  |                   /
                          \________________|____ Action ______|__________________/
                                                  |
 底层 运控           src/robot/control   控制进程：播放动作；同一时刻只有一个程序控制机械臂
                    src/robot/servo     200 Hz：插值、限速、限加速度、碰撞检查、偏差停止、每条指令记来源
                    Arm                 agx_arm（真机，MOVE J -> can0）│ MockArm（模拟臂）
```

- **底层**不知道是谁在控制。限值、防护、Stop、夹爪、遥测都在这里，只有一份，对所有来源相同。
- **中间层**只做翻译：把一种输入（主臂读数、手柄位姿、模型输出、规划路径）变成 `Action`，可以把自己的输出裁到关节限位和夹爪范围内。新增一种控制方式就是写一个 `Policy`。
- **上层**不直接给机械臂发指令。

三份约定各有名字，名字不带版本号；字段改了就是一次提交，以前的样子在 git 历史里：

| 约定 | 名字 | 在哪 | 内容 |
| --- | --- | --- | --- |
| 机械臂接口 | `piperx-infra-arm` | `src/robot/arm.py` | `Policy`、`Action`、`Arm`、`ArmState`、来源名单 |
| 策略服务 | `piperx-infra-policy` | `src/policy/model.py` | 观测的字段名、服务声明的元数据：动作 `absolute_joint_jaw_m`、`fps`、推理方式；传输是 OpenPI 的 WebSocket 客户端 |
| 遥测 | `piperx-infra-servo` | `src/robot/telemetry.py` | servo 每拍的记录，录制服务读它 |

`Policy`、`Action`、`Arm` 的字段，防护的做法，规划、相机和标定，都在 [src/README.md](src/README.md)。

### 换一个组件改哪里

| 要换或要加 | 写什么 | 在哪里接上 | 别的不用动 |
| --- | --- | --- | --- |
| 控制方式（新的遥操设备、规则、模型） | 一个 `Policy` | 自己的程序里 `follow(arm, policy, leave)`；要录数据就在 `scripts/data_collection/collect.py` 加一个会话 | servo、限值、录制 |
| 分段预测的模型，自己训练和加载 | 一个按 `piperx-infra-policy` 应答的策略服务，或进程内的 `metadata` 和 `infer` | 服务的端口；进程内的在自己的程序里交给 `ModelPolicy` 和 `follow` | `bench/`、`src/policy`、`scripts/bench/run_policy.py` |
| 模型，用 bench 微调 | 只加配置不够：`config/bench.yaml` 一节，加上它的训练命令、相对动作处理和 checkpoint 加载；现在只适配了 π0.5 和 LaWAM | `bench/`、`scripts/bench/finetune.py`、`install/weights.py` | `src/policy`、`scripts/bench/run_policy.py` |
| 机械臂驱动（SDK、总线） | 一个 `Arm` | `src/robot/motion.py` 的 `station_arm` | servo、规划、policy |
| 机械臂型号 | URDF、`config/robot.yaml`、标定 | `src/robot/model.py` 的 URDF、标定、碰撞和渲染；主臂反馈的 CAN 帧在 `dual_feedback.py` | servo、policy；代码按六个关节加一个夹爪写 |
| 录制的视角 | 不写代码 | `config/recording.yaml` 的 `images`；相机在 `config/camera.yaml`；bench 里视角的角色在 `config/bench.yaml` 的 `data` | 采集、录制 |
| 限值、速度、端口、相机参数 | 只改 `config/` | | 代码 |

### 防护和限值

都在底层，对所有 policy 相同。任何一条触发都是停住并保持位姿和夹持，不断电、不松爪。参数都在 `config/robot.yaml`。

| 防什么 | 怎么做 | 设置 |
| --- | --- | --- |
| 错误的动作 | 整段先校验：有限值、六个关节、在 URDF 限位和夹爪范围内，否则整段拒绝 | URDF、`gripper.max_opening_m` |
| 动得太快 | 每拍限关节速度和加速度 | 170 度/秒、720 度/秒² |
| 撞桌面 | 每拍用 MuJoCo 模型查下一步，比现在更深就不走，往外退可以 | 容差 50 mm，等于很弱，原因见 [src/README.md](src/README.md#没有验证过的) |
| 撞自己 | 同上，包括底座；相邻的连杆之间不查 | 容差 5 mm |
| 被挡住还在推 | 指令和实测差太多就停，指令退回实测位置；规划运动、遥操和模型都按这一条判 | 30 度 |
| 程序卡住或退出 | 动作过期就停；控制进程独立，程序被杀也会刹停 | 动作自带的有效期，遥操 0.15 秒 |
| 反馈中断 | 反馈过期就停 | 0.5 秒 |
| 电机或夹爪故障 | 读驱动器故障位，报故障就停，人工 Resume 才继续 | 固件给出的故障位 |
| 两个程序同时控制 | 文件锁加内核 CAN 监听检查，后来的拒绝启动 | `can.arm` |

遥操和模型因动作过期、反馈过期或碰撞停住后，条件恢复就继续跟随。偏差过大和硬件故障会锁住，先排除原因再恢复：主从示教按回车重新对齐；
quest3 没有 Resume，要退出采集程序再启动，停住的原因以 `ARM HOLDS` 显示在头显和头显页面上。

夹爪力 5 N。没有的：人进入工作区的检测、力矩限制，软件之外的急停要靠硬件。

## 数据

录制、训练集、训练、策略服务用同一种数据：LeRobot 数据集（v3.0），字段名处处相同（`src/utils/dataset.py`）。
目录、每个字段的类型和没有存的东西见[录制格式](data_collection/README.md#录制格式)。

| 字段 | 内容 |
| --- | --- |
| `observation.images.fixed`、`.alternate`、`.wrist` | 三路 RGB：两台 Gemini 335L（存成 640×400）和腕部相机（640×480） |
| `observation.state` | 六个实测关节角（弧度）加实测夹爪开度（米），名字 `joint1` 到 `joint6`、`gripper` |
| `action` | 六个绝对关节角（弧度）加夹爪总开度（米）。工位记录 servo 发出的指令，外部仿真按[动作来源](data_collection/README.md#仿真数据接入)区分指令和目标 |
| `task` | 这一回合的指令文字，录制时给出，它就是标注 |

```text
 遥操采集                 录制                      导出                        微调                    服务
 scripts.data_collection  datasets/original/real    datasets/refined/<名字>/    weights/finetuned/      piperx-infra-policy
 .collect            ──▶  30 Hz，不断追加回合   ──▶  train、test，10 Hz     ──▶  <模型>/<MMDD_HHMM>/ ──▶  scripts.bench.serve
```

每一段只认前一段的输出，不引用它的代码。录制的回合从不修改；导出时每个回合整个进训练集或测试集，没有 dev 集。

## 结构

| 位置 | 放什么 |
| --- | --- |
| [`src/`](src/README.md) | 底层，用 `src.*` 导入：`robot`、`teleop`、`policy`、`camera`、`utils` |
| [`data_collection/`](data_collection/README.md)、[`bench/`](bench/README.md) | 两个应用的库，用 `data_collection.*`、`bench.*` 导入 |
| `scripts/` | 命令行入口，`python -m scripts.<组>.<名字>`：`data_collection/`（`collect`、`recorder`、`export`）、`bench/`（`sample`、`finetune`、`serve`、`run_policy`），和 `station.sh` |
| `tests/` | pytest 检查，每部分一个文件：`test_infra.py`、`test_data_collection.py`、`test_bench.py` |
| `config/` | 全部参数，每个文件归一个部分：`robot`、`tabletop`、`teleop`、`policy`（底层），`camera`，`recording`，`bench`，`ports`；`calibration/` 是主从臂对齐值和标定板的打印稿 |
| [`webpage/`](webpage/README.md) | 站点页（相机画面、手眼标定、录制、机械臂状态）和头显页面 |
| [`install/`](install/README.md) | Conda 环境、安装脚本、第三方源码的取回和补丁、基座权重的下载 |
| [`external/`](external/README.md) | 第三方源码；来源、版本和补丁登记在 `sources.json` |
| `docs/` | [真机测量记录](docs/MEASUREMENTS.md)，限值的依据 |
| `datasets/` | 指向 `~/hdd1/PiperX-Infra/datasets` 的链接，不入库：`original/` 是录制，`refined/` 是导出和处理得到的 |
| `weights/` | 指向 `~/hdd1/PiperX-Infra/weights` 的链接，不入库：基座权重、下载缓存、`finetuned/` 是微调结果 |
| `logs/` | 运行输出和运行时状态，不入库：`runtime/`（相机的独占锁）、`calibration/<相机>/<时间>/`（标定会话）、`arm_check/<时间>/`（上机测量） |

- 引用方向、路径和配置的规则见 [AGENTS.md](AGENTS.md#structure)。
- 数据盘没挂时，需要数据或权重的程序直接报路径不存在。

## 在模拟臂上接入新实现

1. 自己决定每拍动作时，实现 [`Policy.act`](src/robot/arm.py)，通过 `follow` 接入控制进程。模型按段预测时，提供
   `metadata` 和 `infer(observation)`，交给 [`ModelPolicy`](src/policy/model.py)。进程内模型和 WebSocket 客户端用同一个接口。
2. 用 [`rendered_views()`](src/camera/cameras.py) 观察模拟臂。换成工位相机缓存时使用 `CameraViews.from_servo`，
   保留模型、数据字段、控制进程和 servo。仿真用一阶滞后模拟反馈，MuJoCo 负责运动学、碰撞和画面。
3. 按[仿真数据接入](data_collection/README.md#仿真数据接入)写入或读取 LeRobot，按回合导出，再做采样和训练命令预检。
   外部仿真可直接按数据格式或策略协议对接。任务和评测由使用平台的项目定义。

接入自己的分段模型时，按下面的形式提供 `metadata` 和 `infer`。这里的示例保持当前关节和夹爪位置。
把 `infer` 换成模型前向计算，返回形状为 `(步数, 7)` 的绝对动作。三路图像和状态的单位、顺序见[数据](#数据)。

```python
import numpy as np
from src.policy.model import PROTOCOL
from src.utils.dataset import ACTION_CONTRACT

class HoldModel:
    metadata = dict(protocol=PROTOCOL, action_contract=ACTION_CONTRACT, inference="chunk", fps=10)

    def infer(self, observation):
        return np.tile(observation["observation.state"], (4, 1))
```

[无设备闭环示例](tests/test_bench.py)中的 `test_rendered_policy_closes_the_loop_through_the_simulated_arm`
展示了如何组合模型、渲染器和模拟臂。下面两条命令无需启动模型服务、连接相机或写数据盘。

```bash
MUJOCO_GL=egl python -m pytest tests/test_bench.py -k rendered_policy
python -m pytest tests/test_data_collection.py -k 'simulation_round_trip or camera_cache_feeds'
```

## 运行

在仓库根目录、Conda 环境 `piperx-infra` 下运行（[安装](install/README.md)）。

不需要机械臂和相机：

| 用途 | 命令 |
| --- | --- |
| 下载基座权重（约 26 GB） | `python -m install.weights` |
| 把录制导出成训练集 | `python -m scripts.data_collection.export datasets/original/real datasets/refined/<名字> --action-source servo_command --test-episodes 3 7` |
| 挑训练起点（可选） | `python -m scripts.bench.sample datasets/refined/<名字>/train` |
| 微调 | `python -m scripts.bench.finetune pi05\|lawam datasets/refined/<名字>/train [--sample-indices 文件] [--smoke\|--dry-run]` |
| 策略服务 | `python -m scripts.bench.serve weights/finetuned/<模型>/<时间>/run/checkpoints/last/pretrained_model` |
| 模型在模拟臂上实时执行 | `MUJOCO_GL=egl python -m scripts.bench.run_policy --arm mock --images mujoco --task "指令文字"` |
| 遥操采集程序接模拟臂 | `python -m scripts.data_collection.collect --input quest --arm mock --task "指令文字"`，头显页面 `https://127.0.0.1:8443` |
| 回看数据集 | `lerobot-dataset-viz --repo-id real --root datasets/original/real --episode-index 0` |

真机工位（暂不部署；机械臂只在操作员确认后才运动，需要 `can0`，主从示教还需要 `can1`）：

| 用途 | 命令 |
| --- | --- |
| 站点：三台相机、录制服务、站点页 `http://127.0.0.1:5001/`（[同一网络都能打开，没有登录](webpage/README.md#谁能访问)） | `scripts/station.sh start`，`stop`，`status`；[停之前先存完回合](data_collection/README.md#停止录制) |
| 数据采集：主从示教、quest3 遥操 | `python -m scripts.data_collection.collect --input leader\|quest --arm real --task "指令文字"` |

端口登记在 `config/ports.yaml`。

修改代码时跑哪些检查见 [AGENTS.md](AGENTS.md#tests-and-delivery)。环境有疑问时跑只读的 `python -m install.check_environment`（[查什么、不查什么](install/README.md)）。
`python -m install.sources` 会克隆源码、打补丁，只在安装时用。

### 各项检查能证明什么

没有总顺序，依赖齐了就能并行做。每项只证明自己那一行。

| 检查 | 依赖 | 能证明 | 不能证明 |
| --- | --- | --- | --- |
| [`tests/test_infra.py`](tests/test_infra.py) | 环境 | 所测的运控约定和防护逻辑在模拟臂上成立 | 真机的跟踪、受力和时延 |
| [接入示例](#在模拟臂上接入新实现)的 `rendered_policy` | 环境、EGL 渲染 | 三路渲染画面、策略和模拟臂的闭环接得通 | 训练出的模型的表现 |
| [接入示例](#在模拟臂上接入新实现)的 `simulation_round_trip`、`camera_cache_feeds` | 环境 | 合成数据写入、导出、读回一致；录制和策略从缓存取到相同的观测 | 真实相机的画面和时序 |
| `export`、`sample`、`finetune --dry-run` | 一份录制或仿真数据，基座的 `config.json` | 输入符合格式，声明的动作来源原样保留，训练命令能生成 | 动作来源声明得对不对，训练能跑 |

下面几项用现在的代码还没有做过，按需要做，不是底座的验收条件。动手前先按 [AGENTS.md](AGENTS.md#scope-and-authorization) 征得同意，列在这里不等于已经可以部署：

| 检查 | 依赖 | 能证明 | 不能证明 |
| --- | --- | --- | --- |
| 两个模型各自 `finetune --smoke`、`serve`，再接 `run_policy --arm mock --images mujoco` | 导出的训练集、基座权重、显卡；不需要相机和机械臂 | 训练、checkpoint 契约、加载和闭环走得通 | 模型学会了任务 |
| 开相机和录制服务，用 `collect --input quest --arm mock` 录真实长度的回合并回看 | 三台相机；不需要训练和机械臂 | 三路画面、掉帧和保存用时 | 真机带录制时的 servo 周期 |
| 真机底层 | 机械臂和操作员，手眼标定还要相机；不需要训练 | [src/README.md](src/README.md#没有验证过的) 列出的缺口，结果写进[测量记录](docs/MEASUREMENTS.md) | 模型在真机上的表现 |

## 没有验证过的

- **本机没有机械臂、相机和录制数据。** 底层、遥操、录制只用模拟臂和合成画面检查过；真机上的测量是 2026-11-20 到
  12-03 在当时的工位上做的，之后的改动没有再上真机（[测量记录](docs/MEASUREMENTS.md)，[还缺什么](src/README.md#没有验证过的)）。
- **这个仓库里还没有跑过一次微调。** bench 的配方取自 2026-12-05 实际运行的脚本，改成了现在的数据布局（三路视角、
  `gripper` 这个名字、每台显卡的批量）；训练命令用 LeRobot 的参数解析器核对过，导出、挑起点、`--dry-run` 在合成录制上
  跑通，LaWAM 的数据加载用合成帧检查过；训练进程、模型前向、服务加载 checkpoint 都没有实际运行过（[bench/README.md](bench/README.md)）。
- 模型没有在真机上运行过：`run_policy` 只接受 `--arm mock`，可用 `--images cameras` 在模拟臂上接工位相机缓存。真实传感器、物理跟踪和部署时延尚未验收。
