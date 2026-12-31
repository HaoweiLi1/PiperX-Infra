# Robot control and sensing

## 作用

`scripts/`、`tests/`、`webpage/` 都引用这里，这里不引用它们。这份说明讲底层：三层架构里的运控（`robot/`）和 policy 层（`robot/arm.py` 的接口、`teleop/`、`policy/`），以及相机和公用工具，总图见根 README。两个应用的库各有说明：[data_collection](../data_collection/README.md)、[bench](../bench/README.md)；底层不引用它们。引用任何模块都不会启动设备、进程、线程或界面。只有 `robot/` 接触 CAN，
机械臂和夹爪的每一条指令都从它发出。

| 路径 | 内容 |
| --- | --- |
| `robot/` | 机械臂：`arm.py` 接口约定（`Policy`、`Action`、`Arm`）和模拟机械臂；`motion.py` 打开机械臂（`open_arm`）并执行规划好的运动；`planner.py` 规划步骤运动；`control.py` 控制进程和让 policy 控制机械臂的 `follow`；`servo.py` 限速、保持和记录；`model.py` 由官方 URDF 生成 MuJoCo 模型，提供碰撞检查和渲染所用的工位几何；`ik.py` 正逆解；`agx_arm.py` 经 SDK 接 CAN；`telemetry.py` 给录制的每拍记录；`dual_feedback.py` 被动读两条臂的反馈；`can_link.py` CAN 接口状态和独占；`arm_check.py` 上真机用的测量 |
| `teleop/` | 主臂和 quest3，各是一个 `Policy`：`leader.py` 主臂跟随（对齐补偿、平滑、限位处停）；`quest.py`、`mapping.py`、`grasp_assist.py` 是 quest3 的 D-R2 控制器，`vr_server.py` 头显页面服务 |
| `policy/` | 模型接到机械臂的那一层：`model.py` 的 `PolicyClient` 连接策略服务，`ModelPolicy` 把服务的应答变成 `Action`，并定义服务协议 `piperx-infra-policy` |
| `camera/` | `camera_worker.py` 每台相机的唯一采集进程；`camera.py` 彩色和可选深度采集（`ColorCamera`）和共享帧缓存；`cameras.py` 从相机缓存或 MuJoCo 生成多视角观测；`calibration.py` 手眼和触点标定，`board.py` 标定板的识别和打印 |
| `utils/` | `config.py` 读配置；`paths.py` 管理路径、输出命名和 JSON 原子写入；`dataset.py` 数据集和策略观测共用的视角和字段 |

站点页在 `webpage/station/`（[说明](../webpage/README.md)）。

## 接口

**接口约定 `robot/arm.py`。**

- `Arm`：`read()` 返回 `ArmState`（关节、夹爪开度、接收时刻，可带速度、力矩和故障），`send(关节, 开度, 力)` 发一条指令。
  真机是 `AgxArm`，模拟是 `MockArm`。
- `Policy`：`period_s` 和 `act(state, now_s)`。主臂 `LeaderArm`、quest3 `QuestPolicy`、模型 `ModelPolicy` 都是它。
- `Action`：一个或一串路点。第 i 个在 `start_s + i * period_s` 到期，中间插值，最后一个到期后再过 `valid_s` 就用完，机械臂停住。
  关节或夹爪为 `None` 表示不动。`velocity_rad_s` 是单个路点自身的速度：有它时指令跟着走，没有时按“要停在这里”减速。
  `planned` 是规划并检查过的路径，逐点照走，Stop 沿它刹停；`freeze` 先停在原地；
  `details` 随指令入档。单个路点用 `waypoint(...)` 建。servo 接收动作时用 `check_action` 校验整段。
  规划路径按控制拍逐点读取，模型动作按观测时间插值。规划时钟不会因某拍迟到而跳过路径上的点。

**打开机械臂。** 所有程序都用 `src.robot.motion.open_arm(source, backend, start_rad, opening_m)`：
`real` 占用 `config/robot.yaml` `can.arm`，`sim` 是从 `start_rad` 开始的模拟机械臂；两者都把每拍指令
发布给录制服务。返回的 `ArmMotion`：

- `src.robot.control.follow(arm, policy, leave)` 让 policy 控制它。只有明确的动作拒绝 `ActionRejected` 可以交给
  `on_error` 报告后继续。策略代码错误、动作格式错误和控制进程退出都会结束调用，采集主线程在关闭机械臂后抛出原异常。
- `arm.planner` 规划，`arm.execute` 把路径作为一个 `planned` 动作发出并等它走完；`arm.move_joints(goal, profile, interrupted)`
  从当前保持的指令规划到关节目标。主从示教按回车开始对齐时显式调用一次 `resume`，即使位置已对齐也从实测值接续。
  普通规划不会清除故障。quest3 会话不调用 `resume`，故障后要退出采集程序再启动。Quest 的 Y 键在收到手柄输入的控制周期内启动 Home。右手柄丢失或按 B 取消，重连后需重新按 Y。
  Home 途中 servo 保持时，每个 policy 周期都从保持的指令重新起算 Home 目标，目标仍可领先一个周期的步长，但不会在保持期间累积；
  保持解除后从那里继续，不追赶保持期间的时间。

**servo。** `robot/servo.py` 按 `config/robot.yaml` `servo.rate_hz` 的固定频率发关节目标。
它跟随当前的 `Action`，新的顶掉旧的；每条发出的指令连同动作的来源（`teleop`、`policy`、`program`、`check`；`program` 是按步骤规划运动的程序，`check` 是上机测量 `arm_check`）、目标、实测值
交给调用方给的记录函数。指令受 `limits` 的关节速度和加速度约束，到静止的目标点刚好停住，对移动的目标按它的速度跟随。
模型路点的帧率只决定插值和到期时间。流式动作和其他来源共用一条速度曲线，跨预测保留当前速度。
模型只给出定时目标。servo 每拍用当前编码器位置和一段响应时间前的位置作差，各轴分别取有符号净位移。
`servo.response_s` 采用 MOVE J 的历史滞后测量 52 ms，按 200 Hz 取最近 10 拍。预测换段不重置窗口。
起步允许的关节行程沿用原到位公差内从静止加速、首次跨出公差再减速到停的距离。夹爪从实测开度起允许一拍。
运动中以从静止匀加速的情形估计响应期间的行程，连续两个等长时间段的位移之比为 1:3。
后一段的估计只影响当前参考位置，下一拍重新用实测位置计算。匀速或减速时这个估计会偏大。
位置停住后，旧位移在一个窗口内退出，关节按原速度和加速度约束刹停并回到实测位置附近。夹爪保留已发开度，
避免因接触而反向松开。回退目标仍走同一条速度曲线。持续漂移仍会改变参考位置，位置反馈无法识别接触。
时间轴继续走，各轴独立跟随；一个轴卡住时，其他轴仍可动，恢复时目标可能已变化。高速下制动过程中仍可能到达
原预测终点，见[实测与合成对照](../docs/MEASUREMENTS.md)。
`target_rad` 保留策略请求，`command_rad` 记录经过伺服处理的下发值。减速过程仍按实际下发速度计算。
带前馈的目标接近 URDF 边界时，按现有加速度和剩余距离计算能及时停下的速度。下面任一情况都刹停并保持位姿和夹持，同时继续发送
保持指令：没有动作、动作用完、反馈过期（`protection.feedback_max_age_s`）、关节驱动器或夹爪报故障
（记为故障，夹爪指令不变，Resume 时故障仍在就再次停下）、指令与实测偏差超过
`protection.tracking_tolerance_deg`（记为故障，指令当拍退回实测位置，不再顶着挡住它的东西；Resume 之后从实测位置重新开始；
规划运动、遥操和模型都按这一条判）。`freeze` 让指令当拍停在原地，
遥操松开握键时用。所有控制循环和决策循环都用 `Pacer` 定时：某一拍迟到时下一周期从当前时刻算起，漏掉的拍不补发。退出时刹停、停止发送、电机保持使能；
下一个程序从实测关节和实测夹爪开度开始，不沿用上一个程序的任何东西。
一个 CAN 接口同一时刻只有一个写者：`claim_can` 是本仓库程序之间的文件锁；`can_link.require_exclusive` 读内核的
CAN 接收列表（`/proc/net/can/rcvlist_*`），只要有别的程序挂在这个接口上（包括空闲、不发帧的程序）就拒绝，
`AgxArm` 在连接之前调用它。单位：关节弧度、弧度每秒，夹爪开度米、力牛顿，
主机单调时钟的秒。

- `robot/agx_arm.py`：真机，经厂商 SDK `pyAgxArm`。启动时占用 CAN 接口、要求机械臂在 CAN 控制模式并有新鲜反馈、
  在实测位姿使能、设为 MOVE J 模式和 `driver.speed_percent` 的固件速度；退出不下使能、不松夹爪。
  反馈带上关节驱动器的故障位（欠压、电机或驱动器过温、过流、驱动错误、碰撞保护、堵转、驱动器失能）和夹爪的故障位
  （欠压、过温、过流、驱动错误；传感器和回零位不算）。
- `robot/arm.py` 的 `MockArm`：不接 CAN 的模拟机械臂，实测关节按一阶滞后跟随指令。
- `robot/arm_check.py`：上真机用的测量（目标来源 `check`）。`hold` 在实测位姿使能并只发这个位姿，
  报告周期、反馈间隔和指令与实测的最大偏差，`--abort` 不走退出流程直接结束进程，用来观察程序异常退出后机械臂
  的表现；`step` 让一个关节慢速走出去再回来，报告滞后（指令对齐实测的最佳时移）、最大跟踪偏差和停稳时间。
  报告和每拍记录写到 `logs/arm_check/<MMDD_HHMM>/`。真机要加 `--confirm-clear`。
- `robot/ik.py`：标定后的 TCP 模型（URDF 加 `pose_calibration` 的关节原点修正和 `tcp_offset`）的正解、
  6×6 雅可比和带限位的逆解；`Chain.station()` 复用 MuJoCo 的 TCP 位姿和雅可比计算。各线程独立保存关节状态。相机标定始终使用工位配置中的编码器映射。
- `robot/telemetry.py`：原子更新最近一秒的记录。页面和标定用 `read_state()` 取最新反馈与同拍指令。
  录制器用 `read_history(last)` 从首帧开始依序读取，停止时读到第一条晚于停止请求的指令，保留此前的每一拍。
  要逐拍分析时用 `read_servo_rows(path, max_age_s, last)`，用上一条的 `(stream_id, sequence)` 读取窗口中的后续记录。
- `robot/model.py`：在标定后的 MuJoCo 机械臂和夹爪模型上检查一个位姿是否撞到测绘的桌面或机械臂自身。
  servo 只走不会让最深接触变得更深的步，所以可以往外退，但不保证从每个位姿都能退出来；
  `protection.collision_tolerance_m` 以内的接触不算碰撞（`table` 是碰桌面，`self` 是机械臂和夹爪之间），两个指尖互相接触（夹爪闭合）也不算。
  底座 `base_link` 也算机械臂自身；相邻的连杆（包括底座和转在它上面的 `link1`）之间不查。
  模型里只有机械臂和桌面，没有相机、支架、物体和人。
  程序用 `servo.watch_collisions(...)` 打开检查。
- `robot/control.py`：一个机械臂的控制进程（`python -m src.robot.control`，由 `ArmLink.start` 启动），只加载 servo、
  碰撞模型和机械臂 SDK，所以程序里的规划不会拖慢控制周期（同一进程时规划占住 GIL，真机上出现过 109 ms 的周期）。
  `ArmLink` 通过管道发动作、Stop、Resume 和退出命令。控制进程在 `/dev/shm` 的私有临时目录中原子替换最新状态，
  应用按需读 `row`，等待运动结束时按控制周期检查实测反馈。逐拍历史只由遥测保留。
  规划动作、单独控制夹爪、Stop 和 Resume 按编号应答，流式动作没有应答。控制进程先发布状态，再按批保存应答，
  只在首拍和有应答时通过 Linux `eventfd` 通知应用。应用取走应答后删除该批，控制进程退出无需等待读取。
  规划执行期间拒绝其他动作。夹爪禁用时，带夹爪目标的请求会被拒绝。流式动作和执行中的动作由 servo 每拍读取使能状态，
  夹爪禁用时整条联合动作按已有故障逻辑刹停，夹爪指令保持不变。Stop 让正在走的路径沿
  自身的采样点以 servo 的保持减速度刹停：和直接丢掉路径一样快停下，但不离开检查过的路径（仿真里丢掉路径会偏离
  3 到 5 mm），夹爪保持当前指令。程序结束（包括被杀掉）时连接关闭，控制进程同样沿路径刹停再退出；
  控制进程忽略 SIGINT 和 SIGTERM，由程序决定何时离开。录制用的每拍记录（`robot/telemetry.py`）由控制进程写。
- `robot/dual_feedback.py`：被动读从臂和主臂的关节、速度、电流推算力矩和夹爪（`can.arm`、`can.leader`），不发指令；
  主从示教只读主臂，录制读取控制进程的遥测。主臂没有夹爪时发全零的夹爪帧，这时不给开度。
- `robot/planner.py`：`Planner` 只规划，不需要机械臂。`plan` 把 `PTP`（关节空间直达
  逆解）和 `LIN`（TCP 直线）步骤规划成关节路径；路径先过
  碰撞检查（桌面、自身），再用 TOPP-RA 在 `limits` 乘以步骤档位的范围内定时，按 servo 频率采样。
  一批步骤里，带过渡半径（`blend_radius_m`，不超过 `limits.max_blend_radius_m`）的步骤不在目标点停下：TCP 进入
  目标点的半径后下一步就开始，两段运动叠加，机械臂在半径以内经过目标点；重叠部分仍在站点限位以内
  （取两步档位中较大的一档：关节速度和加速度，两段都是直线时还有 TCP 限位），并重新过碰撞检查。拐角处
  叠加超出加速度限位时，这两步改用略低的加速度定时（不低于档位的 75%）；仍放不下的（例如在目标点掉头）
  照旧停稳。半径为 0 的步骤和每批的最后一步都停稳。
- `robot/motion.py`：`ArmMotion`（在 `ArmLink` 上加执行）。`execute` 把采样点交给控制进程，每拍下发一个，走的就是检查过的路径；起点必须等于 servo 保持的指令，开始和到位都用
  实测关节核对（`servo.position_tolerance_deg`；开始时的容差可以由调用方给）。实测离起点
  超过开始容差时控制进程拒绝这次运动，程序收到 `StartDrifted`，可以从实测关节重新接续。超出 URDF 关节限位的计划（包括起点已在限位外）在规划时就拒绝。控制循环里某一拍出错或控制进程退出时，机械臂保持最后的指令，`status` 报告原因
  并且不再新鲜，之后的运动和 Resume 都拒绝。`stop` 沿路径刹停并保持夹爪，
  被打断的 `execute` 等指令静止后才返回；`resume` 清除故障并从实测关节接续；`status` 给出当前保持的指令（下一次
  规划的起点）和实测值。只有单独请求的夹爪动作可以跨入下一段关节规划，流式动作留下的是已发开度。只动夹爪就发一个关节为 `None` 的 `Action`。位姿是 `base_link` 下的米和 xyzw 四元数。

**Stop。** Stop 保持夹爪，并让正在走的路径沿检查过的采样点刹停。它只结束当前的动作，不锁住机械臂：之后发来的动作照常执行，
停下以后发不发由程序决定（主从示教停下后等回车）。“轨迹走完”“接触估计”“人已确认接收”是
三件分开的事实。

**限值和档位。** 都写在 `config/robot.yaml`，代码里没有第二份。

- `limits`：关节速度和加速度、夹爪力，对所有 policy 相同；`protection`：偏差停止和碰撞容差；另有规划直线用的 TCP 速度、加速度和转动速度，
  以及过渡半径上限 `max_blend_radius_m`。改动需要真机的跟踪证据。
- 档位 `motion.profiles`：`joint` 和 `tcp` 各是 `[速度比例, 加速度比例]`，都在 (0, 1]。每个步骤同时受两者约束的
  只有直线和路径，PTP 只取 `joint`。有 `free`（夹爪空、附近无物）和 `object`（持物、靠近物体、接触物体或人）两档。
  比例是调节值，可按要求修改；代码里没有针对某一档的规则。

**标定模型。** `robot.yaml` `pose_calibration` 是编码器到模型的关节原点修正：有效关节角等于
编码器读数加修正，只用在模型里（MuJoCo、IK、FK），从不加到下发的目标上；厂商 URDF 不改。
现在用的是 2026-11-17 操作员示教水平 Reset 得到的映射（[测量记录](../docs/MEASUREMENTS.md)），
READY 和实时指令都用它。
录制保留原始编码器读数和当次使用的标定快照。换标定不改变已录的数据。
关节顺序取自 `src.robot.arm.JOINTS`，关节限位取自 `src.robot.model.joint_position_limits()`。

**相机。**

- 三台相机（两台 Gemini 335L 和腕部 DaBai，都是 Orbbec）接在同一台电脑上：`camera.yaml` `cameras` 里一项，对应一个采集进程（`camera_worker.py`）。
  它按本机 `config/camera_serials.yaml` 的序列号打开设备，默认三台同时采集 RGB 和[配准的 uint16 深度](../data_collection/README.md#可选深度)。
  每个进程持有独占锁 `logs/runtime/camera_<id>.lock`，把画面写进共享内存缓存
  （`cameras.<id>.cache`）。录制、页面等任意多个进程同时读缓存，从不打开设备。
- 设备断开或不出帧时，缓存里写明原因，进程重新打开设备；连续 `capture.max_failed_opens` 次打开都没有一帧就退出，
  由 systemd 再启动。各相机互不影响。
- `CameraViews(cache_readers(), load("recording"))` 从缓存读 BGR，转 RGB，按录制尺寸缩放。录制器和模型使用同一份
  图像处理、帧龄判断和状态向量。读取失败时直接报告原因。
- `rendered_views()` 在同一组模拟编码器读数下渲染两台固定相机和随 link6 运动的腕部相机。`camera.yaml` 的
  `simulated_views` 仅定义示意机位，不能用于手眼标定。
- 帧龄超过 `capture.max_frame_age_s` 的帧不发布也不读取，超过 `capture.frame_timeout_s` 没有新帧算断开。
  每帧带主机时间戳和设备时间戳，内参是设备出厂的彩色内参。
- 页面画面：`webpage.station.app.install_camera_routes` 提供 `GET /camera/<camera>/frame`，相机名就是 `camera.yaml` 里的键，
  返回 JPEG 和帧龄秒数。
- 站点页的手眼和触点标定共用 `calibration.py` 和一张 ChArUco 板。页面只读取图像和关节反馈，操作者手动定位机械臂。
  - 按 100% 比例打印 `config/calibration/charuco_board_A4.pdf`，量准 100 mm 线，沿边剪下，贴在硬板上。板面为 4×3 格，
    88×66 mm。改动 `camera.yaml` 的 `board` 后用 `python -m src.camera.board` 重新生成。
  - 手眼标定支持三台相机。固定相机看夹爪上牢固安装的板，距离为 0.3 到 0.55 m。腕部相机看桌上固定的板。
    手动转动夹爪，至少绕两个轴，在 16 个不同姿态下分别静止后拍照。前 12 个姿态拟合相机和板的位置，后 4 个只检验。
  - 触点标定支持两台固定相机。把板固定在桌上，先让六个内角点全部可见。填探针尖相对配置 TCP 沿 link6 +Z 的实测偏移量，
    单位 mm，尖端正好在 TCP 时填 0。开始后画面定格，按提示依次用探针轻触 0、2、5、3、1、4 号角点，每次停稳后采样。
    前四个点配准板和基座。后两个点换腕部角度检验探针位置；全程同一角度会让探针长度误差表现为整块板的平移，无法被发现。
    保持探针和夹爪的相对位置不变。移开探针后再求解。平面位姿两个候选的重投影误差差值越接近零，越难从图像分辨朝向。
    程序用开始时的图像确定相机位姿，用结束时的图像检查板和相机是否相对移动。
  - 最大检查误差与现有 5 mm 参考值一起显示。是否应用由操作者决定。应用只改 `config/camera.yaml` 中该相机的
    `calibration`，不写设备序列号。保留工位原有编码器映射，标定不估计关节零位，也不改示教位姿。
  - 应用后可选择 Verify applied calibration 或 Check board position，用新图像检查已存参数，不重新拟合或写文件。手眼标定用新姿态，板的安装保持不变。
    触点标定时板须留在桌上原位。图像误差是角点重投影偏差按焦距和板深度换算的横向距离，无法单独证明绝对三维精度。
  - 变换记作 `T_parent_child`（子坐标到父坐标），单位米，固定相机的父坐标系是 `base_link`，腕部相机是 `link6`。
    用 `python -m src.camera.calibration logs/calibration/<相机>/<会话>` 重新求解已记录的会话，加 `--apply` 写入参数。
- 三台同时采彩色加深度时至少需要 128 MB 的 USBFS 缓冲；只采彩色需要多少没有测过。工位电脑在开机参数里设 `usbcore.usbfs_memory_mb=256`（本机是默认的 16 MB，没有接相机）。


**配置和路径。** `src.utils.config.load(name)` 读 `config/<name>.yaml`，结果有缓存，当只读用。参数都在
`config/` 顶层，每个键带单位注释。`config/tabletop.yaml` 是实测的桌面，碰撞模型读它（`src.robot.model.bounds`）。路径取自 `src.utils.paths`：
`REPO_ROOT`、`CONFIG_DIR`、`LOGS_DIR`（运行输出，`RUNTIME_DIR` 在其下）、`DATASETS_DIR` 下的 `ORIGINAL_DIR`（录制）和
`REFINED_DIR`（导出和处理后的数据）、`WEIGHTS_DIR`（权重，其下 `HF_HOME` 是下载缓存，`FINETUNED_DIR` 是微调结果）。
`src.utils.paths.record_path` 生成 `MMDD_HHMM` 命名的新目录或文件。`utils/dataset.py` 在读取传感器或深度数据时加载 PyArrow。

## 怎么运行

在仓库根目录、Conda 环境 `piperx-infra` 下运行。`scripts/station.sh` 把每个部件作为 systemd 用户单元启动，
它本身不让机械臂运动；启动、停止服务和真机操作都需要负责人授权。

```bash
scripts/station.sh start                   # 整个站点：相机、录制服务、站点页
scripts/station.sh start cameras           # 每台相机一个 piperx-infra-camera-<id>
scripts/station.sh start recorder|page     # piperx-infra-recorder、piperx-infra-page
scripts/station.sh stop [cameras|recorder|page] | status   # stop 不带部件名则全部停止
# 诊断和工具
python -m src.robot.arm_check hold|step --arm mock|real [--joint N]   # 保持位姿、单关节测滞后
python -m src.robot.can_link [--exclusive]     # CAN 接口是否可用、有没有别的程序占用
```

- 机械臂不是站点的部件：让它运动的程序（采集 `scripts.data_collection.collect`）自己驱动它。录制要三台相机、
  录制服务和 servo 发布的记录（`piperx-infra-servo`）；相机标定也用这份记录里的关节角。

检查：`python -m pytest tests/test_infra.py -k "<关键词>"`，修改时只跑相关的关键词。

## 没有验证过的

本机没有机械臂和相机。真机上的测量是 2026-11-20 到 12-03 做的，记录和数字在
[docs/MEASUREMENTS.md](../docs/MEASUREMENTS.md)；那之后改过的部分都只在模拟机械臂上跑过：

- 2026-12-03 的统一限值（170 度/秒、720 度/秒²、偏差停止 30 度、夹爪力 5 N、固件速度 100%）。
- 经控制进程的主从示教和 quest3 遥操；MOVE J 下的手感；夹爪设 5 N 时真实的力。
- 规划运动的 Stop 按 720 度/秒² 刹停，持物时会不会滑脱；`free` 和 `object` 两档带实物的验收。
- 碰底座的检查只在模型里验证过。2026-12-03 用实测姿态核对自碰容差时，底座还不参加接触计算；要用真机录制的姿态重算一遍，确认正常操作不会误停。
- 手眼标定没有用真实相机和机械臂做过（模拟结果见测量记录）。
- 只开彩色流的采集没有在任何一台相机上跑过；不开深度对齐时 SDK 给的彩色内参是否对应所开的分辨率也没有验证（尺寸不符时采集进程拒绝启动）；三台相机同时采集加录制的 USB 带宽、掉帧和 CPU 占用；第二台 Gemini 335L 要接 USB 3 才能跑满 30 帧。

已知的问题和没定的事：

- **桌面碰撞容差为 50 mm，保护很弱。** [离线测量](../docs/MEASUREMENTS.md)显示 J4 的模型偏置可能相差约 10 度，
  模型指尖比实物低约 3 cm。保留现有标定、READY 和桌面坐标。零位修正仅记录在这里，不再作为实施项。
  测试中单独设置的 5 mm 桌面容差只检查算法，不能作为工位实测值。
- 固定相机在 2026-11-16 标定之后很可能动过，要重新标定。
- TCP 限位是否也应该约束 PTP 运动，还没有决定；现在 PTP 只受关节限位约束。
- 是否给控制进程实时优先级（需要 sudo 配置用户的实时优先级上限），还没有决定。
