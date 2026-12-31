# Station and Quest pages

[Hardware setup](../docs/Hardware.md) · [Recording format](../data_collection/README.md#录制格式)

站点页使用 Flask 提供数据，浏览器用原生视频、Canvas 和 WebGL 2 显示回合与机械臂。无需前端构建或额外服务。工位空闲时用
`scripts/station.sh start page` 启动，默认地址为 `http://127.0.0.1:5001/`。端口见 `config/ports.yaml`。
页面只读相机缓存、遥测和录制文件。网页操作可以改变录制和标定状态，不能给机械臂发指令。

## Station

| 页面 | 操作 | 数据来源 |
| --- | --- | --- |
| Live | 三路预览、放大单路、切换已启用的深度、开始和保存录制 | 相机缓存和录制服务 |
| Diagnostics | 对照目标、已发和实测角度，查看速度、力矩、夹爪、跟踪误差、反馈年龄、CAN 和保持原因 | 同拍遥测、内核 CAN 计数 |
| Calibration | 手眼或触点标定、撤销、求解、应用、结束、复验 | 相机缓存和实测编码器 |
| Replay | 按名称选数据集、回合和视角，播放、逐帧看深度、机械臂姿态和传感器参数 | 原始回合的元数据、MP4 和可选 Arrow 文件 |

- 录制使用一个按钮。在 Dataset name 输入或选择数据集名称，留空时使用当前机械臂类型的默认名。
  Episode task 单独填指令。在 Chrome/Linux 按 Alt+R 或点击 Record episode，再按一次 Save episode。
  [主臂的回车和 Quest 的左握键](../data_collection/README.md)也可以开始和保存。页面从录制服务读取实际状态。
  `POST /recording` 只接受 `{"action":"start","label":"Reach","dataset":"Session01"}` 或 `{"action":"stop"}`。其他动作返回 400。
- Diagnostics 用 WebGL 2 绘制 MuJoCo 的机械臂、夹爪和实测桌面，拖动或按方向键旋转视角，滚轮或加减按钮缩放。
  Overlay sent pose 叠加同一拍已下发的橙色半透明姿态。TCP 在基座坐标系中以 mm 显示。
  伺服频率由同一数据流的序号增量除以指令时间差得到。无数据的字段显示破折号。
- Diagnostics 和 Replay 共用一个 WebGL 2 画布。首次显示机械臂时，网页服务用独立进程编译 MuJoCo 场景。
  导出后进程退出，网页服务只保留 gzip 压缩的网格和运动学参数。更改桌面、TCP 或编码器偏移后重启网页服务并刷新页面。
  浏览器根据六轴实测角度和偏移量（rad）、夹爪总开度（m）计算各连杆和 TCP 的位置，姿态或视角变化时才绘制。
  视角操作和姿态叠加都在浏览器内完成，不执行控制或动力学步进。
  `GET /scene` 解压后首行为 JSON，包含零姿态的轴、支点、TCP（基座系，m）、link6 到基座的 3×4 变换、偏移量及网格索引范围。
  后续为 `vertices` 个小端 float32 六元组（XYZ，单位 m，及单位法向量）和小端 uint32 三角形顶点索引。
  查看场景参数可运行 `curl -s --compressed http://127.0.0.1:5001/scene | sed -n '1p'`。
- [标定操作和单位](../src/README.md#接口)见相机说明。触点法只用于固定视角。开始时拍下参考图，
  黄色标记提示下一点。检验点改变腕部角度。Check board position 只检查板与相机的相对位置，
  不复验探针和基座的几何关系。手眼标定的 Verify applied calibration 使用新姿态。两者均不改标定。应用结果时序列号仅留在本地会话。
- Replay 默认选中数据集中最近的回合，编号从 0 开始。浏览器须支持 AV1。页面依据各路视频的
  `from_timestamp` 和数据集 fps 定位并通过 HTTP Range 取原始视频。Inspect depth 按同一回合帧号读取单路，
  热力图颜色从近到远，黑色表示无效，显示的最大值单位为 mm。
  暂停或逐帧查看时显示该帧的关节、夹爪和相机记录。Inspect in MuJoCo 使用录制时的关节读数、夹爪开度、编码器偏移量和 TCP 偏移量，
  桌面和机器人模型使用当前配置。Camera parameters 展开相机内外参，未标定时显示 Not calibrated。
  早期没有传感器文件的回合仍可播放 RGB 和已有的深度。定量分析用[原始深度](../data_collection/README.md#可选深度)。

## 资源使用

页面隐藏时暂停轮询。Live 每路每秒最多请求 4 次 JPEG，总览按录制宽度缩放，单路放大请求原尺寸。
`GET /camera/<camera>/frame` 和 `GET /calibration/frame` 返回二进制 JPEG，`X-Frame` 含 JSON 元数据。
状态每 0.5 秒刷新，录制状态每秒刷新。标定只取所选相机，触点参考图只取一次。
诊断和回看都不请求实时画面。读取回合时才加载 Parquet，站点页不加载模型权重。

## Quest

- 头显页面由采集程序的 quest3 输入启动；`quest/vendor/` 是 A-Frame 和手柄模型（4 MB），头显离线时要用。
- 机械臂停住不跟随时，头显页面显示 `ARM HOLDS` 和 servo 给的原因：浏览器里在状态卡的消息行，头显里在右手柄的提示上，
  这时按着握键也显示。怎样恢复见[防护和限值](../README.md#control-limits)。

## 谁能访问

两个页面都没有登录，只在可信的网络里打开。

- 站点页监听所有网络接口：同一网络里的任何人都能看相机画面和已存回合、开始和结束录制、应用相机标定。同源检查只挡别的网站发来的
  请求，不验证人。它不能让机械臂运动。
- 头显页面真机时监听 `config/teleop.yaml` 的 `headset.host`（热点地址），模拟臂时只监听本机。真机时能连上这个地址的
  任何设备都能发手柄数据，也就能控制机械臂，所以热点只给头显用。

## 浏览器检查

在 Chrome 中用 MuJoCo 渲染的三路画面和模拟服务响应检查了单路切换、断流显示、录制与保存、手眼和触点标定、复验、映射及相邻回合的播放边界。
站点页检查了 320 到 1390 像素的视口。Quest 页面以模拟 WebSocket 消息检查了 `ARM HOLDS` 和原因显示。
