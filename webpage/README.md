# Station and Quest pages

| 路径 | 内容 | 端口 |
| --- | --- | --- |
| `station/` | 站点页：录制的三路画面、手眼标定、回合录制、机械臂状态 | 5001 |
| `quest/` | 头显页面：quest3 遥操的手柄数据经安全 WebSocket 发给 `src.teleop.vr_server` | 8443 |

页面通过 `src` 读取缓存和遥测，通过 `data_collection.client` 调用录制服务。页面不打开相机，也不向机械臂发送指令。

## 站点页的设计

一个 Flask 程序（`station/app.py`）、一个模板、一份样式、四段各管一块的脚本，没有前端框架和构建步骤。
页面是静态的，每块自己定时向后端要 JSON：

| 页面上的一块 | 脚本 | 后端路由 | 数据从哪来 |
| --- | --- | --- | --- |
| 顶栏：机械臂连接、夹爪开度、关节角 | `station.js` | `GET /state` | servo 发布的记录、CAN 接口状态 |
| 录制的三路画面（`config/recording.yaml` 的 `images`） | `cameras.js` | `GET /camera/<相机>/frame` | 相机进程的共享缓存，只取彩色 |
| 手眼标定：选相机、记姿态、解、应用 | `calibration.js` | `GET/POST /calibration`、`GET /calibration/frame` | `src.camera.calibration` 的会话 |
| 回合录制：填指令、开始、保存 | `recording.js` | `GET/POST /recording` | 转给录制服务（5007） |

- 关节角旁显示这条反馈来自真机（Real）还是模拟臂（Simulated）。
- 站点页由 `scripts/station.sh start page` 启动（`python -m webpage.station.app`），不依赖任何应用；相机、录制服务没起时
  对应的那一块显示原因，其余照常。
- 页面没有自己的配置文件：端口在 `config/ports.yaml`，显示哪几路画面取 `config/recording.yaml` 的 `images`。画面每 0.25 秒要
  一次、状态每 0.5 秒一次，写在各自的脚本里；超过 0.5 秒的旧画面后端不给（`config/camera.yaml` 的 `capture.max_frame_age_s`）。
- 留着页面而没有换成命令行，是因为手眼标定要在同一个画面里看相机、看板角点、记姿态、看结果。其余三块都很薄，
  录制也可以不经页面，直接由采集程序的任务标记开始和保存。
- 头显页面由采集程序的 quest3 输入启动；`quest/vendor/` 是 A-Frame 和手柄模型（4 MB），头显离线时要用。
- 机械臂停住不跟随时，头显页面显示 `ARM HOLDS` 和 servo 给的原因：浏览器里在状态卡的消息行，头显里在右手柄的提示上，
  这时按着握键也显示。怎样恢复见[防护和限值](../README.md#control-limits)。

回看数据集不用页面，用 LeRobot 自带的 `lerobot-dataset-viz`（Rerun 查看器）：

```bash
lerobot-dataset-viz --repo-id real --root datasets/original/real --episode-index 0
```

## 谁能访问

两个页面都没有登录，只在可信的网络里打开。

- 站点页监听所有网络接口：同一网络里的任何人都能看相机画面、开始和结束录制、应用相机标定。同源检查只挡别的网站发来的
  请求，不验证人。它不能让机械臂运动。
- 头显页面真机时监听 `config/teleop.yaml` 的 `headset.host`（热点地址），模拟臂时只监听本机。真机时能连上这个地址的
  任何设备都能发手柄数据，也就能控制机械臂，所以热点只给头显用。

## 没有验证过的

这一版的标定和录制面板没有在真机工位上跑过；页面本身用 Flask 的测试客户端渲染过，三路画面的路由有检查。头显页面的 `ARM HOLDS` 提示没有在头显或浏览器里看过。
