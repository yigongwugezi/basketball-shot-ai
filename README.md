# P-SHOT · 单球投篮回看

把一次投篮拖到时间线上，检查下蹲、举球、起身和随挥怎样衔接。选一条建议，回到原片逐帧核对，再用同一机位拍下一球。

[交互动作示例](https://yigongwugezi.github.io/p-shot/) · [拍摄与报告指南](demo/GUIDE.md) · [安装与排错](docs/SETUP.md) · [实验与已知问题](docs/RESEARCH.md) · [反馈](../../issues)

## 先试一下

- **看动作示意**　下载仓库，直接在浏览器打开 `demo/index.html`。八个观察角度可以播放、暂停和拖动。示意动画随源码提供，支持离线查看。
- **分析自己的视频**　以下步骤在本机运行服务。建议使用 64 位 Python 3.10、固定机位和 3～10 秒的单次投篮原速 MP4。基础分析无需 API 密钥。

```sh
git clone https://github.com/yigongwugezi/basketball-shot-ai.git
cd basketball-shot-ai
```

Windows PowerShell

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-product.txt
.\.venv\Scripts\python.exe scripts/fetch_models.py
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8020
```

Linux 或 macOS

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-product.txt
python scripts/fetch_models.py
sh run.sh
```

打开 [投篮分析](http://127.0.0.1:8020/basketball)，选择视频并开始分析。完成后先看主要观察，点开对应片段，切换慢放或逐帧查看，按需导出报告。用 Ctrl+C 退出服务。

## 你会看到什么

| 观察 | 如何核对 | 适用条件 |
| --- | --- | --- |
| 举球和腿部动作的先后 | 对照双手上移与屈膝最低点 | 双手和膝部持续可见 |
| 上身姿态变化 | 对照准备、下蹲和起身时的躯干朝向 | 机位固定，角度为画面投影 |
| 离手附近的球路 | 回看手与球分开的前后几帧 | 球可见，候选轨迹能连续对应同一个球 |

球太小或被手遮住时，优先检查能看清的身体动作。单机位画面适合回看动作顺序。肌肉力量、精确三维出手角和命中率变化还需要其他测量。

## 开发与复现

| 目录 | 用途 |
| --- | --- |
| `backend/` | FastAPI、视频处理、动作事件、测量和可选教练服务 |
| `shot-analyzer-prototype/` | 默认产品界面、回放和报告 |
| `shot-analyzer-next/` | [实验界面](http://127.0.0.1:8020/next/)，部分流程需要研究配置 |
| `demo/` | 无需安装的动作示意和拍摄指南 |
| `tests/`、`reference_v1/`、`benchmarks/reference_v1/` | 回归测试、基线和人工标注协议 |
| `scripts/`、`research/` | 实验、训练和数据处理工具，运行前核对各自输入 |

[贡献与测试](CONTRIBUTING.md) · [隐私和安全](SECURITY.md) · [版本记录](CHANGELOG.md)

## 许可和数据

项目原创代码及演示采用 [GNU AGPL v3.0](LICENSE)。安装脚本从 [Ultralytics 官方发布页](https://github.com/ultralytics/assets/releases/tag/v8.3.0) 获取模型并校验 SHA-256。使用前阅读 [Ultralytics 许可说明](https://www.ultralytics.com/license)。第三方库和数据各自适用其原许可。

开源包提供程序、示意动画和精简测试数据。原始拍摄、第三方视频、训练集、实验权重和个人配置不随包分发。请使用自己有权处理的素材，在本地填写可选配置。
