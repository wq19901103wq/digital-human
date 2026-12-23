# Digital Human

[![CI](https://github.com/wq19901103wq/digital-human/actions/workflows/verify.yml/badge.svg)](https://github.com/wq19901103wq/digital-human/actions/workflows/verify.yml)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Digital Human 从授权的聊天历史中检索示例，结合当前对话生成回复草稿，并用同题盲测比较不同版本。生成、审核和评测可以独立使用。微信窗口操作、会话核对和消息发送由接入方负责。

[运行手册](docs/OPERATIONS.md) · [代码架构](docs/ARCHITECTURE.md) · [实验流程](docs/SOP.md) · [数据契约](docs/DATA_CONTRACT.md)

## 先用合成对话跑通一次

在 macOS 或 Linux 上使用 Python 3.10 或更高版本。从仓库根目录执行以下命令。演示会使用模拟模型，无需 API 密钥和真实聊天记录。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
demo_dir=$(mktemp -d)
.venv/bin/python scripts/check.py code --demo-output "$demo_dir"
cat "$demo_dir/verification.json"
```

查看 `training`、`source_audit` 和 `evaluation`，确认材料构建、来源检查和开发评测状态。
`external_model_requests` 应为 0。打开输出目录下的 `dashboard/index.html` 查看合成实验报告。
每次演示使用新目录，避免覆盖已有结果。

## 从哪里接入

| 目标 | 入口 | 产物 |
|---|---|---|
| 导入授权历史 | [数据和基线初始化](docs/OPERATIONS.md#首次建数据与基线) | 有来源和用途约束的数据版本 |
| 从已有实例生成草稿 | [draft_stdio.py](scripts/draft_stdio.py) | 按行交换 JSON，返回草稿，发送交给宿主 |
| 接入内容审核 | [Review](src/review/replies.py) | 信息核对与回复审核结果 |
| 比较生成策略 | [Gen SOP](docs/SOP-GEN.md) | 同一 Judge 下的配对成绩和开发案例 |
| 比较判别能力 | [Judge SOP](docs/SOP-JUDGE.md) | 固定回复集上的识别表现 |
| 排查速度或中断 | [性能 SOP](docs/SOP-PERFORMANCE.md) · [运行手册](docs/OPERATIONS.md#查看取消与恢复) | 耗时分解、可复用结果和续跑步骤 |

## 如何读一轮结果

1. **先看条件。** 同一批对话、同一数据版本和同一协议下，每轮只改一个变量。开发阶段可以查看逐题回复。固定验收只展示汇总。
2. **再看方向。** Gen 的拟人指标看 Judge 识别出 AI 的次数是否减少，Judge 的指标看正确识别是否增加。事实、人物归属和接话是否合理，需要另外核对。
3. **最后看版本。** 新分支默认在开发比较后停止。固定验收、自动采用各有独立开关。以生产指针和采用凭证确认实际版本，详见[对照停止边界](docs/SOP.md#evaluation-only)。

### Few-shot 与 JEV

线上历史选例从 [RecallSession](src/generator/fewshot/session.py) 进入。
离线上下文召回实验使用 [ContextGenerator](src/generator/fewshot/context_examples.py)，
可以比较示例数量、准入和多稿选择。新实验使用 `context_jev_v2` 可保留不同上文中的同文回复，
旧版继续按回复文本去重。这两种实验配置仅供离线使用。

选例和选稿由 JEV 基座按不同题面打分。配对评测使用的 [JEV Judge](src/judge/scoring/jev/adapter.py) 另有训练权重。
对照版本配置与 `context_score` 事件可以核实实际使用的基座、题面与适配器。详见[模块边界](docs/ARCHITECTURE.md)。

## 实例和私有数据

- 每个实例在 `instances/<name>/` 独立保存数据、生成器、Judge、实验和版本指针。用 `DH_INSTANCE` 选择实例，配置默认从 [settings-default.yaml](config/settings-default.yaml) 读取。
- 聊天、身份、人设、密钥、模型权重和调用记录保留在本机私有目录。公开示例和测试使用合成数据。
- [后台服务](scripts/serve_dashboard.py) 监听 `127.0.0.1:8080`。本机直接打开页面可免登录，代理转发的请求需要 HTTP Basic 认证。首次启动生成的凭据保存在 `~/.config/digital-human/dashboard-auth.json`。远程访问请通过 HTTPS，勿把凭据放入链接。

## 开发与维护

[目录与冻结边界](docs/ARCHITECTURE.md) · [缓存与复用](docs/RESULT-CACHE.md) · [检索性能历史记录](docs/RETRIEVAL-PERFORMANCE.md) · [贡献说明](CONTRIBUTING.md)

按修改范围选择回归文件。发布前检查完整公开历史。

```bash
.venv/bin/python scripts/check.py code --tests tests/generator/test_context_examples.py
.venv/bin/python scripts/check.py code --history
```

代码采用 [MIT 许可证](LICENSE)。
