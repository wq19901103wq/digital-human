# Digital Human

[![CI](https://github.com/wq19901103wq/digital-human/actions/workflows/verify.yml/badge.svg)](https://github.com/wq19901103wq/digital-human/actions/workflows/verify.yml)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Digital Human 是一套用于迭代拟人化对话 AI 的对抗式评测框架。它从授权的聊天历史中检索示例，结合当前对话生成回复草稿，再用同题盲测回答一个问题——换了提示词、历史示例或模型以后，回复真的更像本人了吗？

[运行手册](docs/OPERATIONS.md) · [代码架构](docs/ARCHITECTURE.md) · [实验流程](docs/SOP.md) · [数据契约](docs/DATA_CONTRACT.md)

## 思路：把 GAN 的对抗循环搬到对话迭代上

GAN 里生成器造样本，判别器辨真假，双方在对抗中一起变强。Digital Human 借用了这个思路。给定同一段上文，**生成器 Gen** 写一条回复，**判别器 Judge** 同时看到真人原回复和生成稿，但不知道各自的来源。它能认出哪条是 AI 写的吗？

两边同时变动，就分不清是生成器进步了，还是判别器退步了。因此每轮只升级一方。

- **迭代 Gen** 时固定 Judge。让基线和候选分别回答同一道题，各自与同一条真人回复配对盲测。基线被认出、候选没被认出，候选赢一题。反过来输一题，结果相同打平。
- **迭代 Judge** 时固定生成器和已经生成的回复。新旧 Judge 判同一批题，看谁能多认出 AI。保存回复还能避免第二次生成时的随机性混入比较。

这里靠受控实验完成交替迭代。Judge 本身也会判断失误，单次判定还是分歧题补判由每轮冻结的协议决定。**骗过 Judge 只回答了拟人度问题。** 一句很像本人口吻的回复也可能认错说话人、接了上一段话题，或答应了本人没承诺的事。开发阶段还要把上文、参考示例和实际回复放在一起复盘。

## 系统架构

### 总览：三层分工

```mermaid
graph TD
    subgraph Engine["迭代引擎"]
        BR["branches · 多分支调度"] --> RUN["runner · 并行与断点续跑"]
        GUARD["materials · 学习来源核验"] --> RUN
        GATE["gates · 晋升门槛"]
    end
    subgraph Versions["版本层 · 创建后只读"]
        DATA["Data · 数据切分与示例池"]
        SHARE["Share · 共享知识快照"]
        GEN["Gen · 行为配置与人格快照"]
        JUDGE["Judge · 判别配置与提示词"]
        GEN -->|冻结绑定| SHARE
        JUDGE -->|冻结绑定| SHARE
    end
    subgraph Evidence["证据层"]
        SPEC["spec · 冻结输入与协议"]
        CASES["cases.jsonl · 逐题判定"]
        TRACE["traces · 提示词与响应"]
    end
    SPEC -->|引用版本| Versions
    SPEC --> RUN
    RUN --> CASES
    RUN --> TRACE
    CASES -->|重新核算| GATE
    GATE -->|通过并获准采用| PTR["pointers.json · 切换版本"]
```

**版本层**把会影响结果的材料分开保存。一次实验可以换掉其中一项，其余条件仍能逐一核对。

| 资产 | 冻结的内容 | 为什么单独建版 |
|---|---|---|
| Data `d-XXXX` | 原始消息来源、用途清单、时间边界和 few-shot 池 | 把训练、开发和固定验收隔开，避免从未来消息里找到答案 |
| Share `s-XXXX` | 有来源的 Wiki、称呼、关系与背景 | Gen 和 Judge 各自绑定版本及摘要，更新知识不会隐式改变旧实验 |
| Gen `g-XXXX` | 模型配置、人格与场景、示例选择策略及相关权重 | 能单独检验换一种选例方式是否有效 |
| Judge `j-XXXX` | 判别配置、盲测提示词及相关模型材料 | 判别方式变了，仍能在同一批已保存的回复上重测 |

**证据层**保留创建时的输入快照、逐题判定和模型调用记录。看报告可以定位某一题，沿着调用记录能还原模型实际看到了什么。晋升时从原始判定重新核算，与汇总值对不上就拒绝执行。

**迭代引擎**负责跑实验、算指标和管理开发分支。每个分支可以保留自己的开发基线。采用时切换版本指针，旧版本和产生结论的证据留在原处，便于复核与回退。

### 一条候选的完整旅程

假设这轮只改历史示例数量。先在开发集上与分支基线同题比较，净胜等于赢的题数减去输的题数。连续几轮小改动可能都赢了各自的上一版，但比较的题目和对手未必相同，**不能把几轮净胜相加当作相对生产版的收益**。申请替换生产版时，要直接与生产版对照，再按冻结门槛进入固定验收。

新分支默认在开发比较后停下并保存成绩。冒烟、固定验收和自动采用有[独立开关](docs/SOP.md#evaluation-only)。同条件的成功判定按版本、题目和轮次复用，缺哪一轮就补哪一轮。固定验收沿用原题集，按协议只展示汇总。实际采用情况看版本指针和采用凭证。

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

## 一道题如何选出历史示例

给模型看三条示例，并不意味着检索时只处理了三条。历史池先按当前输入的时间点、来源和消息 ID 排除不合格样本，再从候选中排序，最后按条数和提示词预算装入完整示例。当前对话提供事实，历史样本提供本人在类似场合的接话方式。

为什么增加 worker 有时没能加速？多个进程可能都在读同一个大候选集、解码和打分。把时间、聊天、消息资格和词项索引持久化到 SQLite 可以省掉重复扫描，候选打分和排序仍有成本。[检索与实验性能实测](docs/RETRIEVAL-PERFORMANCE.md)保留了从查询、粗排、精排到缓存命中的逐步代码对照和计时数据。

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
- 在开发实验的逐题详情中，点 AI 回复下方的「本人认可」即可保存整组草稿，再点可撤销。每条有效认可保存在该实例的 `reply-approvals/<实验 ID>/` 下，每份 JSON 含聊天上文、AI 回复、题目与版本来源、认可时间及 `owner_approved` 标签。撤销会移除对应文件。未来训练时应按来源去重并隔离评测集，保留 AI 作者标记。此操作不启动训练，也不影响实验成绩。
- [后台服务](scripts/serve_dashboard.py) 监听 `127.0.0.1:8080`。本机直接打开页面可免登录，代理转发的请求需要 HTTP Basic 认证。首次启动生成的凭据保存在 `~/.config/digital-human/dashboard-auth.json`。远程访问请通过 HTTPS，勿把凭据放入链接。

## 开发与维护

[目录与冻结边界](docs/ARCHITECTURE.md) · [缓存与复用](docs/RESULT-CACHE.md) · [检索性能历史记录](docs/RETRIEVAL-PERFORMANCE.md) · [贡献说明](CONTRIBUTING.md)

按修改范围选择回归文件。发布前检查完整公开历史。

```bash
.venv/bin/python scripts/check.py code --tests tests/generator/test_context_examples.py
.venv/bin/python scripts/check.py code --history
```

代码采用 [MIT 许可证](LICENSE)。
