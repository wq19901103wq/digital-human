# 运行与维护

Anthropic 模型配置可指定 `thinking` 和 `output_config`（如 `{"effort":"low"}`）；它们会随请求发送，并分别进入响应缓存身份。省略时沿用服务端默认行为。`output_config` 用于其他协议时会在初始化报错。

同一输入从生成评测转为 Judge 包时，精确重复的 `ai_replies` 不再导致重新抽取盲序：仅当该字段与外层 `candidate_replies` 完全相同才忽略它。上下文、真人答案、候选内容、其他元数据、模型或采样范围变化仍使用独立缓存。

程序调用 `wiki_delivery.inspect(batches, selected_jobs={(batch_path, job_id)})` 可只校验所选页面及其完整修订链的产物，避免检查无关页面。批次绑定仍整体检查；不传 `selected_jobs` 时保持完整目录检查。

已完成的 embedding 搜索用 `evaluate_judge.py embedding --study <study> --change <说明>`
冻结训练内部选定的主候选。入口只重建选定模型以确认训练来源，不重新搜索参数或调用大模型。
普通 `compare --candidate <judge> --saved-draw-manifest <path>` 默认只允许已存观察；
显式加 `--supplement-missing-rounds --workers 4` 才补齐缺失的 r1/r2，两个纯特征判别器
共享同轮观察。初测缺失、已有证据损坏或配置变化均拒绝，不能通过请求回退掩盖。
后续开发晋级、固定准入和正式采用继续使用同一门槛入口和独立补验规则。
Embedding 推理中，两侧离散编码完全相同则概率精确为 0.5，沿用既有平局选 A 的规则；
不同编码仍使用网络原始概率，不做阈值容差。修复不改变冻结训练代码及模型权重。

规范分工及人工判断步骤见 [SOP](SOP.md)，可执行检查和测试映射见 [规则清单](rules.json)。

```bash
python scripts/check.py code
python scripts/check.py experiment --instance demo
python scripts/import_comparisons.py --instance demo --study historical-study
# 上一步核验通过后，才写入 experiments；原始文件保持原样。
python scripts/import_comparisons.py --instance demo --study historical-study --apply
```

新专项比较生产者先调用 `comparisons.register`，用返回的实验目录进入 `record_contract.writer` 写逐题记录，最后调用 `comparisons.complete` 从记录重算指标。禁止自行把比较结果写入训练目录并标记完成。

需要 Python 3.10 或更高版本，以及支持 `fcntl` 文件锁的 macOS/Linux。所有命令从框架根目录执行。实例名和各类任务名只使用字母、数字、下划线与连字符。

## 先验证框架

```bash
python -m pip install -r requirements.txt
python scripts/check.py code --full --history --demo-output /tmp/digital-human-demo
```

演示输出目录必须为空。演示使用合成消息和模拟模型传输，实际构建材料、抽特征、拟合 LR、独立审计和评估，不消耗外部模型调用；不代表模型效果验收。

## 统一校验入口

### Codex Judge 连接排障

`src/judge/codex_transport.py` 为固定的 Codex CLI 0.144.1 提供 HTTP-only 传输，
避开 WebSocket 连接退避。适配器镜像该版本内置 OpenAI provider，仅关闭 WebSocket；
保留 OpenAI 身份认证、托管端点、版本及组织/项目请求头。启动时只读配置层，
忽略原 Judge 已排除的用户/项目配置，未知托管配置、provider 冲突或 CLI 版本变化均拒绝运行。
配置查询每个进程仅执行一次，初始化和读取各有独立的 180 秒上限。
高优先级旧式托管层声明任何 `model_provider`（包括 `openai`）都会覆盖 session flags，
因此一律拒绝，不绕过管理约束或生成虚假的 HTTP-only 凭据。

新架构冻结 worker 先用标准库认证完整归档，再执行归档中的 worker；live bootstrap
仅向归档 Judge 安装窄范围传输适配器，不修改冻结代码、模型、提示词、评分条件或请求缓存键。
实际请求前另写 `codex_transport_overrides/` 凭据，记录 provider、适配器、bootstrap、
归档 worker 摘要及 runtime 引用，不覆盖历史 `transport_overrides/`。旧代 worker 不安装此适配器。
抽特征请求在已有调用方本地 parser 和结构化 schema 的作用域内，格式不合格时最多按原输入
尝试两次；首个有效响应及已有有效缓存立即复用。不修改冻结提示、schema、模型或 parser，
不补写特征，也不增加初判或改判。仅 parser 的 `ValueError` 触发格式重试；连接、来源和
冻结绑定异常直接交回既有脚本。两次仍不合格则抛出原 parser 异常，不再叠加外层格式重试。
Wiki 入口只安装 HTTP 传输，显式关闭该格式重试；Wiki 自身既有的三次解析修复负责重试，
不将一次修复扩大为两层六次请求。同一 worker 生命周期内禁止切换重试归属，避免重复包装。
纯抽取请求通过 session 配置关闭无关的命令、图片读取、搜索、协作、目标、插件、应用、
浏览器、电脑操作和图片生成入口；完整开关见 `codex_transport.SESSION_CONFIG`。
`workspace-write` 沙箱仅限制权限，不能代替移除工具入口；不修改用户配置、模型、提示或来源校验。
管理层明确要求启用应用，或高优先级托管配置覆盖工具策略时拒绝启动，不绕过其约束。
传输凭据记录实际注入的 session 配置；离线检查仅证明配置注入，不证明模型端绝无工具。
CLI 失败的 `codex_transport_failure` 只记录退出码、终止事件类型和连接/超时等信号，
不复制 stdout/stderr、提示或认证信息；信号不等同于根因，不将 MCP 报错直接认作模型失败原因。
CLI 即使 exit 0，冻结客户端认定的工具事件也记录为 `tool_call`，仍按原规则使本题无效，
不格式重试、不写成功缓存、不因工具违规封锁其他请求。诊断仅保留白名单事件与条目类型，
未知类型记为 `other`，不保存工具名称、参数、命令、输出或消息正文。
既有有效缓存继续复用；缓存命中不能证明新 session 配置改善了真实请求的失败率。
每次本地解析结果记录 `codex_response_validation`，统一指标将无效格式对应的实际模型尝试
计入失败耗时（不重复计算一次网络调用）；传输凭据同时记录重试范围和次数上限。
在跑进程不热更新；待其结束后，原脚本只续跑缺口，成功题和原正式比较条件保持不变。
执行期间将 Python 缓存前缀指向独立空目录并禁止写字节码；保留历史归档的缓存文件但不读取，
拒绝未声明的独立字节码及缓存目录中的非字节码文件。外置适配器和归档 driver 直接编译源码，
不依赖仅禁止写缓存的 `-B` 来证明实际执行字节。
默认调度（未指定 timeout）、检索旧基准子进程、冻结 profiler 和晋升来源复核也走同一
认证及源码隔离入口，不允许先导入再核验。默认调度保留冻结客户端的原始等待上限；
worker 凭据中的 `timeout_seconds=0` 表示没有等待上限覆盖，并非零秒超时。
指定 `--timeout-seconds` 才提高等待下限；无论是否覆盖等待上限，新代 worker 都安装
带 bootstrap 和归档 driver 来源摘要的 HTTP-only 适配器。

```bash
python scripts/check.py codex-transport
python scripts/check.py --output /path/to/rate-limits.json codex-transport --rate-limits
python scripts/check.py --output /path/to/new-report.json codex-transport \
  --live --model gpt-5.6-luna --timeout-seconds 180
```

群聊和私聊共用单稿写稿模型时，把 0.177.3 版 Codex 可执行文件放在本机 `private/tools/writer-0.177.3`，与原 Judge 客户端分开。先用公开 JSON 测试检查该账户和型号，再从支持本地检索的版本冻结新号。

```bash
python scripts/check.py codex-transport --live-writer --model MODEL
python scripts/iterate_branches.py --instance demo freeze-gen --base GEN --with-codex-writer MODEL
```

`reply_pipeline.first_draft` 记录实际写稿模型。检索、信息核对和单稿审核沿用父版配置，线上阈值随版本复制。只写一稿，跳过选稿和改稿。写稿失败直接报错，空列表按静默处理。冻结不会切换生产指针。

默认静态检查不调用模型；`--live` 只发送一条公共 JSON 探针，分开记录预检和请求时间，
不读取正式题、不写项目请求缓存、不代表正式实验测速或模型效果。新模型必须另建不可变
Judge 候选，不能在旧实验中途换模型；正式测速沿用现行数据及评分条件，通过分支入口
冻结新 runtime、启动任务，并复用同条件已有结果。运行时耗时应区分真实调用、缓存、
准备和检索，累计并发耗时不能当墙钟。

`--rate-limits` 与 `--live` 互斥，通过 `account/rateLimits/read` 只读当前账号限流窗口，
兼容单桶和多桶响应，只保存桶标识、使用百分比、窗口长度和重置时间（Unix 秒）。
不创建线程、提示词或模型请求，不输出凭据、账号、余额或额度重置奖励，不消耗重置奖励。
窗口不可读或缺失时明确失败；查询成功或使用率未满不证明长请求及原并行生产负载已恢复，
不能仅凭元数据检查通过反复续跑。恢复应结合原服务错误及确有变化的外部条件判断。

学习式示例选择已完成召回、仅剩特征补缺时，可运行
`python scripts/evaluate_learned_fewshot.py features --instance demo --output EXISTING_OUTPUT --feature-workers 4`。
此入口加载既有实验的冻结执行器，核对完整召回断点、来源及候选材料，只补缺失特征，
不占历史内存槽、不重新召回、不推进分支或改变验收；缺失或不匹配的断点直接拒绝。
特征齐备不代表正式实验通过，后续仍由原实验入口按冻结协议执行。

所有主动校验使用 `scripts/check.py`，复用运行时的规则实现。普通实验创建、续跑、完成、晋级已自动检查数据内容、来源、模型资产和证据；日常推进无需先手动再跑整套检查。新增规则补进现有模块和回归测试，不为具体实验另写校验脚本。原检查模块保留兼容入口。

```bash
# 只在修改框架后，执行静态检查和相关回归；CI 使用 --full。
python scripts/check.py code --tests tests/test_draw_replay.py tests/test_check.py
# 可选预检/排障：冻结开发包、双方学习来源、当前基线上下文及已存观察。
python scripts/check.py --output /path/to/private/check-report.json judge \
  --instance demo --pack PACK_ID --candidate JUDGE_ID \
  --saved-draw-manifest /path/to/private/saved-draws.json
# 正式开发证据和分层门槛；固定准入要求已有生产版的直接对比。
python scripts/check.py experiment --instance demo --exp EXP_ID --gate development
python scripts/check.py experiment --instance demo --exp EXP_ID --gate fixed-entry
python scripts/check.py materials --instance demo --data DATA_REF --judge JUDGE_REF --generator GEN_REF
```

`judge --baseline JUDGE_ID` 可检查待衔接的对照；材料检查和当前指针是否匹配分别报告，指针不匹配时总状态仍失败。此命令仅适用于开发包，既有观察核验不代表所有必需独立轮次齐全；正式运行器继续按分歧要求补验，复用模式缺失轮次会停止，不自动发出模型请求。`experiment` 省略 `--exp` 时只检查实例历史结果是否已登记。

`materials` 将聊天对象重合与答案、未来信息泄漏分别报告。熟悉对象的早期聊天允许用于学习；对象重合不阻塞评测，但相关样本不能解释为模型从未见过该对象。数据版本变化时，模型仍按原训练版本核验来源，再检查新评测答案与时间边界；不重写训练证明，也不把旧数据上的成绩当作新数据成绩。

运行时检查不请求模型、不生成实验结果、不写基线指针，也不读取固定验收答案。JSON 报告给出每项通过或失败以及原因；任一失败均返回非零，互不依赖的检查继续汇总。`--output` 只能写入新报告路径。检查通过是当前材料/证据通过相应检查，实际晋级仍从晋级入口重验当前条件。

若回归在 XGBoost 或 PyTorch 原生库内中止，可单独核验已有评分资产的在线加载和预测：

```bash
python scripts/check.py inference --kind fewshot-xgboost --model /path/to/ranker/model.json
python scripts/check.py inference --kind judge-gbdt --model /path/to/scorer.json
python scripts/check.py inference --kind judge-embedding --model /path/to/embedding.json
```

`inference` 在隔离子进程中调用实际在线评分 API，以两条合成输入检查导入、已有权重加载和有限预测值，限时 60 秒；原生中止或超时均报告失败，不静默跳过。它不拟合、不发模型请求、不修改模型资产；通过不代表来源证明已核验、实验效果达标或完整推理链路可用。失败阶段保留在报告中，用于区分训练测试限制与在线评分故障。

已冻结候选和观察可以交给普通实验命令，沿用创建和执行时的自动保护：

```bash
python scripts/evaluate_judge.py --instance demo compare --pack PACK_ID \
  --candidate JUDGE_ID --saved-draw-manifest /path/to/private/saved-draws.json \
  --change "复用已存特征比较冻结候选"
```

并行 Judge 分支的 `iterate_branches.py submit` 同样支持 `--saved-draw-manifest`，
将观察绑定到该提案的开发包和双方版本。完整开发轮和已启用的冒烟都复用已有请求。
分支是否接续固定阶段、是否保留为开发版，由[对照阶段开关](SOP.md#evaluation-only)决定。开发观察不会带入
固定轮；生产条件变化时须提交匹配新条件的提案，旧观察不会自动回退为实时请求。

只研究相对某个已冻结开发版本的单点改进时，可用 `compare --baseline JUDGE_ID`
配合 `--override` 或 `--candidate`，直接使用该版本作对照并保留其提示词及资产。
此模式不修改指针，结果明确禁止晋级或固定准入；不能叠加 `--against-production`、
`--shared-override` 或用于固定轮。正式准入仍需按既有流程与现用版本直接比较。

Gen 的两个既有版本也可直接进行开发对照：

```bash
python scripts/run.py --instance demo --dataset development \
  --baseline GEN_BASE --candidate GEN_CANDIDATE --change "冻结版本间的单点改动" \
  --workers 16
```

双方使用各自冻结的配置和资产，数据与 Judge 在创建时冻结；可先加 `--limit 5` 做冒烟。
此模式同样禁止晋级或固定准入，不支持覆盖配置或更换用途。运行沿用冻结执行器、
资源队列和断点，已有实验通过 `--exp EXP_ID` 恢复；它不会修改模型指针。

### 显式继承 GBDT 配方重训

训练真人样本绑定 `data_ref` 的 `judge_training` 人口；AI 负样本绑定显式指定的
`generator_ref`，不会自动跟随最新生成器。`history_gbdt_training` 计划必须指定
`data_ref`、`generator_ref`、`source_judge` 和 `change`，继承来源 Judge 的完整抽取、
渲染、评分条件和 GBDT 配方，不接受配方或策略覆盖。重新拟合只用认证训练行，
不继承旧权重、词表或参考材料；冻结 XGBoost 版本并独立重建全部树。

该训练默认保持 `needs_attention`，不会被调度器自动启动。先运行代表性预检：

```bash
python scripts/iterate_branches.py --instance demo worker --kind training \
  --job STUDY_ID --workers 4 --timeout-seconds 360 --training-preflight-only
```

预检覆盖群聊、私聊及长上下文，默认四题；仅生成并抽取这些训练题，保存认证结果和
传输 profile，不拟合、不生成开发包、不修改版本指针。正式续跑复用已有有效生成和
特征。准备阶段与逐题时间分开报告，确认剩余调用及墙钟预算后才启动完整训练或比较。

### 固定轮的统一执行流程

已启用固定阶段的候选由 `scripts/iterate_branches.py run` 连续推进。`status` 和后台历史表读取同一份状态。启用方式见[共同 SOP](SOP.md#evaluation-only)。

| 阶段 | 代码负责的动作 | 重复执行与复用边界 |
| --- | --- | --- |
| 开发结论、固定准入 | `branches.advance`、`gates` 使用完整开发记录；固定准入使用候选对生产版的直接比较 | 已有同条件直接比较复用；准入不足时保存开发成绩并停止 |
| 分配固定批次、准备回复包 | `acceptance`、`branch_packs` 分配封存批次，冻结数据、Gen、Judge 和协议 | 同一任务恢复原批次、原成功回复；开发观察不得充当固定观察 |
| 创建、启动或续跑 | `branches._ensure_trial`、`learning_guard.execution_seal` 自动检查学习来源、时间边界及内容指纹 | 创建时冻结；实际启动或续跑重验当前输入。调度轮询已有任务不重建来源、不重验开发准入 |
| 初测、分歧补验、失败重试 | `runner`、`scheduler` 完成两侧初测，分歧题按冻结规则独立补验，失败按重试上限续跑 | 同条件成功步骤与相应独立轮次复用；运行中用轻量封印检测输入变化 |
| 完成、正式采用 | `experiment.finish` 汇总成绩；已启用自动采用时，`branches.promote_experiment` 按冻结门槛在事务内切生产指针 | 采用时核对当前生产基线、来源和准入凭证，防止过期结果覆盖新版本 |
| 历史与后续分支 | 后台从实验记录、共享指针及分支开发记录生成；其他分支在新生产基线上继续 | 不手填表，不把已结束固定轮重跑到达标 |

曾经在这些自动入口之外重复运行 `check.py judge/experiment`、手工读取逐题数据重算、逐个查版本整理表，均不是正常流程的必需步骤。`check.py` 用于明确故障的排查和代码改动后的相关回归，不作为每轮前置清单。创建、续跑、完成、采用跨越了输入或状态可能变化的边界，其自动保护保留；轮询等待本身不触发完整审计。

需要负责人判断的是下一项假设和候选方向、预算、异常的共同原因与修复方案、结果适用范围，以及是否变更样本/评分规则/门槛。既定条件下的计数、缓存命中、重试、门槛判定、登记、晋级和历史更新全部由代码完成，不增加逐步人工批准。具体分工见 [SOP §10](SOP.md)。

当前配置三个门槛均为 `0.005`，即每 1000 有效题确认净胜至少 5 题。负责人明确修订已结束固定轮的门槛后，通过同一晋级入口复用成绩：

```bash
python scripts/promote.py --instance demo judge --exp FIXED_EXPERIMENT_ID \
  --threshold-reason "用户决定：开发及固定门槛统一为 +5/1000"
```

此命令不发起模型请求，不改写原结论；新规则仍要求固定初测严格改善、原有独立补验和失败率达标。没有明确门槛修订时，普通晋级继续使用冻结协议。

## 连接一个实例

### 全离散 embedding DNN 批量调参

安装可选 PyTorch 依赖后，运行同一个入口；相同命令可续跑成功断点：

入口默认设置 `OMP_NUM_THREADS=1`，避免 PyTorch 与 XGBoost 同进程时竞争 OpenMP 线程池；实验并行数由 `--workers` 控制。

```bash
python scripts/tune_embedding_judge.py --instance demo --study EMBEDDING_STUDY \
  --source CLEAN_TRAINING_STUDY --arm luna --pack DEVELOPMENT_PACK \
  --saved-draws /path/to/private/saved-draws.json --workers 3
```

复用原训练对和已有 LLM 特征，所有字段（包括布尔、分桶长度、类别和上下文）进入独立的 8 维 embedding，没有数值旁路。A/B 共用网络，损失使用两侧 logit 之差。BN 的同一次前向包含两侧回复，推理冻结统计量。未知类别使用零向量，词表仅从拟合数据构建。

一次调用共用训练来源检查、数组准备和开发观察读取：36 组 MLP/交叉层、none/BN/LN 及优化参数先按训练内部后 20% 的 logloss 筛选；前 6 组补 2 个种子；按 3 种子平均选前 4 组，在完整训练集各重训 3 种子。完整训练轮数取内部最优轮数中位数。共 60 次拟合、12 项原正式开发包比较；选择在观察开发结果前冻结。内部留出只是缓存特征上的分类头筛选，抽特征参考材料曾使用整个训练区，因此不宣称它是端到端时间留出。最终结论来自原正式开发集。

批次绑定输入、特征、代码、配方和运行版本；续跑复用成功模型文件，变化时要求新任务 ID。来源检查只在批次启动/恢复时运行，单配置使用轻量变更检测。正式比较在 `experiments` 登记后写入逐题结果，共用同一批独立观察，不请求大模型。缺失分歧补验标为 `awaiting_independent_evidence`；`judge_training/STUDY/report.md`、`results.json` 自动列出完整初测与缺口，不能把初测收益直接当作确认净胜或晋级。模型选择与固定轮门槛沿用原流程。

```bash
export DH_INSTANCES_ROOT=/path/to/private/instances
export DH_ENV_FILE=/path/to/private/connection.env
export DH_SETTINGS_FILE=/path/to/private/settings.yaml
python scripts/iterate_branches.py --instance demo status
python scripts/serve_dashboard.py --daemon --port 8080
```

`DH_INSTANCES_ROOT` 指向实例的父目录。`DH_ENV_FILE` 提供连接配置，已有环境变量优先；`DH_SETTINGS_FILE` 提供评估规模、比例和门槛。没有显式设置时使用框架默认路径。模型选择、数据窗口和额度均由实例明确配置。

后台为 `/dashboard/demo/index.html#workflows`；`scripts/serve_dashboard.py --status` 查看服务，`--stop` 停止服务。后台服务与实验进程分开，停止后台不等于停止实验。

## 首次建数据与基线

参考 [数据策略模板](../examples/data-policy.template.json)，按真实历史填写窗口和规模。

```bash
python scripts/bootstrap.py --instance demo \
  --data /path/to/private/messages.jsonl \
  --policy /path/to/private/data_policy.json \
  --model GENERATOR_MODEL --judge-model JUDGE_MODEL --initialize
```

这个入口使用统一 JSONL 消息，生成数据版本和通用机械指令基线；不调用模型，已有基线不会被覆盖。对于 WeFlow 目录导出，使用下面的容量检查，确认参数后增加 `--build`：

```bash
python scripts/prepare_history.py --instance demo \
  --exports /path/to/private/exports --policy /path/to/private/data_policy.json
```

已有实例更换数据或建立新的兼容起点时，先准备迁移凭证，再用返回的凭证 ID 应用：

```bash
python scripts/migrate_baseline.py --instance demo prepare \
  --data d-0002 --generator g-0002 --judge j-0002 --reason "建立已核验的新数据起点"
python scripts/migrate_baseline.py --instance demo apply --receipt RECEIPT_ID
```

迁移会重验材料和原指针，不是效果晋升。不能为了让命令通过而给未知来源的旧资产补写 `verified: true`。

用户明确选择速度与质量取舍时，可仅迁移生成器，保留数据、生产和开发 Judge、分支采用记录：

```bash
python scripts/migrate_baseline.py --instance demo prepare-generator \
  --generator g-0003 --reason "用户明确选择速度优先；保留原实验结论"
python scripts/migrate_baseline.py --instance demo apply --receipt RECEIPT_ID
```

仅选择下一轮开发起点时，在 `prepare-generator` 中加 `--role iteration`；只更新开发生成器，保留生产生成器。默认 `--role both` 同时更新生产和开发生成器。

此入口核验目标生成器与保留的数据、生产 Judge 的材料来源，不改变既有实验结论或晋升门槛，也不认证保留的开发 Judge 在新生成器下的效果。凭证保存完整旧指针；应用时任何指针或元数据变化均拒绝覆盖。可用 `rollback --receipt RECEIPT_ID --reason "撤销原因"` 恢复完整旧指针，保留迁移审计记录。

## 提交候选并自动执行

先按 [训练方案模板](../examples/training-plan.template.json) 明确数据、生成器、特征模型、初判模型及配方。训练题数来自用途清单。

```bash
python scripts/iterate_branches.py --instance demo train \
  --name study-a --plan /path/to/private/training-plan.json
python scripts/iterate_branches.py --instance demo run --max-experiments 2 --workers 4
```

训练依次执行两题预检、训练回复、各臂特征和 LR、开发回复及独立审计。多个研究任务可并行；一个研究内部的训练臂顺序执行，各臂的题目可并行。

方案设置 `branch_name` 和 `candidate_arm` 后，会将人指定的那一臂交给候选分支；未设置时完成训练与审计后停止。数据与当前基线不兼容时显示 `needs_attention`，不会自动更换真实基线。

生成器的人工配置改动直接提交：

```bash
python scripts/iterate_branches.py --instance demo submit --name generator-a \
  --kind gen --change "调整示例条数" --overrides '{"max_shots_per_case":4}'
```

Judge 候选需要开发回复包。训练结果会给出开发包引用；独立构建时也使用同一个可恢复构建器：

```bash
python scripts/evaluate_judge.py --instance demo build --workers 2
python scripts/iterate_branches.py --instance demo seal --data d-0001 --batch-size 1000
python scripts/iterate_branches.py --instance demo submit --name judge-a \
  --kind judge --change "人工选择的判别改动" --candidate j-0002 \
  --development-pack PACK_ID
```

上面的 `--sample` 已不是抽样开关；可省略，提供时只校验是否等于完整冻结清单。固定包由分支在准入通过、分配批次之后构建，独立 `build --kind validation` 会拒绝提前生成固定答案。旧任务已保存的固定包仍按兼容路径核验。

`run --once` 只推进一次，已经启动的子进程继续执行；默认 `run` 持续调度。`max-experiments` 包括训练、回复包和评测三类任务，`workers` 是每个任务内的题目并发，不是实例总请求并发。

## 生成器提示词分支

```bash
python scripts/iterate_branches.py --instance demo submit --name conversation --kind gen \
  --prompt-recipe conversation --change "保持原立场，改善上下文承接"
```

`--prompt-recipe` 与 `--candidate`、`--overrides` 三选一，仅用于生成器。
当前提供 `mechanical`、`conversation`、`conversation_partner` 和 `conversation_rhythm` 四个已审阅的通用指令配方。后两者分别在接话指令上增加按对象互动、消息节奏说明，不加入具体答案、事实或学习样本。对象只能根据当前输入和已提供历史判断，材料不足时不猜关系。指令精确内容仍由材料保护绑定，不能靠重签来源文件放行任意内容。
新候选继承该分支当前有效开发版的模型、few-shot 数量及预算；没有开发版时继承生产版。创建不更改指针，后续沿用统一分支调度。
并行试验可设置 `--from-branch conversation`，以该来源分支已采用的开发版作为共同对照及改动起点。提交自动核对同一生产条件、正式采用记录、未变的材料和数据、完整补验净胜；不重新请求历史结果，不重签原实验。来源记录冻结在提案中，新实验仍执行当前材料保护。无效或过期来源会拒绝，不能用任意候选充当开发基线。
实例可在新配置版本设置 `dev_min_net_win_rate: 0.0`，表示确认净胜严格大于零即可开发晋级。`fixed_entry_min_net_win_rate` 与 `formal_min_net_win_rate` 仍可保持 `0.005`：先直接对生产版确认累计收益，再进入固定轮；不能相加不同对照下的净胜。配置通过 `DH_SETTINGS_FILE` 加载，旧实验使用冻结门槛。

已冻结的示例排序生成器可通过 `scripts/evaluate_learned_fewshot.py start --candidate <版本> --base <现用生产版> --data <当前数据版> --name <分支> --instance <实例> --output <续跑目录>` 对照。该入口沿用[分支开关](SOP.md#evaluation-only)。重复启动使用相同分支和目录，只补缺项。新数据使用新分支，历史结果继续绑定原数据。

## 生成器并行开发比较

few-shot 默认仍使用规则召回。版本配置可显式设置 `retriever.reranker` 为标准 ChatClient 模型配置；先按原规则与历史时间过滤召回，再由模型选择 `max_shots_per_case` 条。当前输入只包含聊天类型、对象和消息正文，不包含评测答案；例子必须来自可验证的历史。例子数量与展示预算不变，重复请求使用现有缓存，无效选择重试一次后记失败。

版本也可设置 `retriever.selection: context_mmr_v1`，使用本地选择策略，不能与 `retriever.reranker` 同时启用。分别用最近三句、最后一句在同一历史检索器中召回最多 12 条，沿用相同的时间、对象及样本排除保护。按例子 ID 合并后，用 0.35/0.65 权重融合两路排名，再逐条选择相关性高且与已选内容重复较少的示例。该策略不调用重排模型；数量与字符预算仍由原配置控制，超长例子跳过后继续寻找能完整放入的例子，选择依据写入逐题 trace。未设置此策略的版本保持原选择行为。

已有分支的停止边界与续跑命令统一见[共同 SOP](SOP.md#evaluation-only)。示例排序候选使用原分支及目录接续。

已采用的开发结果不会重复晋级。读取已完成的开发证据时，执行代码可按原实验冻结的 runtime 核对；模型、提示词、数据、学习来源和确认票仍须一致。该兼容仅用于历史证据，不允许变更执行代码后续跑旧实验，也不修改或补签旧记录。

`run --timeout-seconds 180` 或 `worker --kind experiment --timeout-seconds 180` 可提高传输等待下限。每次启动记录操作凭证，仍运行原代码快照，保留请求身份、模型配置和成功断点；等待上限更高的客户端保持原值。

`run --branch BRANCH_A --branch BRANCH_B --max-experiments 1 --workers 4 --timeout-seconds 360 --time-slice-seconds 900` 可限定已有分支轮换，不推进其他分支或训练任务。时间片不包含排队和跑题前的准备；首批题中惰性构建组件、历史索引的等待，在首次进入生成或评分时完整补回计时预算。后续题或补验不重置时钟，始终准备失败也不延长预算；模型请求和重试照常计时。到时仅停止提交新题，全部在途题及独立补验落盘后释放历史数据内存槽。排空期间不会强杀请求，因此实际时长可以超过时间片。未跑完的实验不生成完赛结论，不消耗失败重试次数，后续轮换复用成功断点和原请求缓存；显式取消仍然有效。原阶段上限、来源保护和晋级门槛保持不变。新启动凭证以 `time_slice_clock: first_operation_full_warmup_v2` 标识当前计时方式；旧凭证可能记录先前的有界补回方式。日志记录惰性准备耗时及本次落盘成功、失败数，须连同启动前准备和排空时间比较实际吞吐，不把补回预算当作请求加速。

新启动的调度器 Gen 实验及 `evaluate_learned_fewshot.py` 的独立比较默认使用 900 秒协作时间片：预算到达后，仅当另一个历史任务正在等内存槽时停止提交新题，排空落盘后退出并自动续跑；没有等待者就持续执行，避免无效的重复准备。等待标记由内核共享锁持有，任务取消或进程退出即释放，不扫描历史材料，也不依据旧 PID 文件判断排队。默认仍只有一个历史内存槽；已运行的旧进程不会被中断或热更新。新 worker 在 `queue_transports/` 记录调度适配凭证，归档请求代码和缓存身份不变。显式 `--time-slice-seconds` 保持原来的固定轮换语义，`run --once --wait` 仍仅执行一轮。15 分钟是工作预算，另含准备和在途排空时间，不是开始执行的硬期限，也不保证总完工时间缩短；重进程会重新准备材料。训练、构包和采用任务只登记等待，不在不支持断点的位置主动让出。

历史内存槽按登记顺序分配。排队任务在 `instances/.history_memory.queue/` 留一张由文件锁保护的临时票，只等登记时排在自己前面的任务。拿到槽位后立即交给下一名继续申请，时间片结束重进队尾。等待时仍检查取消与截止时间，异常退出遗留的票在后续申请时回收。新进程的调度凭证为 `fifo_history_handoff_v2`。旧进程仍共用原内存槽，完成原时间片并以新版重新入队后才按新顺序轮转。

调度入口在加载机制模块前默认设置 `OMP_NUM_THREADS=1`，避免创建实验、重建学习来源时本地数值库的线程池冲突；显式环境设置保留，题目并发仍由 `--workers` 控制。

有限并发试跑可使用 `run --once --wait`：只执行一次调度，等待本轮拥有的子进程全部落盘、更新重试状态后退出，不自动启动下一轮。它不等待其他父进程遗留的任务，也不绕过活跃任务防重保护；试跑前应确认原调度器已停止且在途任务自然排空，试跑后恢复原有分支轮换。

传输执行器在任务目录的 `transport_profiles/` 自动写入有界聚合计时，每 30 秒更新并在退出时收尾：历史内存槽等待、源索引/检索索引加载、检索计算、串行检索总耗时、请求准入、模型单次调用和含重试的调用总耗时。原逐题 trace 的生成/评审计时继续保留。计时仅观察原函数，恢复时不修改冻结字节、请求与缓存身份；输出不含提示词或正文。指标互相嵌套且跨线程重叠，不能相加当作墙钟时间；串行检索总耗时减计算耗时包含锁等待及来源检查，含重试总耗时减模型与准入时间的余量也不是纯退避时间。进程墙钟、准备/排空及落盘成功/失败数应一起比较，当前活跃调用尚不计入已完成耗时。

历史检索还分别记录锁等待、逐题来源核验、全池时间资格过滤、磁盘行与特征的缓存命中/未命中，以及未命中时读取和解析耗时。精确召回缓存按完整输入（含截止点、来源、排除集合和查询）、检索器开关及相似度环境值隔离；同一请求 key 用短期去重锁，不同 query 不再由整次检索大锁串行。仅复用同一个受保护检索器的完全相同调用，不复用后续重排或生成结果。每次命中仍检查池、审批和原始来源文件变更，返回独立副本。缓存只保存进程内生成的序列化结果，每个检索器最多 128 项、载荷及记账开销合计 4 MiB；这是存储预算，不是整个进程 RSS 上限。退出即清空，异常和未知输入不缓存。传输记录保留适配器摘要、容量及命中/未命中计数；不修改冻结检索代码或派生磁盘索引身份。

新架构的精确召回复用由正式模块 `src/generator/recall_reuse.py` 提供；旧 `retrieval_cache.py` 仅为归档兼容 re-export。live bootstrap 在认证新架构归档后，为归档执行器的 profile 上下文安装来源保护缓存及模型请求计时，归档文件本身不变。`recall_transport_overrides/` 记录 bootstrap、归档执行器与复用模块摘要、容量和来源保护口径；这是安装凭证，不是成功请求证明。profile 的 `recall_engine_<类名>` 记录实际批准的引擎类型，`model_llm` / `model_codex` 记录真实传输尝试。旧进程不会热更新，旧 profile 未记录的模型耗时不能反推为零；此次包外接线不改变 fewshot 包摘要或要求重建现有索引。

新启动的传输 profile 将召回进一步拆成 `retrieval_excluded_ids`（时间资格与显式排除）、`retrieval_candidate_selection`（情境桶候选）、`retrieval_term_features`（引擎词项特征）和 `retrieval_rank`（逐行打分及选择）。包含独立稀疏筛选入口的新运行时还记录 `retrieval_sparse_selection`（整段筛选与回退，不为每行增加计时包装）；不含该入口的旧归档不记录此项，也不视为零耗时。这些计时嵌套在 `retrieval_compute` 内，不能相加为墙钟或把未覆盖的余量认作纯 CPU 开销；旧进程不热更新。活树 PreparedPool 在内存装载与索引水合的统一冻结入口一次性生成分组 ID 只读集合，检索特征不再为每题重扫全组 ID；打分将查询词数、长度和响应动作移到候选循环外。此优化保留排序、重复 ID 的惰性画像绑定及返回特征语义，不自动替换归档实现；fewshot 包字节变化仍按既有规则改变新建索引身份，不能通过跳过绑定检查复用旧身份，也不能将当前归档实验的速度归因于活树优化。

`prioritize_latest_turn` 路径另将不启用信息缺口动作的最新消息画像按池内行对象缓存到 RecallSession：只在该行首次进入评分循环时计算，后续题目复用，不为索引水合额外读取全池正文。缓存键不是示例 ID，重复 ID 的不同正文仍独立计算；信息缺口查询继续使用原按 ID 物化的画像，非最新轮次路径仍保留原首次命中 ID 的惰性缓存。缓存随会话释放，来源检查与池冻结边界不变。

稀疏输入筛选也按池内行对象惰性缓存具体内容和可移植回复资格，情境桶、回退候选与后续题目复用同一结果。简短惊叹只检查具体内容，不提前读取回复；普通稀疏输入才按原短路顺序检查回复是否依赖上下文及是否可移植。重复 ID 独立缓存，历史排除仍先于筛选，关闭开关或非稀疏输入不填充缓存。缓存只保存布尔值，不保留正文，不在准备或索引水合时额外遍历全池；逐题候选扫描、打分与排序仍存在，不能据此声称消除了全部召回成本。

候选排序保留原稳定全排序：所有候选仍按原公式评分，排序键按响应动作、同群优先、评分和 ID 比较，同键保持原候选顺序，排序键每个候选仅计算一次。按需堆排序方案已在离线内核测速中证实退步并撤回，不进入生产路径；过滤前排名、重复 ID 和多样性跳过语义不变。

`scripts/check.py code --ranking-profile` 复用离线检索诊断模块比较排序内核：固定合成池规模、混合/有序/同键输入、短前缀/全量消费，交替运行参考稳定排序和当前实现，记录每次样本与中位数并核对稳定顺序。它不加载真实历史池、不重建索引、不请求模型或改写实验；排序倍数只属于该内核，不涵盖评分、召回、生成、Judge 或完整实验墙钟。

新架构 SQLite 引擎按历史资格边界复用 SQL 排除结果：时间截止点、认证同秒顺序和索引、来源聊天、排除聊天与回复消息 ID 全部进入键，显式排除每次独立合并，返回集合不共享。recent3 / recent1 两路因此可复用同一资格结果；来源核验和输入完整性检查仍每次执行，重复 ID 仍遵循任一行允许即允许。缓存是引擎实例内线程安全 LRU，最多 8 项、估算键及结果载荷最多 4 MiB，结果以不可变元组保存；先按 ID 数量及准备期预计算的最短 ID 长度判断载荷下界，明确超预算时不逐项估算或复制元组。最短长度在内存装载和索引水合的统一冻结入口计算一次、只保存一个只读整数，逐题不重扫池；未提供准备元数据时仍按空字符串下界判断。需要实际估算时一旦超过预算立即停止，仅准入结果复制元组；键载荷也在超预算时停止估算。超预算只记有界拒绝标记，后续仍查询 SQL 但不重复估算结果大小，键本身超预算则不存。关闭读取器后不能命中，关闭会话清空缓存。它只缓存资格 ID，不缓存正文或跳过来源检查，不改变词项、打分和排序。少于两次复用或超预算时可能没有收益，活树变更不热更新在途归档实验；包字节变化仍遵守既有索引绑定规则。

`scripts/check.py code --eligibility-profile` 使用固定合成 SQLite 池和真实只读查询实现，交替比较关闭缓存与启用缓存的两路总耗时，同时保存首路、次路样本、对照执行顺序、逐对速度比及其中位数，并记录各路实际 SQL 查询次数；`--eligibility-repeats N` 可增加重复次数，不用两组独立中位数的比值掩盖样本漂移。分别覆盖新边界冷 miss / 第二路 hit 和已预热边界，并覆盖早、中、晚时间边界及预算拒绝。报告明确缓存是否准入和估算载荷，只核对资格排除等价，不重建真实索引、不请求模型或写实验。并行负载仍会扰动耗时，逐对速度比也不等于因果提速。不得把热命中倍数当作完整召回、生成或正式实验提速结论。

`scripts/check.py experiment --reply-model-report` 的 `judge_speed` 从当前实验全部 trace 读取成功、失败及记录为运行中的 Judge 尝试，核对数据集和冻结版本，按初测 / 独立补验分列墙钟与模型耗时。重试纳入尝试统计；Judge 和请求缓存命中、尚未结束的尝试及缺失耗时单独列出，不补造零延迟。记录为运行中不等于进程当前仍存活。该口径与只统计最终成功对的生成延迟不同，不应直接混比；完整正式实验未完成时只能汇报进度，不能据此宣布完整性能验收通过。

同一报告的 `run_window_speed` 按进程 profile 记录的起止时间分列运行窗口；`recorded_wall_time_ms` 是该记录窗口的墙钟，尚在运行时不是完整实验耗时。各阶段和模型的 `attempt_time` 分列有记录的成功与失败 API 尝试耗时总量；它是请求占用时间，不是墙钟，不能将并发或嵌套阶段直接相加当成实验耗时。生成模型的 `generation_evidence` 另列尝试序号、明确的 HTTP 429 / 读超时 / TLS EOF 分类，以及按成功、失败、运行中分组的请求字符数、冻结超时与 token 上限、服务端实报 token 用量及 thinking/text 类型。HTTP 429 按已记录的状态分类，不据此推断限流或服务端过载的具体原因。没有用量不补零；不复制提示或回复正文，不导入缓存历史用量，不据此推断服务端内部耗时。窗口题目、重试、缓存温度或服务状态不同，应分别报告，不能用阶段均值宣布修复前后的整体提速。

同一报告的 `run_window_speed` 用每次正式进程 profile 的 `started_at` / `updated_at` 分窗，生成分 baseline / candidate，Judge 分初测 / 独立补验，并保留失败题和未结束的尝试。操作墙钟、真实模型请求和缓存命中分别按各自起始时间归属；跨窗口结束的请求显式计数，缺失时间戳、窗口外和重叠窗口的数据留在 `unattributed`，不混入修复前后样本。真实调用统计不导入命中缓存的历史耗时。各窗列出题目集合和最终落盘成功 / 失败数；不同题集、缓存温度和服务端状态不构成同时对照，不能用累计均值或异题前后均值宣称因果提速。

该入口对 `fixed_test` 回复模型报告复用 `record_contract.validate_completion` 检查完赛、冻结题单覆盖、逐题及补验汇总，不误用仅接受开发实验的晋级门槛。未完赛时仍输出速度进度但整体检查失败；完赛检查通过不代表达到采用收益门槛，也不改变任何版本指针。显式 `--gate fixed-entry` 仍只接受正式开发证据。

传输适配在原冻结分词函数之后共享相等的不可变词元字符串，减少历史索引中重复词元的内存占用；词元内容、顺序、次数及每次返回的独立列表不变。启动凭证以 `history_term_storage: intern_equal_terms_v1` 记录，仅新启动的执行器生效，不修改快照、提示词、请求缓存身份或来源核验。它不消除跨进程重建索引的准备成本；并发调整仍须参考实际成功速度、准备耗时及换页情况。

需要历史材料的传输执行器同时使用 `history_storage: source_offsets_frozen_features_v1`：原始消息和示例正文仍在源 JSONL，SQLite 只保存定位、轻量头字段、原冻结检索器逐块计算的特征和桶归属。存储层旧读取器定义正文与特征各至多 256 条缓存、SQLite 页缓存 2 MiB；新启动任务由下述独立读取适配接管，不填充这些共享 LRU，实际使用每 worker 单记录复用与 256 KiB 页缓存。全量正文和词频表不再常驻 Python 堆。按来源、冻结代码、检索开关及适配器摘要绑定索引，在材料父目录的 `.cache/disk-history` 下加锁构建、校验完整性后原子发布，新轮换可复用；来源变更或索引损坏仍拒绝运行，不绕过原逐字段核验。凭证记录适配器摘要和缓存上限，既有在途进程不热更新，纯已存回复 Judge 与特征后处理不启用该存储。

磁盘适配保留原排序、特征数值与提示词，不改变请求缓存身份或冻结配置。首次建索引和按需读取有 I/O 成本；轻量示例头字段和桶引用仍驻内存，原审批的全文件摘要读取仍有瞬时内存开销。先比较原任务的准备耗时、实际内存 footprint、成功完成速度与失败率，再决定是否增加历史内存槽或题目并发，不能仅凭缓存缩小就宣布提速。

新启动的历史任务还启用 `history_source_reads: worker_local_sqlite_single_record_v3`：worker 使用独立只读 SQLite 连接，页缓存各限制为 256 KiB，查询不共享连接锁。正文和特征不使用跨记录 LRU，每个读取器的每个 worker 只保留当前一条正文和一条特征，逐字段读取复用这次解析，切换记录即替换；标量消息读取另外只保留一个最多 256 条的偏移窗口。已初始化的检索器以整次检索为关闭保护范围，避免每个字段重复获取生命周期锁；初始化和关闭保护仍保留。来源切片中每条消息只取行一次；原逐字段来源核验、时间边界和文件变更检查全部保留，连接和当前记录在关闭及退出时释放。派生磁盘索引身份不变，现有索引可直接复用，既有在途进程不热更新。启动凭证记录读取适配摘要、窗口容量、单记录与页缓存上限；profile 保留读锁及读取解析计时，并在退出时汇总偏移窗口命中/未命中计数。必须用原未完成任务的实际成功速度确认收益，不将锁或缓存数量减少等同于端到端提速。旧读取器的 256 条缓存定义保留供历史兼容，但此适配下不填充这些共享 LRU；精确请求/召回结果复用仍保持原有边界，不属于此次移除范围。

轮换只适用于用此入口新启动的进程，不会热更新或抢占旧执行器。旧多线程实验若需要让位，只能在确认其执行器会排空线程池、缓存已启用后，向工作进程主线程发送一次中断并等待自行退出；不要向进程组、模型子进程发送信号，也不要设置取消标记代替排空。未汇入逐题文件的完整在途结果由原执行器从缓存恢复，不能手工补写；单线程执行器不适用这种迁移。

## 已保存的 GBDT 判别器

运行器支持 `decision_policy: gbdt_only`，通过 `scorer_file` 指定版本内的评分资产，并在 `assets` 绑定其 SHA-256。评分资产使用 schema 1、`rank:pairwise` 的 XGBoost JSON 权重，依赖可选的 `xgboost>=2.0`，运行版本必须与权重内记录的版本一致。特征沿用冻结的结构化定义及顺序；分别计算两个选项的分数，再计算 `sigmoid(score(A)-score(B))`。不对特征差直接运行树模型。

该入口只加载权重，不进行训练；已有特征可按原样本、回复和独立轮次复用。运行支持本身不授予来源合格或晋级资格：历史专项比较仍为诊断记录，候选进入正式实验前仍须通过学习来源核验，不能通过新增模型文件或重登记绕过验收。

来源核验先重建原始训练、参考例子及特征请求，再按冻结的 GBDT 配方在内存中复现全部树权重。此核验不请求大模型、不改变已保存模型、不读取评测答案。候选须绑定 `scorer_source.json`、训练矩阵清单和权重凭证，并保持原有特征配置、材料及学习时间边界；旧比较记录不会因此自动获得采用资格。

混合对照或纯 LR/GBDT 对照与纯 LR/GBDT 候选可通过 `create_judge_eval_experiment(..., saved_draw_manifest=...)` 复用已保存的开发观察。观察来源不必是当前对照版本；双方使用各自冻结判别器对相同特征重评分。清单须绑定完整开发包、原观察来源配置与资产、双方一致的特征请求配置、每题每轮的原始请求证据，以及所有证据文件和缓存条目的内容哈希。运行器在已登记实验内重新评分、写入逐题结果并核验完成；不导入历史汇总或改写其采用标记。原记录后续步骤失败，不影响其中已成功且来源核验通过的步骤。

该入口只用于开发轮。初测产生分歧时，仍读取两轮独立补验；缺失轮次直接拒绝，不能用初测代替，也不会自动请求大模型。样本、模型配置、生成回复、证据或轮次发生变化均拒绝复用。固定轮仍通过既定封存、分配和独立验收流程执行。

### GBDT 与 LR 分数融合

```bash
python scripts/evaluate_judge.py --instance demo fuse --gbdt GBDT_ID --lr LR_ID \
  --data DATA_ID --change "固定 80% GBDT 与 20% LR 分数融合"
```

此命令只创建冻结候选，不请求大模型、不改生产指针。两个父版本须来自同一份可重建的训练、特征及参考材料；各自原始分数以完整训练集的配对分差 RMS 归一化，再按 0.8/0.2 融合。两个回复分别过模型后才求分差，评分为 `sigmoid(score(A)-score(B))`。权重固定，开发和固定评测不参与尺度估计。

新候选仍通过普通分支提交、开发补验、固定准入和正式采用流程；开发可使用同一份 `--saved-draw-manifest`，不会重新抽特征或用初测替代独立补验。来源保护自动重建父模型及训练尺度，绑定父版本全部学习证据并检测运行中变更。

## 查看、取消与恢复

```bash
python scripts/iterate_branches.py --instance demo status
python scripts/iterate_branches.py --instance demo cancel --kind training --job study-a
python scripts/iterate_branches.py --instance demo retry --kind training --job study-a
```

`kind` 可以是 `training`、`pack` 或 `experiment`。重试只重置调度重试额度和取消标记，不改样本、规格、已成功断点或固定题绑定；固定题可重复使用，不存在已消耗批次。之后运行调度器，由它选择原代码快照。直接创建的回复包和实验也可以通过这个重试入口交给调度器。

普通 Judge 比较可先通过认证的归档执行器，仅使用精确匹配的请求缓存续跑已有实验：

```bash
python scripts/evaluate_judge.py --instance demo resume \
  --experiment <已有实验ID> --cache-only --workers 4
```

该入口不创建实验、不发送模型请求、不修改指针；缓存仍按原请求身份、分区和轮次核验。完整配对结果由原结果写入器保存，缺少任一侧请求的题目保持待完成，不写失败票或形成不完整结论。`cache_only_runs/` 保存本次逐题缓存报告；每侧的缺口是首个未命中的请求，不代表该题全部后续调用数。

| 状态或原因 | 处理 |
| --- | --- |
| `waiting_retry` | 调度器会按重试间隔重新启动 |
| `retry_exhausted` | 查 scheduler.log/任务错误，修复后显式 retry |
| `runtime_unavailable` | 恢复原解释器、依赖及完整快照；不重新签名旧结果 |
| `feature_environment_unavailable` | 特征抽取权限或 Codex app-server 初始化权限失败；停止派发、保存在途结果并进入 `needs_attention`，修复执行环境后显式 retry 原任务，不刷逐题重试 |
| `legacy_runtime_not_frozen` | 使用旧执行器处理旧任务，或创建新任务 |
| `request_budget_exhausted`、`cost_budget_exhausted` | 检查实例额度和已消耗记录，调整后显式 retry |
| `deadline_reached`、`cancelled` | 按需要调整截止时间或解除取消，再 retry |
| 历史 `acceptance_exhausted` | 旧版限制已取消；沿用原固定题恢复任务，不因此取新题或升级 data |
| `conflict`、`blocked`、`baseline_review` | 检查候选、当前基线及来源条件，由人决定下一方案 |

资源策略参考 [额度模板](../examples/resource-policy.template.json)。失败请求仍消耗额度；缓存命中不新增传输调用，但仍检查取消和截止时间。成本单位是保守预留，不是服务商实付账单。取消的实际生效时间受在途外部调用影响；运行中的调度器可以停止自己持有且身份匹配的任务进程组。

Wiki 原批次可用 `scripts/batch_wiki.py run --output instances/demo/background/wiki-batch --skip-incomplete --max-jobs 4 --object-workers 4` 先推进尚未执行或中断的对象，避免已知语义失败反复占满时间片。人物生成、补充批次和 `revise` 修订批次均支持该选项；保留失败项的错误、尝试次数和覆盖缺口，不将其计为完成，也不改变冻结输入、来源检查或完成产物校验。默认仍会重试未完成项，修复失败原因后可去掉该选项续跑。

人物批次可重复指定 `run --job-id <对象任务ID>`，只续补已确认恢复条件的对象；例如旧客户端超时上限确为 360 秒时，可结合 `--request-timeout-seconds 900` 定向续补，而不重跑其他条件未变的失败项。空或未知任务选择拒绝运行；选择与已有重试筛选取交集，不绕过传输诊断、纠错范围或完成检查。未选缺口及全部原请求预算保留，已完成正文仍核验复用；进度和 `status` 的 `selected_jobs` 记录范围。仅支持人物批次，不据此把缺少完整诊断的旧超时认定为纯传输失败。

人物批次在传输条件恢复或诊断识别修正后，可用 `run --retry-transport-only` 只续补错误全部包含完整传输诊断、且对象阶段记录与批次失败记录一致的未完成项；语义、超时但无完整诊断或未知失败仍保留缺口。已知阶段的截断摘要仅在同对象 `failures/` 中有唯一完整原错误、摘要逐字匹配其末尾、请求键和尝试次数与文件名一致、且同请求历史从首次到最新尝试连续完整、全部是无输出的完整传输失败时恢复诊断；缺失、歧义、矛盾或混合格式错误均拒绝。`status` 显示恢复记录和数量，核对过程不修改历史证据或格式预算。该选项与 `--skip-incomplete` 互斥，不支持补充批次。旧版执行失败包装中的末尾诊断须与包装退出码一致才可恢复格式预算；真实输出和未知记录仍保留原预算。成功缓存继续重验复用，已完成正文不重新请求，模型及来源标准不变。

若只确认某类传输条件恢复，可附加 `--retry-transport-signal rate_limit`（可重复）。每项失败必须有非空终端信号且全部属于指定列表；stderr 中的辅助诊断不代替终端信号。未确认恢复的断流、混合信号和语义缺口不续跑。历史包装仅兼容完整末尾诊断：退出码标题紧接单换行诊断，或 stderr 后双换行诊断；无法通过完整记录核对的截断、退出码不一致、附加语义文本仍拒绝。

Wiki 传输遇到明确的限流、认证、权限、模型不可用或服务端错误时，共享保护会停止接收新对象和发送后续请求，等待已接纳的任务保存结果。人物、群/话题补充和旧修订批次保存为 `stage=blocked`，清空 PID 并记录安全诊断；在途已成功正文保留，未接纳对象维持待处理，不把服务中断当作语义失败反复重试。传输失败不消耗格式纠错预算，也不进入模型纠错反馈；恢复时先零请求复用合格缓存和已完成正文，冻结输入及归属校验不变。

客户端 `subprocess.TimeoutExpired` 同样保存为结构化传输失败：`failure_kind=subprocess_timeout` 和 `timeout_seconds` 记录本地截止，`exit_code=124` 配合 `exit_code_source=client_timeout` 是适配器的超时分类码，不是远端返回的退出码。无远端终端事件时 `terminal_signals` 仍为空，不把本地截止伪装成服务端超时或恢复证据；部分输出只抽取安全诊断，不保存命令、原文或密钥。新超时不扣格式纠错预算，已有格式失败的已用次数不重置；历史非结构化超时记录不据文本追溯改写或恢复预算。此修正不自动续跑，不改变超时参数、模型或并行配置。

外部服务的恢复须覆盖原模型、原服务商与既有生产负载；短公共探针成功不等于长请求或生产并行已恢复，目录查询超时也不能单独确定额度、认证或并发方面的原因。条件未变时不原样续跑或反复探测，不自行换模型、降低归属标准或改为串行。确认限制解除后显式沿用原批次及原并行参数恢复，例如 `run --workers 2 --object-workers 4`；本地保护回归通过仅证明断点保存与恢复机制，不代表外部服务可用。

`scripts/batch_wiki.py status --output instances/demo/background/wiki-batch` 会分别显示每个在跑对象的基础抽取与复读进度，以及提及窗口的 `mention_completed/mention_batches` 和 `mention_reread_completed/mention_batches`。基础抽取完成不代表提及阶段或人物正文完成；进程锁释放后，保存的在跑对象仍按中断显示，不将旧进度误报为活跃任务。

`status` 的 `failure_evidence_summary` 和未完成对象的 `failure_evidence` 进一步区分输出未通过检查、客户端失败证据和无法唯一定位的请求。`output_rejected` 只表示已有输出未通过格式或引用检查，不等同于事实错误。诊断会按既有截断长度核对失败历史；旧记录缺失请求摘要时仅允许从严格匹配的文件名定位，歧义或损坏记录保留未知。该只读诊断不请求模型、不改写历史、不恢复纠错预算，也不放宽传输续跑资格。`cache_file_present` 仅表示所匹配请求的局部缓存文件存在，不证明内容合格、对象已完成或可交付；未匹配请求和其他成功片段不计入该字段。

人物 Wiki 批次的新启动执行器使用共享选材索引 `wiki_source_offsets_and_mention_hits_v1`，不降低对象或模型请求并发。原始 JSONL 只在冷构建时统一扫描两次：一次保存定位与聊天顺序，一次预计算名字命中；索引不保存聊天正文，运行时只水合选中的原始片段，每个读连接的 SQLite 页缓存限制为 2 MiB。索引按来源完整哈希、导出账号、名字词表与适配器/原选材代码摘要绑定，复用时核验索引字节，损坏或来源变更拒绝运行。`source_selection_runtime.json` 独立记录准备进度、索引复用和耗时；冻结生成文件、输入 manifest、片段排序、行号/哈希与精确请求缓存身份不变。既有进程不会热更新，需要沿用原批次续跑；已完成对象不重跑。

人物批次可用 `run --workers 2 --object-workers 4 --request-workers 8` 把原先固定分给对象的 4×2 请求槽位改成共享总额度 8：各对象阶段最多使用 8 个线程，实际同时调用客户端不超过 8 个；对象收尾时闲置的额度可供长对象使用。不设置 `--request-workers` 时保留原调度。该选项不改变模型、提示词、回读及来源校验，也不改变请求缓存身份或冻结 manifest；运行额度记录在进度和 `status` 的 `request_workers`、`stage_workers` 中。已有进程不会热更新，应停止接收新对象、等待在途对象保存后，用同批次续跑。当前仅支持人物批次；此项优化减少额度闲置，不保证服务等待减少或端到端倍速。

人物批次续跑可增加 `--request-timeout-seconds 900 --profile-requests`，将本次客户端请求上限设为 15 分钟，并在批次的 `request-profile.jsonl` 中记录共享请求槽排队与客户端调用时间。超时不含槽位排队，不是对象总时限；延长上限减少过早中断，但卡住的请求也可能占槽更久。不设置时沿用冻结配置；覆盖只传给运行时客户端，不修改原 manifest、模型、提示词或成功请求缓存身份，`status` 显示生效的 `effective_request_timeout_seconds` 和 `profile_run_id`。切换前仍须等待旧进程在途对象保存，不能热改旧进程。

用 `scripts/batch_wiki.py profile --output instances/demo/background/wiki-batch` 汇总所有已记录请求，或加 `--run-id <profile_run_id>` 只看一次运行；此入口不调用模型。按阶段和对象（`by_job`）分别报告成功、失败、排队和客户端调用耗时，每个对象也包含分阶段汇总。调用时间可能包含全局缓存命中与传输等待，不能直接称为远端推理耗时或 CPU profile。成功的 Wiki 局部缓存复用发生在客户端之前，不进入请求计时；在途请求尚未落记录，累计调用时间在并行下也不等于端到端耗时。`wall_span_seconds` 仅为已记录请求的观察窗口，不是对象完整生成耗时。记录不含提示词、正文、账号或异常全文。

人物批次可用 `run --cached-only --object-workers 4 --workers 8` 离线复核历史输出：不构造传输客户端、不探测服务、不发出模型请求，只读取同模型、提示词和 schema 精确匹配的旧结果。仍由原流水线执行全部格式、引用、归属和属性检查；失败历史、原输入及请求预算不改写。合格片段可以进入成功缓存，但只有完整流水线通过并写出正文才增加完成数，局部恢复不算交付。`cached_recovery.json` 绑定来源文件、原请求记录、缓存和运行实现；条件未变时复用复核结论，不反复运行失败项。缺少合格旧输出时保留原诊断和缺口，不回退到在线请求。该选项不能与在线请求额度、超时、计时或重试筛选选项混用。

缓存放在批次父目录的 `.cache/wiki-selection`，同目录批次和并发对象共用；不向只读封存的数据目录写入。用 `scripts/check.py wiki-selection --batch instances/demo/background/wiki-batch --jobs 1` 离线逐字段比较原选材与索引选材，记录冷/热准备和选材耗时，不调用模型、不改冻结任务或结论，也不覆盖运行适配凭据。它会读取全量原来源作参照；不能将选材阶段提速直接当作端到端生成提速。

人物补缺反复出现 `entity_account_without_source_anchor` 时，停止原批次接收新对象并等待在途对象保存后，可用 `scripts/batch_wiki.py prepare-continuation --source instances/demo/background/wiki-batch --output instances/demo/background/wiki-continued --structured-contract structured_source_v2` 显式创建续批；原批次持锁时拒绝迁移，不修改其冻结清单。新契约明确 E0/E1 可省略，并提供按原始发送账号生成的作者行号索引：账号存在的锚点不能证明事实归属，转发不充当直接自述。来源与称呼校验不放宽；只有校验不合格的结构化请求使用新提示，合格旧结果零请求复用，上游精确缓存及失败预算完整保留。此选项仅支持登记过完整实现快照的旧人物批次，不支持补充批次、重复升级或拼接快照。

续批沿用 `run --workers 2 --object-workers 4 --attempts 1` 等原并行参数，并用 `catalog --batch instances/demo/background/wiki-continued --output instances/demo/background/wiki-delivery --follow` 更新可读目录。正文完成数、可靠归属数与人物/群/话题的覆盖缺口分别报告；已完成正文只复用、不重新生成，不把本次补缺或人物批次结束当成全部 Wiki 完成。

目录持续刷新时，已核对材料和已写出的对象正文使用进程内缓存。对象元数据、成员状态、归属依据、合入来源或输出文件变化／缺失时重新检查或构造；未变对象不重复合并、渲染 XML 或读写正文。对象缓存仅保存摘要和文件变更指纹，不驻留大段正文；冷启动仍执行完整核对，不把磁盘上的旧目录当作新的校验凭据，也不改变身份待核实内容的单列规则。跟随目录仅在批次锁已释放、最新进度与本次目录快照一致时退出；生成启动核验期间仍持锁，或冷核对期间进度已变化时继续刷新，避免误读启动前状态而漏收新正文。

续跑导出离线卡片时，按单条事实与新增身份的 JSON 字符长度累计分包，保持既有分包边界及输出字节，不再为每条事实重复序列化增长中的整张卡片。卡片、来源侧车和清单内容未变时不改写文件，避免无变化的导出反复失效目录缓存或与目录核对产生文件变更冲突；来源、分包参数或输出变化／缺失时仍重新构造并修复，不增加磁盘信任凭据。

冻结实验按时间片续跑时，可在 `src/iteration/pack_transport.py --kind experiment --time-slice-seconds 900` 的原命令上加 `--unattempted-first`：只把未尝试题排在历史失败重试前面，保留原题号、全部待办及失败记录。未尝试题推进完后仍会重试失败题；成功题仍由原执行器跳过，最终失败率、补验和准入条件不变。该选项不能用于没有时间片的执行或其他任务类型，调度选择记录在 `transport_overrides` 中。

人物 Wiki 的已知连接缺口经明确授权后，可在原批次运行 `run --attempts 1 --job-id <对象ID> --connection-retry-seconds 60`（多篇重复 `--job-id`）。启动时逐项要求完整且一致的纯连接失败证据；已使用单次客户端恢复机会的对象仍须属于原许可范围，不重新领取机会、不改封存清单或失败预算。运行中仅对断流和客户端超时按间隔重发同一请求，等待不占共享请求槽；成功缓存及格式、引用、身份归属检查原样复用。`connection-retry.jsonl` 追加请求摘要、诊断和重试记录，`status` 显示等待项与下次自动重试时间，不记录提示词或原文。鉴权、权限、额度、服务阻断、未知错误及内容不合格仍按原规则停止；不清除服务阻断状态，也不自动增加内容纠错预算。默认不启用，不能与其他重试筛选或离线恢复模式混用。

### Judge 身份特征迭代复盘与防复发（2026-10-09）

本轮问题不是身份特征必须引入复杂判定链，而是旧配置继承、展示与执行分离、环境错误分类及断点序列化边界没有得到同等约束。当前身份改进固定为**一次大模型联合抽特征 → 一个 GBDT 预测概率**；历史混合架构的说明和可运行归档不代表新候选可以重新使用初判或规则改判。

开始或恢复前，先对齐真人原始指令、当前候选的冻结配置与实际执行路径；旧报告、历史版本和转述仅作为核查证据，不能替代新的架构变更授权。若三者不一致，先查清差异，不用“继承旧版本”或“只是展示问题”直接解释所有偏离。

| 失败经验与根因 | 固化防护与回归 | 仍需遵守的操作边界 |
| --- | --- | --- |
| 从旧配置继承初判、阈值或规则改判，偏离“身份混淆只作为特征” | `src/judge/identity_features.py::require_policy` 拒绝初判配置、额外改判及旧特征重放；`tests/judge/test_identity_features.py` 覆盖单次联合请求、单一 GBDT 及违规配置 | 身份状态进入特征向量，理由和归属分析仅供审阅；不得靠强制概率或额外层处理失败题 |
| 工厂只检查 feature_channel 是否存在，硬编码 v1 执行器，导致 v2 被误派 | `src/judge/identity_channels.py::runtime_class` 按冻结通道严格分流；工厂回归覆盖 v1/v2 实际构建、单抽取单GBDT、未知或空通道及模式冲突拒绝 | 不改冻结通道资产或旧 runtime；零题启动错误保留原记录，修复后以同候选、同包创建新执行记录，不重训或重生成 |
| 流程图只按 mode 套旧模板，忽略冻结的 decision_policy，显示并非实际执行链 | `src/dashboard/report.py` 按版本配置分支展示；`tests/dashboard/test_version_view.py::test_judge_version_page_shows_frozen_feature_only_pipeline` 禁止纯小模型版本显示初判和改判阈值 | 图不是调用追踪；报告以版本冻结配置、运行代码和 trace 交叉核实，不凭图推断实验已执行 |
| 内存 tuple 写入 JSON 后变 list，恢复拿原内存结构直接比较导致误拒绝 | `src/iteration/identity_training_evidence.py` 统一 JSON 规范化；`tests/iteration/test_identity_training.py::test_reconstruction_matches_real_training_rows_json` 覆盖真实训练行写盘和重建 | 不通过修改历史输入、跳过来源验证或重建评测包来消除序列化差异 |
| 本机权限失败被当作逐题模型失败，遍历题单并进入多轮重试 | `src/iteration/training_operations.py` 窄范围识别 PermissionError 及 Codex app-server 初始化权限错误，保存失败 trace/尝试历史，停止补充队列并落盘已在途结果；`training.py` 标记 needs_attention，调度器不自动重试；身份训练回归覆盖停止、在途成功和只补缺口 | PATH 别名警告、一般超时、连接错误和非法模型输出不冒充此类环境故障；未经授权不自动提权、换模型或变更冻结配置 |
| 模型引用候选回复、名册、记忆或不存在的消息作为证据 | `identity_features.py::parse_response` 只接受题内原始消息 ref，有结论的身份状态必须有有效证据；`tests/judge/test_identity_features.py` 覆盖非法 ref 和无证据断言 | 不放宽证据要求、不因输出错误重建数据；保留失败，计入覆盖缺口和失败损耗 |
| 恢复运行、阶段成功或开发领先被误当作完整实验通过 | 训练入口要求完整有效特征才能拟合；来源和晋级仍走已有保护；`tests/iteration/test_identity_training.py` 覆盖候选断点及生产指针不变 | 分开报告训练来源与正式比较条件，列出未完成题、真人误判和整轮耗时；阶段均值不能代替整体提速或正式采用结论 |

恢复顺序：先只读核实生产指针、任务状态、进程身份、冻结比较条件及已保存结果；修复实际失败原因后，显式恢复同一任务，只补失败或缺失项。已有有效结果及未变化的核验结论直接复用，不重新 submit、不另建候选、不重生成评测包，不重复推全。

代码防护随任务的运行快照冻结。新增防护不能热更新正在运行或历史任务，不能覆盖归档来伪装旧任务已受新防护保护；旧快照遇到同类环境故障仍须按以上纪律停止并恢复。授权提权、是否更换模型和是否正式采用不能由错误分类或页面代码自动替用户决定。

回归统一通过 `scripts/check.py code --tests tests/iteration/test_identity_training.py tests/judge/test_identity_features.py` 执行；显示防护的未变化有效证据可复用。修改防护不改变模型、题单、材料身份、证据标准或采用门槛。

### 先用已有错例诊断身份特征

```bash
.venv/bin/python scripts/evaluate_judge.py --instance <实例> identity-features \
  --experiment instances/<实例>/experiments/<已有实验> --judge <原特征模型版本> \
  --case <case_id> --case <另一case_id> --output instances/<实例>/analysis/<诊断批次> \
  --channel identity_joint_v2 --workers 2 --attempts 3
```

固定入口复用原实录的回复与 A/B 盲映射，沿用指定 Judge 的 `feature_llm`，一次联合抽取基础特征与细化身份特征；不重新生成、不预测概率、不训练、不改版本指针。新通道分别编码经历与承诺归属、回应角色、立场、同主体同属性同时间的事实、断言范围和信息覆盖。回应角色先记录原命题和回复命题的主体，不混淆话语接收者与被评价者，也不把正常分享或回答后转问当作角色错位。无法核实编码为未知或信息不足，不据此标记错误；理由、角色比较及事实比较只供审阅，不进入评分向量。

原答案来源、旧特征和错例分析不传给抽取模型；提示词使用通用定义，不写入具体错例答案。题内引用与结构只由本地契约检查，不追加模型初判或审核。抽取异常按累计上限重试，权限、Codex 配置初始化退出或冻结条件异常停止提交；环境恢复后用原目录续跑，环境故障不占内容抽取重试额度，但原尝试及全部耗时损耗仍保留。成功结果、真实请求 trace、重试损耗和每次运行壁钟保存在同一批次，同条件续跑复用成功项，条件变化拒绝混用。

`report.json` 与 `report.md` 自动分列旧、新抽取及来源映射。错例用于诊断语义和误伤风险，不能回灌训练、补写标签或据此宣称正式识别率提高；正式收益仍需独立的完整比较。相关回归通过 `scripts/check.py code --tests tests/judge/test_identity_features.py tests/judge/test_identity_refined_features.py tests/judge/test_identity_inspection.py` 执行。

### 细化身份特征的正式比较

细化通道沿用既有训练入口，计划只包含 `kind`、`source_study`、`source_arm` 和 `change`。`identity_feature_gbdt_v1` 对应原联合通道；`identity_feature_gbdt_v2` 对应 `identity_joint_v2`。通道由冻结计划显式确定，不允许未知通道或退回旧通道。来源必须是已认证的历史训练分支，全量复用其训练生成回复，不能用诊断或评测题拟合。

```bash
.venv/bin/python scripts/iterate_branches.py --instance <实例> train \
  --name <训练名称> --plan instances/<实例>/analysis/<计划>.json
.venv/bin/python scripts/iterate_branches.py --instance <实例> worker \
  --kind training --job <训练名称> --workers 2
.venv/bin/python scripts/evaluate_judge.py --instance <实例> compare \
  --pack <原冻结开发包> --candidate <训练产生的版本> --against-production \
  --change "细化身份特征正式比较" --workers 2
```

正常拒绝、纠正或结束话题不等于主体挪用；原文支持必须匹配具体程度和时点，宽泛领域经历不证明具体个人主张。信息不足仍为未知，不以规则改判概率。新通道改变了抽取条件，因此创建新训练快照并抽取新特征；原生成回复和同条件基线结果照常复用，旧训练和诊断记录不覆盖。训练固定拟合一个 GBDT，不增设初判或额外审核。训练完成只产生候选，不更新生产指针；正式效果、真人误判、群聊/私聊和完整耗时由统一实验指标汇报，诊断均时不代表整轮提速。

相关训练回归通过 `scripts/check.py code --tests tests/iteration/test_identity_training.py tests/judge/test_identity_refined_features.py` 执行。断点续跑仍用原任务，只补缺失或失败特征，不再次提交计划。

### 已存正式结果的离线群聊诊断

```bash
.venv/bin/python scripts/evaluate_judge.py --instance <实例> identity-report \
  --experiment <已完成实验ID> --output instances/<实例>/analysis/<报告目录> --attribution
```

仅读取单票正式比较的最终成功记录、两侧实录与候选冻结资产；不重新抽取、不请求模型、不重跑评测、不训练、不更新采用状态。按群聊/私聊与改善/退步/共同正确/共同错误分别统计，按原始盲映射对齐真人和生成回复，不把预测选项当真实来源。重复特征事件合并，缺失或冲突实录显式列为证据缺口，不当作零风险；信息不足不是事实错误。

`--attribution` 只读冻结 GBDT，逐题核对重建概率与已存概率及 TreeSHAP 加和；不一致不采信该题归因。贡献解释的是候选分数，不是因果消融，也不能推断删特征后的收益。基础抽取与权重同时改变，正式配对结果不能独立证明新增身份特征的因果影响。报告列出正文、引用、两侧基础抽取变化及分数贡献，写入源实验和冻结 Judge 之外的目录。回归走 `scripts/check.py code --tests tests/judge/test_identity_report.py`。

同项改动的上轮候选对照不能替代与现用 base 的直接比较。若同一冻结包已有 base 的 baseline 侧结果，可离线逐题对齐：

```bash
.venv/bin/python scripts/evaluate_judge.py --instance <实例> saved-comparison \
  --baseline-experiment <保存base基线侧的实验ID> --experiment <保存候选侧的实验ID> \
  --output instances/<实例>/analysis/<报告目录>
```

只复用原侧的单票最终记录，要求数据、冻结包 SHA 和协议一致，并核对原题、上下文、真人/生成回复与盲映射。报告列明失败、缺失及冲突，不相加历轮净胜、不写回实验、不重新请求或拟合。单项改动收益与相对 base 的整体表现分别汇报；跨实验已存票仍可能含抽取波动，不冒充固定验收或自动采用依据。回归走 `scripts/check.py code --tests tests/judge/test_saved_comparison.py`。

## 维护与发布

### 统一实验指标

已完成开发实验可用 `scripts/check.py --output REPORT.json experiment --instance demo --exp EXPERIMENT --gate evidence` 只读核验原始证据。该模式先认证实验绑定的归档执行器，再在隔离进程中执行其原始学习来源、材料、样本和逐题完成检查；解释器与依赖仍须匹配，所有模型请求入口禁用，缺失或变化的证据直接拒绝，不自动重跑。`--selected-proposal PROPOSAL.json` 可额外确认联合特征候选来自所选训练方案。证据有效但净胜为负时，证据检查可以通过，冻结协议的开发决定仍单独显示；不更新指针，也不替代 `development` / `fixed-entry` 或正式采用保护。

隔离进程继承显式环境变量及 `DH_ENV_FILE`（默认项目 `.env`）的连接配置，以保留已存请求的端点身份；显式环境变量优先，不改变父进程环境。实例和门槛配置始终由已认证归档覆盖，不能用当前 `.env` 的设置替换冻结条件。连接初始化不允许模型请求。

若完整归档核验在原生模型加载时崩溃，可在同一入口加 `--native-preflight`，只诊断已绑定的两侧 GBDT 加载与合成预测（60 秒超时）。该模式先认证归档和依赖环境，并导入归档证据模块，但不执行来源重建、前置拟合或原始证据门；禁止模型请求，不重跑评测。加载前记录侧别、版本和资产哈希，返回 `evidence_passed=false`，不输出实验指标或淘汰结论；诊断通过不证明完整核验环境稳定，也不证明来源与比较公平。它不能与 `--selected-proposal`、`--metrics-report` 或 `--reply-model-report` 组合，正式证据仍需单独核验。

使用 `scripts/check.py --output REPORT.json experiment --instance demo --exp EXPERIMENT --metrics-report`，在既有完成和证据检查后附加 `experiment_metrics`。统计统一位于 `src/iteration/metrics.py`，支持生成器和 Judge 比较；仅读冻结题单、最终记录与 trace，不调用模型、不重跑题目、不改版本指针或晋级门槛。固定实验只核验完成，不冒充开发晋级。开发结论未通过时仍可输出统计，但整体检查保持失败。

`cohorts.all/group/private` 分别给出识别数、识别率、净胜、失败率和题单覆盖；识别率分母为成功配对数，失败和未完成题单列。生成器指标是“生成回复被识别为 AI”，越低越好；Judge 指标是“正确识别真人与 AI”，越高越好，两者不可混称准确率。`per_case` 保存逐题两侧的阶段耗时与证据缺口，不包含回复或提示正文。

逐题 Gen/Judge 延迟只统计最终成功题的初测阶段：先题内聚合，再计算跨题均值、P50、P95，并列出样本数、缺失数和覆盖率。

- `current_wall_ms`：本次完整生成或判定阶段的端到端耗时，包括本地处理及响应缓存查询，不含实验启动准备。
- `pre_response_cache_wall_ms`：未命中框架响应缓存的完整阶段耗时；全阶段命中时追溯原始 trace。若仅部分请求命中缓存，无法还原没有缓存时的完整阶段，标为缺失，不用 API 时间相加冒充端到端。此口径不排除模型服务商自己的 prompt cache。
- `model_attempt_ms`：每题该阶段可追溯的模型请求尝试耗时合计，包括失败尝试；不是平均单请求耗时，也不是端到端时间。当前调用与历史调用分别计数，历史不同服务时段不能直接证明提速。

Judge 实验复用冻结生成回复，Gen 延迟记为 `not_executed`，不是 0ms。成功题延迟可能有幸存者偏差；完整运行跨度、重试和失败请求累计损耗另看 `run_window_speed`，补验与初测分开。缺少 trace 或耗时的历史实验只报告已有覆盖，不为了补指标重跑。

`run_window_speed.totals` 汇总全部有记录的正式运行窗口：`elapsed_span_ms` 是首次记录启动至最后记录更新的跨度，`recorded_active_time_ms` 是窗口区间并集，重叠时间只计一次；`uncovered_time_ms` 仅表示没有进程 profile 覆盖的时间，不能自动认定为停机或空闲。`real_calls.attempt_time` 汇总成功和失败尝试的请求占用时间，含未归属窗口的真实调用，不导入缓存历史，不给缺失耗时或未结束请求补零；它不是墙钟损失。`retained_final_records` 是当前仍保留的最终结果，后续续跑会替换旧失败，不能据此还原每窗曾写入的全部结果。运行未结束或时间证据有缺口时，这些数值只代表已记录部分，不宣称完整耗时或整体提速。

### 生成连接诊断与定向直连

`scripts/check.py llm-transport --instance demo --exp EXPERIMENT --route both` 按原实验的冻结模型配置检查 HTTPS 可达性，不读取实验题目、不带密钥发送 HEAD、不写实验状态。`--live` 另对每个唯一模型和路径发送一次公共 JSON 探针，沿用原模型、温度、token 上限及超时，不走缓存、不重试；它验证 POST 连接，不是正式速度或质量结果。报告只含连接分类、模型和耗时，不记录密钥、提示正文或回复。HTTP 可达不等于生成请求已修复，公共短请求也不能证明长请求稳定。

生成连接受本机代理影响时，可在原调度命令前显式设置 `DH_LLM_DIRECT_HOSTS=api.example.com`。仅认证后的新代生成比较 worker 会在自身进程内为列出的生成 endpoint 合并 `NO_PROXY/no_proxy`，退出或异常均恢复；不修改系统代理、`.env`、归档字节、请求内容、缓存身份或冻结超时。其他域名沿用原代理配置，旧代 worker 拒绝此选项。进入实验执行器前只做一次无密钥 HEAD 预检，失败即停止，不自行循环恢复；直连配置、代码摘要、冻结比较和预检记录在实验的 `generation_transport_overrides/`。预检通过后仍须续跑原实验并核验完整结果；有效断点照常复用，最终失败率门槛不变。

修改框架前保留可恢复版本，避免改动旧任务绑定的文件。运行快照能保存执行代码，环境仍需要维护；不要把安装最新版依赖当作旧任务恢复方案。

本地启用 `git config core.hooksPath .githooks`，CI 再执行公开边界、文档和回归检查。新增公开文件须逐项进入 `public-files.json`。检查器覆盖常见秘密、个人路径、私有依赖和 Git 历史，不能认证任意自然语言内容适合公开。含私有历史的原仓库不能通过删除当前文件就直接公开。

本框架没有规定开源许可证；真正发布前由所有者决定许可证和目标仓库。
