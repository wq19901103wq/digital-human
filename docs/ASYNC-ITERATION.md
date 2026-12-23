# 多分支异步迭代

每个方向有自己的候选与评测进度。配置、提示词与冻结的模型资产都可以成为实验改动。
新分支默认交付开发结果。各阶段开关集中在[共同 SOP](SOP.md#evaluation-only)。采用后的全量版本由
`instances/<实例>/pointers.json` 的 production 指针记录。

以下是历史调度示例，启用了冒烟、固定验收和自动采用。两个 worker 并行，首次采用后其余分支基于新全量重评。

```text
全量 P0 ───── 实验 A：冒烟 → 开发 → 固定通过 ───── 全量 P1
       └──── 实验 B：基于 P0 运行                  │
                  保留旧结果，重放 B 的改动 ──────┘
                              ↓
                  B 基于 P1：冒烟 → 开发 → 固定 → P2
```

## 提交和启用

以下命令在仓库根目录执行。`python` 使用已安装项目依赖的 Python 环境。
提交示例用于说明接口。调度并发按本轮已授权参数传入。

```bash
# 两个独立生成器方向；提交只冻结提案，不调用模型、不推全。
python scripts/iterate_branches.py --instance example-agent submit \
  --name gen-model --kind gen --change '验证候选模型对生成器识别率的影响' \
  --overrides '{"llm":{"model":"<候选模型>"}}'

python scripts/iterate_branches.py --instance example-agent submit \
  --name gen-budget --kind gen --change '验证示例字符预算的影响' \
  --overrides '{"shots_char_budget":12000}'

# Judge 开发需要生产生成器生成的开发包。
python scripts/iterate_branches.py --instance example-agent submit \
  --name judge-model --kind judge --change '验证候选 Judge 的识别增益' \
  --overrides '{"llm":{"model":"<候选模型>"}}' \
  --development-pack '<pack-calibration-ID>'

# 只读查看；生产版本、分支轮次、调度任务都在输出中。
python scripts/iterate_branches.py --instance example-agent status

# 限定一个分支，连续推进到该分支的停止点。
python scripts/iterate_branches.py --instance example-agent run \
  --branch gen-model --workers '<每任务题目并发>' --max-attempts '<调度尝试上限>'
```

`--candidate g-XXXX` 或 `--candidate j-XXXX` 可替代 `--overrides`，提交已有不可变版本，
用于提示词、场景或 Judge 模型权重资产变化。候选应基于当前全量准备，提交时冻结其相对全量的差异。
给已有分支名再次 `submit` 会创建新提案，旧实验保留；解决冲突也用这种方式。
分支名最长 80 字符，只能包含字母、数字、下划线和连字符，首字符为字母或数字。

`--max-experiments` 限制本实例同时执行的实验/生成包任务总数，也计入旧入口的在途任务。
`--workers` 控制每个任务同时处理的题数。当前生成器 A/B 先依次生成同题的基线稿和候选稿。
单次判定协议下，两份稿可并行评分。实际在途请求数还取决于缓存、服务耗时与请求间隔。
不同生成器分支也可以同时运行。入口默认值由 [`scripts/iterate_branches.py`](../scripts/iterate_branches.py) 定义。
`run --once --wait` 推进一次并等待本次启动的子进程。未限定分支的 `run` 持续调度本实例的可运行任务。

独立 worker 默认按 `DH_WORKER_MIN_REQUEST_INTERVAL_SECONDS` 对所有实际请求统一限速，未设置时不额外等待。
当 ChatClient 和 Codex CLI 使用独立服务配额时，可另设 `DH_WORKER_LLM_MIN_REQUEST_INTERVAL_SECONDS`，
让 ChatClient 单独按该间隔发起请求，Codex CLI 继续使用原间隔。两个值均为正数，单位为秒。
两路共享请求总预算、实例并发上限和截止时间，重试计入预算，缓存命中不占用间隔。
只在目标调度进程的环境中设置，下一次启动的 worker 生效。撤销第二个变量即可回到统一限速。

使用服务恢复和请求间隔的实验可按需设置 `DH_WORKER_RETRY_SINGLE_429=1`。每个 worker 进程首次收到
单纯的 HTTP 429 时，对该请求通道暂停派发 60 秒，在原进程内按相同输入重试一次。重试计入原预算，
不改变已在途的请求。再次限流、明确额度耗尽、认证错误或其他服务故障仍走原停派流程。
不设置时维持首次限流即停派。需要生成独立运行时同时设置上面的 ChatClient 间隔。

反复遇到间歇性限流时，可在设置上述两个独立间隔后使用 `DH_WORKER_ADAPTIVE_429=1` 代替单次冷却。
每个实验 worker 最多冷却三次，依次为 60、120、180 秒。每次将当前 Judge 发起间隔加倍，最多调至
60 秒，原间隔更长时不缩短。只有原请求重试成功后才允许再次冷却，期间再次限流仍会停派。
每连续完成 10 次成功的 Judge 实际请求，将当前发起间隔缩短 20%，最低调至 6 秒。
缓存命中和生成请求不计入。评分请求失败后重新计数，冷却前发出、冷却后才返回的请求不计入新一轮。
若请求明确只返回 HTTP 429，且标准错误仅附带模型目录刷新超时警告，仍按限流处理。请求本身超时不适用。
每个请求只重试一次，原预算、调度退避上限和生成间隔不变。`worker_budgets` 中的 `judge_speedups`
和 `judge_backoffs` 分别记录提速与降速。下一时间片从配置间隔重新开始，撤销此变量即可退出自适应模式。

## 采用与重测

- 已启用的冒烟使用 2 题，通过后进入开发。识别率方向、确认净胜和失败率门槛在提交时冻结。
- 已启用自动采用且固定通过时，在锁内核对完整生产版本，随后原子推进 production 并写入采用凭证。
  若旧 iteration 仍等于旧 production，会一起推进；已有其他单线候选则保留。
- 多个实验同时达标时，每次采用只推进一个候选。新全量上的对照用于后续采用，已保存的对照结果保留。
  不相交的配置改动自动合并；同一字段或同一资产文件改成不同内容时显示 `conflict`。
- 生成器推全后，Judge 分支需要新的 AI 回复，会按原包相同题目重建；原包与原结果不改。
  明确的模型拒答作为失败题保留，其他异常可按断点重试。数据版本变化则显示 `blocked`。
- 固定题可跨轮次、跨候选复用。同条件完整结果直接复用，缺题或缺轮续跑；
  评分基线等实际比较条件变化时，在原固定题上比较，只补无法复用的部分。
  换分支名或来源元信息不改变结果身份，不能借此重抽随机结果挑选结论。
  固定逐题答案及验证包生成断点不通过后台提供。

## 暂停与恢复

```bash
python scripts/iterate_branches.py --instance example-agent pause --name gen-model
python scripts/iterate_branches.py --instance example-agent resume --name gen-model

# 停止调度器后，修复任务错误，再重置该任务的调度尝试次数。
python scripts/iterate_branches.py --instance example-agent retry \
  --kind experiment --job '<status 中的任务 ID>'
```

暂停阻止后续调度和推全，不中断已运行的子进程。停止调度器同样不会停止在途实验；重新运行调度器
会识别已有进程和锁，避免重复执行。瞬时错误最多尝试 `--max-attempts` 次，成功题断点保留；
耗尽后显示 `retry_exhausted`，查看对应目录的 `scheduler.log`。`retry` 仅重置尝试次数，
不会解除版本冲突或晋级门槛；评估包任务使用 `--kind pack`。

只接续一个已存在的实验时，可使用独立 `worker --kind experiment`。一旦显式取消，等旧执行器退出再用
`--resume` 解除该实验的取消标记，原成功结果和冻结条件沿用。需要等待临时服务故障恢复时可指定
`--service-retry-seconds`，同时指定 `--timeout-seconds`，参数取本轮设置。

```bash
python scripts/iterate_branches.py --instance '<实例>' worker --kind experiment \
  --job '<原实验 ID>' --workers '<每任务题目并发>' \
  --timeout-seconds '<请求超时秒数>' --service-retry-seconds '<首次退避秒数>' --resume
```

服务恢复等待使用指数退避，最多三次恢复重试，冷却截止时间和已用次数随任务保存。该 worker 只接续指定实验，
已完成结果直接保留，分支和采用指针由各自入口推进。认证故障、未分类故障和重试耗尽按原状态处理。

文件位于 `instances/<实例>/`：

| 路径 | 内容 |
| --- | --- |
| `branches/<name>/revisions/v-XXXX.json` | 冻结的提案、原基线、候选、评分协议和源包指纹 |
| `branches/<name>/rounds/r-XXXX.json` | 每一轮的生产基线、合并候选、阶段与阻塞原因 |
| `branches/<name>/state.json` | 当前提案、轮次列表、阶段开关与暂停状态 |
| `experiments/branch-<name>-r-XXXX-{smoke,dev,fixed}/` | 原有 spec/cases/state 和后台报告 |
| `judge_eval/pack-*-rebase-*/` | 按原题重建的回复包、断点与生成实录 |
| `scheduling/` | 调度尝试次数与子进程记录 |
| `pointers.json` | 当前生产/开发版本以及 `branch_promotions` 采用凭证 |

现有单线入口继续可用，不会被自动纳入分支推全。调度器不会自动训练新模型或提出下一项改动；
学习得到的候选先冻结为版本，再提交到分支。各进程仍共享本仓库的 Python 实现和全局资源，
本能力没有为不同运行时代码提供独立 checkout；运行期间不要用改共享代码的方式区分实验。
