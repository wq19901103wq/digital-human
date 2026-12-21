# 回复实验

这些离线模块只接收调用方准备的输入。真实消息、请求、模型回执和逐题结果放在本机受忽略的目录。单元测试使用合成数据。

- [检索和整稿选择](context_choice.py)、[近况](recent_wiki.py)、[同群召回](group_recall.py) 和 [公开来源](public_updates.py) 各自独立。查询结果进入提示前须核对所属聊天、可见时间与分享范围。
- [来话](scenario_replay.py)、[路由](scenario_routing.py)、[校订](scenario_revision.py) 和 [资料用途及示例](initiative_pilot.py) 用于固定输入对照。不要将本人后续回复放进候选输入。
- [训练样本清理](clean_sft.py) 和 [扩秩](expand_lora.py) 用于离线训练实验。

## 群聊三项组合

[两条基础提醒](../../src/generator/context/feature_stack.py) 和 [按上文选择的纠正](../../src/generator/context/personal_hints.py) 由 [提示构造器](../../src/generator/context/persona.py) 组合。生成器配置项 `group_draft_hints` 默认关闭。只有 `condition-addressee-correction-v1` 启用补具体条件、识别被叫到的人和按近五句选一条场景纠正。私聊、示例、工具和原来是否允许沉默的设置不变。不能和另行投影的上文混用。

通过 `scripts/iterate_branches.py` 的 `freeze-gen` 从基线冻结这一个配置项。正式对照使用现有生成分支流程和同一 Judge。离线回放的胜负不参与正式计分。
