# 离线实验

本目录只保存通用代码和合成测试。聊天内容、派生的 Skill、触发规则、人物偏好及试点记录只存于本机私有目录。不要将这些材料附在提交、评审或对外链接中。

[同群候选](group_recall.py)、[来话切分](scenario_replay.py) 和 [公开信息源](public_updates.py) 各自独立。[样本清理](clean_sft.py) 与 [扩秩](expand_lora.py) 用于训练实验。

[生成器](../../src/generator/context/persona.py) 仅在私有生成版本配置了 `group_draft_hints` 时启用群聊提示。配置随实例版本冻结，不在源码中提供个人规则或默认文案。[合成用例](../../tests/generator/test_group_draft_hints.py) 演示配置形状。线上与评测继续沿用各自的回复或沉默规则。
