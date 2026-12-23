"""四对象架构测试：版本、实验、晋升。全部用 monkeypatched 私有根，不碰真实 private/。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.config import load_settings
from src.iteration import experiment, promote, runner, versions
from gate_support import finish_with_cases
from leakage_support import isolated_legacy_provenance

pytestmark = pytest.mark.usefixtures('isolated_legacy_provenance')


# ---------- fixtures：最小私有树 ----------

def _write(path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, bytes):
        path.write_bytes(data)
    elif isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _case(cid: str, chat_type: str = "group") -> dict:
    return {
        "case_id": cid, "chat_type": chat_type,
        "context": [{"sender": "甲", "text": "在吗"}],
        "human_reply": ["在"], "source_message_id": f"c:{cid}",
    }


@pytest.fixture()
def priv(tmp_path, monkeypatch):
    """最小可用私有树：数据版本 d-0001 + g-0001 + j-0001 + 指针。"""
    priv_root = tmp_path / "private"
    data = priv_root / "data" / "d-0001"
    _write(data / "manifest.json", {"id": "d-0001", "seed": 42})
    _write(data / "dev_pool.jsonl", "\n".join(json.dumps(_case(f"d{i}", "group" if i % 2 else "private")) for i in range(6)))
    _write(data / "fixed_test.jsonl", "\n".join(json.dumps(_case(f"f{i}", "group" if i % 2 else "private")) for i in range(6)))
    _write(data / "persona.md", "<instructions>测试人格</instructions>")
    (data / "scenarios").mkdir(parents=True)
    _write(data / "scenarios" / "friend.md", "# friend")
    _write(data / "report.json", {"total": 9000, "review_status": "approved",
                                  "examples_sha256": "x"})  # 规模准入用
    _write(data / "fewshot_pool.jsonl", "")

    gen_cfg = {"llm": {"model": "m1"}, "retriever": {"enabled": False},
               "max_shots_per_case": 3, "shots_char_budget": 100}
    gdir = priv_root / "generators" / "g-0001"
    _write(gdir / "config.json", {**gen_cfg, "data_version": "d-0001", "persona_sha256": "x"})
    _write(gdir / "persona.md", "<instructions>测试人格</instructions>")  # 与工作区一致
    (gdir / "scenarios").mkdir(parents=True)
    _write(gdir / "scenarios" / "friend.md", "# friend")  # 与工作区一致

    jdir = priv_root / "judges" / "j-0001"
    _write(jdir / "config.json", {"mode": "pairwise_llm", "llm": {"model": "m1"}})
    _write(jdir / "meta.json", {"note": "bootstrap"})

    _write(priv_root / "pointers.json",
           {"data": "d-0001", "production_gen": "g-0001", "iteration_gen": "g-0001",
            "production_judge": "j-0001", "iteration_judge": "j-0001"})

    monkeypatch.setattr(versions, "PRIVATE", priv_root)
    monkeypatch.setattr(versions, "DATA_ROOT", priv_root / "data")
    monkeypatch.setattr(versions, "GEN_ROOT", priv_root / "generators")
    monkeypatch.setattr(versions, "JUDGE_ROOT", priv_root / "judges")
    monkeypatch.setattr(versions, "POINTERS_PATH", priv_root / "pointers.json")
    monkeypatch.setattr(experiment, "EXP_ROOT", priv_root / "experiments")
    return priv_root


# ---------- 版本 ----------

def test_version_write_once(priv):
    with pytest.raises(Exception, match="不可变|已存在"):
        versions.create_data_version("d-0001", {})
    with pytest.raises(Exception, match="已存在"):
        versions.create_generator_version({"llm": {}}, "d-0001", version_dir_name="g-0001")
    # 版本簿记字段不得进入行为配置
    with pytest.raises(Exception, match="簿记"):
        versions.create_generator_version({"baseline_id": "x"}, "d-0001")


def test_generator_version_self_contained(priv):
    gid = versions.create_generator_version(
        {"llm": {"model": "m2"}, "retriever": {"enabled": False}}, "d-0001")
    g = versions.load_generator(gid)
    assert g["config"]["llm"]["model"] == "m2"
    assert (g["dir"] / "persona.md").exists() and (g["dir"] / "scenarios" / "friend.md").exists()
    # 快照与数据版本工作区独立：改工作区不影响版本
    (priv / "data" / "d-0001" / "persona.md").write_text("被改", encoding="utf-8")
    assert (g["dir"] / "persona.md").read_text(encoding="utf-8") != "被改"


# ---------- 实验 ----------

def test_create_dev_experiment(priv, monkeypatch):
    # 冒烟跳过池规模/构成准入；候选创建即得普通版本号
    exp_dir = experiment.create_gen_experiment(
        "development", "测试改动：llm.model m1→m2", {"llm": {"model": "m2"}}, limit=5)
    spec = experiment.spec_of(exp_dir)
    assert spec["baseline_ref"] == "g-0001"
    assert spec["candidate_ref"].startswith("g-") and spec["candidate_ref"] != "g-0001"
    assert (priv / "generators" / spec["candidate_ref"] / "config.json").exists()
    assert spec["config_diff"] == ["llm.model: 'm1' -> 'm2'"]
    assert spec["smoke"] is True


def test_gen_frozen_development_control_preserves_versions_assets_and_pointers(priv):
    from src.iteration import gates
    cfg = versions.load_generator('g-0001')['config']
    control = versions.create_generator_version({**cfg, 'self_name': 'Self'}, 'd-0001')
    candidate = versions.create_generator_version({**cfg, 'self_name': 'Self',
        'shots_char_budget': 200}, 'd-0001', source_dir=versions.generator_dir(control))
    before = versions.POINTERS_PATH.read_bytes()
    versions_before = sorted((priv / 'generators').iterdir())
    (priv / 'data/d-0001/persona.md').write_text('unrelated workspace edit')
    directory = experiment.create_gen_experiment('development', 'frozen candidate change',
        baseline_ref=control, candidate_ref=candidate, limit=2)
    spec = experiment.spec_of(directory)
    assert spec['baseline_ref'] == spec['development_control_ref'] == control
    assert spec['candidate_ref'] == spec['candidate_source_ref'] == candidate
    assert spec['config_diff'] == ['shots_char_budget: 100 -> 200']
    assert spec['candidate_fingerprint'] == experiment._candidate_fingerprint(
        versions.load_generator(candidate)['config'], versions.generator_dir(candidate))
    assert spec['adoption_allowed'] is False
    assert versions.POINTERS_PATH.read_bytes() == before
    assert sorted((priv / 'generators').iterdir()) == versions_before
    with pytest.raises(ConfigError, match='专项比较'):
        gates.require_promotable(spec)


@pytest.mark.parametrize('options', [
    {'dataset': 'fixed_test'}, {'against_production': True},
    {'overrides': {'self_name': 'Other'}}, {'purpose': 'gen_optimization'},
    {'baseline_ref': None}, {'candidate_ref': None}, {'baseline_ref': '../outside'},
])
def test_gen_frozen_control_rejects_invalid_modes_before_creating(priv, options):
    before = sorted((priv / 'generators').iterdir())
    with pytest.raises(ConfigError, match='冻结 Gen'):
        experiment.create_gen_experiment(single_change='frozen comparison',
            **{'dataset': 'development', 'baseline_ref': 'g-0001',
               'candidate_ref': 'g-0001', **options})
    assert sorted((priv / 'generators').iterdir()) == before
    assert not (priv / 'experiments').exists()


def test_gen_frozen_control_does_not_use_workspace_asset_changes(priv):
    (priv / 'data/d-0001/persona.md').write_text('workspace-only change')
    with pytest.raises(ConfigError, match='没有可迭代的改动'):
        experiment.create_gen_experiment('development', 'unchanged frozen pair',
            baseline_ref='g-0001', candidate_ref='g-0001')


def test_empty_diff_rule(priv):
    """SOP §2.3 统一规则：冒烟可无改动（接线验证），完整实验必须拒绝空 diff。"""
    experiment.create_gen_experiment("development", "冒烟接线", {}, limit=5)  # 冒烟允许
    import src.iteration.experiment as exp_mod
    settings = load_settings()
    settings["evaluation"]["development"]["total"] = 6
    settings["evaluation"]["development"]["group_ratio"] = 0.5
    monkey = None  # 直接临时替换
    orig = exp_mod.load_settings
    exp_mod.load_settings = lambda: settings
    try:
        with pytest.raises(Exception, match="没有可迭代的改动"):
            experiment.create_gen_experiment("development", "无改动", {})
    finally:
        exp_mod.load_settings = orig


def test_prompt_change_is_a_valid_single_change(priv, monkeypatch):
    """提示词迭代：配置不变、工作区 persona 相对基线快照有更新 → 合法唯一改动。"""
    (priv / "data" / "d-0001" / "persona.md").write_text("<instructions>新人格</instructions>",
                                                         encoding="utf-8")
    exp = experiment.create_gen_experiment("development", "人格语气迭代", {}, limit=5)
    spec = experiment.spec_of(exp)
    assert any(d.startswith("asset:persona.md") for d in spec["config_diff"])


def test_formal_experiment_rejects_override_and_smoke(priv):
    with pytest.raises(Exception, match="禁止 override"):
        experiment.create_gen_experiment("fixed_test", "x", {"llm": {"model": "m2"}})
    with pytest.raises(Exception, match="禁止冒烟"):
        experiment.create_gen_experiment("fixed_test", "x", {}, limit=5)


def test_fixed_reuse_preserves_completed_and_incomplete_experiments(priv, monkeypatch):
    # 先推进开发基线，fixed 轮才有可比较的候选（iteration ≠ production）
    e0 = _mk_dev_exp(priv, monkeypatch, model="m0")
    _finish_exp(e0, "merge_to_iteration_baseline")
    promote.promote_gen(e0.name)
    e1 = experiment.create_gen_experiment("fixed_test", "改动A", exp_id="fixed-A")
    finish_with_cases(e1, 'reject', wins=0, losses=2)
    repeated = experiment.create_gen_experiment("fixed_test", "复用改动A对照", exp_id="fixed-A-reuse")
    assert experiment.spec_of(repeated)['candidate_ref'] == experiment.spec_of(e1)['candidate_ref']
    assert experiment.state_of(e1)['verdict'] == 'reject'
    # 开发基线再前进 → 新候选可测；可恢复失败必须恢复原实验
    e_dev = _mk_dev_exp(priv, monkeypatch, model="mB")
    _finish_exp(e_dev, "merge_to_iteration_baseline")
    promote.promote_gen(e_dev.name)
    endpoint = experiment.create_gen_experiment("development", "最新开发版对生产版", against_production=True)
    _finish_exp(endpoint, "merge_to_iteration_baseline")
    e2 = experiment.create_gen_experiment("fixed_test", "改动B", exp_id="fixed-B")
    experiment.finish(e2, {'attempted': 6, 'pairs': 0, 'failures': 0,
                          'identified_baseline': 0, 'identified_candidate': 0},
                      {"verdict": "experiment_incomplete", "reason": "y"})
    assert experiment.load_experiment('fixed-B') == e2
    assert experiment.state_of(e2)['verdict'] == 'experiment_incomplete'
    with pytest.raises(Exception):
        experiment.create_gen_experiment("fixed_test", "禁止覆盖原记录", exp_id="fixed-B")


def test_full_run_gates(priv):
    """非冒烟：构成与池规模按 settings 强制（小 fixture 必然拒绝）。"""
    with pytest.raises(Exception, match="未达准入"):
        experiment.create_gen_experiment("development", "改动", {"llm": {"model": "m2"}})
    # 池规模单独验证
    (priv / "data" / "d-0001" / "report.json").write_text(
        json.dumps({"total": 10}), encoding="utf-8")
    settings = load_settings()
    settings["evaluation"]["development"]["total"] = 6
    settings["evaluation"]["development"]["group_ratio"] = 0.5
    import src.iteration.experiment as exp_mod
    orig = exp_mod.load_settings
    exp_mod.load_settings = lambda: settings
    try:
        with pytest.raises(Exception, match="5000"):
            experiment.create_gen_experiment("development", "改动", {"llm": {"model": "m2"}})
    finally:
        exp_mod.load_settings = orig


# ---------- 晋升 ----------


def _use_small_settings(monkeypatch):
    """非冒烟实验的构成准入：把 settings 调到 fixture 的体量（6 题、3 群聊）。
    调用计数类用例按旧两次判定协议（v6）钉死；v7 单次判定见 test_single_draw_judge.py。"""
    settings = load_settings()
    for ds in ("development", "fixed_test"):
        settings["evaluation"][ds]["total"] = 6
        settings["evaluation"][ds]["group_ratio"] = 0.5
    settings["evaluation"]["flip_verification"]["extra_rounds_per_version"] = 2
    import src.iteration.experiment as exp_mod
    monkeypatch.setattr(exp_mod, "load_settings", lambda: settings)


def _mk_dev_exp(priv, monkeypatch, model="m2"):
    _use_small_settings(monkeypatch)
    return experiment.create_gen_experiment("development", f"改动→{model}", {"llm": {"model": model}},
                                            exp_id=f"dev-{model}")


def _finish_exp(exp_dir, verdict):
    finish_with_cases(exp_dir, verdict)


def test_promote_dev_advances_iteration_only(priv, monkeypatch):
    exp_dir = _mk_dev_exp(priv, monkeypatch)
    _finish_exp(exp_dir, "merge_to_iteration_baseline")
    pointers = promote.promote_gen(exp_dir.name)
    assert pointers["iteration_gen"] == experiment.spec_of(exp_dir)["candidate_ref"]
    assert pointers["production_gen"] == "g-0001"
    # 候选版本本来就是 generators/ 下的普通版本，晋升无拷贝
    assert (priv / "generators" / pointers["iteration_gen"] / "config.json").exists()


def test_promote_rejects_wrong_verdict_and_stale(priv, monkeypatch):
    exp_dir = _mk_dev_exp(priv, monkeypatch)
    _finish_exp(exp_dir, "observe")
    with pytest.raises(Exception, match="禁止后门晋升"):
        promote.promote_gen(exp_dir.name)
    # 同代基线上的两个实验都完赛；晋升其一后，另一个因基线过期被拒
    exp_ok = _mk_dev_exp(priv, monkeypatch, model="m3")
    exp_stale = _mk_dev_exp(priv, monkeypatch, model="m4")
    _finish_exp(exp_ok, "merge_to_iteration_baseline")
    _finish_exp(exp_stale, "merge_to_iteration_baseline")
    promote.promote_gen(exp_ok.name)  # iteration → g-0003
    with pytest.raises(Exception, match="已过期"):
        promote.promote_gen(exp_stale.name)


def test_promote_formal_production(priv, monkeypatch):
    exp_dev = _mk_dev_exp(priv, monkeypatch)
    _finish_exp(exp_dev, "merge_to_iteration_baseline")
    promote.promote_gen(exp_dev.name)  # iteration = g-0002
    exp_formal = experiment.create_gen_experiment("fixed_test", "正式验证 g-0002")
    assert experiment.spec_of(exp_formal)["candidate_source_ref"] == "g-0002"
    _finish_exp(exp_formal, "adopt")
    pointers = promote.promote_gen(exp_formal.name)
    assert pointers["production_gen"] == "g-0002"


@pytest.mark.parametrize('retriever', [
    dict(candidate_scope=dict(policy='context_jev_v1', mode='mixed')),
    dict(candidate_scope='all_eligible_history_v1'),
    dict(candidate_scope='all_eligible_history_v1', learned='pairwise_xgb_v1', enabled=False),
])
def test_offline_scope_can_develop_but_never_change_production(priv, retriever):
    _write(priv / 'generators/g-offline/config.json', dict(retriever=retriever))
    dev = dict(versions.load_pointers(), iteration_gen='g-offline')
    versions.save_pointers(dev)
    with pytest.raises(ConfigError, match='candidate_scope'):
        versions.save_pointers(dict(dev, production_gen='g-offline', branch_promotions={'exp': 'g-offline'}))
    assert versions.load_pointers() == dev
    assert not (priv / 'production_history/gen.json').exists()


def test_missing_production_generator_cannot_create_a_history_entry(priv):
    before = versions.load_pointers()
    with pytest.raises(ConfigError, match='生成器版本不存在'):
        versions.save_pointers(dict(before, production_gen='g-missing'))
    assert versions.load_pointers() == before
    assert not (priv / 'production_history/gen.json').exists()


def test_online_learned_scope_can_be_adopted(priv):
    retriever = dict(candidate_scope='all_eligible_history_v1', learned='pairwise_xgb_v1')
    _write(priv / 'generators/g-online/config.json', dict(retriever=retriever))
    versions.save_pointers(dict(versions.load_pointers(), production_gen='g-online'))
    assert versions.load_pointers()['production_gen'] == 'g-online'


def _fixed_rejected_under_old_threshold(priv, monkeypatch):
    dev = _mk_dev_exp(priv, monkeypatch)
    _finish_exp(dev, 'merge_to_iteration_baseline')
    promote.promote_gen(dev.name)
    old_settings = load_settings()
    for dataset in ('development', 'fixed_test'):
        old_settings['evaluation'][dataset].update(total=6, group_ratio=.5)
    old_settings['evaluation']['adoption']['formal_min_net_win_rate'] = .5
    # 与开发证据同协议（旧两次判定，v6 口径），否则固定准入按 protocol 快照不匹配
    old_settings['evaluation']['flip_verification']['extra_rounds_per_version'] = 2
    monkeypatch.setattr(experiment, 'load_settings', lambda: old_settings)
    fixed = experiment.create_gen_experiment('fixed_test', 'old threshold')
    finish_with_cases(fixed, 'reject', wins=1)
    return fixed


def test_threshold_review_preserves_records_and_reuses_fixed_result(priv, monkeypatch):
    fixed = _fixed_rejected_under_old_threshold(priv, monkeypatch)
    # 显式固定门槛复核所读的"当前配置"输入（v7 的 0.011），不依赖本机 .env
    current = load_settings()
    current['evaluation']['adoption']['formal_min_net_win_rate'] = .011
    monkeypatch.setattr(promote, 'load_settings', lambda: current)
    before = {name: (fixed / name).read_bytes() for name in ('spec.json', 'state.json', 'cases.jsonl')}
    with pytest.raises(ConfigError, match='固定实验决定'):
        promote.promote_gen(fixed.name)
    result = promote.promote_gen(fixed.name, threshold_reason='用户统一调整为 +5/1000')
    assert result['production_gen'] == experiment.spec_of(fixed)['candidate_ref']
    assert before == {name: (fixed / name).read_bytes() for name in before}
    receipt = promote.threshold_review(fixed)
    assert receipt['original_verdict'] == 'reject'
    assert receipt['decision']['verdict'] == 'adopt'
    assert receipt['protocol']['formal_min_net_win_rate'] == .011  # v7 现行门槛（+11/1000）
    assert promote.promote_gen(fixed.name, threshold_reason=receipt['reason']) == result
    with pytest.raises(ConfigError, match='禁止覆盖'):
        promote.promote_gen(fixed.name, threshold_reason='another reason')


@pytest.mark.parametrize('problem', ['stale', 'record', 'entry', 'failure', 'threshold', 'empty_reason'])
def test_threshold_review_cannot_bypass_existing_guards(priv, monkeypatch, problem):
    fixed = _fixed_rejected_under_old_threshold(priv, monkeypatch)
    reason = '用户修改门槛'
    if problem == 'stale':
        pointers = versions.load_pointers()
        pointers['production_gen'] = 'g-0999'
        _write(priv / 'pointers.json', pointers)
    elif problem == 'record':
        _write(fixed / 'cases.jsonl', '')
    elif problem == 'entry':
        spec = experiment.spec_of(fixed)
        spec['fixed_entry']['net_win_confirmed'] += 1
        _write(fixed / 'spec.json', spec)
    elif problem == 'failure':
        state = experiment.state_of(fixed)
        state['metrics']['failure_rate'] = .1
        _write(fixed / 'state.json', state)
    elif problem == 'threshold':
        current = load_settings()
        current['evaluation']['adoption']['formal_min_net_win_rate'] = .5
        monkeypatch.setattr(promote, 'load_settings', lambda: current)
    else:
        reason = ''
    before = versions.POINTERS_PATH.read_bytes()
    with pytest.raises(ConfigError):
        promote.promote_gen(fixed.name, threshold_reason=reason)
    assert versions.POINTERS_PATH.read_bytes() == before
    assert not (fixed / 'threshold_review.json').exists()


def test_promote_judge_dev_then_formal(priv):
    # 开发轮：候选 = 新 Judge 版本
    (priv / "judge_eval" / "pack-cal1").mkdir(parents=True, exist_ok=True)
    _write(priv / "judge_eval" / "pack-cal1" / "pack.json", {"c0_gen_version": "g-0001", "rows": [
        {"case_id": f"c{i}", "chat_type": "group", "context": [], "human_reply": ["在"],
         "ai_replies": ["AI回复样本"]} for i in range(6)]})
    exp_dev = experiment.create_judge_eval_experiment(
        "development", "pack-cal1", {"llm": {"model": "m9"}}, change="换 judge 模型 m1→m9",
        exp_id="judge-dev-1")
    spec = experiment.spec_of(exp_dev)
    assert spec["candidate_ref"].startswith("j-")
    _finish_exp(exp_dev, "merge_to_iteration_baseline")
    pointers = promote.promote_judge(exp_dev.name)
    assert pointers["iteration_judge"] == spec["candidate_ref"]
    assert pointers["production_judge"] == "j-0001"   # 生产不动
    # 固定轮：禁止 override；候选 = 开发 Judge 基线
    (priv / "judge_eval" / "pack-validation-1").mkdir(parents=True, exist_ok=True)
    _write(priv / "judge_eval" / "pack-validation-1" / "pack.json", {"c0_gen_version": "g-0001", "rows": [
        {**_case(f'f{i}'), 'ai_replies': ['AI']} for i in range(6)]})
    with pytest.raises(Exception, match="禁止 override"):
        experiment.create_judge_eval_experiment("fixed_test", "pack-validation-1", {"llm": {"model": "mX"}}, "x")
    exp_f = experiment.create_judge_eval_experiment("fixed_test", "pack-validation-1", {}, "正式验证",
                                                    exp_id="judge-fixed-1")
    assert experiment.spec_of(exp_f)["candidate_ref"] == spec["candidate_ref"]
    finish_with_cases(exp_f, 'adopt')
    pointers = promote.promote_judge(exp_f.name)
    assert pointers["production_judge"] == spec["candidate_ref"]


def _independent_fixed_judge(priv, monkeypatch):
    _use_small_settings(monkeypatch)
    candidate = versions.create_judge_version({'mode': 'pairwise_llm', 'llm': {'model': 'm9'}}, {})
    for label in ('calibration', 'validation'):
        prefix = 'd' if label == 'calibration' else 'f'
        _write(priv / f'judge_eval/pack-{label}-selected/pack.json', {
            'c0_gen_version': 'g-0001', 'rows': [
                {**_case(f'{prefix}{index}', 'group' if index % 2 else 'private'), 'ai_replies': ['AI']}
                for index in range(6)]})
    development = experiment.create_judge_eval_experiment('development', 'pack-calibration-selected', {},
        'direct production comparison', candidate_ref=candidate, against_production=True)
    _finish_exp(development, 'merge_to_iteration_baseline')
    fixed = experiment.create_judge_eval_experiment('fixed_test', 'pack-validation-selected', {},
        'independent fixed candidate', candidate_ref=candidate)
    _finish_exp(fixed, 'adopt')
    return fixed, candidate


def test_explicit_judge_selection_preserves_evidence_and_other_pointers(priv, monkeypatch):
    fixed, candidate = _independent_fixed_judge(priv, monkeypatch)
    before = versions.load_pointers()
    original = {name: (fixed / name).read_bytes() for name in ('spec.json', 'state.json', 'cases.jsonl')}
    old_judge = (priv / 'judges/j-0001/config.json').read_bytes()
    with pytest.raises(ConfigError, match='开发 Judge 已前进'):
        promote.promote_judge(fixed.name)
    result = promote.promote_judge(fixed.name, select_from='j-0001', selection_reason='用户选择已验收候选')
    assert result == {**before, 'production_judge': candidate, 'iteration_judge': candidate}
    receipt = json.loads((fixed / 'judge_selection.json').read_text())
    assert receipt['pointers_before'] == before
    assert receipt['pointers_after'] == result
    assert original == {name: (fixed / name).read_bytes() for name in original}
    assert (priv / 'judges/j-0001/config.json').read_bytes() == old_judge
    assert promote.promote_judge(fixed.name, select_from='j-0001',
                                 selection_reason='用户选择已验收候选') == result
    with pytest.raises(ConfigError, match='禁止覆盖'):
        promote.promote_judge(fixed.name, select_from='j-0001', selection_reason='不同决定')
    assert versions.load_pointers() == result


@pytest.mark.parametrize('problem', ['data', 'gen', 'production', 'iteration', 'entry', 'records',
                                    'verdict', 'empty_reason', 'missing_from', 'threshold'])
def test_explicit_judge_selection_cannot_bypass_guards(priv, monkeypatch, problem):
    fixed, candidate = _independent_fixed_judge(priv, monkeypatch)
    options = dict(select_from='j-0001', selection_reason='用户选择已验收候选')
    if problem in ('data', 'gen', 'production', 'iteration'):
        key = {'data': 'data', 'gen': 'production_gen', 'production': 'production_judge',
               'iteration': 'iteration_judge'}[problem]
        if problem == 'gen':
            _write(priv / 'generators/changed/config.json', {})
        versions.save_pointers({**versions.load_pointers(), key: 'changed'})
    elif problem == 'entry':
        spec = experiment.spec_of(fixed)
        spec['fixed_entry']['net_win_confirmed'] += 1
        _write(fixed / 'spec.json', spec)
    elif problem == 'records':
        _write(fixed / 'cases.jsonl', '')
    elif problem == 'verdict':
        _write(fixed / 'state.json', {**experiment.state_of(fixed), 'verdict': 'reject'})
    elif problem == 'empty_reason':
        options['selection_reason'] = ' '
    elif problem == 'missing_from':
        options['select_from'] = None
    else:
        options['threshold_reason'] = '同时修改门槛'
    before = versions.POINTERS_PATH.read_bytes()
    with pytest.raises(ConfigError):
        promote.promote_judge(fixed.name, **options)
    assert versions.POINTERS_PATH.read_bytes() == before
    assert not (fixed / 'judge_selection.json').exists()


def test_explicit_judge_selection_recovers_after_receipt_write(priv, monkeypatch):
    fixed, candidate = _independent_fixed_judge(priv, monkeypatch)
    before = versions.load_pointers()
    original = versions.save_pointers

    def interrupted(pointers):
        raise ConfigError('interrupted pointer write')

    monkeypatch.setattr(versions, 'save_pointers', interrupted)
    with pytest.raises(ConfigError, match='interrupted pointer write'):
        promote.promote_judge(fixed.name, select_from='j-0001', selection_reason='用户选择已验收候选')
    assert versions.load_pointers() == before
    assert (fixed / 'judge_selection.json').exists()
    monkeypatch.setattr(versions, 'save_pointers', original)
    result = promote.promote_judge(fixed.name, select_from='j-0001', selection_reason='用户选择已验收候选')
    assert result == {**before, 'production_judge': candidate, 'iteration_judge': candidate}


@pytest.mark.parametrize('dataset, options, expected', [
    ('development', {'candidate_ref': 'j-0004'}, {'j-0002', 'j-0004'}),
    ('development', {'against_production': True, 'candidate_ref': 'j-0004'}, {'j-0001', 'j-0004'}),
    ('development', {'against_production': True}, {'j-0001', 'j-0002'}),
    ('development', {'baseline_ref': 'j-0003', 'candidate_ref': 'j-0004'}, {'j-0003', 'j-0004'}),
    ('development', {'baseline_ref': 'j-0003', 'judge_overrides': {'llm': {'model': 'new'}}}, {'j-0003'}),
    ('development', {'judge_overrides': {'llm': {'model': 'new'}}}, {'j-0002'}),
    ('development', {'judge_overrides': {'llm': {'model': 'new'}},
                     'shared_judge_overrides': {'llm': {'reasoning_effort': 'low'}}}, {'j-0002'}),
    ('fixed_test', {'candidate_ref': 'j-0004'}, {'j-0001', 'j-0004'}),
    ('fixed_test', {}, {'j-0001', 'j-0002'}),
])
def test_judge_creation_checks_only_selected_materials(priv, monkeypatch, dataset, options, expected):
    from src.iteration import gates
    for number in range(2, 5):
        versions.create_judge_version({'mode': 'pairwise_llm', 'llm': {'model': f'm{number}'}}, {})
    versions.save_pointers({**versions.load_pointers(), 'iteration_judge': 'j-0002'})
    before = versions.POINTERS_PATH.read_bytes()
    _write(priv / 'judge_eval/pack-validation-selected/pack.json', {
        'c0_gen_version': 'g-0001', 'rows': [
            {**_case(f'c{index}'), 'ai_replies': ['AI']} for index in range(6)]})
    calls = []
    original = gates.require_learning_materials

    def check(data_ref, directories, role='development'):
        calls.append((data_ref, {directory.name for directory in directories}, role))
        return original(data_ref, directories, role)

    monkeypatch.setattr(gates, 'require_learning_materials', check)
    monkeypatch.setattr(gates, 'require_fixed_entry', lambda *args: None)
    directory = experiment.create_judge_eval_experiment(dataset, 'pack-validation-selected',
        change='selected materials only', **{'judge_overrides': {}, **options})
    spec = experiment.spec_of(directory)
    assert calls == [('d-0001', expected, 'development')]
    if options.get('shared_judge_overrides'):
        assert spec['shared_judge_control']['source_ref'] in expected
    else:
        assert spec['baseline_ref'] in expected
    if 'candidate_ref' in options:
        assert spec['candidate_ref'] == options['candidate_ref']
    assert versions.POINTERS_PATH.read_bytes() == before


@pytest.mark.parametrize('rejected', ['j-0001', 'j-0002'])
def test_judge_selected_material_failure_stops_creation(priv, monkeypatch, rejected):
    from src.iteration import gates
    candidate = versions.create_judge_version({'mode': 'pairwise_llm', 'llm': {'model': 'candidate'}}, {})
    _write(priv / 'judge_eval/pack-selected/pack.json', {
        'c0_gen_version': 'g-0001', 'rows': [{**_case('c1'), 'ai_replies': ['AI']}]})
    before = versions.POINTERS_PATH.read_bytes()
    judges_before = sorted((priv / 'judges').iterdir())

    def reject(data_ref, directories):
        assert rejected in {directory.name for directory in directories}
        raise ConfigError('selected material is invalid')

    monkeypatch.setattr(gates, 'require_learning_materials', reject)
    with pytest.raises(ConfigError, match='selected material is invalid'):
        experiment.create_judge_eval_experiment('development', 'pack-selected', {},
            'invalid selected material', against_production=True, candidate_ref=candidate)
    assert sorted((priv / 'judges').iterdir()) == judges_before
    assert not (priv / 'experiments').exists()
    assert versions.POINTERS_PATH.read_bytes() == before


def test_judge_shared_control_isolates_candidate_change_without_promoting(priv):
    from src.infrastructure.config import ROOT
    from src.iteration import gates
    prompt = (ROOT / 'prompts/judge_pairwise.template.md').read_bytes()
    _write(priv / 'judges/j-0001/prompt.md', prompt)
    _write(priv / 'judge_eval/pack-control/pack.json', {
        'c0_gen_version': 'g-0001', 'rows': [
            {**_case(f'c{index}'), 'ai_replies': ['AI']} for index in range(6)]})
    before = versions.POINTERS_PATH.read_bytes()
    source_config = (priv / 'judges/j-0001/config.json').read_bytes()
    directory = experiment.create_judge_eval_experiment('development', 'pack-control',
        {'llm': {'model': 'm2'}}, 'isolated model change',
        shared_judge_overrides={'llm': {'reasoning_effort': 'low'}})
    spec = experiment.spec_of(directory)
    baseline = versions.judge_dir(spec['baseline_ref'])
    candidate = versions.judge_dir(spec['candidate_ref'])
    assert baseline['id'] != 'j-0001'
    assert baseline['config']['llm'] == {'model': 'm1', 'reasoning_effort': 'low'}
    assert candidate['config']['llm'] == {'model': 'm2', 'reasoning_effort': 'low'}
    assert spec['config_diff'] == ["llm.model: 'm1' -> 'm2'"]
    assert spec['shared_judge_control'] == {'source_ref': 'j-0001',
        'overrides': {'llm': {'reasoning_effort': 'low'}}}
    assert spec['adoption_allowed'] is False
    assert (baseline['dir'] / 'prompt.md').read_bytes() == prompt
    assert (candidate['dir'] / 'prompt.md').read_bytes() == prompt
    assert (priv / 'judges/j-0001/config.json').read_bytes() == source_config
    assert versions.POINTERS_PATH.read_bytes() == before
    with pytest.raises(ConfigError, match='专项比较'):
        gates.require_promotable(spec)


@pytest.mark.parametrize('options', [
    {'dataset': 'fixed_test'}, {'against_production': True}, {'candidate_ref': 'j-0001'},
])
def test_judge_shared_control_rejects_incompatible_modes_before_creating(priv, options):
    before = sorted((priv / 'judges').iterdir())
    with pytest.raises(ConfigError, match='共同 Judge 改动'):
        experiment.create_judge_eval_experiment(pack_id='unused', judge_overrides={'llm': {'model': 'm2'}},
            change='control', shared_judge_overrides={'llm': {'reasoning_effort': 'low'}},
            **{'dataset': 'development', **options})
    assert sorted((priv / 'judges').iterdir()) == before


@pytest.mark.parametrize('shared, candidate, message', [
    ({'llm': {'model': 'm1'}}, {'llm': {'model': 'm2'}}, '与当前基线相同'),
    ({'llm': {'reasoning_effort': 'low'}}, {}, '没有可校准的改动'),
    ({'llm': {'reasoning_effort': 'low'}}, {'llm': {'reasoning_effort': 'high'}}, '不能覆盖'),
])
def test_judge_shared_control_rejects_invalid_changes_without_versions(priv, shared, candidate, message):
    _write(priv / 'judge_eval/pack-control/pack.json', {
        'c0_gen_version': 'g-0001', 'rows': [{**_case('c1'), 'ai_replies': ['AI']}]})
    before = sorted((priv / 'judges').iterdir())
    with pytest.raises(ConfigError, match=message):
        experiment.create_judge_eval_experiment('development', 'pack-control', candidate,
            'control', shared_judge_overrides=shared)
    assert sorted((priv / 'judges').iterdir()) == before


def test_judge_frozen_development_control_preserves_assets_and_pointers(priv):
    from src.iteration import gates
    prompt = b'frozen development prompt'
    control = versions.create_judge_version({'mode': 'pairwise_llm', 'llm': {'model': 'm2'}},
        meta={'origin': 'development'}, assets={'prompt.md': prompt})
    _write(priv / 'judge_eval/pack-control/pack.json', {
        'c0_gen_version': 'g-0001', 'rows': [{**_case('c1'), 'ai_replies': ['AI']}]})
    before = versions.POINTERS_PATH.read_bytes()
    directory = experiment.create_judge_eval_experiment('development', 'pack-control',
        {'llm': {'model': 'm3'}}, 'frozen control', baseline_ref=control)
    spec = experiment.spec_of(directory)
    candidate = versions.judge_dir(spec['candidate_ref'])
    assert spec['baseline_ref'] == spec['development_control_ref'] == control
    assert spec['config_diff'] == ["llm.model: 'm2' -> 'm3'"]
    assert (candidate['dir'] / 'prompt.md').read_bytes() == prompt
    assert spec['adoption_allowed'] is False
    assert versions.POINTERS_PATH.read_bytes() == before
    with pytest.raises(ConfigError, match='专项比较'):
        gates.require_promotable(spec)


@pytest.mark.parametrize('options', [
    {'dataset': 'fixed_test'}, {'against_production': True},
    {'shared_judge_overrides': {'llm': {'reasoning_effort': 'low'}}},
    {'baseline_ref': '../outside'},
])
def test_judge_frozen_control_rejects_invalid_modes_before_creating(priv, options):
    before = sorted((priv / 'judges').iterdir())
    with pytest.raises(ConfigError):
        experiment.create_judge_eval_experiment(pack_id='unused', judge_overrides={'llm': {'model': 'm3'}},
            change='control', **{'dataset': 'development', 'baseline_ref': 'j-0001', **options})
    assert sorted((priv / 'judges').iterdir()) == before


def test_judge_comparator_changes_only_after_development_promotion(priv):
    _write(priv / 'judge_eval/pack-stable/pack.json', {
        'c0_gen_version': 'g-0001', 'rows': [
            {**_case(f'c{i}'), 'ai_replies': ['AI']} for i in range(6)]})
    before = versions.POINTERS_PATH.read_bytes()
    pending = []
    for i in range(2):
        directory = experiment.create_judge_eval_experiment('development', 'pack-stable',
            {'llm': {'model': f'candidate-{i}'}}, change='candidate comparison', exp_id=f'judge-stable-{i}')
        assert experiment.spec_of(directory)['baseline_ref'] == 'j-0001'
        _finish_exp(directory, 'merge_to_iteration_baseline')
        assert versions.POINTERS_PATH.read_bytes() == before
        pending.append(directory)
    original_spec = (pending[0] / 'spec.json').read_bytes()
    selected = experiment.spec_of(pending[1])['candidate_ref']
    promote.promote_judge(pending[1].name)
    assert versions.load_pointers()['iteration_judge'] == selected
    assert versions.load_pointers()['production_judge'] == 'j-0001'
    with pytest.raises(ConfigError, match='已过期'):
        promote.promote_judge(pending[0].name)
    assert (pending[0] / 'spec.json').read_bytes() == original_spec
    following = experiment.create_judge_eval_experiment('development', 'pack-stable',
        {'llm': {'model': 'next-candidate'}}, change='next comparison', exp_id='judge-stable-next')
    assert experiment.spec_of(following)['baseline_ref'] == selected


@pytest.mark.parametrize('schema', [1, 2])
@pytest.mark.parametrize('entry', ['promote', 'evidence'])
def test_control_cannot_promote_or_supply_evidence_even_with_matching_pointers(priv, schema, entry):
    from src.iteration import gates
    directory = priv / 'experiments' / 'control'
    _write(directory / 'spec.json', {'id': 'control', 'kind': 'judge_eval',
        'dataset': 'development', 'baseline_ref': 'j-0001', 'candidate_ref': 'j-0002',
        'data_ref': 'd-0001', 'protocol': {'gate_schema': schema},
        'source_audit': {'promotion_eligible': True}, 'material_repair': {'adoption_allowed': False}})
    _write(directory / 'state.json', {'status': 'finished', 'verdict': 'merge_to_iteration_baseline'})
    before = versions.POINTERS_PATH.read_bytes()
    with pytest.raises(ConfigError, match='重训控制实验'):
        if entry == 'promote':
            promote.promote_judge(directory.name)
        else:
            gates.evidence(directory)
    assert versions.POINTERS_PATH.read_bytes() == before


# ---------- 统计（runner 纯逻辑） ----------

@pytest.mark.parametrize('workers', [1, 4])
def test_judge_pack_generation_failure_uses_existing_failure_denominator(priv, monkeypatch, workers):
    rows = [{**_case(f'c{i}'), 'ai_replies': ['AI']} for i in range(3)]
    rows.append({**_case('refused'), 'generation_status': 'failed',
                 'generation_error': {'type': 'LLMRefusal', 'message': 'stop_reason=refusal'},
                 'generation_trace_ref': 'refusal-trace'})
    _write(priv / 'judge_eval' / 'pack-refusal' / 'pack.json', {'c0_gen_version': 'g-0001', 'rows': rows})
    # 本用例调用计数按旧两次判定协议（v6）钉死：1 题分歧 → 两轮补测
    settings = load_settings()
    settings['evaluation']['flip_verification']['extra_rounds_per_version'] = 2
    monkeypatch.setattr(experiment, 'load_settings', lambda: settings)
    exp = experiment.create_judge_eval_experiment('development', 'pack-refusal',
        {'llm': {'model': 'm9'}}, change='test model', exp_id='judge-refusal')
    calls = []
    class Scorer:
        def __init__(self, is_candidate):
            self.is_candidate = is_candidate
        def is_ai(self, case, replies):
            assert case['case_id'] != 'refused'
            calls.append((case['case_id'], self.is_candidate))
            return case['case_id'] == 'c0' or (self.is_candidate and case['case_id'] == 'c1')
    monkeypatch.setattr(runner, 'build_judge', lambda settings, info: Scorer(info['id'] != 'j-0001'))
    runner.run_judge_experiment(exp, workers=workers)
    state = experiment.state_of(exp)
    metrics = state['metrics']
    assert (metrics['attempted'], metrics['pairs'], metrics['failures']) == (4, 3, 1)
    assert metrics['failure_rate'] == .25
    assert metrics['identification_rate_baseline'] == .3333
    assert metrics['identification_rate_candidate'] == .6667
    assert metrics['net_win_confirmed'] == 1
    assert state['verdict'] == 'experiment_incomplete'
    assert len(calls) == 10  # 3 题初测 + 1 题两轮补测
    records, _ = runner._final_records(exp / 'cases.jsonl')
    failed = records['refused']
    assert failed['generation_trace_ref'] == 'refusal-trace'
    assert 'stop_reason=refusal' in failed['reason']
    trace = json.loads((exp / 'traces' / (failed['trace_ref'] + '.json')).read_text())
    assert trace['status'] == 'failed' and trace['operations'] == []


def test_final_records_last_state():
    import src.iteration.runner as r
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cases.jsonl"
        rows = ([dict(case_id=f"c{i}", status="ok", chat_type="group",
                      identified_baseline=True, identified_candidate=True,
                      baseline_latency_ms=1.0, candidate_latency_ms=1.0) for i in range(9)]
                + [{"case_id": f"c{i}", "status": "failed", "reason": "x"} for i in range(9, 10)]
                + [dict(case_id="c9", status="ok", chat_type="group",
                        identified_baseline=True, identified_candidate=True,
                        baseline_latency_ms=1.0, candidate_latency_ms=1.0)])
        p.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
        final, retries = r._final_records(p)
        assert retries == 1
        assert sum(1 for x in final.values() if x["status"] == "failed") == 0


# ---------- 失败恢复（#1 回归） ----------

def test_incomplete_keeps_running_and_failed_cases_retryable(priv, monkeypatch):
    exp = _mk_dev_exp(priv, monkeypatch, model="mX")
    # 模拟跑过一轮：3 题成功、1 题失败
    cases_path = exp / "cases.jsonl"
    ok_row = {"case_id": "d0", "status": "ok", "chat_type": "group",
              "identified_baseline": True, "identified_candidate": True,
              "baseline_latency_ms": 1.0, "candidate_latency_ms": 1.0}
    rows = [dict(ok_row, case_id=f"d{i}") for i in range(3)]
    rows.append({"case_id": "d3", "status": "failed", "reason": "boom"})
    cases_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    experiment.finish(exp, {"attempted": 6, 'pairs': 3, "failures": 1, "failure_rate": 1/6,
                           'identified_baseline': 3, 'identified_candidate': 3},
                      {"verdict": "experiment_incomplete", "reason": "超上限"})
    state = experiment.state_of(exp)
    assert state["status"] == "running", "incomplete 不算完赛，必须可恢复"

    # 恢复时的跳过集合只含成功题：失败题 d3 必须重试
    import src.iteration.runner as r
    final, _ = r._final_records(cases_path)
    done = {cid: rec for cid, rec in final.items() if rec.get("status") == "ok"}
    assert "d3" not in done and len(done) == 3


def test_judge_direction_and_oneshot_kind(priv):
    from src.iteration import protocol
    proto = {"max_failure_rate": 0.01, "dev_min_net_win_rate": 0.01, "formal_min_net_win_rate": 0.01}
    m = {"pairs": 100, "attempted": 100, "failures": 0, "failure_rate": 0.0,
         "identified_baseline": 40, "identified_candidate": 60,
         "wins": 20, "losses": 0, "wins_confirmed": 20, "losses_confirmed": 0,
         "net_win_confirmed": 20}
    # Judge 方向：识别数增多 + 净胜 → 通过
    assert protocol.decide(m, "fixed_test", proto, higher_is_better=True)["verdict"] == "adopt"
    # 生成器方向：同一数字必须拒绝
    assert protocol.decide(m, "fixed_test", proto)["verdict"] == "reject"


@pytest.mark.parametrize("wins, eligible", [(9, False), (10, True)])
def test_layered_formal_boundary_and_reuse(priv, monkeypatch, wins, eligible):
    from src.iteration import gates
    settings = load_settings()
    settings["evaluation"]["development"].update(total=1000, group_ratio=.5)
    # Exercise separate configurable gates independently of the current defaults.
    settings["evaluation"]["adoption"].update(
        dev_min_net_win_rate=.001, fixed_entry_min_net_win_rate=.01)
    monkeypatch.setattr(experiment, "load_settings", lambda: settings)
    _write(priv / "data/d-0001/dev_pool.jsonl", "\n".join(
        json.dumps(_case(f"d{i}", "group" if i % 2 else "private")) for i in range(1000)))
    dev = experiment.create_gen_experiment("development", "候选模型", {"llm": {"model": "m2"}})
    finish_with_cases(dev, wins=wins)
    promote.promote_gen(dev.name)
    spec = experiment.spec_of(dev)
    receipt = gates.fixed_entry("gen_ab", "d-0001", "g-0001", spec["candidate_ref"],
                                spec["protocol"], judge_ref="j-0001")
    assert receipt["eligible"] is eligible and receipt["required_net_win"] == 10
    before = (dev / "state.json").read_bytes()
    assert experiment.create_gen_experiment("development", "直接生产对比", against_production=True) == dev
    assert (dev / "state.json").read_bytes() == before
    if not eligible:
        # 固定答案即使不存在，也应先报告净胜不足。
        (priv / "data/d-0001/fixed_test.jsonl").unlink()
        with pytest.raises(ConfigError, match="未达到固定轮门槛"):
            experiment.create_gen_experiment("fixed_test", "不应读取固定答案")


@pytest.mark.parametrize("mutation, message", [
    ("missing_case", "逐题记录不完整"), ("votes", "票数不完整"),
    ("failure", "失败题"), ("model", "条件.*变化"),
    ("data", "数据指纹已变化"), ("source", "边界核验"),
    ("metrics", "汇总.*不一致")])
def test_development_promotion_rejects_invalid_evidence(priv, monkeypatch, mutation, message):
    dev = _mk_dev_exp(priv, monkeypatch)
    finish_with_cases(dev)
    spec = experiment.spec_of(dev)
    rows = [json.loads(s) for s in (dev / "cases.jsonl").read_text().splitlines()]
    if mutation == "missing_case":
        rows.pop()
    elif mutation == "votes":
        rows[0]["flip_verified"]["baseline_votes"].pop()
    elif mutation == "failure":
        rows[-1]["status"] = "failed"
    elif mutation == "model":
        from src.iteration import gates
        monkeypatch.setattr(gates, 'verify_learning', gates.verify_materials)
        path = priv / "generators" / spec["candidate_ref"] / "persona.md"
        path.chmod(0o644)
        path.write_text("changed")
    elif mutation == "data":
        path = priv / "data/d-0001/dev_pool.jsonl"
        data_rows = [json.loads(line) for line in path.read_text().splitlines()]
        data_rows[0]["context"] = "新问题"
        path.write_text("\n".join(json.dumps(row) for row in data_rows))
    elif mutation == "source":
        spec["source_audit"] = {"promotion_eligible": False}
        _write(dev / "spec.json", spec)
    elif mutation == "metrics":
        state = experiment.state_of(dev)
        state["metrics"]["net_win_confirmed"] = 99
        _write(dev / "state.json", state)
    _write(dev / "cases.jsonl", "\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ConfigError, match=message):
        promote.promote_gen(dev.name)
    assert versions.load_pointers()["iteration_gen"] == "g-0001"


def test_fixed_receipt_rejects_changed_development_evidence(priv, monkeypatch):
    dev = _mk_dev_exp(priv, monkeypatch)
    finish_with_cases(dev)
    promote.promote_gen(dev.name)
    fixed = experiment.create_gen_experiment("fixed_test", "固定验收")
    _finish_exp(fixed, "adopt")
    with (dev / "cases.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ConfigError, match="准入证据已变化"):
        promote.promote_gen(fixed.name)
    assert versions.load_pointers()["production_gen"] == "g-0001"


def test_validation_pack_build_requires_entry_before_reading_answers(priv, monkeypatch):
    from argparse import Namespace
    from scripts import evaluate_judge
    (priv / "data/d-0001/fixed_test.jsonl").unlink()
    with pytest.raises(ConfigError, match="直接比较"):
        evaluate_judge.cmd_build(Namespace(kind="validation", sample=1000, reuse_generations=False))


def test_fixed_judge_rejects_candidate_changes_before_pack_read(priv):
    arguments = dict(dataset='fixed_test', pack_id='pack-validation-does-not-exist',
                     judge_overrides={'llm': {'model': 'new'}}, change='invalid fixed request')
    with pytest.raises(ConfigError, match='锁定'):
        experiment.create_judge_eval_experiment(**arguments)


def test_fixed_judge_explicit_candidate_requires_admission_before_pack_read(priv, monkeypatch):
    from src.iteration import gates
    calls = []

    def reject(*arguments):
        calls.append(arguments)
        raise ConfigError('candidate not admitted')

    monkeypatch.setattr(gates, 'require_fixed_entry', reject)
    with pytest.raises(ConfigError, match='candidate not admitted'):
        experiment.create_judge_eval_experiment('fixed_test', 'pack-validation-does-not-exist', {},
            'explicit fixed candidate', candidate_ref='j-0002')
    assert calls[0][:4] == ('judge_eval', 'd-0001', 'j-0001', 'j-0002')


def test_fixed_judge_explicit_candidate_is_frozen_without_pointer_changes(priv, monkeypatch):
    from src.iteration import gates
    candidate = versions.create_judge_version({'mode': 'pairwise_llm', 'llm': {'model': 'candidate'}}, {})
    before = versions.POINTERS_PATH.read_bytes()
    admissions = []
    monkeypatch.setattr(gates, 'require_fixed_entry', lambda *args: admissions.append(args))
    _write(priv / 'judge_eval/pack-validation-explicit/pack.json', {
        'c0_gen_version': 'g-0001', 'rows': [
            {**_case(f'f{index}'), 'ai_replies': ['AI']} for index in range(6)]})
    directory = experiment.create_judge_eval_experiment('fixed_test', 'pack-validation-explicit', {},
        'explicit fixed candidate', candidate_ref=candidate)
    spec = experiment.spec_of(directory)
    info = versions.judge_dir(candidate)
    assert spec['baseline_ref'] == 'j-0001'
    assert spec['candidate_ref'] == candidate
    assert spec['candidate_fingerprint'] == experiment._candidate_fingerprint(info['config'], info['dir'])
    assert admissions[0][:4] == ('judge_eval', 'd-0001', 'j-0001', candidate)
    assert versions.POINTERS_PATH.read_bytes() == before
