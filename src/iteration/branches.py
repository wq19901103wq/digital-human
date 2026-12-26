"""并行实验分支：不可变提案/轮次，生产晋升后在新基线上重放改动。"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import time
from pathlib import Path

from src.infrastructure.config import ConfigError
from src.infrastructure.config import load_settings
from src.infrastructure.config import sha256_file
from src.infrastructure.config import valid_name
from . import datasets, experiment, gates, jobs as job_status, protocol, versions
from src.infrastructure.storage import write_json

_MISSING = object()
_RESULTS_ONLY = {"development_complete", "fixed_complete"}
TERMINAL = _RESULTS_ONLY | {"rejected", "superseded", "promoted", "integrated", "conflict", "blocked", "development_accepted"}


_name = valid_name


def _root(name: str) -> Path:
    return versions.PRIVATE / "branches" / _name(name, 80)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def basis() -> dict:
    ptr = versions.load_pointers()
    return {key: ptr[key] for key in ("data", "production_gen", "production_judge")}


def _version(kind: str, ref: str) -> dict:
    return versions.load_generator(ref) if kind == "gen" else versions.judge_dir(ref)


def _snapshot(kind: str, ref: str) -> dict:
    info = _version(kind, ref)
    cfg = copy.deepcopy(info["config"])
    if kind == "gen":
        cfg.pop("data_version", None)
        cfg.pop("persona_sha256", None)
        names = ["persona.md", *[str(p.relative_to(info["dir"]))
                                 for p in sorted((info["dir"] / "scenarios").rglob("*")) if p.is_file()]]
        if (info["dir"] / "learning.json").is_file():
            names.append("learning.json")
        names.extend(str(p.relative_to(info['dir']))
                     for p in sorted((info['dir'] / 'ranker').rglob('*')) if p.is_file())
    else:
        names = ["prompt.md", *cfg.pop("assets", {})]
        cfg.pop("prompt_sha256", None)
    return {"config": cfg, "assets": {name: (info["dir"] / name).read_bytes() for name in names}}


def _copy(value):
    return _MISSING if value is _MISSING else copy.deepcopy(value)


def rebase(base, proposed, current, path=""):
    """三方合并；只重放分支改动，同字段不同改动拒绝自动选择。"""
    if proposed == base:
        return _copy(current)
    if current == base or current == proposed:
        return _copy(proposed)
    if all(isinstance(value, dict) for value in (base, proposed, current)):
        out = {}
        for key in sorted(base.keys() | proposed.keys() | current.keys()):
            merged = rebase(base.get(key, _MISSING), proposed.get(key, _MISSING),
                            current.get(key, _MISSING), f"{path}.{key}".strip("."))
            if merged is not _MISSING:
                out[key] = merged
        return out
    raise ConfigError(f"重放冲突: {path}（分支和新全量修改了同一字段/资产）")


def _create_version(kind: str, snapshot: dict, data_ref: str) -> str:
    if kind == "judge":
        cfg = copy.deepcopy(snapshot["config"])
        assets = snapshot["assets"]
        cfg["assets"] = {name: hashlib.sha256(blob).hexdigest()
                         for name, blob in assets.items() if name != "prompt.md"}
        return versions.create_judge_version(cfg, {"origin": "branch"}, assets=assets)
    with tempfile.TemporaryDirectory(prefix="branch-", dir=versions.PRIVATE) as temp:
        source = Path(temp)
        (source / "scenarios").mkdir()
        for name, blob in snapshot["assets"].items():
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
        return versions.create_generator_version(snapshot["config"], data_ref, source_dir=source)


def _pack_info(pack_ref: str, current: dict, dataset: str, *, sealed: bool = False) -> dict:
    _name(pack_ref)
    path = versions.PRIVATE / "judge_eval" / pack_ref / "pack.json"
    if not path.exists():
        raise ConfigError(f"评估包不存在: {pack_ref}")
    if ("validation" in pack_ref) != (dataset == "fixed_test"):
        raise ConfigError("开发轮使用 calibration 包；固定轮必须使用 validation 包")
    if sealed:
        # 提交只冻结已有验证包的引用和内容指纹；达标后才解析题目。
        return {"ref": pack_ref, "sha256": sha256_file(path), "sealed_basis": current}
    pack = _read(path)
    if pack.get("c0_gen_version") != current["production_gen"]:
        raise ConfigError(f"评估包 {pack_ref} 不是当前生产生成器的产物")
    if pack.get("data_ref", current["data"]) != current["data"]:
        raise ConfigError(f"评估包 {pack_ref} 数据版本不一致")
    rows = pack.get("rows", [])
    if not rows or len({str(row["case_id"]) for row in rows}) != len(rows):
        raise ConfigError("评估包为空或题目 ID 重复")
    return {"ref": pack_ref, "sha256": sha256_file(path)}


def _accepted_source(name: str, kind: str, current: dict) -> dict:
    """Reuse a completed adoption receipt as a development starting point.

    This neither re-adopts a version nor re-signs its historical learning guard.
    New trials still bind and verify both models under the current source rules.
    """
    path = _root(name) / 'state.json'
    state = _read(path) if path.is_file() else {}
    accepted = state.get('development', {})
    if state.get('kind') != kind or accepted.get('basis') != current or not accepted.get('experiment_id'):
        raise ConfigError('来源分支没有同条件、已通过的开发版')
    directory = experiment.load_experiment(accepted['experiment_id'])
    spec, result = experiment.spec_of(directory), experiment.state_of(directory)
    record = round_of(spec['branch_round'])
    if (record['name'] != name or record['basis'] != current or spec.get('production_basis') != current
            or record.get('candidate_ref') != accepted.get('candidate_ref')
            or spec.get('candidate_ref') != accepted.get('candidate_ref')
            or spec.get('kind') != (experiment.KIND_GEN_AB if kind == 'gen' else experiment.KIND_JUDGE_EVAL)
            or accepted['experiment_id'] != _trial_id(record, 'development')
            or spec.get('dataset') != 'development' or result.get('status') != 'finished'
            or result.get('verdict') != 'merge_to_iteration_baseline'):
        raise ConfigError('来源分支的开发采用记录与正式实验不一致')
    gates.require_promotable(spec)
    gates.verify_materials(spec, historical_directory=directory)
    metrics = gates.confirmed_metrics(directory,
        gates.development_rows(spec, historical_directory=directory), spec)
    if protocol.decide(metrics, 'development', spec['protocol'])['verdict'] != 'merge_to_iteration_baseline':
        raise ConfigError('来源开发版缺少完整确认净胜')
    return {**accepted, 'branch': name, 'spec_sha256': sha256_file(directory / 'spec.json')}


@versions.transaction
def submit(name: str, kind: str, change: str, *, overrides: dict | None = None,
           candidate_ref: str | None = None, development_pack: str | None = None,
           validation_pack: str | None = None, saved_draw_manifest: str | None = None,
           prompt_recipe: str | None = None, from_branch: str | None = None,
           revalidate: bool = False, stage: str | None = None, reuse_development: str | None = None,
           reuse_fixed: str | None = None, smoke: bool = False, auto_adopt: bool = False) -> dict:
    """创建/更新一个方向。每次提交冻结新的提案；已有在途实验保留。

    revalidate=True 仅允许在分支已完成开发晋级（stage_limit=fixed_test）且
    提案候选 == 已接受开发候选时跳过"与全量相同"检查——目的是在执行器
    演进（如模块化重构）后以当前代码重跑固定验收；提案记录 revalidate 意图。"""
    root = _root(name)
    if kind not in {"gen", "judge"} or not change.strip():
        raise ConfigError("需要 gen/judge 类型和非空改动说明")
    if saved_draw_manifest is not None and kind != 'judge':
        raise ConfigError('Saved development draws require a Judge branch')
    if sum(map(bool, (overrides, candidate_ref, prompt_recipe))) != 1:
        raise ConfigError("提供非空 overrides、candidate_ref 或 prompt_recipe，三选一")
    if prompt_recipe and kind != 'gen':
        raise ConfigError('prompt_recipe requires a generator branch')
    state_path = root / "state.json"
    state = _read(state_path) if state_path.exists() else {"name": name, "kind": kind, "rounds": []}
    if state["kind"] != kind:
        raise ConfigError("已有分支不能改变 gen/judge 类型")
    current = basis()
    packs = {}
    if kind == "judge":
        if not development_pack:
            raise ConfigError("Judge 分支必须提供开发校准包")
        packs = {ds: _pack_info(ref, current, ds, sealed=ds == 'fixed_test') for ds, ref in
                 (("development", development_pack), ("fixed_test", validation_pack)) if ref}
    origin = current[f"production_{kind}"]
    accepted = state.get('development', {})
    if reuse_fixed is not None and (not revalidate or smoke or stage == 'development'):
        raise ConfigError('Fixed pair reuse requires revalidation of an accepted candidate')
    if revalidate:
        # 先于候选/来源分支解析执行：revalidate 请求条件不符时尽早拒绝，
        # 且不允许借 --from-branch 替换本分支接受记录。
        if kind != 'gen':
            raise ConfigError('revalidate 仅限 gen 分支（Judge 分支的固定轮复用路径未定义），拒绝提交')
        if from_branch is not None:
            raise ConfigError('revalidate 禁止与 --from-branch 组合：接受记录必须来自本分支')
        if not (state.get('stage_limit') == 'fixed_test' and candidate_ref and
                accepted.get('candidate_ref') == candidate_ref and
                accepted.get('basis') == current):
            raise ConfigError('revalidate 仅限已通过开发晋级、候选与基线均未变的分支'
                              '（重跑固定验收），禁止用于绕过迭代检查')
    if from_branch is not None:
        accepted = _accepted_source(from_branch, kind, current)
    development_ref = accepted.get('candidate_ref') if accepted.get('basis') == current else origin
    before = _snapshot(kind, development_ref)
    if prompt_recipe:
        from .training import generator_with_prompt_recipe
        candidate_ref = generator_with_prompt_recipe(current['data'], development_ref, prompt_recipe)
    if candidate_ref:
        _name(candidate_ref)
        after = _snapshot(kind, candidate_ref)
        if kind == "gen" and not prompt_recipe:
            from .materials import validation
            validation.require_materials(current["data"], [_version(kind, candidate_ref)["dir"]])
    else:
        if {"data_version", "persona_sha256", "prompt_sha256", "assets"} & overrides.keys():
            raise ConfigError("资产/指纹变更请提交完整候选版本，不能只覆盖指纹")
        after = {**before, "config": experiment._merge(before["config"], overrides)}
    if before == after and not revalidate:
        raise ConfigError("提案与当前全量相同，没有可迭代的改动")
    candidate_ref = candidate_ref or _create_version(kind, after, current["data"])
    replay_binding = None
    if saved_draw_manifest is not None:
        from .draw_replay import manifest
        pack = _read(versions.PRIVATE / 'judge_eval' / development_pack / 'pack.json')
        replay_binding, _ = manifest(saved_draw_manifest, pack, _version(kind, development_ref),
                                     _version(kind, candidate_ref))
    rev_dir = root / "revisions"
    revision = versions._next_id([p.stem for p in rev_dir.glob("*.json")], "v")
    proposal = {"name": name, "kind": kind, "revision": revision, "change": change.strip(),
                "basis": current, "origin_ref": origin, "candidate_ref": candidate_ref,
                "development_ref": development_ref,
                "packs": packs, "protocol": experiment._protocol_snapshot(load_settings()),
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if kind == 'gen':
        proposal['protocol'] = experiment.generation_protocol(proposal['protocol'],
            before['config'], after['config'])
    if reuse_development is not None:
        from . import development_reuse
        if (kind != 'gen' or smoke or revalidate or from_branch or development_ref != origin
                or proposal['protocol']['flip_extra_rounds'] != 0):
            raise ConfigError('Pair reuse requires a direct single-draw generator development trial')
        proposal['development_reuse'] = development_reuse.source(reuse_development, name, current, candidate_ref)
    if revalidate:
        proposal['revalidate'] = True
        if reuse_fixed is not None:
            from . import development_reuse
            proposal['fixed_reuse'] = development_reuse.source(reuse_fixed, name, current, candidate_ref, fixed=True)
    if replay_binding is not None:
        proposal['saved_draw_replay'] = replay_binding
    if from_branch is not None:
        proposal['development_source'] = accepted
    write_json(rev_dir / f"{revision}.json", proposal)
    state.update(revision=revision, paused=False,
                 stage_limit=stage or ('fixed_test' if revalidate else 'development'),
                 smoke=smoke, auto_adopt=auto_adopt)
    write_json(state_path, state)
    return proposal


def round_of(ref: str) -> dict:
    parts = ref.split("/")
    if len(parts) != 2:
        raise ConfigError(f"非法分支轮次: {ref}")
    name, rid = map(_name, parts)
    return _read(_root(name) / "rounds" / f"{rid}.json")


def _save_round(record: dict) -> None:
    write_json(_root(record["name"]) / "rounds" / f"{record['id']}.json", record)


def _trial_id(record: dict, dataset: str) -> str:
    stage = {"smoke": "smoke", "development": "dev", "entry": "entry", "fixed_test": "fixed"}[dataset]
    return f"branch-{record['name']}-{record['id']}-{stage}"


def _development_id(record: dict) -> str:
    return record.get('carried_development_id') or _trial_id(record, 'development')


def _continue_fixed(state: dict, proposal: dict, current: dict, record: dict) -> None:
    """Reuse accepted development under unchanged or compatible data conditions."""
    old_basis = proposal['basis']
    accepted = state.get('development', {})
    if (state['kind'] != 'gen' or state.get('stage_limit') != 'fixed_test' or
            accepted.get('candidate_ref') != proposal['candidate_ref'] or
            accepted.get('basis') != old_basis or
            any(current[k] != old_basis[k] for k in ('production_gen', 'production_judge'))):
        raise ConfigError('数据版本已变化：需提交基于新数据的提案，禁止自动换样本')
    datasets.fixed_refresh_compatible(old_basis['data'], current['data'], required=True)
    receipt = gates.require_fixed_entry(experiment.KIND_GEN_AB, current['data'],
        current['production_gen'], proposal['candidate_ref'], proposal['protocol'],
        judge_ref=current['production_judge'], evidence_id=accepted['experiment_id'])
    record.update(phase='fixed_test', baseline_ref=current['production_gen'],
        candidate_ref=proposal['candidate_ref'], carried_development_id=accepted['experiment_id'],
        development_comparison=receipt)


def _carry_development(state, record):
    """Continue the interrupted proposal, never select a source by score."""
    if (not state['rounds'] or record['protocol'].get('flip_extra_rounds') != 0
            or 'development_reuse' in record):
        return
    previous = round_of(f"{state['name']}/{state['rounds'][-1]}")
    current, old = record['basis'], previous['basis']
    if (previous['phase'] != 'superseded' or previous['revision'] != record['revision']
            or previous.get('baseline_ref') != old['production_gen']
            or record['baseline_ref'] != current['production_gen']
            or old['production_gen'] == current['production_gen']
            or any(old[key] != current[key] for key in ('data', 'production_judge'))):
        return
    source_id = _development_id(previous)
    path = versions.PRIVATE / 'experiments' / source_id / 'cases.jsonl'
    if path.exists() and any(row['status'] == 'ok' for row in protocol.summarize_final_records(path)[0].values()):
        from . import development_reuse
        record['development_reuse'] = development_reuse.source(
            source_id, state['name'], current, record['candidate_ref'])


def _new_round(state: dict, proposal: dict, current: dict) -> dict:
    rounds_dir = _root(state["name"]) / "rounds"
    rid = versions._next_id([p.stem for p in rounds_dir.glob("*.json")], "r")
    record = {"id": rid, "name": state["name"], "kind": state["kind"],
              "revision": proposal["revision"], "basis": current, "phase": "preparing",
              "origin_ref": proposal["origin_ref"], "protocol": proposal["protocol"],
              "change": proposal["change"], "packs": {},
              "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        if current == proposal['basis'] and 'development_reuse' in proposal:
            record['development_reuse'] = proposal['development_reuse']
        if proposal.get('saved_draw_replay'):
            if current != proposal['basis']:
                raise ConfigError('Saved development draws require a new proposal after production changes')
            record['saved_draw_replay'] = proposal['saved_draw_replay']
        accepted = state.get('development', {})
        reuse_development = (state['kind'] == 'gen' and state.get('stage_limit') == 'fixed_test'
                             and current == proposal['basis']
                             and accepted.get('basis') == current
                             and accepted.get('candidate_ref') == proposal['candidate_ref'])
        if current["data"] != proposal["basis"]["data"] or reuse_development:
            _continue_fixed(state, proposal, current, record)
            if current == proposal['basis'] and 'fixed_reuse' in proposal:
                record['fixed_reuse'] = proposal['fixed_reuse']
            _save_round(record)
            state['rounds'].append(rid)
            write_json(_root(state['name']) / 'state.json', state)
            return record
        old = _snapshot(state["kind"], proposal["origin_ref"])
        proposed = _snapshot(state["kind"], proposal["candidate_ref"])
        base_ref = current[f"production_{state['kind']}"]
        latest = _snapshot(state["kind"], base_ref)
        merged = rebase(old, proposed, latest)
        if merged == latest:
            record.update(phase="integrated", reason="分支改动已包含在当前全量中")
        else:
            candidate = (proposal["candidate_ref"] if merged == proposed else
                         _create_version(state["kind"], merged, current["data"]))
            development_ref = proposal.get('development_ref', base_ref) if current == proposal['basis'] else base_ref
            record.update(baseline_ref=development_ref, candidate_ref=candidate)
            if state["kind"] == "gen":
                _carry_development(state, record)
            if state["kind"] == "judge":
                from .branch_packs import prepare
                record["packs"]["development"] = prepare(proposal["packs"]["development"], current, "development")
                record['fixed_pack_source'] = proposal['packs'].get('fixed_test')
    except ConfigError as exc:
        record.update(phase="conflict" if "重放冲突" in str(exc) else "blocked", reason=str(exc))
    _save_round(record)
    state["rounds"].append(rid)
    write_json(_root(state["name"]) / "state.json", state)
    return record


def _ensure_trial(record: dict, dataset: str) -> Path:
    exp_id = _trial_id(record, dataset)
    path = versions.PRIVATE / "experiments" / exp_id
    if (path / "spec.json").exists():
        # Polling is not execution. The worker checks sources on every start or
        # resume, and promotion checks them again before changing adopted state.
        return path
    if basis() != record["basis"]:
        raise ConfigError("全量已前进，不能在过期轮次上创建新评测")
    smoke = dataset == "smoke"
    actual_dataset = "development" if smoke or dataset == "entry" else dataset
    entry = None
    if dataset == "fixed_test":
        dev = experiment.load_experiment(_development_id(record))
        if experiment.state_of(dev).get("verdict") != "merge_to_iteration_baseline" or \
                experiment.state_of(dev).get("status") != "finished":
            raise ConfigError("开发实验尚未通过，不能进入固定验收")
        if record['protocol'].get('gate_schema', 1) >= 2:
            entry = _entry(record, required=True)
    kind = record["kind"]
    baseline_ref = record['basis'][f'production_{kind}'] if dataset in ('entry', 'fixed_test') else record['baseline_ref']
    baseline = _version(kind, baseline_ref)
    candidate = _version(kind, record["candidate_ref"])
    if kind == 'gen' and experiment.generation_protocol(
            record['protocol'], baseline['config'], candidate['config']) != record['protocol']:
        raise ConfigError('重放后的生成器与冻结回复协议不符，请重新提交')
    data_dir = versions.data_version_dir(record["basis"]["data"])
    diff = protocol.config_diff(baseline["config"], candidate["config"])
    if kind == "gen":
        diff += experiment._asset_diff(baseline["dir"], candidate["dir"])
        data_dir = versions.data_version_dir(record["basis"]["data"])
        from . import acceptance
        receipt = None
        if dataset == 'fixed_test' and acceptance.exists(record['basis']['data']):
            receipt = acceptance.claim(_acceptance_spec(record))
            cases = acceptance.rows(receipt)
        else:
            cases = [json.loads(line) for line in datasets.case_path(data_dir, actual_dataset).read_text().splitlines() if line.strip()]
        if not smoke:
            experiment._verify_composition(cases, actual_dataset)
            experiment._verify_pool_minimum(data_dir)
    else:
        pack_ref = record["packs"][actual_dataset]
        _pack_info(pack_ref, record["basis"], actual_dataset)
    fp = experiment._candidate_fingerprint(candidate["config"], candidate["dir"])
    spec = {"id": exp_id, "kind": experiment.KIND_GEN_AB if kind == "gen" else experiment.KIND_JUDGE_EVAL,
            "dataset": actual_dataset, "single_change": record["change"], "role": "production vs branch",
            "baseline_ref": baseline_ref, "candidate_ref": record["candidate_ref"],
            "candidate_source_ref": baseline_ref, "candidate_fingerprint": fp,
            "judge_ref": record["basis"]["production_judge"], "data_ref": record["basis"]["data"],
            "config_diff": diff, "protocol": record["protocol"], "smoke": smoke,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "smoke_limit": 2 if smoke else None,
            "branch_round": f"{record['name']}/{record['id']}", "production_basis": record["basis"],
            "against_production": dataset == 'entry', "branch_stage": dataset}
    if dataset == 'fixed_test':
        if kind == 'gen' and receipt:
            spec['acceptance'] = receipt
        elif kind == 'judge':
            pack = _read(versions.PRIVATE / 'judge_eval' / record['packs'][actual_dataset] / 'pack.json')
            if pack.get('acceptance'):
                spec['acceptance'] = pack['acceptance']
                spec['generator_ref'] = pack['c0_gen_version']
    if kind == "judge":
        spec["pack_ref"] = record["packs"][actual_dataset]
        spec["pack_sha256"] = sha256_file(versions.PRIVATE / "judge_eval" / spec["pack_ref"] / "pack.json")
        if record.get('saved_draw_replay') and actual_dataset == 'development':
            from .draw_replay import manifest
            binding = record['saved_draw_replay']
            if sha256_file(Path(binding['path'])) != binding['sha256']:
                raise ConfigError('Saved development observation manifest changed')
            pack = _read(versions.PRIVATE / 'judge_eval' / spec['pack_ref'] / 'pack.json')
            checked, _ = manifest(binding['path'], pack, baseline, candidate)
            spec['saved_draw_replay'] = checked
    else:
        from .data_guard import generation_snapshot
        spec["trigger_preflight"] = False
        spec["data_snapshot"] = generation_snapshot(cases[:2] if smoke else cases, data_dir,
                                                     [baseline["config"], candidate["config"]])
    if record['protocol'].get('gate_schema', 1) >= 2:
        counterpart = (_version('gen', record['basis']['production_gen']) if kind == 'judge' else
                       _version('judge', record['basis']['production_judge']))
        spec['purpose_snapshot'] = datasets.snapshot(data_dir)
        spec['source_audit'] = datasets.static_sources(data_dir, [baseline['dir'], candidate['dir'], counterpart['dir']], actual_dataset)
        if dataset == 'fixed_test':
            datasets.acceptance_available(data_dir, exp_id)
            if spec['source_audit'].get('promotion_eligible') is False:
                raise ConfigError('静态学习来源尚未核验，禁止进入固定验收')
        if entry:
            spec['fixed_entry'] = entry
    if dataset == 'development' and 'development_reuse' in record:
        spec['development_reuse'] = record['development_reuse']
        if 'rebase' in record['development_reuse']:
            spec['single_change'] += '（开发成绩含原基线成功配对）'
    if dataset == 'fixed_test' and 'fixed_reuse' in record:
        spec['fixed_reuse'] = record['fixed_reuse']
    spec['evaluation_materials'] = gates.materials(spec)
    gates.bind_learning(spec)
    spec["fingerprint"] = experiment._fingerprint(spec, diff)
    experiment.write_spec(path, spec)
    if 'development_reuse' in spec or 'fixed_reuse' in spec:
        from . import development_reuse
        development_reuse.seed(path)
    return path


@versions.transaction
def promote_experiment(exp_id: str) -> dict:
    """生产推进采用同一个实例锁，核对完整生产快照，旧结果不得覆盖新全量。"""
    from .promote import _require_finished
    exp_dir, spec, state = _require_finished(exp_id)
    record = round_of(spec["branch_round"])
    branch_state = _read(_root(record["name"]) / "state.json")
    if branch_state["revision"] != record["revision"] or branch_state.get("paused"):
        raise ConfigError("提案已更新或分支已暂停，禁止推全旧轮次")
    if spec.get("against_production"):
        raise ConfigError("生产对比只用于固定轮准入")
    if exp_id != _trial_id(record, spec["dataset"]) or spec["candidate_ref"] != record["candidate_ref"]:
        raise ConfigError("实验与分支轮次不一致")
    required = "merge_to_iteration_baseline" if spec["dataset"] == "development" else "adopt"
    if state.get("verdict") != required:
        raise ConfigError(f"实验未达到 {required}，禁止推全")
    ptr = versions.load_pointers()
    # 崩溃恢复：指针和采用凭证一起原子写入，避免已推全后重复操作。
    receipt = ptr.get("branch_promotions", {}).get(exp_id)
    if receipt == record["candidate_ref"]:
        record.update(phase="promoted", promoted_by=exp_id)
        _save_round(record)
        return ptr
    if basis() != record["basis"] or spec["production_basis"] != record["basis"]:
        raise ConfigError("生产基线/数据/Judge 已前进：旧实验已过期，必须在新全量上重测")
    if spec["dataset"] == "development":
        if spec['protocol'].get('gate_schema', 1) >= 2:
            gates.require_development(exp_dir)
            branch_state['development'] = {'candidate_ref': spec['candidate_ref'], 'basis': record['basis'],
                                           'experiment_id': exp_id}
            write_json(_root(record['name']) / 'state.json', branch_state)
            if branch_state.get('stage_limit', 'development') == 'development':
                record.update(phase='development_accepted', reason='已保留有收益的开发版；本分支仅运行开发比较')
                _save_round(record)
        return ptr  # 各分支保留自己的开发版，不争抢共享 iteration 指针。
    dev = experiment.load_experiment(_development_id(record))
    if experiment.state_of(dev).get("status") != "finished" or \
            experiment.state_of(dev).get("verdict") != "merge_to_iteration_baseline":
        raise ConfigError("缺少同轮候选的开发通过证据")
    if spec["protocol"].get("gate_schema", 1) >= 2:
        gates.verify_fixed_receipt(spec)
    _version(record["kind"], record["candidate_ref"])
    prod_key, iteration_key = f"production_{record['kind']}", f"iteration_{record['kind']}"
    old = ptr[prod_key]
    ptr[prod_key] = record["candidate_ref"]
    if ptr[iteration_key] == old:
        ptr[iteration_key] = record["candidate_ref"]
    ptr.setdefault("branch_promotions", {})[exp_id] = record["candidate_ref"]
    versions.save_pointers(ptr)
    record.update(phase="promoted", promoted_by=exp_id)
    _save_round(record)
    return ptr


def _entry(record, *, required=False):
    check = gates.require_fixed_entry if required else gates.fixed_entry
    return check(experiment.KIND_GEN_AB if record['kind'] == 'gen' else experiment.KIND_JUDGE_EVAL,
        record['basis']['data'], record['basis'][f"production_{record['kind']}"], record['candidate_ref'],
        record['protocol'], judge_ref=record['basis']['production_judge'],
        development_pack=record['packs'].get('development'),
        evidence_id=record.get('carried_development_id'))



def _acceptance_spec(record):
    return {'id': _trial_id(record, 'fixed_test'), 'kind': experiment.KIND_GEN_AB if record['kind'] == 'gen' else experiment.KIND_JUDGE_EVAL,
            'data_ref': record['basis']['data'], 'baseline_ref': record['basis'][f"production_{record['kind']}"],
            'candidate_ref': record['candidate_ref'], 'judge_ref': record['basis']['production_judge'],
            'generator_ref': record['basis']['production_gen'] if record['kind'] == 'judge' else None, 'protocol': record['protocol']}


def _fixed_job(record):
    path = versions.PRIVATE / 'experiments' / _trial_id(record, 'fixed_test')
    if (path / 'spec.json').exists():
        return {'kind': 'experiment', 'id': path.name}
    if record['kind'] == 'judge' and 'fixed_test' not in record['packs']:
        if record['protocol'].get('gate_schema', 1) >= 2:
            _entry(record, required=True)
        from .branch_packs import prepare, prepare_batch
        from . import acceptance
        source = record.get('fixed_pack_source')
        if source is None:
            if not acceptance.exists(record['basis']['data']):
                raise ConfigError('Judge 固定验收需要验证包或固定题清单')
            receipt = acceptance.claim(_acceptance_spec(record))
            record['packs']['fixed_test'] = prepare_batch(receipt, record['basis'])
        else:
            if 'sealed_basis' in source:
                checked = _pack_info(source['ref'], source['sealed_basis'], 'fixed_test')
                if checked['sha256'] != source['sha256']:
                    raise ConfigError('原评估包已变化，禁止偷偷换样本')
            record['packs']['fixed_test'] = prepare(source, record['basis'], 'fixed_test')
        _save_round(record)
    pack = record['packs'].get('fixed_test')
    if pack:
        job = {'kind': 'pack', 'id': pack}
        task = job_status.snapshot(job)
        if task['active'] or not task['finished']:
            return job
    return {'kind': 'experiment', 'id': _ensure_trial(record, 'fixed_test').name}


def _phase_job(record):
    phase = record['phase']
    if phase == 'preparing':
        pack = record['packs'].get('development')
        return {'kind': 'pack', 'id': pack} if pack else None
    job = {'kind': 'experiment', 'id': _trial_id(record, phase)}
    if phase == 'fixed_test' and not (job_status.directory(job) / 'spec.json').exists():
        pack = record['packs'].get('fixed_test')
        if pack:
            return {'kind': 'pack', 'id': pack}
    return job


@versions.transaction
def advance(name: str | None = None, *, waiting: set | None = None) -> list[dict]:
    """推进所有分支的状态机，返回可调度任务；模型调用均在锁外的独立进程。"""
    jobs = []
    for path in sorted((versions.PRIVATE / "branches").glob("*/state.json")):
        if name is not None and path.parent.name != name:
            continue
        state = _read(path)
        if state.get("paused"):
            continue
        root = path.parent
        proposal = _read(root / "revisions" / f"{state['revision']}.json")
        record = round_of(f"{state['name']}/{state['rounds'][-1]}") if state["rounds"] else None
        current = basis()
        stage_limit = state.get('stage_limit', 'development')
        smoke = state.get('smoke', False)
        auto_adopt = state.get('auto_adopt', False)
        if record and versions.load_pointers().get("branch_promotions", {}).get(
                _trial_id(record, "fixed_test")) == record.get("candidate_ref") and record.get("candidate_ref"):
            record["phase"] = "promoted"
            _save_round(record)
        if record and record["phase"] not in TERMINAL:
            phase = record['phase']
            job = _phase_job(record)
            task = job_status.snapshot(job) if job else {}
            stale = record['basis'] != current or record['revision'] != state['revision']
            limited = ((phase == 'smoke' and not smoke) or
                       (phase in ('entry', 'fixed_test') and stage_limit == 'development'))
            if task.get('active') and (stale or limited or task['finished']):
                if waiting is not None:
                    waiting.add((job['kind'], job['id']))
                continue
            if stale:
                if (record['revision'] == state['revision'] and job and job['kind'] == 'experiment'
                        and task['finished'] and (phase == 'fixed_test' or
                            (phase == 'development' and stage_limit == 'development'))):
                    record.update(phase='fixed_complete' if phase == 'fixed_test' else 'development_complete',
                                  reason='对照已完成，保留原基线结果')
                    _save_round(record)
                    continue
                record.update(phase="superseded", reason="全量或提案已更新，开启新轮次")
                _save_round(record)
        if record and record["phase"] in TERMINAL:
            if record["revision"] == state["revision"] and (record["basis"] == current or
                    record["phase"] in _RESULTS_ONLY | {"promoted", "integrated"}):
                continue
            record = None
        if record is None:
            record = _new_round(state, proposal, current)
        if record["phase"] in TERMINAL:
            continue
        try:
            if record["phase"] == "preparing":
                pack = record["packs"].get("development")
                if pack:
                    job = {"kind": "pack", "id": pack}
                    task = job_status.snapshot(job)
                    if not task['finished'] or task['active']:
                        jobs.append(job)
                        continue
                record["phase"] = "smoke" if smoke else "development"
                _save_round(record)
            if record["phase"] == "smoke":
                development = versions.PRIVATE / "experiments" / _trial_id(record, "development")
                if not smoke or (development / "spec.json").exists():
                    job = {'kind': 'experiment', 'id': _trial_id(record, 'smoke')}
                    if job_status.snapshot(job)['active']:
                        if waiting is not None:
                            waiting.add((job['kind'], job['id']))
                        continue
                    record["phase"] = "development"
                    _save_round(record)
            dataset = record["phase"]
            if stage_limit == 'development' and dataset in ('entry', 'fixed_test'):
                job = _phase_job(record)
                if dataset == 'fixed_test' and job['kind'] == 'experiment' and job_status.snapshot(job)['finished']:
                    record.update(phase='fixed_complete', reason='固定验收已完成')
                else:
                    development = experiment.load_experiment(_development_id(record))
                    result = experiment.state_of(development)
                    record.update(phase='development_complete', resume_phase=dataset,
                                  reason=result.get('reason', '开发对照已完成'))
                _save_round(record)
                continue
            if dataset == 'fixed_test':
                job = _fixed_job(record)
                if job['kind'] == 'pack':
                    jobs.append(job)
                    continue
                exp_path = experiment.load_experiment(job['id'])
            else:
                exp_path = _ensure_trial(record, dataset)
            result = experiment.state_of(exp_path)
            job = {"kind": "experiment", "id": exp_path.name}
            if result.get("status") != "finished":
                jobs.append(job)
                continue
            if job_status.snapshot(job)['active']:
                if waiting is not None:
                    waiting.add((job['kind'], job['id']))
                continue
            if dataset == "smoke":
                if result.get("metrics", {}).get("failures") != 0:
                    raise ConfigError("冒烟有失败，不能启动开发全量")
                record["phase"] = "development"
                _save_round(record)
                development = _ensure_trial(record, "development")
                jobs.append({"kind": "experiment", "id": development.name})
                continue
            if dataset == 'development' and stage_limit == 'development' and not auto_adopt:
                record.update(phase='development_complete', reason=result.get('reason', '开发对照已完成'))
                _save_round(record)
                continue
            if dataset == 'fixed_test' and not auto_adopt:
                record.update(phase='fixed_complete', reason=result.get('reason', '固定验收已完成'))
                _save_round(record)
                continue
            if dataset in ('development', 'entry') and record['protocol'].get('gate_schema', 1) >= 2:
                if dataset == 'development':
                    if result.get('verdict') != 'merge_to_iteration_baseline':
                        record.update(phase='rejected', reason=result.get('reason', '未达开发晋级门槛'))
                        _save_round(record)
                        continue
                    if auto_adopt:
                        if state.get('development', {}).get('experiment_id') == exp_path.name:
                            _accepted_source(state['name'], state['kind'], current)
                        else:
                            promote_experiment(exp_path.name)
                    if stage_limit == 'development':
                        record.update(phase='development_accepted', reason='已保留有收益的开发版；本分支仅运行开发比较')
                        _save_round(record)
                        continue
                    if record['baseline_ref'] != record['basis'][f"production_{record['kind']}"]:
                        reused = gates.reusable_comparison(
                            experiment.KIND_GEN_AB if record['kind'] == 'gen' else experiment.KIND_JUDGE_EVAL,
                            record['basis']['data'], record['basis'][f"production_{record['kind']}"],
                            record['candidate_ref'], record['protocol'],
                            judge_ref=record['basis']['production_judge'],
                            development_pack=record['packs'].get('development'))
                        if reused is None:
                            record['phase'] = 'entry'
                            _save_round(record)
                            jobs.append({'kind': 'experiment', 'id': _ensure_trial(record, 'entry').name})
                            continue
                receipt = _entry(record)
                record['development_comparison'] = receipt
                if receipt['eligible']:
                    record['phase'] = 'fixed_test'
                    _save_round(record)
                    jobs.append(_fixed_job(record))
                else:
                    accepted = _read(path).get('development', {})
                    adopted = (accepted.get('candidate_ref') == record['candidate_ref'] and
                               accepted.get('basis') == record['basis'] and
                               accepted.get('experiment_id') == _development_id(record))
                    record.update(phase='development_accepted' if adopted else 'development_complete',
                                  reason=f"对生产版确认净胜 {receipt['net_win_confirmed']:+d}/{receipt['pairs']}，"
                                         f"固定准入需 +{receipt['required_net_win']}")
                    _save_round(record)
            else:
                required = 'merge_to_iteration_baseline' if dataset == 'development' else 'adopt'
                if result.get('verdict') != required:
                    record.update(phase='rejected', reason=result.get('reason', '未达晋升门槛'))
                    _save_round(record)
                elif dataset == 'development':
                    if auto_adopt:
                        promote_experiment(exp_path.name)
                    if stage_limit == 'development':
                        record.update(phase='development_complete', reason=result.get('reason', '开发对照已完成'))
                        _save_round(record)
                        continue
                    record['phase'] = 'fixed_test'
                    _save_round(record)
                    jobs.append(_fixed_job(record))
                else:
                    promote_experiment(exp_path.name)
        except ConfigError as exc:
            record.update(blocked_phase=record['phase'], phase="blocked", reason=str(exc))
            _save_round(record)
    # 同一轮 tick 的后一个分支可能刚推全；不要再启动前面收集的旧基线任务。
    return fresh_jobs(jobs)


def fresh_jobs(jobs: list[dict]) -> list[dict]:
    current = basis()
    def fresh(job):
        if job["kind"] == "experiment":
            return experiment.spec_of(experiment.load_experiment(job["id"]))["production_basis"] == current
        recipe = _read(versions.PRIVATE / "judge_eval" / job["id"] / "recipe.json")
        return recipe["generator_ref"] == current["production_gen"] and recipe["data_ref"] == current["data"]
    jobs = [job for job in jobs if fresh(job)]
    return list({(job["kind"], job["id"]): job for job in jobs}.values())


@versions.transaction
def set_stage_limit(name: str, stage: str | None = None, *, smoke: bool | None = None,
                    auto_adopt: bool | None = None) -> None:
    if stage is not None and stage not in {'development', 'fixed_test'}:
        raise ConfigError('stage limit must be development or fixed_test')
    path = _root(name) / 'state.json'
    state = _read(path)
    if stage is not None:
        state['stage_limit'] = stage
    if smoke is not None:
        state['smoke'] = smoke
    if auto_adopt is not None:
        state['auto_adopt'] = auto_adopt
    if state['rounds']:
        record = round_of(f"{name}/{state['rounds'][-1]}")
        if record['revision'] == state['revision']:
            phase = record['phase']
            resume = None
            if phase == 'development_accepted' and stage == 'fixed_test':
                resume = 'development'
            elif record['basis'] == basis():
                if phase == 'development_complete' and (stage == 'fixed_test' or auto_adopt is True):
                    resume = record.get('resume_phase', 'development') if stage == 'fixed_test' else 'development'
                elif phase == 'fixed_complete' and state.get('stage_limit') == 'fixed_test' and auto_adopt is True:
                    resume = 'fixed_test'
            if resume:
                record['phase'] = resume
                record.pop('resume_phase', None)
                record.pop('reason', None)
                _save_round(record)
    write_json(path, state)


@versions.transaction
def set_paused(name: str, paused: bool) -> None:
    path = _root(name) / "state.json"
    state = _read(path)
    if not paused and state['rounds']:
        record = round_of(f"{name}/{state['rounds'][-1]}")
        if record['phase'] == 'blocked':
            phase = record.get('blocked_phase')
            if phase is None and record['kind'] == 'gen' and record.get('candidate_ref') and \
                    record.get('baseline_ref') and not any(
                        (versions.PRIVATE / 'experiments' / _trial_id(record, stage) / 'spec.json').exists()
                        for stage in ('smoke', 'development', 'entry', 'fixed_test')):
                phase = 'preparing'  # Legacy block before the first experiment was created.
            if phase not in {'preparing', 'smoke', 'development', 'entry', 'fixed_test'}:
                raise ConfigError('blocked round has no recoverable stage; submit a corrected proposal')
            record.update(phase=phase)
            record.pop('reason', None)
            record.pop('blocked_phase', None)
            _save_round(record)
    state["paused"] = paused
    write_json(path, state)


def status() -> list[dict]:
    out = []
    for path in sorted((versions.PRIVATE / "branches").glob("*/state.json")):
        state = _read(path)
        record = round_of(f"{state['name']}/{state['rounds'][-1]}") if state["rounds"] else None
        out.append({**state, "current_round": record})
    return out
