"""分支端到端状态流和真实进程竞争；模型返回用可控结果，不调用外部服务。"""
from __future__ import annotations

import builtins
import json
import os
import runpy
import subprocess
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from src.infrastructure.config import ConfigError
from src.infrastructure.config import load_settings
from src.dashboard import report
from src.iteration import branch_packs, branches, experiment, promote, runner, scheduler, versions
from src.iteration.progress import track_run
from src.infrastructure.storage import LockBusy
from src.infrastructure.storage import file_lock
from src.infrastructure.storage import write_json
from gate_support import finish_with_cases
from leakage_support import isolated_legacy_provenance as _legacy_fixture

isolated_legacy_provenance = _legacy_fixture


pytestmark = pytest.mark.usefixtures('isolated_legacy_provenance')


def test_freeze_gen_preserves_base_assets_and_pointers(tree, monkeypatch, capsys):
    from scripts import iterate_branches
    base = versions.load_pointers()['production_gen']
    directory = versions.generator_dir(base)
    original = (directory / 'config.json').read_bytes()
    pointers = versions.POINTERS_PATH.read_bytes()
    monkeypatch.setattr(sys, 'argv', ['iterate_branches.py', 'freeze-gen', '--base', base,
        '--overrides', '{"retriever":{"same_sender_recall":"same_chat_latest_sender_v1"}}'])
    iterate_branches.main()
    result = json.loads(capsys.readouterr().out)
    candidate = versions.load_generator(result['generator'])
    assert result['base'] == base and candidate['id'] != base
    assert candidate['config']['retriever'] == dict(enabled=False,
        same_sender_recall='same_chat_latest_sender_v1')
    assert candidate['config']['llm'] == versions.load_generator(base)['config']['llm']
    assert (candidate['dir'] / 'persona.md').read_bytes() == (directory / 'persona.md').read_bytes()
    assert (candidate['dir'] / 'scenarios/friend.md').read_bytes() == (directory / 'scenarios/friend.md').read_bytes()
    assert (directory / 'config.json').read_bytes() == original
    assert versions.POINTERS_PATH.read_bytes() == pointers


@pytest.mark.parametrize('overrides', ['[]', '{"data_version":"wrong"}'])
def test_freeze_gen_rejects_nonbehavior_overrides(monkeypatch, overrides):
    from scripts import iterate_branches
    monkeypatch.setattr(sys, 'argv', ['iterate_branches.py', 'freeze-gen', '--base', 'unused',
                                    '--overrides', overrides])
    with pytest.raises(SystemExit):
        iterate_branches.main()


@pytest.mark.parametrize('configured', [None, '3'])
@pytest.mark.parametrize('entrypoint', [
    'iterate_branches.py', 'evaluate_judge.py', 'run.py', 'migrate_baseline.py',
])
def test_iteration_entrypoint_bounds_openmp_before_imports(monkeypatch, configured, entrypoint):
    if configured is None:
        monkeypatch.delenv('OMP_NUM_THREADS', raising=False)
    else:
        monkeypatch.setenv('OMP_NUM_THREADS', configured)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    original_import = builtins.__import__
    observed = []

    def checked_import(name, *args, **kwargs):
        if name == 'src.iteration':
            observed.append(os.environ.get('OMP_NUM_THREADS'))
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', checked_import)
    runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts' / entrypoint))
    assert observed == [configured or '1']


@pytest.fixture
def tree(tmp_path, monkeypatch):
    root = tmp_path / "instances" / "demo"
    for attr, value in {"PRIVATE": root, "DATA_ROOT": root / "data", "GEN_ROOT": root / "generators",
                        "JUDGE_ROOT": root / "judges", "POINTERS_PATH": root / "pointers.json"}.items():
        monkeypatch.setattr(versions, attr, value)
    data = root / "data" / "d-0001"
    data.mkdir(parents=True)
    write_json(data / "manifest.json", {"id": "d-0001"})
    (data / "persona.md").write_text("测试人格")
    (data / "scenarios").mkdir()
    (data / "scenarios" / "friend.md").write_text("测试场景")
    cases = [{"case_id": str(i), "chat_type": "group" if i % 2 else "private",
              "context": [{"sender": "甲", "text": "在吗"}], "human_reply": ["在"]} for i in range(6)]
    for file in ("dev_pool.jsonl", "fixed_test.jsonl"):
        (data / file).write_text("\n".join(json.dumps(case) for case in cases))
    write_json(data / "report.json", {"total": 9000})
    (data / "fewshot_pool.jsonl").write_text("")
    gid = versions.create_generator_version({"llm": {"model": "m0", "temperature": 0.5},
             "retriever": {"enabled": False}, "max_shots_per_case": 3, "shots_char_budget": 100}, "d-0001")
    jid = versions.create_judge_version({"mode": "pairwise_llm", "llm": {"model": "j0"}}, {},
                                        assets={"prompt.md": b"judge prompt"})
    versions.save_pointers({"data": "d-0001", "production_gen": gid, "iteration_gen": gid,
                            "production_judge": jid, "iteration_judge": jid})
    for kind in ("calibration", "validation"):
        ref = f"pack-{kind}-test"
        write_json(root / "judge_eval" / ref / "pack.json", {"pack_id": ref, "data_ref": "d-0001",
                   "c0_gen_version": gid, "rows": [{**case, "ai_replies": ["AI"]} for case in cases]})
    settings = load_settings()
    for ds in ("development", "fixed_test"):
        settings["evaluation"][ds].update(total=6, group_ratio=0.5)
    # 夹具调用计数按旧两次判定协议（v6）钉死；v7 单次判定见 test_single_draw_judge.py
    settings["evaluation"]["flip_verification"]["extra_rounds_per_version"] = 2
    monkeypatch.setattr(experiment, "load_settings", lambda: settings)
    monkeypatch.setattr(branches, "load_settings", lambda: settings)
    return root


def submit_gen(name, overrides):
    return branches.submit(name, "gen", "单一改动", overrides=overrides,
                           smoke=True, stage="fixed_test", auto_adopt=True)


def submit_judge(name, overrides):
    return branches.submit(name, "judge", "单一改动", overrides=overrides,
                           smoke=True, stage="fixed_test", auto_adopt=True,
                           development_pack="pack-calibration-test", validation_pack="pack-validation-test")


@pytest.mark.parametrize('kind', [experiment.KIND_GEN_AB, experiment.KIND_JUDGE_EVAL])
def test_worker_forwards_case_concurrency_to_both_runners(monkeypatch, kind):
    from types import SimpleNamespace
    from scripts import iterate_branches
    directory = Path('/unused/experiments/worker-test')
    calls = []
    monkeypatch.setattr(experiment, 'load_experiment', lambda _: directory)
    monkeypatch.setattr(experiment, 'spec_of', lambda _: {'kind': kind})
    name = 'run_gen_experiment' if kind == experiment.KIND_GEN_AB else 'run_judge_experiment'
    monkeypatch.setattr(runner, name, lambda path, **kwargs: calls.append((path, kwargs)))
    iterate_branches.work(SimpleNamespace(kind='experiment', job='worker-test', workers=4))
    assert calls == [(directory, {'workers': 4})]


def test_worker_preflight_forwards_bounds_and_explicit_resume(monkeypatch):
    from scripts import iterate_branches
    from src.iteration import control, jobs, pack_transport
    directory = Path('/unused/experiments/worker-test')
    calls = []
    monkeypatch.setattr(sys, 'argv', ['iterate_branches.py', 'worker', '--kind', 'experiment',
        '--job', 'worker-test', '--workers', '4', '--timeout-seconds', '360',
        '--time-slice-seconds', '600', '--preflight-cases', '24', '--resume'])
    monkeypatch.setattr(jobs, 'directory', lambda job: directory)
    monkeypatch.setattr(control, 'resume', lambda path: calls.append(('resume', path)))
    monkeypatch.setattr(pack_transport, 'launch', lambda path, **kwargs: calls.append(('launch', path, kwargs)) or 75)
    with pytest.raises(SystemExit) as stopped:
        iterate_branches.main()
    assert stopped.value.code == 75
    assert calls[0] == ('resume', directory)
    assert calls[1] == ('launch', directory, dict(instance=versions.PRIVATE.name, job='worker-test',
        workers=4, seconds=360, kind='experiment', time_slice_seconds=600, preflight_cases=24,
        training_preflight_only=False))


def test_worker_routes_service_wait_without_clearing_cancellation_early(monkeypatch):
    from scripts import iterate_branches
    from src.iteration import control, jobs, scheduler
    calls = []
    monkeypatch.setattr(sys, 'argv', ['iterate_branches.py', 'worker', '--kind', 'experiment',
        '--job', 'worker-test', '--workers', '1', '--timeout-seconds', '180',
        '--service-retry-seconds', '900', '--resume'])
    monkeypatch.setattr(jobs, 'directory', lambda job: Path('/unused'))
    monkeypatch.setattr(control, 'resume', lambda path: pytest.fail('recovery owns explicit resume'))
    monkeypatch.setattr(scheduler, 'wait_for_service', lambda job, **kwargs: calls.append((job, kwargs)) or 75)
    with pytest.raises(SystemExit) as stopped:
        iterate_branches.main()
    assert stopped.value.code == 75
    assert calls == [('worker-test', dict(workers=1, seconds=180, retry_seconds=900, resume=True))]


@pytest.mark.parametrize('options', [
    ['--kind', 'pack', '--resume'],
    ['--kind', 'pack', '--timeout-seconds', '360', '--time-slice-seconds', '600'],
    ['--kind', 'experiment', '--time-slice-seconds', '600', '--resume'],
    ['--kind', 'experiment', '--timeout-seconds', '360', '--preflight-cases', '24', '--resume'],
    ['--kind', 'experiment', '--timeout-seconds', '360', '--time-slice-seconds', 'nan', '--resume'],
    ['--kind', 'experiment', '--timeout-seconds', '360', '--time-slice-seconds', '600', '--preflight-cases', '3', '--resume'],
    ['--kind', 'experiment', '--timeout-seconds', 'inf', '--resume'],
    ['--kind', 'pack', '--timeout-seconds', '180', '--service-retry-seconds', '900', '--resume'],
    ['--kind', 'experiment', '--timeout-seconds', '180', '--service-retry-seconds', 'nan', '--resume'],
    ['--kind', 'experiment', '--timeout-seconds', '180', '--service-retry-seconds', '0', '--resume'],
])
def test_worker_rejects_invalid_preflight_before_resuming(monkeypatch, options):
    from scripts import iterate_branches
    from src.iteration import control
    monkeypatch.setattr(sys, 'argv', ['iterate_branches.py', 'worker', '--job', 'worker-test', *options])
    monkeypatch.setattr(control, 'resume', lambda path: pytest.fail('invalid arguments must not resume a job'))
    with pytest.raises(SystemExit) as stopped:
        iterate_branches.main()
    assert stopped.value.code == 2


def test_parallel_branches_reuse_the_same_fixed_batch(tree, monkeypatch):
    from src.iteration import acceptance
    (tree / 'judge_eval/pack-validation-test/pack.json').unlink()
    settings = experiment.load_settings()
    settings['evaluation']['fixed_test'].update(total=2, group_ratio=.5)
    monkeypatch.setattr(experiment, 'load_settings', lambda: settings)
    monkeypatch.setattr(branches, 'load_settings', lambda: settings)
    acceptance.seal('d-0001', 2)
    submit_gen('sealed-a', {'llm': {'model': 'mA'}})
    submit_gen('sealed-b', {'llm': {'model': 'mB'}})
    jobs = pass_to_fixed()
    assert len(jobs) == 2
    specs = [experiment.spec_of(experiment.load_experiment(job['id'])) for job in jobs]
    assert len({spec['acceptance']['batch_id'] for spec in specs}) == 1
    from src.iteration import datasets
    left, right = [datasets.rows_for(spec) for spec in specs]
    assert len(left) == len(right) == 2
    assert left == right
    assert acceptance.status('d-0001')['remaining'] == 3


def test_judge_branch_builds_validation_only_after_development_entry(tree, monkeypatch):
    from src.iteration import acceptance
    (tree / 'judge_eval/pack-validation-test/pack.json').unlink()
    acceptance.seal('d-0001', 2)
    branches.submit('sealed-judge', 'judge', 'human-selected model change',
                    smoke=True, stage='fixed_test', auto_adopt=True,
                    overrides={'llm': {'model': 'j1'}}, development_pack='pack-calibration-test')
    jobs = branches.advance()
    assert acceptance.status('d-0001')['consumed'] == 0
    for job in jobs:
        finish(job, 'observe')
    for job in branches.advance():
        finish(job)
    jobs = branches.advance()
    assert jobs and jobs[0]['kind'] == 'pack'
    recipe = json.loads((tree / 'judge_eval' / jobs[0]['id'] / 'recipe.json').read_text())
    assert recipe['dataset'] == 'fixed_test'
    assert len(acceptance.rows(recipe['acceptance'])) == 2
    assert acceptance.status('d-0001')['consumed'] == 0
    binding = acceptance.status('d-0001')['jobs']
    monkeypatch.setattr(branches, '_entry', lambda *a, **kw: pytest.fail('repeated pack admission'))
    assert branches.advance() == jobs
    assert branches.advance() == jobs
    assert acceptance.status('d-0001')['jobs'] == binding


def finish(job, verdict="merge_to_iteration_baseline", failures=0):
    directory = experiment.load_experiment(job["id"])
    finish_with_cases(directory, verdict, failures=failures)


def pass_to_fixed():
    smoke = branches.advance()
    for job in smoke:
        assert experiment.spec_of(experiment.load_experiment(job["id"]))["smoke"]
        finish(job, "observe")
    dev = branches.advance()
    for job in dev:
        finish(job)
    return branches.advance()


@pytest.mark.parametrize('other_finished', [False, True])
def test_two_branches_roll_out_then_rebase_and_revalidate(tree, other_finished):
    original = versions.load_pointers()
    for name, change in [('a', {"llm": {"model": "mA"}}), ('b', {"shots_char_budget": 200})]:
        branches.submit(name, 'gen', 'single change', overrides=change,
                        smoke=True, stage='fixed_test', auto_adopt=True)
    fixed = pass_to_fixed()
    assert len(fixed) == 2
    assert versions.load_pointers() == original  # 开发通过不争抢共享指针
    old_b = experiment.load_experiment(next(j["id"] for j in fixed if "-b-" in j["id"]))
    old_spec = (old_b / "spec.json").read_bytes()
    finish(next(job for job in fixed if "-a-" in job["id"]), "adopt")
    if other_finished:
        finish(next(job for job in fixed if "-b-" in job["id"]), "adopt")
    next_jobs = branches.advance()
    a = branches.round_of("a/r-0001")
    assert a["phase"] == "promoted"
    if other_finished:
        assert not next_jobs and branches.round_of("b/r-0001")["phase"] == "fixed_complete"
        with pytest.raises(ConfigError, match="已过期"):
            branches.promote_experiment(old_b.name)
        assert versions.load_pointers()["production_gen"] == a["candidate_ref"]
        return
    assert branches.round_of("b/r-0001")["phase"] == "superseded"
    b = branches.round_of("b/r-0002")
    assert b["baseline_ref"] == a["candidate_ref"]
    candidate = versions.load_generator(b["candidate_ref"])["config"]
    assert candidate["llm"]["model"] == "mA"
    assert candidate["shots_char_budget"] == 200
    assert (old_b / "spec.json").read_bytes() == old_spec
    assert len(next_jobs) == 1 and "smoke" in next_jobs[0]["id"]
    finish(next_jobs[0], "observe")
    for job in branches.advance():
        finish(job)
    for job in branches.advance():
        finish(job, "adopt")
    assert branches.advance() == []
    assert versions.load_pointers()["production_gen"] == b["candidate_ref"]
    assert branches.round_of("b/r-0002")["phase"] == "promoted"


@pytest.mark.parametrize('kind', ['gen', 'judge'])
def test_fixed_polling_does_not_repeat_source_or_entry_audit(tree, monkeypatch, kind):
    from src.iteration.materials import validation as learning_guard
    submit = submit_gen if kind == 'gen' else submit_judge
    submit('polling', {'llm': {'model': 'candidate'}})
    jobs = pass_to_fixed()
    assert len(jobs) == 1 and jobs[0]['id'].endswith('-fixed')
    directory = experiment.load_experiment(jobs[0]['id'])
    before = (directory / 'spec.json').read_bytes()
    pointers = versions.load_pointers()
    monkeypatch.setattr(learning_guard, 'verify', lambda *a: pytest.fail('poll reconstructed sources'))
    monkeypatch.setattr(branches, '_entry', lambda *a, **kw: pytest.fail('poll repeated admission'))
    for _ in range(3):
        assert branches.advance() == jobs
    assert (directory / 'spec.json').read_bytes() == before
    assert versions.load_pointers() == pointers


def test_same_field_conflict_does_not_overwrite_winner(tree):
    submit_gen("a", {"llm": {"model": "mA"}})
    submit_gen("b", {"llm": {"model": "mB"}})
    fixed = pass_to_fixed()
    finish(next(job for job in fixed if "-a-" in job["id"]), "adopt")
    branches.advance()
    assert branches.round_of("b/r-0001")["phase"] == "superseded"
    b = branches.round_of("b/r-0002")
    assert b["phase"] == "conflict" and "config.llm.model" in b["reason"]
    assert versions.current_generator("production")["config"]["llm"]["model"] == "mA"


def test_stale_direct_promotion_and_smoke_are_rejected(tree):
    submit_gen("a", {"llm": {"model": "mA"}})
    submit_gen("b", {"shots_char_budget": 200})
    smoke = branches.advance()
    finish(smoke[0])
    with pytest.raises(ConfigError, match="冒烟"):
        promote.promote_gen(smoke[0]["id"])
    finish(smoke[1])
    for job in branches.advance():
        finish(job)
    fixed = branches.advance()
    for job in fixed:
        finish(job, "adopt")
    promote.promote_gen(fixed[0]["id"])
    with pytest.raises(ConfigError, match="过期"):
        promote.promote_gen(fixed[1]["id"])


def test_failed_development_never_gets_fixed_or_promoted(tree):
    submit_gen("a", {"llm": {"model": "mA"}})
    smoke = branches.advance()[0]
    finish(smoke, "observe")
    dev = branches.advance()[0]
    finish(dev, "observe")
    assert branches.advance() == []
    assert branches.round_of("a/r-0001")["phase"] == "rejected"
    assert versions.load_pointers()["production_gen"] == "g-0001"


def test_changed_revision_stays_isolated_and_pause_blocks_promotion(tree):
    submit_gen("a", {"llm": {"model": "mA"}})
    fixed = pass_to_fixed()[0]
    finish(fixed, "adopt")
    branches.set_paused("a", True)
    assert branches.advance() == []
    with pytest.raises(ConfigError, match="暂停"):
        promote.promote_gen(fixed["id"])
    submit_gen("a", {"llm": {"model": "mA2"}})
    with pytest.raises(ConfigError, match="更新"):
        promote.promote_gen(fixed["id"])
    jobs = branches.advance()
    assert len(jobs) == 1
    assert branches.round_of("a/r-0002")["revision"] == "v-0002"


@pytest.mark.parametrize('legacy', [False, True])
def test_resume_blocked_creation_reuses_round_and_rechecks_sources(tree, monkeypatch, legacy):
    submit_gen('recover', {'llm': {'model': 'mA'}})
    original = branches._ensure_trial
    def unavailable(*args):
        raise ConfigError('historical provenance unavailable')
    monkeypatch.setattr(branches, '_ensure_trial', unavailable)
    assert branches.advance() == []
    record = branches.round_of('recover/r-0001')
    assert record['phase'] == 'blocked' and record['blocked_phase'] == 'smoke'
    if legacy:
        record.pop('blocked_phase')
        branches._save_round(record)
    branches.set_paused('recover', False)
    assert branches.advance() == []  # Resume never bypasses the original protection.
    monkeypatch.setattr(branches, '_ensure_trial', original)
    branches.set_paused('recover', False)
    jobs = branches.advance()
    assert jobs == [{'kind': 'experiment', 'id': 'branch-recover-r-0001-smoke'}]
    state = json.loads((tree / 'branches/recover/state.json').read_text())
    assert state['rounds'] == ['r-0001']


def test_active_old_round_is_not_rewritten_on_new_production(tree, monkeypatch):
    submit_gen("a", {"shots_char_budget": 200})
    smoke = branches.advance()[0]
    original = branches.round_of("a/r-0001")
    new = versions.create_generator_version({**versions.current_generator("production")["config"],
                                             "llm": {"model": "mA"}}, "d-0001")
    ptr = versions.load_pointers()
    ptr["production_gen"] = new
    versions.save_pointers(ptr)
    monkeypatch.setattr(branches.job_status, "locked", lambda path: True)
    waiting = set()
    assert branches.advance(waiting=waiting) == []
    assert waiting == {(smoke['kind'], smoke['id'])}
    assert branches.round_of("a/r-0001") == original
    monkeypatch.setattr(branches.job_status, "locked", lambda path: False)
    finish(smoke)
    assert branches.advance()[0]["id"].endswith("r-0002-smoke")


def test_judge_branches_keep_calibration_and_validation_separate(tree):
    submit_judge("judge-a", {"llm": {"model": "jA"}})
    fixed = pass_to_fixed()[0]
    spec = experiment.spec_of(experiment.load_experiment(fixed["id"]))
    assert spec["pack_ref"] == "pack-validation-test"
    assert spec["pack_sha256"]
    finish(fixed, "adopt")
    branches.advance()
    assert versions.load_pointers()["production_judge"] != "j-0001"


def test_validation_pack_stays_unparsed_until_fixed_entry(tree, monkeypatch):
    read = branches._read
    opened = []

    def guard(path):
        if path.name == 'pack.json' and 'validation' in path.parent.name:
            opened.append(path)
            assert allowed, 'validation answers opened before fixed entry'
        return read(path)

    monkeypatch.setattr(branches, '_read', guard)
    allowed = False
    submit_judge('sealed-judge', {'llm': {'model': 'jA'}})
    smoke = branches.advance()[0]
    finish(smoke, 'observe')
    dev = branches.advance()[0]
    assert opened == []
    finish(dev)
    allowed = True
    fixed = branches.advance()[0]
    assert opened and fixed['id'].endswith('-fixed')


def test_completed_candidate_can_enter_another_fixed_comparison(tree):
    proposal = submit_gen("a", {"llm": {"model": "mA"}})
    fixed = pass_to_fixed()[0]
    finish(fixed, "reject")
    branches.advance()
    branches.submit("b", "gen", "同一候选换分支", candidate_ref=proposal["candidate_ref"],
                    smoke=True, stage="fixed_test", auto_adopt=True)
    assert pass_to_fixed()[0]['id'].endswith('-fixed')
    assert experiment.state_of(experiment.load_experiment(fixed['id']))['verdict'] == 'reject'


def test_promotion_receipt_recovers_crash_between_pointer_and_round(tree, monkeypatch):
    branches.submit("a", "gen", "单一改动", overrides={"llm": {"model": "mA"}},
                    smoke=True, stage="fixed_test", auto_adopt=True)
    fixed = pass_to_fixed()[0]
    finish(fixed, "adopt")
    save = branches._save_round
    monkeypatch.setattr(branches, "_save_round", lambda record: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError, match="crash"):
        promote.promote_gen(fixed["id"])
    adopted = versions.load_pointers()["production_gen"]
    monkeypatch.setattr(branches, "_save_round", save)
    assert branches.advance() == []
    assert branches.round_of("a/r-0001")["phase"] == "promoted"
    assert promote.promote_gen(fixed["id"])["production_gen"] == adopted


def test_rebase_handles_deletion_and_retains_unrelated_changes():
    assert branches.rebase({"a": 1, "b": 2}, {"b": 2}, {"a": 1, "b": 3}) == {"b": 3}
    assert branches.rebase({"a": 1}, {"a": 2}, {"a": 2}) == {"a": 2}
    with pytest.raises(ConfigError, match="冲突"):
        branches.rebase({"a": {"x": 1}}, {}, {"a": {"x": 2}})


def test_duplicate_runner_cannot_overwrite_progress(tree):
    submit_gen("a", {"llm": {"model": "mA"}})
    job = branches.advance()[0]
    directory = experiment.load_experiment(job["id"])
    write_json(directory / "state.json", {"status": "running", "sentinel": "unchanged"})
    before = (directory / "state.json").read_bytes()

    @track_run
    def work(exp_dir, _progress=None):
        raise AssertionError("second worker ran")

    with file_lock(directory / ".run.lock"):
        with ThreadPoolExecutor(1) as pool:
            with pytest.raises(LockBusy):
                pool.submit(work, directory).result()
    assert (directory / "state.json").read_bytes() == before


def test_cross_process_version_allocation_and_lock_release(tree):
    code = """
import sys
from pathlib import Path
from src.iteration import versions
root = Path(sys.argv[1])
versions.PRIVATE = root
versions.JUDGE_ROOT = root / 'judges'
print(versions.create_judge_version({'mode': 'pairwise_llm', 'llm': {'model': 'new'}}, {},
                                  assets={'prompt.md': b'new'}), flush=True)
"""
    processes = [subprocess.Popen([sys.executable, "-c", code, str(tree)], stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True) for _ in range(4)]
    ids = []
    for process in processes:
        out, err = process.communicate(timeout=30)
        assert process.returncode == 0, err
        ids.append(out.strip())
    assert len(set(ids)) == 4
    for ref in ids:
        assert versions.judge_dir(ref)["config"]["llm"]["model"] == "new"


def test_scheduler_ignores_cache_directories(tree):
    for folder in scheduler.jobs.FOLDERS.values():
        (tree / folder / '.cache').mkdir(parents=True)
    assert scheduler.Scheduler().tick() == []


@pytest.mark.parametrize('scoped', [False, True])
@pytest.mark.parametrize('fails', [False, True])
def test_scheduler_reuses_material_validation_during_preparation(tree, monkeypatch, scoped, fails):
    from contextlib import contextmanager
    from src.iteration.materials import validation

    events = []
    active = []
    advanced = []

    @contextmanager
    def reuse_materials():
        events.append('enter')
        active.append(True)
        try:
            yield
        finally:
            active.pop()
            events.append('exit')

    def advance(name=None, *, waiting=None):
        assert active == [True]
        advanced.append(name)
        if fails:
            raise ConfigError('preparation failed')
        return []

    def pending():
        assert active == [True]
        return []

    names = ['first', 'second'] if scoped else None
    for name in names or []:
        write_json(tree / 'branches' / name / 'state.json', {})
    monkeypatch.setattr(validation, 'verified_materials', reuse_materials)
    monkeypatch.setattr(branches, 'advance', advance)
    monkeypatch.setattr(scheduler.training, 'pending', pending)
    sched = scheduler.Scheduler(branch_names=names)
    if fails:
        with pytest.raises(ConfigError, match='preparation failed'):
            sched.tick()
    else:
        assert sched.tick() == []
    assert advanced == ((names[:1] if fails else names) if scoped else [None])
    assert events == ['enter', 'exit']
    assert active == []


@pytest.mark.parametrize('quantum', [None, 900])
def test_scheduler_scoped_rotation_preserves_unselected_and_cancelled_jobs(tree, monkeypatch, quantum):
    from src.iteration import control
    for name in ('first', 'second', 'outside'):
        submit_gen(name, {'llm': {'model': name}})
    outside = branches.advance('outside')[0]
    scheduler.retry(outside['kind'], outside['id'])
    before = scheduler.jobs.metadata_path(outside).read_bytes()
    commands = []

    class Child:
        pid = 99999999
        result = None

        def __init__(self, command, **kwargs):
            commands.append(command)

        def poll(self):
            return self.result

    monkeypatch.setattr(scheduler.subprocess, 'Popen', Child)
    monkeypatch.setattr(scheduler.task_state, 'process_start', lambda pid: 'synthetic-start')
    monkeypatch.setattr(scheduler.training, 'pending', lambda: pytest.fail('unselected training'))
    clock = [100.0]
    monkeypatch.setattr(scheduler.time, 'time', lambda: clock[0])
    sched = scheduler.Scheduler(max_experiments=1, max_attempts=1, retry_delay=0,
        branch_names=['first', 'second'], timeout_seconds=360, time_slice_seconds=quantum)
    first = sched.tick()[0]
    assert first['id'].startswith('branch-first-')
    clock[0] += 60
    assert sched.tick() == []
    process = sched.children[(first['kind'], first['id'])][1]
    write_json(scheduler.jobs.directory(first) / 'state.json',
               {'status': 'needs_attention', 'reason': 'time_slice_complete'})
    process.result = 75
    second = sched.tick()[0]
    assert second['id'].startswith('branch-second-')
    metadata = json.loads(scheduler.jobs.metadata_path(first).read_text())
    assert metadata['attempts'] == 0 and metadata['status'] == 'queued'
    write_json(scheduler.jobs.directory(second) / 'state.json',
               {'status': 'needs_attention', 'reason': 'time_slice_complete'})
    sched.children[(second['kind'], second['id'])][1].result = 75
    control.cancel(scheduler.jobs.directory(second))
    clock[0] += 60
    assert sched.tick() == [first]
    assert control.read(scheduler.jobs.directory(second) / 'control.json')['cancelled']
    assert scheduler.jobs.metadata_path(outside).read_bytes() == before
    assert all(float(command[command.index('--time-slice-seconds') + 1]) == 900 for command in commands)
    assert all(('--cooperative-history' in command) == (quantum is None) for command in commands)


def test_scheduler_rotation_requires_existing_branches_and_transport(tree):
    with pytest.raises(ConfigError, match='Unknown branch'):
        scheduler.Scheduler(branch_names=['missing'])
    with pytest.raises(ConfigError, match='timeout-seconds'):
        scheduler.Scheduler(time_slice_seconds=900)


def test_scoped_scheduler_discards_jobs_after_later_branch_promotion(tree, monkeypatch):
    submit_gen('first', {'shots_char_budget': 200})
    submit_gen('second', {'llm': {'model': 'mA'}})
    fixed = pass_to_fixed()
    finish(next(job for job in fixed if 'branch-second-' in job['id']), 'adopt')
    monkeypatch.setattr(scheduler.subprocess, 'Popen',
                        lambda *args, **kwargs: pytest.fail('stale baseline launched'))
    sched = scheduler.Scheduler(branch_names=['first', 'second'])
    assert sched.tick() == []
    assert branches.round_of('second/r-0001')['phase'] == 'promoted'


@pytest.mark.parametrize('stop_mode', ['interrupt', 'time_slice'])
def test_case_drain_resume_preserves_successful_requests_and_rounds(tree, monkeypatch, stop_mode):
    import signal
    from collections import Counter
    from threading import Condition, Event
    from src.infrastructure import cache
    from src import llm
    from src.iteration import control, parallel, pack_transport
    submit_gen('drain', {'llm': {'model': 'mA'}})
    finish(branches.advance('drain')[0], 'observe')
    job = branches.advance('drain')[0]
    directory = scheduler.jobs.directory(job)
    calls = Counter()
    started = Condition()
    release = Event()
    clock = [0.0]

    def request(kind, case, model):
        def produce():
            with started:
                context = cache._scope.get()['context']
                calls[(kind, str(case['case_id']), model, context['round'])] += 1
                started.notify_all()
            assert release.wait(10)
            return {'replies': [model], 'latency_ms': 0} if kind == 'gen' else model == 'm0'
        return cache.memo('synthetic_request', {'kind': kind, 'model': model}, produce)

    class Generator:
        def __init__(self, settings, config, clients, **kwargs):
            self.model = config['llm']['model']

        def generate(self, case, **kwargs):
            return request('gen', case, self.model)

    class Scorer:
        def is_ai(self, case, replies):
            return request('judge', case, replies[0])

    monkeypatch.setattr(runner, 'ReplyGenerator', Generator)
    monkeypatch.setattr(runner, 'build_judge', lambda *args: Scorer())
    monkeypatch.setattr(llm, 'build_clients', lambda *args: {})
    original_wait = parallel.wait

    def draining_wait(*args, **kwargs):
        with started:
            assert started.wait_for(lambda: sum(calls.values()) >= 2, timeout=10)
        if stop_mode == 'time_slice':
            clock[0] = 2.0
        release.set()
        if stop_mode == 'interrupt':
            signal.raise_signal(signal.SIGINT)
        return original_wait(*args, **kwargs)

    monkeypatch.setattr(parallel, 'wait', draining_wait)
    if stop_mode == 'interrupt':
        with pytest.raises(KeyboardInterrupt):
            runner.run_gen_experiment(directory, workers=2)
    else:
        monkeypatch.setattr(pack_transport.time, 'monotonic', lambda: clock[0])
        with pytest.raises(control.StopRequested, match='time_slice_complete'):
            with pack_transport.case_time_slice(1):
                runner.run_gen_experiment(directory, workers=2)
    assert experiment.state_of(directory)['status'] != 'finished'
    assert sum(calls.values()) == 24
    assert set(key[3] for key in calls) == {0, 1, 2}
    assert not control.read(directory / 'control.json').get('cancelled')
    assert not experiment.state_of(directory)['progress'].get('active_cases')
    saved = (directory / 'cases.jsonl').read_bytes()
    if stop_mode == 'time_slice':
        assert len(saved.splitlines()) == 2
    monkeypatch.setattr(parallel, 'wait', original_wait)
    runner.run_gen_experiment(directory, workers=2)
    assert (directory / 'cases.jsonl').read_bytes().startswith(saved)
    assert set(calls.values()) == {1}
    assert set(calls) == {(kind, str(case), model, draw)
                          for kind in ('gen', 'judge') for case in range(6)
                          for model in ('m0', 'mA') for draw in range(3)}
    state = experiment.state_of(directory)
    assert state['status'] == 'finished'
    assert state['metrics']['pairs'] == 6 and state['metrics']['failures'] == 0


@pytest.mark.parametrize('timeout', [None, 180])
def test_scheduler_launches_two_independent_jobs_and_bounds_retries(tree, monkeypatch, timeout):
    submit_gen("a", {"llm": {"model": "mA"}})
    submit_gen("b", {"shots_char_budget": 200})
    commands = []

    class Child:
        pid = 99999999
        result = None

        def __init__(self, command, **kwargs):
            commands.append(command)

        def poll(self):
            return self.result

    monkeypatch.setattr(scheduler.subprocess, "Popen", Child)
    monkeypatch.setattr(scheduler.task_state, "process_start", lambda pid: "synthetic-start")
    clock = [100.0]
    monkeypatch.setattr(scheduler.time, "time", lambda: clock[0])
    sched = scheduler.Scheduler(max_experiments=2, workers=3, max_attempts=1, timeout_seconds=timeout)
    assert len(sched.tick()) == 2
    assert len(commands) == 2 and commands[0] != commands[1]
    assert all(command[command.index('--workers') + 1] == '3' for command in commands)
    assert all(command[3].endswith('pack_transport.py') for command in commands)
    assert all(command[command.index('--kind') + 1] == 'experiment' for command in commands)
    assert all(Path(command[command.index('--snapshot') + 1]).is_dir() for command in commands)
    if timeout is not None:
        assert all(command[command.index('--timeout-seconds') + 1] == '180.0' for command in commands)
    else:
        assert all('--timeout-seconds' not in command for command in commands)
    assert sched.tick() == []
    Child.result = 1
    clock[0] += 60
    assert sched.tick() == []
    assert all(job["status"] == "retry_exhausted" for job in scheduler.jobs_status())


def test_scheduler_once_wait_reaps_owned_children_without_rescheduling(tree, monkeypatch):
    sched = scheduler.Scheduler()
    calls = []

    def tick():
        calls.append('tick')
        sched.children['owned'] = object()
        return []

    def reap():
        calls.append('reap')
        if calls.count('reap') == 2:
            sched.children.clear()

    monkeypatch.setattr(sched, 'tick', tick)
    monkeypatch.setattr(sched, '_reap', reap)
    monkeypatch.setattr(scheduler.time, 'sleep', lambda seconds: calls.append('sleep'))
    sched.run(once=True, wait=True)
    assert calls == ['tick', 'reap', 'sleep', 'reap']
    assert not sched.children
    with pytest.raises(ConfigError, match='wait requires once'):
        sched.run(wait=True)


def test_pack_rebuild_preserves_original_sample_and_resumes(tree, monkeypatch):
    proposal = submit_judge("judge-a", {"llm": {"model": "jA"}})
    ptr = versions.load_pointers()
    cfg = versions.current_generator("production")["config"]
    ptr["production_gen"] = versions.create_generator_version({**cfg, "llm": {"model": "mA"}}, "d-0001")
    versions.save_pointers(ptr)
    jobs = branches.advance()
    assert len(jobs) == 1 and jobs[0]["kind"] == "pack"
    assert "validation" not in jobs[0]["id"]  # 固定包在开发准入通过后才重建
    ref = next(job["id"] for job in jobs if "calibration" in job["id"])
    source_path = tree / "judge_eval" / proposal["packs"]["development"]["ref"] / "pack.json"
    before = source_path.read_bytes()
    calls = []

    class Generator:
        fail = True

        def __init__(self, *args, **kwargs):
            pass

        def generate(self, case, forced_reply=True):
            calls.append(case["case_id"])
            if self.fail and len(calls) == 3:
                raise RuntimeError("transport")
            return {"replies": ["new"]}

    monkeypatch.setattr(branch_packs, "ReplyGenerator", Generator)
    monkeypatch.setattr(branch_packs, "build_clients", lambda *args: {})
    with pytest.raises(RuntimeError, match="transport"):
        branch_packs.build(ref)
    assert len(json.loads((tree / "judge_eval" / ref / "building.json").read_text())["rows"]) == 2
    Generator.fail = False
    branch_packs.build(ref)
    result = json.loads((tree / "judge_eval" / ref / "pack.json").read_text())
    assert [row["case_id"] for row in result["rows"]] == [str(i) for i in range(6)]
    assert calls.count("0") == 1 and calls.count("1") == 1
    assert all(row["human_reply"] == ["在"] for row in result["rows"])
    assert source_path.read_bytes() == before


def test_judge_pipeline_runs_real_scoring_and_reports_before_promotion(tree, monkeypatch):
    from types import SimpleNamespace
    from scripts import iterate_branches
    submit_judge("judge-a", {"llm": {"model": "jA"}})
    calls = []

    class Scorer:
        def __init__(self, ref):
            self.ref = ref

        def is_ai(self, case, replies):
            calls.append((case["case_id"], self.ref))
            return self.ref != "j-0001"

    monkeypatch.setattr(runner, "build_judge", lambda settings, info: Scorer(info["id"]))
    for stage, total in (("smoke", 2), ("dev", 6), ("fixed", 6)):
        job = branches.advance()[0]
        assert job["id"].endswith(stage)
        directory = experiment.load_experiment(job["id"])
        iterate_branches.work(SimpleNamespace(kind="experiment", job=job["id"], workers=2))
        spec, state = experiment.spec_of(directory), experiment.state_of(directory)
        assert spec["created"]
        assert state["metrics"]["pairs"] == total
        assert state["metrics"]["identified_baseline"] == 0
        assert state["metrics"]["identified_candidate"] == total
        assert (directory / "index.html").exists()
        assert versions.load_pointers()["production_judge"] == "j-0001"
        if stage == "smoke":
            assert len(calls) == 4  # 两版各两题，不做补测
        elif stage == "dev":
            assert "采用状态以分支开发版与推全记录为准" in report._adoption_note(report._load_run(directory))
    assert branches.advance() == []
    assert versions.load_pointers()["production_judge"] != "j-0001"
    assert "本轮已推全" in report._adoption_note(report._load_run(directory))


@pytest.mark.parametrize('stage', ['smoke', 'fixed'])
def test_changed_pack_is_rejected_before_any_scoring(tree, monkeypatch, stage):
    submit_judge("judge-a", {"llm": {"model": "jA"}})
    job = (branches.advance() if stage == 'smoke' else pass_to_fixed())[0]
    directory = experiment.load_experiment(job['id'])
    path = tree / 'judge_eval' / experiment.spec_of(directory)['pack_ref'] / 'pack.json'
    pack = json.loads(path.read_text())
    pack["rows"][0]["ai_replies"] = ["changed"]
    write_json(path, pack)
    monkeypatch.setattr(runner, "build_judge", lambda *args: pytest.fail("called model"))
    with pytest.raises(ConfigError, match="指纹"):
        runner.run_judge_experiment(experiment.load_experiment(job["id"]))


def test_data_drift_blocks_without_replacing_sample(tree):
    submit_gen("a", {"llm": {"model": "mA"}})
    ptr = versions.load_pointers()
    ptr["data"] = "d-0002"
    versions.save_pointers(ptr)
    assert branches.advance() == []
    record = branches.round_of("a/r-0001")
    assert record["phase"] == "blocked" and "禁止自动换样本" in record["reason"]


def test_judge_legacy_fingerprint_does_not_block_fixed_reuse(tree):
    import hashlib

    proposal = submit_judge("a", {"llm": {"model": "jA"}})
    fixed = pass_to_fixed()[0]
    directory = experiment.load_experiment(fixed["id"])
    spec = experiment.spec_of(directory)
    info = versions.judge_dir(proposal["candidate_ref"])
    # 模拟改造前规格：其指纹包含来源 meta。
    payload = versions.version_payload(info["dir"])
    spec["candidate_fingerprint"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
    write_json(directory / "spec.json", spec)
    finish(fixed, "reject")
    branches.advance()
    duplicate = versions.create_judge_version(info["config"], {"different": "origin"}, source_dir=info["dir"])
    branches.submit("b", "judge", "同模型换来源", candidate_ref=duplicate,
                    smoke=True, stage="fixed_test", auto_adopt=True,
                    development_pack="pack-calibration-test", validation_pack="pack-validation-test")
    assert pass_to_fixed()[0]['id'].endswith('-fixed')
    assert experiment.state_of(directory)['verdict'] == 'reject'


def test_two_processes_cannot_promote_over_each_other(tree):
    submit_gen("a", {"llm": {"model": "mA"}})
    submit_gen("b", {"shots_char_budget": 200})
    fixed = pass_to_fixed()
    for job in fixed:
        finish(job, "adopt")
    code = """
import sys, time
from pathlib import Path
from src.infrastructure.config import ConfigError
from src.iteration import promote, versions
from src.iteration.materials import validation
# Same isolated legacy fixture as the parent test: this child tests the
# cross-process promotion lock, not source reconstruction.
validation.verify = lambda *a, **kw: None
root = Path(sys.argv[1])
versions.PRIVATE = root
versions.DATA_ROOT = root / 'data'
versions.GEN_ROOT = root / 'generators'
versions.JUDGE_ROOT = root / 'judges'
versions.POINTERS_PATH = root / 'pointers.json'
while not (root / 'start').exists():
    time.sleep(.01)
try:
    promote.promote_gen(sys.argv[2])
    print('promoted')
except ConfigError as exc:
    print(str(exc))
"""
    processes = [subprocess.Popen([sys.executable, "-c", code, str(tree), job["id"]],
                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for job in fixed]
    (tree / "start").touch()
    results = []
    for process in processes:
        out, err = process.communicate(timeout=30)
        assert process.returncode == 0, err
        results.append(out.strip())
    assert results.count("promoted") == 1
    assert sum("过期" in result for result in results) == 1
    assert len(versions.load_pointers()["branch_promotions"]) == 1


def test_small_gains_continue_from_accepted_branch_and_use_direct_endpoint(tree, monkeypatch):
    settings = branches.load_settings()
    settings["evaluation"]["adoption"]["fixed_entry_min_net_win_rate"] = .5
    monkeypatch.setattr(branches, "load_settings", lambda: settings)
    submit_gen("a", {"llm": {"model": "mA"}})
    assert pass_to_fixed() == []  # +2/6 < +3；但开发版被保留
    first = branches.round_of("a/r-0001")
    assert first["phase"] == "development_accepted"
    assert versions.load_pointers()["production_gen"] == "g-0001"
    second = submit_gen("a", {"shots_char_budget": 200})
    assert second["development_ref"] == first["candidate_ref"]
    assert versions.load_generator(second["candidate_ref"])["config"]["llm"]["model"] == "mA"
    finish(branches.advance()[0], "observe")
    dev_job = branches.advance()[0]
    assert experiment.spec_of(experiment.load_experiment(dev_job["id"]))["baseline_ref"] == first["candidate_ref"]
    finish(dev_job)  # B→C 又 +2，不能将两次 +2 相加。
    endpoint = branches.advance()[0]
    endpoint_dir = experiment.load_experiment(endpoint["id"])
    spec = experiment.spec_of(endpoint_dir)
    assert spec["against_production"] and spec["baseline_ref"] == "g-0001"
    finish_with_cases(endpoint_dir, wins=1)  # A→C 实测仅 +1
    assert branches.advance() == []
    assert branches.round_of("a/r-0002")["phase"] == "development_accepted"
    assert not any(p.name.endswith("-fixed") for p in (tree / "experiments").iterdir())


def test_scheduler_restart_recognizes_existing_child_without_duplicate(tree, monkeypatch):
    submit_gen("a", {"llm": {"model": "mA"}})
    job = branches.advance()[0]
    directory = experiment.load_experiment(job["id"])
    write_json(directory / "state.json", {"progress": {"status": "running", "pid": os.getpid()}})
    monkeypatch.setattr(scheduler.subprocess, "Popen", lambda *a, **kw: pytest.fail("duplicate process"))
    assert scheduler.Scheduler().tick() == []


def test_long_branch_name_produces_valid_worker_job_id(tree):
    submit_gen("a" * 80, {"llm": {"model": "mA"}})
    assert branches._name(branches.advance()[0]["id"])


def test_development_stage_limit_retains_winner_without_fixed_or_production(tree):
    before = versions.load_pointers()
    proposal = submit_gen('limited', {'llm': {'model': 'mA'}})
    branches.set_stage_limit('limited', 'development')
    assert pass_to_fixed() == []
    assert branches.advance() == []
    state = branches.status()[0]
    assert state['current_round']['phase'] == 'development_accepted'
    assert state['development']['candidate_ref'] == proposal['candidate_ref']
    assert versions.load_pointers() == before
    assert not list((tree / 'experiments').glob('*-fixed'))
    next_proposal = branches.submit('limited', 'gen', '调整示例预算', overrides={'shots_char_budget': 200})
    assert next_proposal['development_ref'] == proposal['candidate_ref']
    assert branches.status()[0]['stage_limit'] == 'development'
    with pytest.raises(ConfigError, match='stage limit'):
        branches.set_stage_limit('limited', 'unknown')


@pytest.mark.parametrize('eligible', [True, False])
def test_raising_stage_limit_reuses_development_and_obeys_entry_gate(tree, monkeypatch, eligible):
    settings = branches.load_settings()
    settings['evaluation']['adoption']['fixed_entry_min_net_win_rate'] = .1 if eligible else .5
    monkeypatch.setattr(branches, 'load_settings', lambda: settings)
    submit_gen('limited', {'llm': {'model': 'mA'}})
    branches.set_stage_limit('limited', 'development')
    assert pass_to_fixed() == []
    record = branches.round_of('limited/r-0001')
    directory = experiment.load_experiment(branches._trial_id(record, 'development'))
    evidence = {name: (directory / name).read_bytes() for name in ('spec.json', 'state.json', 'cases.jsonl')}
    pointers = versions.load_pointers()
    branches.set_stage_limit('limited', 'fixed_test')
    jobs = branches.advance('limited')
    assert all((directory / name).read_bytes() == blob for name, blob in evidence.items())
    assert versions.load_pointers() == pointers
    state = branches.status()[0]
    assert state['rounds'] == ['r-0001']
    assert state['current_round']['phase'] == ('fixed_test' if eligible else 'development_accepted')
    assert len(jobs) == int(eligible)
    assert all(job['id'].endswith('-fixed') for job in jobs)
    branches.set_stage_limit('limited', 'fixed_test')
    assert branches.advance('limited') == jobs


@pytest.mark.parametrize('eligible', [True, False])
def test_restored_basis_reuses_accepted_development_without_new_dev(tree, monkeypatch, eligible):
    settings = branches.load_settings()
    settings['evaluation']['adoption']['fixed_entry_min_net_win_rate'] = .1 if eligible else .5
    monkeypatch.setattr(branches, 'load_settings', lambda: settings)
    proposal = submit_gen('restored', {'llm': {'model': 'mA'}})
    branches.set_stage_limit('restored', 'development')
    assert pass_to_fixed() == []
    original = branches.basis()
    directory = experiment.load_experiment('branch-restored-r-0001-dev')
    evidence = {name: (directory / name).read_bytes() for name in ('spec.json', 'state.json', 'cases.jsonl')}
    branches.set_stage_limit('restored', 'fixed_test')
    state = branches.status()[0]
    branches._new_round(state, proposal, {**original, 'data': 'd-missing'})
    jobs = branches.advance('restored')
    assert all((directory / name).read_bytes() == blob for name, blob in evidence.items())
    assert len(jobs) == int(eligible)
    assert all(job['id'].endswith('-fixed') for job in jobs)
    assert not list((tree / 'experiments').glob('branch-restored-r-0003-dev'))
    record = branches.round_of('restored/r-0003')
    assert record['phase'] == ('fixed_test' if eligible else 'blocked')
    if eligible:
        assert record['carried_development_id'] == directory.name


def test_fork_accepted_development_uses_common_control(tree):
    pointers = versions.load_pointers()
    parent = submit_gen('parent', {'llm': {'model': 'mA'}})
    branches.set_stage_limit('parent', 'development')
    assert pass_to_fixed() == []
    for name, count in [('one', 1), ('five', 5)]:
        proposal = branches.submit(name, 'gen', 'few-shot count',
            overrides={'max_shots_per_case': count}, from_branch='parent')
        branches.set_stage_limit(name, 'development')
        assert proposal['development_ref'] == parent['candidate_ref']
        assert proposal['development_source']['experiment_id'] == 'branch-parent-r-0001-dev'
        config = versions.load_generator(proposal['candidate_ref'])['config']
        assert config['llm']['model'] == 'mA'
        assert config['max_shots_per_case'] == count
    jobs = branches.advance()
    assert len(jobs) == 2
    assert all(experiment.spec_of(experiment.load_experiment(job['id']))['baseline_ref']
               == parent['candidate_ref'] for job in jobs)
    assert versions.load_pointers() == pointers


@pytest.mark.parametrize('reuse', ['fork', 'fixed'])
@pytest.mark.parametrize('invalid', [None, 'missing', 'implementation', 'source',
                                    'data', 'data_implementation', 'missing_data_implementation'])
def test_historical_receipt_after_executor_migration(tree, monkeypatch, invalid, reuse):
    from src.infrastructure.config import sha256_file
    from src.iteration import data_guard, gates, runtime
    original_snapshot = data_guard.generation_snapshot
    executor = {'generator/generator.py': sha256_file(Path(__file__).parents[2] / 'src/generator/generator.py')}

    def snapshot_with_executor(*args):
        return {**original_snapshot(*args), 'implementation_sha256': dict(executor)}

    monkeypatch.setattr(data_guard, 'generation_snapshot', snapshot_with_executor)
    submit_gen('parent', {'llm': {'model': 'mA'}})
    branches.set_stage_limit('parent', 'development')
    assert pass_to_fixed() == []
    directory = experiment.load_experiment('branch-parent-r-0001-dev')
    snapshot = runtime.verify(directory / 'runtime.json')
    material_bytes = {name: (directory / name).read_bytes()
                      for name in ('spec.json', 'state.json', 'cases.jsonl')}
    original = gates.materials

    def migrated(spec):
        value = original(spec)
        value['implementation']['judge/judge.py'] = '0' * 64
        return value

    monkeypatch.setattr(gates, 'materials', migrated)
    monkeypatch.setattr(runtime, 'environment', lambda: {'different': 'host'})
    executor['generator/generator.py'] = '0' * 64
    if invalid == 'missing':
        (directory / 'runtime.json').unlink()
    elif invalid == 'implementation':
        spec = experiment.spec_of(directory)
        spec['evaluation_materials']['implementation']['judge/judge.py'] = '1' * 64
        write_json(directory / 'spec.json', spec)
    elif invalid == 'source':
        (snapshot / 'src/judge/judge.py').write_text('changed')
    elif invalid == 'data':
        path = tree / 'data/d-0001/dev_pool.jsonl'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[0]['context'][0]['text'] = '变更后的输入'
        path.write_text('\n'.join(json.dumps(row) for row in rows))
    elif invalid in {'data_implementation', 'missing_data_implementation'}:
        spec = experiment.spec_of(directory)
        if invalid == 'data_implementation':
            spec['data_snapshot']['implementation_sha256']['generator/generator.py'] = '1' * 64
        else:
            del spec['data_snapshot']['implementation_sha256']
        write_json(directory / 'spec.json', spec)
    if reuse == 'fixed':
        monkeypatch.setattr(branches, 'promote_experiment', lambda *a: pytest.fail('repeated development adoption'))
        branches.set_stage_limit('parent', 'fixed_test')
        jobs = branches.advance('parent')
        record = branches.round_of('parent/r-0001')
        assert record['phase'] == ('blocked' if invalid else 'fixed_test')
        assert len(jobs) == (0 if invalid else 1)
        if not invalid:
            assert jobs[0]['id'] == 'branch-parent-r-0001-fixed'
            assert all((directory / name).read_bytes() == blob for name, blob in material_bytes.items())
    elif invalid:
        with pytest.raises((ConfigError, OSError)):
            branches.submit('fork', 'gen', 'count', overrides={'max_shots_per_case': 1},
                            from_branch='parent')
        assert not (tree / 'branches/fork/state.json').exists()
    else:
        with pytest.raises(ConfigError, match='environment'):
            runtime.verify(directory / 'runtime.json')
        proposal = branches.submit('fork', 'gen', 'count',
            overrides={'max_shots_per_case': 1}, from_branch='parent')
        assert proposal['development_source']['experiment_id'] == directory.name
        assert all((directory / name).read_bytes() == blob for name, blob in material_bytes.items())


@pytest.mark.parametrize('invalid', ['unaccepted', 'stale', 'kind', 'candidate', 'evidence', 'materials'])
def test_fork_rejects_invalid_development_receipt(tree, invalid):
    submit_gen('parent', {'llm': {'model': 'mA'}})
    branches.set_stage_limit('parent', 'development')
    if invalid != 'unaccepted':
        assert pass_to_fixed() == []
        path = tree / 'branches/parent/state.json'
        state = json.loads(path.read_text())
        if invalid == 'stale':
            state['development']['basis']['production_gen'] = 'g-stale'
        elif invalid == 'kind':
            state['kind'] = 'judge'
        elif invalid == 'candidate':
            state['development']['candidate_ref'] = 'g-0001'
        elif invalid == 'evidence':
            directory = experiment.load_experiment(state['development']['experiment_id'])
            (directory / 'cases.jsonl').write_text('')
        elif invalid == 'materials':
            asset = versions.generator_dir(state['development']['candidate_ref']) / 'persona.md'
            asset.chmod(0o644)
            asset.write_text('changed material')
        write_json(path, state)
    with pytest.raises(ConfigError):
        branches.submit('fork', 'gen', 'few-shot count', overrides={'max_shots_per_case': 1},
                        from_branch='parent')
    assert not (tree / 'branches/fork/state.json').exists()


def test_direct_development_promotion_recovers_blocked_round(tree):
    before = versions.load_pointers()
    proposal = submit_gen('limited', {'llm': {'model': 'mA'}})
    branches.set_stage_limit('limited', 'development')
    finish(branches.advance()[0], 'observe')
    job = branches.advance()[0]
    finish(job)
    directory = experiment.load_experiment(job['id'])
    evidence = {name: (directory / name).read_bytes() for name in ('spec.json', 'state.json', 'cases.jsonl')}
    record = branches.round_of('limited/r-0001')
    record.update(phase='blocked', reason='historical source path unavailable')
    branches._save_round(record)
    assert branches.advance() == []
    for _ in range(2):
        assert promote.promote_gen(job['id']) == before
        assert branches.round_of('limited/r-0001')['phase'] == 'development_accepted'
        assert branches.status()[0]['development']['candidate_ref'] == proposal['candidate_ref']
        assert branches.advance() == []
    assert versions.load_pointers() == before
    assert not list((tree / 'experiments').glob('*-fixed'))
    assert all((directory / name).read_bytes() == blob for name, blob in evidence.items())


def _accepted_fixed_branch(monkeypatch, eligible=True):
    """已过开发晋级、stage_limit=fixed_test 的 gen 分支；返回 (候选 ref, 原始提案)。"""
    settings = branches.load_settings()
    settings['evaluation']['adoption']['fixed_entry_min_net_win_rate'] = .1 if eligible else .5
    monkeypatch.setattr(branches, 'load_settings', lambda: settings)
    proposal = submit_gen('reval', {'llm': {'model': 'mA'}})
    branches.set_stage_limit('reval', 'development')
    assert pass_to_fixed() == []
    branches.set_stage_limit('reval', 'fixed_test')
    candidate = branches.status()[0]['development']['candidate_ref']
    return candidate, proposal


def test_revalidate_submit_re_runs_fixed_acceptance(monkeypatch, tree):
    candidate, _ = _accepted_fixed_branch(monkeypatch)
    with pytest.raises(ConfigError, match='没有可迭代的改动'):
        branches.submit('reval', 'gen', '重跑固定验收', candidate_ref=candidate)
    proposal = branches.submit('reval', 'gen', '执行器演进后重跑固定验收',
                               candidate_ref=candidate, revalidate=True)
    assert proposal['revalidate'] is True
    jobs = branches.advance('reval')
    assert jobs and all(job['id'].endswith('-fixed') for job in jobs)
    assert branches.status()[0]['rounds'] == ['r-0001', 'r-0002']
    assert branches.advance('reval') == jobs  # 重复 advance 不新增轮次


def test_revalidate_rejects_judge_and_from_branch_and_mismatch(monkeypatch, tree):
    candidate, _ = _accepted_fixed_branch(monkeypatch)
    with pytest.raises(ConfigError, match='from-branch'):
        branches.submit('reval', 'gen', '重跑固定验收', candidate_ref=candidate,
                        revalidate=True, from_branch='other')
    with pytest.raises(ConfigError, match='禁止用于绕过迭代检查'):
        branches.submit('reval', 'gen', '重跑固定验收', candidate_ref='g-missing', revalidate=True)


def test_revalidate_rejects_judge_branch(monkeypatch, tree):
    submit_judge('reval-judge', {'llm': {'model': 'mA'}})
    root = branches._root('reval-judge')
    state = branches._read(root / 'state.json')
    state['stage_limit'] = 'fixed_test'
    state['development'] = {'candidate_ref': 'j-x', 'basis': branches.basis()}
    branches.write_json(root / 'state.json', state)
    with pytest.raises(ConfigError, match='仅限 gen'):
        branches.submit('reval-judge', 'judge', '重跑固定验收', candidate_ref='j-x', revalidate=True,
                        development_pack='pack-calibration-test',
                        validation_pack='pack-validation-test')
        branches.submit('reval', 'gen', '重跑固定验收', candidate_ref=candidate,
                        revalidate=True, from_branch='other')
    with pytest.raises(ConfigError, match='禁止用于绕过迭代检查'):
        branches.submit('reval', 'gen', '重跑固定验收', candidate_ref='g-missing', revalidate=True)


def test_revalidate_rejects_branch_without_accepted_development(monkeypatch, tree):
    submit_gen('fresh', {'llm': {'model': 'mA'}})
    branches.set_stage_limit('fresh', 'fixed_test')
    candidate = submit_gen('other', {'llm': {'model': 'mB'}})['candidate_ref']
    with pytest.raises(ConfigError, match='禁止用于绕过迭代检查'):
        branches.submit('fresh', 'gen', '重跑固定验收', candidate_ref=candidate, revalidate=True)


def test_development_pair_reuse_aggregates_once_then_uses_new_judge_for_fixed(tree):
    from src.iteration import development_reuse, measurements, protocol, record_contract
    branches.load_settings()['evaluation']['flip_verification']['extra_rounds_per_version'] = 0
    p = branches.submit('carry', 'gen', '单一改动', overrides={'llm': {'model': 'new-generator'}})
    old = experiment.load_experiment(branches.advance('carry')[0]['id'])

    def record(i, b, c):
        votes = None if b == c else dict(baseline_votes=[b], candidate_votes=[c],
            baseline_identified_final=b, candidate_identified_final=c)
        return dict(case_id=str(i), status='ok', trace_ref=f'trace-{i}', chat_type='group',
                    identified_baseline=b, identified_candidate=c, flip_verified=votes,
                    baseline_latency_ms=1, candidate_latency_ms=1)

    with record_contract.writer(old) as append:
        for i in (0, 1, 2):
            write_json(old / 'traces' / f'trace-{i}.json', dict(case_id=str(i)))
            append(record(i, True, False))
        append(dict(case_id='3', status='failed', reason='temporary'))
    previous = (old / 'cases.jsonl').read_bytes()
    judge = versions.create_judge_version({'mode': 'pairwise_llm', 'llm': {'model': 'j-new'}}, {},
                                          assets={'prompt.md': b'judge prompt'})
    versions.save_pointers(dict(versions.load_pointers(), production_judge=judge, iteration_judge=judge))
    options = dict(candidate_ref=p['candidate_ref'], stage='fixed_test',
                   auto_adopt=True, reuse_development=old.name)
    with pytest.raises(ConfigError):
        branches.submit('other', 'gen', 'wrong source', **options)
    branches.submit('carry', 'gen', 'use previous development pairs', **options)
    new = experiment.load_experiment(branches.advance('carry')[0]['id'])
    spec = experiment.spec_of(new)
    assert spec['judge_ref'] == judge
    assert measurements.apply_replay_safely(new) == dict(replayed=3, run=3)
    assert not list(measurements.iter_side_measurements(new))
    assert (new / 'traces/trace-0.json').read_bytes() == (old / 'traces/trace-0.json').read_bytes()
    for key, value in [('dataset', 'fixed_test'), ('baseline_ref', 'other'), ('data_snapshot', {})]:
        with pytest.raises(ConfigError):
            development_reuse._pairs({**spec, key: value})
    with record_contract.writer(new) as append:
        for i in (3, 4, 5):
            append(record(i, i != 3, True))
    rows, retries = protocol.summarize_final_records(new / 'cases.jsonl')
    assert retries == 0 and len(rows) == 6
    assert rows['0']['development_source']['judge_ref'] == p['basis']['production_judge']
    assert 'development_source' not in rows['3']
    with pytest.raises(ConfigError):
        development_reuse.verify(spec, dict(rows, **{'0': record(0, False, True)}))
    metrics = runner._metrics(list(rows.values()), 6, 0)
    assert metrics['net_win_confirmed'] == 2
    experiment.finish(new, metrics, protocol.decide(metrics, 'development', spec['protocol']))
    fixed = experiment.spec_of(experiment.load_experiment(branches.advance('carry')[0]['id']))
    assert fixed['dataset'] == 'fixed_test' and fixed['judge_ref'] == judge
    assert 'development_reuse' not in fixed and fixed['fixed_entry']['net_win_confirmed'] == 2
    assert (old / 'cases.jsonl').read_bytes() == previous
    (old / 'cases.jsonl').write_bytes(previous + b'\n')
    with pytest.raises(ConfigError, match='source results changed'):
        development_reuse.verify(spec, rows)


@pytest.mark.parametrize('prefix', [False, True])
def test_rebased_development_preserves_pairs_and_original_judge_only_in_development(tree, prefix):
    from src.iteration import development_reuse, measurements, protocol, record_contract
    branches.load_settings()['evaluation']['flip_verification']['extra_rounds_per_version'] = 0

    def hints(value, prior=()):
        return dict(group_draft_hints=dict(prefix=list(prior), rules=[], repeat=value, fallback=value))

    def add_pair(directory, i):
        with record_contract.writer(directory) as append:
            write_json(directory / 'traces' / f't-{i}.json', dict(case_id=str(i)))
            append(dict(case_id=str(i), status='ok', trace_ref=f't-{i}', chat_type='group',
                        identified_baseline=True, identified_candidate=False,
                        baseline_latency_ms=1, candidate_latency_ms=1,
                        flip_verified=dict(baseline_votes=[True], candidate_votes=[False],
                                           baseline_identified_final=True, candidate_identified_final=False)))

    change = hints('B') if prefix else {'shots_char_budget': 200}
    first = branches.submit('feature', 'gen', 'single change', overrides=change,
                            stage='fixed_test', auto_adopt=True)
    original = experiment.load_experiment(branches.advance('feature')[0]['id'])
    add_pair(original, 0)
    old = original
    if prefix:
        judge = versions.create_judge_version({'mode': 'pairwise_llm', 'llm': {'model': 'j2'}}, {},
                                              assets={'prompt.md': b'new'})
        versions.save_pointers(dict(versions.load_pointers(), production_judge=judge))
        branches.submit('feature', 'gen', 'change judge', candidate_ref=first['candidate_ref'],
                        reuse_development=original.name)
        old = experiment.load_experiment(branches.advance('feature')[0]['id'])
    add_pair(old, 1)
    with record_contract.writer(old) as append:
        append(dict(case_id='2', status='failed', reason='timeout'))
    production = submit_gen('independent', hints('A'))['candidate_ref']
    versions.save_pointers(dict(versions.load_pointers(), production_gen=production))
    with pytest.raises(ConfigError):
        branches.submit('feature', 'gen', 'extra change', overrides=hints('B', ['X']) if prefix else
                        {'shots_char_budget': 201}, reuse_development=old.name)
    if prefix:
        branches.submit('feature', 'gen', 'rebase', overrides=hints('B', ['A']),
                        stage='fixed_test', auto_adopt=True, reuse_development=old.name)
    new = experiment.load_experiment(branches.advance('feature')[0]['id'])
    spec = experiment.spec_of(new)
    assert spec['development_reuse']['experiment'] == old.name
    assert spec['candidate_ref'] != first['candidate_ref']
    assert measurements.apply_replay_safely(new) == dict(replayed=2, run=4)
    assert not list(measurements.iter_side_measurements(new))
    rows, retries = protocol.summarize_final_records(new / 'cases.jsonl')
    assert retries == 0 and set(rows) == {'0', '1'}
    assert rows['0']['development_source'] == dict(experiment=original.name,
        judge_ref=first['basis']['production_judge'], baseline_ref=first['origin_ref'],
        candidate_ref=first['candidate_ref'])
    assert rows['1']['development_source']['experiment'] == old.name
    for field, value in [('purpose_snapshot', {'changed': True}), ('record_contract', {}), ('judge_ref', 'j-invalid'),
                         ('protocol', dict(spec['protocol'], force_reply=not spec['protocol']['force_reply']))]:
        with pytest.raises(ConfigError):
            development_reuse.verify({**spec, field: value}, rows)
    for i in range(2, 6):
        add_pair(new, i)
    final, _ = protocol.summarize_final_records(new / 'cases.jsonl')
    metrics = runner._metrics(list(final.values()), 6, 0)
    experiment.finish(new, metrics, protocol.decide(metrics, 'development', spec['protocol']))
    fixed = experiment.spec_of(experiment.load_experiment(branches.advance('feature')[0]['id']))
    assert (fixed['baseline_ref'], fixed['candidate_ref']) == (production, spec['candidate_ref'])
    assert fixed['fixed_entry']['net_win_confirmed'] == 6 and fixed['dataset'] == 'fixed_test'
    assert 'fixed_reuse' not in fixed and 'development_reuse' not in fixed
    with (original / 'cases.jsonl').open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ConfigError, match='source results changed'):
        development_reuse.verify(spec, final)


def test_fixed_reuse_keeps_admission_and_only_fills_gaps(tree):
    from src.iteration import acceptance, development_reuse, measurements, protocol, record_contract
    branches.load_settings()['evaluation']['flip_verification']['extra_rounds_per_version'] = 0
    (tree / 'judge_eval/pack-validation-test/pack.json').unlink()
    acceptance.seal('d-0001', 6)
    p = branches.submit('carry', 'gen', 'one change', overrides={'llm': {'model': 'new-generator'}},
                        stage='fixed_test', auto_adopt=True)
    finish(branches.advance('carry')[0])
    old = experiment.load_experiment(branches.advance('carry')[0]['id'])
    ids = experiment.spec_of(old)['record_contract']['case_ids']
    with record_contract.writer(old) as append:
        for cid in ids[:2]:
            write_json(old / 'traces' / f'trace-{cid}.json', dict(case_id=cid))
            append(dict(case_id=cid, trace_ref=f'trace-{cid}', status='ok', chat_type='group',
                        identified_baseline=True, identified_candidate=False,
                        baseline_latency_ms=1, candidate_latency_ms=1,
                        flip_verified=dict(baseline_votes=[True], candidate_votes=[False],
                                           baseline_identified_final=True, candidate_identified_final=False)))
        append(dict(case_id=ids[2], status='failed', reason='temporary'))
    previous = (old / 'cases.jsonl').read_bytes()
    options = dict(candidate_ref=p['candidate_ref'], revalidate=True, auto_adopt=True)
    with pytest.raises(ConfigError):
        branches.submit('carry', 'gen', 'same judge', reuse_fixed=old.name, **options)
    judge = versions.create_judge_version({'mode': 'pairwise_llm', 'llm': {'model': 'j-new'}}, {},
                                          assets={'prompt.md': b'judge prompt'})
    versions.save_pointers(dict(versions.load_pointers(), production_judge=judge, iteration_judge=judge))
    dev = branches.advance('carry')[0]
    finish(dev)
    empty = experiment.load_experiment(branches.advance('carry')[0]['id'])
    assert 'fixed_reuse' not in experiment.spec_of(empty)
    with pytest.raises(ConfigError):
        branches.submit('carry', 'gen', 'wrong stage', reuse_fixed='branch-carry-r-0001-dev', **options)
    branches.submit('carry', 'gen', 'carry fixed pairs', reuse_fixed=old.name, **options)
    jobs = branches.advance('carry')
    assert branches.advance('carry') == jobs
    new = experiment.load_experiment(jobs[0]['id'])
    spec = experiment.spec_of(new)
    assert spec['fixed_entry']['experiment_id'] == dev['id'] and spec['judge_ref'] == judge
    assert not (tree / 'experiments' / new.name.replace('-fixed', '-dev')).exists()
    assert measurements.apply_replay_safely(new) == dict(replayed=2, run=4)
    assert not list(measurements.iter_side_measurements(new))
    with pytest.raises(ConfigError, match='batch changed'):
        development_reuse._pairs({**spec, 'acceptance': dict(spec['acceptance'], batch_id='other')})
    with record_contract.writer(new) as append:
        for cid in ids[2:]:
            append(dict(case_id=cid, status='ok', chat_type='group', identified_baseline=True,
                        identified_candidate=True, baseline_latency_ms=1, candidate_latency_ms=1))
    rows, retries = protocol.summarize_final_records(new / 'cases.jsonl')
    assert retries == 0 and len(rows) == len(ids)
    assert [cid for cid in ids if 'fixed_source' in rows[cid]] == ids[:2]
    assert rows[ids[0]]['fixed_source']['judge_ref'] == p['basis']['production_judge']
    with pytest.raises(ConfigError):
        development_reuse.verify(spec, {**rows, ids[0]: rows[ids[2]]})
    metrics = runner._metrics(list(rows.values()), len(ids), 0)
    assert metrics['net_win_confirmed'] == 2
    experiment.finish(new, metrics, protocol.decide(metrics, 'fixed_test', spec['protocol']))
    assert branches.advance('carry') == []
    assert versions.load_pointers()['production_gen'] == p['candidate_ref']
    assert (old / 'cases.jsonl').read_bytes() == previous


def test_last_branch_waits_for_next_time_slice(tree, monkeypatch):
    from src.iteration import control
    submit_gen('last', {'llm': {'model': 'candidate'}})

    class Child:
        pid = 99999999

        def poll(self):
            return 75

    clock = [100.0]
    monkeypatch.setattr(scheduler.time, 'time', lambda: clock[0])
    monkeypatch.setattr(scheduler.subprocess, 'Popen', lambda *a, **kw: Child())
    monkeypatch.setattr(scheduler.task_state, 'process_start', lambda pid: None)
    sched = scheduler.Scheduler(branch_names=['last'], timeout_seconds=360, time_slice_seconds=900)
    job, = sched.tick()
    clock[0] += 900
    write_json(scheduler.jobs.directory(job) / 'state.json',
               {'status': 'needs_attention', 'reason': 'time_slice_complete'})
    assert sched.tick() == [] and not sched.children
    assert sched._branch_work_pending()
    clock[0] += sched.retry_delay
    assert sched.tick() == [job]
    control.cancel(scheduler.jobs.directory(job))
    clock[0] += 900
    assert sched.tick() == [] and not sched._branch_work_pending()
