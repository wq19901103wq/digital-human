"""单实例调度器，多个独立子进程；只管理显式提交的分支任务。"""
from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import time

from src.infrastructure.config import ConfigError
from . import branches, control, jobs, runtime, task_state, training, versions
from .materials import validation
from src.infrastructure.storage import write_json
from src.infrastructure.storage import file_lock
from src.infrastructure.storage import read_json


def _load(path):
    return read_json(path, default={})


def _active(job, metadata):
    return jobs.snapshot(job, metadata)['active'] or bool(
        metadata.get('process_start') and
        task_state.active({**metadata, 'status': 'running'}))


class Scheduler:
    def __init__(self, *, max_experiments=2, workers=4, max_attempts=3, retry_delay=30, timeout_seconds=None,
                 branch_names=None, time_slice_seconds=None):
        if not 1 <= max_experiments <= 16 or not 1 <= workers <= 16 or max_attempts < 1 or retry_delay < 0:
            raise ConfigError("实验并发数和题目并发数须为 1–16，最大尝试次数至少 1，重试间隔非负")
        self.max_experiments = max_experiments
        self.workers = workers
        self.max_attempts = max_attempts
        self.retry_delay = retry_delay
        self.children = {}
        self.pending = []
        self.waiting = set()
        from .pack_transport import timeout_value
        self.timeout_seconds = timeout_value(timeout_seconds) if timeout_seconds is not None else None
        self.branch_names = tuple(dict.fromkeys(branch_names)) if branch_names else None
        for name in self.branch_names or ():
            branches._name(name)
            if not (versions.PRIVATE / 'branches' / name / 'state.json').is_file():
                raise ConfigError(f'Unknown branch: {name}')
        from .pack_transport import time_slice_value
        self.time_slice_seconds = (time_slice_value(time_slice_seconds)
                                   if time_slice_seconds is not None else None)
        if self.time_slice_seconds is not None and self.timeout_seconds is None:
            raise ConfigError('time slices require frozen transport --timeout-seconds')

    def _reap(self):
        for key, (job, process) in list(self.children.items()):
            result = process.poll()
            if result is None:
                continue
            path = jobs.metadata_path(job)
            metadata = _load(path)
            metadata.update(exit_code=result, exited_at=time.time())
            state = _load(jobs.directory(job) / 'state.json')
            if state.get('status') == 'needs_attention':
                metadata.update(status='needs_attention', reason=state.get('reason', state.get('phase')))
            if result == 75 and state.get('reason') == 'time_slice_complete':
                metadata.update(status='queued', attempts=max(0, metadata.get('attempts', 1) - 1))
            write_json(path, metadata)
            del self.children[key]

    def tick(self) -> list[dict]:
        with file_lock(versions.PRIVATE / ".scheduler.lock", blocking=False):
            return self._tick()

    def _tick(self) -> list[dict]:
        self._reap()
        self.waiting.clear()
        with validation.verified_materials():
            pending = (branches.fresh_jobs([job for name in self.branch_names
                                           for job in branches.advance(name, waiting=self.waiting)])
                       if self.branch_names else branches.advance(waiting=self.waiting) + training.pending())
        # Explicit retries also cover standalone packs and direct experiments.
        retry_paths = () if self.branch_names else (versions.PRIVATE / 'scheduling').glob('*.json')
        for path in retry_paths:
            metadata = _load(path)
            job = metadata.get('job')
            if not job or metadata.get('status') not in {'queued', 'submitted', 'launch_failed'}:
                continue
            directory = jobs.directory(job)
            # Branch tasks can be retried only when advance selects the frozen stage.
            if job['kind'] == 'experiment' and _load(directory / 'spec.json').get('branch_round'):
                continue
            if job['kind'] == 'pack':
                receipt = _load(directory / 'recipe.json').get('acceptance') or {}
                if job['id'].startswith(('pack-calibration-rebase-', 'pack-validation-rebase-')) or \
                        re.fullmatch(r'branch-.+-r-\d+-fixed', receipt.get('experiment_id', '')):
                    continue
            if not jobs.snapshot(job, metadata)['finished']:
                pending.append(job)
        pending = list({(job['kind'], job['id']): job for job in pending}.values())
        pending.sort(key=lambda job: _load(jobs.metadata_path(job)).get('launched_at', 0))
        self.pending = pending
        selected = {(job['kind'], job['id']) for job in pending} | self.waiting
        active = set(self.children)
        # 计算本实例所有在途任务，包括旧入口启动的实验；不会接管它们的晋升。
        for kind, folder in jobs.FOLDERS.items():
            for directory in (versions.PRIVATE / folder).glob("*"):
                if not directory.is_dir() or directory.name.startswith('.'):
                    continue
                job = {"kind": kind, "id": directory.name}
                metadata = _load(jobs.metadata_path(job))
                if _active(job, metadata):
                    active.add((kind, directory.name))
                    if self.branch_names and (kind, directory.name) not in selected:
                        continue
                    try:
                        control.check(directory)
                    except control.StopRequested as exc:
                        # Only signal scheduler-owned process groups with a matching start identity.
                        owner = {**metadata, 'status': 'running'}
                        if metadata.get('process_start') and task_state.active(owner):
                            try:
                                os.killpg(metadata['pid'], signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                        metadata.update(status='needs_attention', reason=exc.reason)
                        write_json(jobs.metadata_path(job), metadata)
        slots = max(0, self.max_experiments - len(active))
        launched = []
        for job in pending:
            key = (job["kind"], job["id"])
            metadata = _load(jobs.metadata_path(job))
            if key in active or jobs.snapshot(job, metadata)['finished']:
                continue
            try:
                control.check(jobs.directory(job))
                if metadata.get('status') == 'needs_attention':
                    continue
            except control.StopRequested as exc:
                metadata.update(job=job, status='needs_attention', reason=exc.reason)
                write_json(jobs.metadata_path(job), metadata)
                continue
            if metadata.get("attempts", 0) >= self.max_attempts:
                metadata["status"] = "retry_exhausted"
                write_json(jobs.metadata_path(job), metadata)
                continue
            if metadata and time.time() - metadata.get("exited_at", metadata.get("launched_at", 0)) < self.retry_delay:
                continue
            if not slots:
                break
            directory = jobs.directory(job)
            if not (directory / 'runtime.json').is_file():
                metadata.update(job=job, status='needs_attention', reason='legacy_runtime_not_frozen')
                write_json(jobs.metadata_path(job), metadata)
                continue
            try:
                snapshot = runtime.verify(directory / 'runtime.json')
            except (ConfigError, OSError, ValueError, KeyError) as exc:
                metadata.update(job=job, status='needs_attention', reason='runtime_unavailable', error=str(exc))
                write_json(jobs.metadata_path(job), metadata)
                continue
            from . import pack_transport
            command = [sys.executable, '-B', '-u', str(pack_transport.__file__),
                       '--snapshot', str(snapshot), '--instance', versions.PRIVATE.name,
                       '--kind', job['kind'], '--job', job['id'], '--workers', str(self.workers)]
            if self.timeout_seconds is not None:
                command.extend(['--timeout-seconds', str(self.timeout_seconds)])
            if self.time_slice_seconds is not None and job['kind'] == 'experiment':
                command.extend(['--time-slice-seconds', str(self.time_slice_seconds)])
            elif job['kind'] == 'experiment' and pack_transport.needs_history_memory(directory, job['kind']):
                command.extend(['--time-slice-seconds', str(pack_transport.HISTORY_QUEUE_QUANTUM_SECONDS),
                                '--cooperative-history'])
            metadata.update(job=job, attempts=metadata.get("attempts", 0) + 1,
                            launched_at=time.time(), status="submitted")
            write_json(jobs.metadata_path(job), metadata)
            try:
                with (directory / "scheduler.log").open("a", encoding="utf-8") as log:
                    process = subprocess.Popen(command, cwd=snapshot, env={**os.environ,
                                                   "DH_INSTANCES_ROOT": str(versions.PRIVATE.parent),
                                                   "DH_JOB_DIR": str(directory),
                                                   "DH_SETTINGS_FILE": str(snapshot / "settings.snapshot.yaml")}, stdin=subprocess.DEVNULL,
                                               stdout=log, stderr=subprocess.STDOUT,
                                               close_fds=True, start_new_session=True)
            except OSError as exc:
                metadata.update(status="launch_failed", error=str(exc), exited_at=time.time())
                write_json(jobs.metadata_path(job), metadata)
                continue
            metadata["pid"] = process.pid
            metadata["process_start"] = task_state.process_start(process.pid)
            write_json(jobs.metadata_path(job), metadata)
            self.children[key] = (job, process)
            launched.append(job)
            slots -= 1
        return launched

    def run(self, *, once=False, wait=False, poll_seconds=5):
        if poll_seconds <= 0:
            raise ConfigError("轮询间隔必须为正数")
        if wait and not once:
            raise ConfigError('wait requires once')
        with file_lock(versions.PRIVATE / ".scheduler.lock", blocking=False):
            while True:
                for job in self.tick():
                    print(f"已调度 {job['kind']}: {job['id']}", flush=True)
                if once:
                    while wait and self.children:
                        self._reap()
                        if self.children:
                            time.sleep(poll_seconds)
                    return
                if self.branch_names and not self.children and not self._branch_work_pending():
                    return
                time.sleep(poll_seconds)

    def _branch_work_pending(self):
        if self.waiting:
            return True
        if self.pending:
            for job in self.pending:
                metadata = _load(jobs.metadata_path(job))
                if metadata.get('status') == 'queued' and metadata.get('reason') == 'time_slice_complete':
                    return True
                state = jobs.snapshot(job, metadata)
                if state['finished'] or _active(job, state) or state['status'] not in {'needs_attention', 'retry_exhausted'}:
                    return True
            return False
        # advance may temporarily return no runnable jobs while an older round drains.
        return any(not branch.get('paused') and
                   (branch.get('current_round') or {}).get('phase') not in branches.TERMINAL
                   for branch in branches.status() if branch['name'] in self.branch_names)


def retry(kind: str, job_id: str) -> None:
    job = {"kind": kind, "id": job_id}
    directory = jobs.directory(job)
    if not directory.is_dir():
        raise ConfigError("任务不存在，不能创建空的重试任务")
    with file_lock(versions.PRIVATE / ".scheduler.lock", blocking=False):
        job = {"kind": kind, "id": job_id}
        if _active(job, _load(jobs.metadata_path(job))):
            raise ConfigError("任务还在运行，不能重复提交")
        control.resume(jobs.directory(job))
        if kind == "training":
            task_state.update(jobs.directory(job), "queued", status="queued")
        write_json(jobs.metadata_path(job), {"job": job, "attempts": 0, "status": "queued"})


def wait_for_service(job_id, *, workers, seconds, retry_seconds, resume=False,
                     kind='experiment', preflight_cases=None, time_slice_seconds=None):
    """Resume one experiment or pack with durable service retries, never promotion.

    This explicit recovery allowance is separate from historical scheduler
    attempts. Restarting the waiter preserves both the cooldown and retries used.
    """
    from . import pack_transport
    seconds = pack_transport.timeout_value(seconds)
    retry_seconds = pack_transport.time_slice_value(retry_seconds)
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ConfigError('workers 必须为 1–16 的整数')
    if kind not in {'experiment', 'pack'}:
        raise ConfigError('服务恢复仅支持 experiment/pack')
    if preflight_cases is not None:
        if kind != 'experiment' or type(preflight_cases) is not int or preflight_cases < 4:
            raise ConfigError('测速需要 experiment 和至少四题')
        time_slice_seconds = pack_transport.time_slice_value(time_slice_seconds)
    elif time_slice_seconds is not None:
        raise ConfigError('显式时间片仅用于测速')
    job = {'kind': kind, 'id': job_id}
    directory = jobs.directory(job)
    if not directory.is_dir():
        raise ConfigError('任务不存在')
    path = jobs.metadata_path(job)
    with file_lock(directory / '.service-recovery.lock', blocking=False):
        with file_lock(versions.PRIVATE / '.scheduler.lock', blocking=False):
            metadata = _load(path)
            if _active(job, metadata):
                raise ConfigError('任务还在运行，不能重复提交')
            if jobs.snapshot(job, metadata)['finished']:
                return 0
            recovery = metadata.setdefault('service_recovery', {
                'started_at': time.time(), 'retries_used': 0, 'max_retries': 3})
            if recovery.get('status') == 'exhausted':
                return 75
            if recovery.get('status') == 'stopped':
                explicit_cancel_resume = (resume and recovery.get('reason') == 'cancelled'
                    and recovery['retries_used'] < recovery['max_retries'])
                if not explicit_cancel_resume:
                    return metadata.get('exit_code') or 75
            if recovery.get('status') == 'running':
                # An interrupted launch already consumed its admission. Re-entry
                # must not create an uncounted execution after the last retry.
                if recovery['retries_used'] >= recovery['max_retries']:
                    recovery.update(status='exhausted', ended_at=time.time())
                    metadata.update(status='needs_attention', reason='service_retry_exhausted')
                    write_json(path, metadata)
                    return 75
                recovery.update(reason='service_recovery_interrupted',
                    next_retry_at=time.time() + retry_seconds * (2 ** recovery['retries_used']))
            if resume:
                # Authenticate before clearing the old stop, once per explicit invocation.
                runtime.verify(directory / 'runtime.json')
                control.resume(directory)
            metadata.update(job=job, pid=os.getpid(), process_start=task_state.process_start(os.getpid()))
            write_json(path, metadata)
        try:
            while True:
                control.check(directory)
                if jobs.snapshot(job, metadata)['finished']:
                    metadata.update(status='finished', reason=None)
                    recovery.update(status='finished', finished_at=time.time())
                    write_json(path, metadata)
                    return 0
                due = recovery.get('next_retry_at')
                if due is not None:
                    recovery['status'] = 'waiting'
                    metadata.update(status='waiting_service', reason=recovery['reason'])
                    write_json(path, metadata)
                    print(f'Service cooldown until {time.ctime(due)}; '
                          f'retries used={recovery["retries_used"]}/3', flush=True)
                    while time.time() < due:
                        control.check(directory)
                        time.sleep(min(5, max(0, due - time.time())))
                    control.check(directory)
                    recovery['retries_used'] += 1
                    recovery.pop('next_retry_at')
                metadata.update(status='submitted', reason=None, launched_at=time.time(),
                                attempts=metadata.get('attempts', 0) + 1)
                recovery['status'] = 'running'
                write_json(path, metadata)
                options = (dict(preflight_cases=preflight_cases, time_slice_seconds=time_slice_seconds)
                           if preflight_cases is not None else {})
                code = pack_transport.launch(directory, instance=versions.PRIVATE.name, job=job_id,
                    workers=workers, seconds=seconds, kind=kind,
                    cooperative_history=kind == 'experiment' and preflight_cases is None,
                    stop_on_service_failure=True, **options)
                state = _load(directory / 'state.json')
                metadata.update(exit_code=code, exited_at=time.time())
                if jobs.snapshot(job, metadata)['finished']:
                    metadata.update(status='finished', reason=None)
                    recovery.update(status='finished', finished_at=time.time())
                    write_json(path, metadata)
                    return code
                reason = state.get('reason')
                if preflight_cases is not None and (code == 0 or
                        (code == 75 and reason == 'time_slice_complete')):
                    metadata.update(status='queued', reason=None)
                    recovery.update(status='ready', reason=None)
                    # The probe has drained; the caller may continue this job
                    # in the same process without retaining a live owner claim.
                    metadata.pop('pid', None)
                    metadata.pop('process_start', None)
                    write_json(path, metadata)
                    return 0
                if code == 75 and reason == 'time_slice_complete':
                    # Voluntary handoffs are not failed attempts or service retries.
                    metadata['attempts'] -= 1
                    write_json(path, metadata)
                    continue
                if code != 75 or reason not in {'service_rate_limited', 'service_unavailable'}:
                    metadata.update(status='needs_attention', reason=reason or 'worker_failed')
                    recovery.update(status='stopped', reason=metadata['reason'])
                    write_json(path, metadata)
                    return code or 1
                recovery['reason'] = reason
                if recovery['retries_used'] >= recovery['max_retries']:
                    recovery.update(status='exhausted', ended_at=time.time())
                    metadata.update(status='needs_attention', reason='service_retry_exhausted')
                    write_json(path, metadata)
                    return 75
                due = time.time() + retry_seconds * (2 ** recovery['retries_used'])
                recovery['next_retry_at'] = due
                recovery.setdefault('waits', []).append(dict(reason=reason, recorded_at=time.time(),
                                                            next_retry_at=due))
                write_json(path, metadata)
        except control.StopRequested as error:
            metadata.update(status='needs_attention', reason=error.reason)
            recovery.update(status='stopped', reason=error.reason)
            write_json(path, metadata)
            return 75
        except Exception:
            metadata.update(status='needs_attention', reason='service_recovery_failed')
            recovery.update(status='stopped', reason='service_recovery_failed')
            write_json(path, metadata)
            raise


def jobs_status() -> list[dict]:
    out = []
    for path in sorted((versions.PRIVATE / "scheduling").glob("*.json")):
        metadata = _load(path)
        out.append(jobs.snapshot(metadata['job'], metadata) if metadata.get('job') else metadata)
    return out
