#!/usr/bin/env python3
"""JSONL stdio entrypoint for isolated text drafts, never WeChat sending."""
from __future__ import annotations

import argparse
from contextlib import nullcontext, redirect_stdout
import json
from pathlib import Path
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.generator.draft import DraftRuntime
from src.data.history.sources import digest
from src.tracing import CaseTrace


def emit(value, *, stream=None):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False), file=stream, flush=True)


def prompt_reviewer(request_id, output, started):
    def review(messages):
        fingerprint = digest(messages)
        emit({'type': 'prompt_review', 'request_id': request_id, 'prompt_sha256': fingerprint,
              'messages': messages, 'pre_generation_ms': round((time.perf_counter() - started) * 1000, 3),
              'draft_only': True, 'sent': False}, stream=output)
        line = sys.stdin.buffer.readline(4097)
        if len(line) > 4096 or not line.endswith(b'\n'):
            return False
        ack = json.loads(line)
        return (isinstance(ack, dict) and set(ack) == {'request_id', 'prompt_sha256', 'approve'}
                and ack['request_id'] == request_id and ack['prompt_sha256'] == fingerprint
                and ack['approve'] is True)
    return review


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--history-db", type=Path, help="共用 RPA SQLite；默认 WECHAT_HISTORY_DB 或本机 RPA 数据库")
    parser.add_argument("--history-account", default="unspecified", help="数据库所属账号标识")
    parser.add_argument("--history-source", help="来源标识，默认数据库 URI")
    parser.add_argument("--history-limit", type=int, default=50, help="最近上下文条数，DH 接受 1 至 200 条")
    parser.add_argument("--history-chat", help="用共用 RPA SQLite 中此会话的最近记录生成一次草稿")
    parser.add_argument('--instance', required=True)
    parser.add_argument('--generator', help='仅用于草稿的冻结生成版本；省略时使用生产版')
    parser.add_argument('--data', help='草稿使用的历史数据版本；省略时使用生成版本绑定的数据')
    parser.add_argument('--sent-replies', type=Path, help='绑定已确认发送记录的 JSON 文件，排除历史机器人回复')
    parser.add_argument('--trace-dir', type=Path, help='保存草稿的实际提示、选例和调用记录')
    parser.add_argument('--review-prompt', action='store_true', help='生成前输出实际提示并等待匹配的 JSONL 确认')
    args = parser.parse_args()
    runtime = None
    output = sys.stdout
    try:
        if args.history_chat is not None:
            from personal_context.digital_human import draft_input_from_args
            request_lines = [json.dumps({"request_id": uuid.uuid4().hex,
                "input": draft_input_from_args(args)}, ensure_ascii=False).encode() + b"\n"]
        else:
            request_lines = iter(lambda: sys.stdin.buffer.readline(4 * 1024 * 1024 + 1), b"")
        with redirect_stdout(sys.stderr):
            runtime = DraftRuntime(args.instance, generator_ref=args.generator, data_ref=args.data,
                sent_replies=json.loads(args.sent_replies.read_text()) if args.sent_replies else None)
        emit({'type': 'ready', 'protocol': 1, 'binding': runtime.binding})
        for line in request_lines:
            if len(line) > 4 * 1024 * 1024 or not line.endswith(b'\n'):
                break
            request = None
            trace = None
            try:
                request = json.loads(line)
                if args.trace_dir is not None:
                    trace = CaseTrace(args.trace_dir, {
                        'case_id': request.get('request_id', 'draft') if isinstance(request, dict) else 'draft',
                        'request': request}, {'kind': 'draft', 'cache': {'enabled': False},
                        'candidate_ref': runtime.binding['generator']})
                with redirect_stdout(sys.stderr):
                    with (trace.operation('generate', 'draft', 0, {'binding': runtime.binding})
                          if trace else nullcontext()) as operation:
                        options = ({'review_prompt': prompt_reviewer(request['request_id'], output,
                                                                    time.perf_counter())}
                                   if args.review_prompt else {})
                        response = runtime.draft(request, **options)
                        if operation is not None:
                            operation['output'] = response
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                response = {'status': 'error', 'error': type(exc).__name__,
                            'request_id': request.get('request_id') if isinstance(request, dict) else None,
                            'binding': runtime.binding, 'draft_only': True, 'sent': False}
            if trace is not None:
                trace.finish('failed' if response['status'] == 'error' else 'ok')
            emit(response)
        return 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit({'type': 'error', 'error': type(exc).__name__, 'draft_only': True, 'sent': False})
        return 1
    finally:
        if runtime is not None:
            runtime.close()


if __name__ == '__main__':
    raise SystemExit(main())
