#!/usr/bin/env python3
"""Audit/build global history and purpose manifests without adopting or training."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import conversations
from src.data import history_build as history
from src.data import ingest
from src.data import import_coverage# noqa: E402
from src.infrastructure.config import ConfigError
from src.infrastructure.config import sha256_file# noqa: E402
from src.iteration import versions  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance', required=True)
    parser.add_argument('--policy', type=Path, help='实例数据策略，默认 instances/<instance>/data_policy.json')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--exports', type=Path)
    source.add_argument('--source-data', help='复用已有版本的冻结原始消息，仅重新切分')
    source.add_argument('--reimport-data', help='从旧版清单指定且哈希一致的原始导出补全消息类型')
    source.add_argument('--refresh-fixed-data', help='仅换未使用的固定批次；保留学习及开发材料')
    source.add_argument('--repair-fixed-data', help='仅替换非真人固定答案；保留有效题与全部非固定材料')
    parser.add_argument('--human-account', action='append', help='修复固定答案时显式指定的真人账号')
    source.add_argument('--rebuild-judge-data', help='按题答隔离同规模补齐 Judge；保留固定和 Gen 材料')
    parser.add_argument('--generator', help='Judge 重建绑定的生成器版本')
    parser.add_argument('--fixed-seed', type=int, default=43)
    parser.add_argument('--fixed-chat-cap', type=int, help='仅新固定批次的每聊天上限；不改开发规则')
    parser.add_argument('--minimize-fixed-chat-cap', action='store_true',
                        help='固定答案修复时仅将每聊天上限放宽至可补齐的最小值')
    parser.add_argument('--build', action='store_true')
    parser.add_argument('--development-start', type=int)
    parser.add_argument('--acceptance-start', type=int)
    parser.add_argument('--max-context', type=int, default=8, help='每题上文窗口（条）')
    parser.add_argument('--context-gap-seconds', type=int, default=7200)
    parser.add_argument('--response-gap-seconds', type=int, default=600)
    parser.add_argument('--reply-gap-seconds', type=int, default=120)
    args = parser.parse_args()
    if args.fixed_chat_cap is not None and not args.refresh_fixed_data:
        parser.error('--fixed-chat-cap 仅可用于 --refresh-fixed-data')
    if args.minimize_fixed_chat_cap and not args.repair_fixed_data:
        parser.error('--minimize-fixed-chat-cap 仅可用于 --repair-fixed-data')
    versions.switch_instance(args.instance)
    if args.human_account and not args.repair_fixed_data:
        parser.error('--human-account 仅可用于 --repair-fixed-data')
    if args.repair_fixed_data:
        if not args.human_account:
            parser.error('--repair-fixed-data 需要 --human-account')
        from src.data.acceptance_repair import repair
        print(json.dumps(repair(args.repair_fixed_data, human_accounts=args.human_account,
                         seed=args.fixed_seed, build=args.build,
                         minimize_chat_cap=args.minimize_fixed_chat_cap), ensure_ascii=False), flush=True)
        return
    if args.rebuild_judge_data:
        if not args.generator:
            parser.error('--rebuild-judge-data 需要 --generator')
        from src.data.judge_rebuild import rebuild
        print(json.dumps(rebuild(args.rebuild_judge_data, args.generator, build=args.build),
                         ensure_ascii=False), flush=True)
        return
    if args.generator:
        parser.error('--generator 仅可用于 --rebuild-judge-data')
    if args.refresh_fixed_data:
        from src.data.acceptance_refresh import refresh
        print(json.dumps(refresh(args.refresh_fixed_data, seed=args.fixed_seed,
                         fixed_chat_cap=args.fixed_chat_cap, build=args.build),
                         ensure_ascii=False), flush=True)
        return
    if args.source_data:
        archive = versions.data_version_dir(args.source_data) / 'messages.jsonl'
        source_paths = [archive]
    elif args.reimport_data:
        source_paths = [Path(p) for p in import_coverage.frozen_exports(versions.data_version_dir(args.reimport_data))]
    else:
        source_paths = sorted(args.exports.rglob('*.json'))
    source_files = {str(p.resolve()): sha256_file(p) for p in source_paths}
    import_statistics = {}
    messages = (ingest.load_unified(archive) if args.source_data else
                ingest.load_weflow_files(source_paths, statistics=import_statistics))
    segmentation = conversations.policy(context_gap_seconds=args.context_gap_seconds,
        response_gap_seconds=args.response_gap_seconds, reply_gap_seconds=args.reply_gap_seconds)
    statistics = {}
    rows = history.examples(messages, max_context=args.max_context, segmentation=segmentation, statistics=statistics)
    print(json.dumps({'source_messages': len(messages), 'examples': len(rows),
                      'reply_segmentation': segmentation, 'construction_counts': statistics,
                      'types': dict(Counter(r['relationship'] for r in rows))}, ensure_ascii=False), flush=True)
    policy_path = args.policy or versions.PRIVATE / 'data_policy.json'
    policy = {k: v for k, v in json.loads(policy_path.read_text()).items() if not isinstance(v, str)}
    for name in ('development_start', 'acceptance_start'):
        if getattr(args, name) is not None:
            policy[name] = getattr(args, name)
    roles, protocol = history.plan(rows, segmentation=segmentation, **policy)
    protocol['construction_counts'] = statistics
    protocol['max_context'] = args.max_context  # 构建参数入冻结协议，可溯源
    if args.source_data:
        protocol['source_data_ref'] = args.source_data
    if args.reimport_data:
        protocol['reimport_data_ref'] = args.reimport_data
    if import_statistics:
        protocol['message_ingestion'] = import_statistics
    print(json.dumps({'protocol': {k: v for k, v in protocol.items() if k != 'unseen_chat_ids'},
                      'roles': {k: len(v) for k, v in roles.items()}}, ensure_ascii=False), flush=True)
    current_paths = source_paths if (args.source_data or args.reimport_data) else sorted(args.exports.rglob('*.json'))
    if source_files != {str(p.resolve()): sha256_file(p) for p in current_paths}:
        raise ConfigError('构建期间来源文件变化')
    if args.build:
        print('Created', history.publish(messages, rows, roles, protocol, source_files), flush=True)


if __name__ == '__main__':
    main()
