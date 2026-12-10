#!/usr/bin/env python3
"""Freeze, inspect and independently bind shared Wiki versions to Gen/Judge."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.share import versions as shares
from src.iteration import versions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance', required=True)
    actions = parser.add_subparsers(dest='action', required=True)
    freeze = actions.add_parser('freeze')
    freeze.add_argument('--source', type=Path, required=True)
    library = actions.add_parser('freeze-wiki', help='冻结目录中已完成且归属明确的 Wiki 材料')
    library.add_argument('--catalog', type=Path, required=True)
    library.add_argument('--self-account', required=True)
    library.add_argument('--source-sha256', help='混合来源目录中显式选择生成器绑定的原始消息 SHA256')
    profile = actions.add_parser('add-self-profile', help='冻结以本人原始消息为来源的精简基础资料')
    profile.add_argument('--share', required=True)
    profile.add_argument('--data', required=True)
    profile.add_argument('--facts', type=Path, required=True)
    actions.add_parser('list')
    show = actions.add_parser('show')
    show.add_argument('ref')
    bind = actions.add_parser('bind')
    bind.add_argument('--kind', choices=['gen', 'judge'], required=True)
    bind.add_argument('--model', required=True)
    bind.add_argument('--share', required=True)
    configure = actions.add_parser('configure-gen', help='冻结按账号 Wiki 和按需 search_memory 生成器候选')
    configure.add_argument('--model', required=True)
    configure.add_argument('--share', required=True)
    configure.add_argument('--memory-index', type=Path, required=True)
    configure.add_argument('--memory-model', type=Path, required=True)
    tools = actions.add_parser('configure-gen-wiki', help='冻结本人身份常驻、按需查询 Wiki 的候选')
    tools.add_argument('--model', required=True)
    tools.add_argument('--share', required=True)
    tools.add_argument('--self-name', required=True)
    tools.add_argument('--self-account', required=True)
    from src.generator.context.wiki_tools import POLICY, POLICIES
    tools.add_argument('--policy', choices=POLICIES, default=POLICY)
    judge = actions.add_parser('configure-judge', help='冻结本人身份与按题 Wiki 资料的 Judge 候选')
    judge.add_argument('--model', required=True)
    judge.add_argument('--share', required=True)
    judge.add_argument('--data', required=True)
    judge.add_argument('--self-name', required=True)
    judge.add_argument('--self-account', required=True)
    args = parser.parse_args(argv)
    versions.switch_instance(args.instance)
    if args.action == 'freeze':
        ref = shares.create(args.source)
        result = shares.load(ref)['manifest']
    elif args.action == 'freeze-wiki':
        from src.share.library import freeze
        result = freeze(args.catalog, args.self_account, source_sha256=args.source_sha256)
    elif args.action == 'add-self-profile':
        from src.share.self_profile import freeze
        result = freeze(args.share, args.data, args.facts)
    elif args.action == 'show':
        result = shares.load(args.ref)['manifest']
    elif args.action == 'bind':
        result = {'kind': args.kind, 'version': shares.bind_model(args.kind, args.model, args.share),
                  'share_ref': args.share, 'pointers_changed': False, 'runtime_usable': False}
    elif args.action == 'configure-gen':
        from src.generator.context.background import configure
        result = {'kind': 'gen', 'version': configure(args.model, args.share,
                  args.memory_index, args.memory_model), 'share_ref': args.share,
                  'pointers_changed': False, 'runtime_policy': 'account_wiki_memory_v1'}
    elif args.action == 'configure-gen-wiki':
        from src.generator.context.wiki_tools import configure
        result = {'kind': 'gen', 'version': configure(args.model, args.share,
                  args.self_name, args.self_account, policy=args.policy), 'share_ref': args.share,
                  'pointers_changed': False, 'runtime_policy': args.policy}
    elif args.action == 'configure-judge':
        from src.judge.background import configure, POLICY
        result = {'kind': 'judge', 'version': configure(args.model, args.share, args.data,
                  args.self_name, args.self_account), 'share_ref': args.share,
                  'pointers_changed': False, 'runtime_policy': POLICY}
    else:
        result = shares.inventory()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
