"""Local two-stage Judge and historical replay adapter."""
import argparse
import os
from pathlib import Path


def register_legacy(sub):
    j = sub.add_parser('jev-cache', help='仅本机复用 JEV 两阶段判定与共享特征，禁止联网和采用')
    j.add_argument('--manifest', type=Path, required=True, help='冻结的权重、训练索引、开发包与判定缓存清单')
    j.add_argument('--cache-only', action='store_true', required=True)
    j.add_argument('--allow-development-overlap', required=True, metavar='SHA256',
                   help='只允许该清单中逐题列出的开发交集，固定题不可豁免')
    fixed = j.add_mutually_exclusive_group()
    fixed.add_argument('--fixed-inventory', action='store_true', help='开发达标后检查原固定全集的隔离和同版缓存')
    fixed.add_argument('--fixed-rpa-cache', nargs='+', type=Path, metavar='PATH',
                       help='本机固定题统计，依次传 RPA 汇总与同权重判分缓存目录。主动静默双方零分，缺档计技术失败')
    j.add_argument('--reuse-web-drafts', action='store_true',
                   help='仅限固定题本机缓存。网页缺档时复用已判分的同稿，隔离题也计入未覆盖数')
    j.set_defaults(func=cmd_jev_cache)


def cmd_jev_cache(args: argparse.Namespace) -> None:
    import json
    from src.iteration.materials import validation
    from . import legacy, rpa
    if args.reuse_web_drafts and not args.fixed_rpa_cache:
        raise SystemExit('--reuse-web-drafts 仅适用于 --fixed-rpa-cache')
    os.umask(0o077)
    with validation.verified_materials():
        if args.fixed_rpa_cache:
            summary, *scores = args.fixed_rpa_cache
            result = rpa.run(args.manifest.resolve(), args.allow_development_overlap,
                                       summary.resolve(), scores, reuse_web_drafts=args.reuse_web_drafts)
        else:
            result = legacy.run(args.manifest.resolve(), args.allow_development_overlap,
                                   fixed=args.fixed_inventory)
    print(json.dumps(result, ensure_ascii=False, indent=2))
