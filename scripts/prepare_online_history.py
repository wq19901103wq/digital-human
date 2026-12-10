#!/usr/bin/env python3
"""Prepare an immutable online-only history child without changing version pointers."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import online_history
from src.infrastructure.config import valid_name
from src.iteration import versions
from src.iteration.pack_transport import online_history_transport


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance', required=True)
    parser.add_argument('--parent-data', required=True)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--sent-replies', type=Path, required=True)
    parser.add_argument('--output-version', required=True)
    args = parser.parse_args()
    versions.switch_instance(valid_name(args.instance))
    parent = versions.data_version_dir(valid_name(args.parent_data))
    name = valid_name(args.output_version)
    with online_history_transport():
        binding = online_history.build(parent, args.export, args.sent_replies, versions.DATA_ROOT / name)
    versions.finalize_data_version(name)
    print(json.dumps(dict(data=name, **binding), ensure_ascii=False))


if __name__ == '__main__':
    main()
