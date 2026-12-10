"""Judge command discovery must work without starting an experiment."""
from pathlib import Path
import subprocess
import sys


def test_evaluate_judge_help_formats_fusion_percentages():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, str(root / 'scripts/evaluate_judge.py'), '--help'],
                            cwd=root, text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert '80% GBDT + 20% LR' in result.stdout
