"""Activate pllm; USE_TF=0 python -B -m pytest THIS_FILE -q.

Reject a foreign Python SDK during preparation and before GPU startup.
"""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts.research.prepare_bert_v12 import bind_wandb_vendor


def foreign_vendor(tmp_path):
    vendor = tmp_path/'vendor'
    vendor.mkdir()
    extension = vendor/'pydantic_core/_pydantic_core.cpython-399-x86_64-linux-gnu.so'
    extension.parent.mkdir()
    extension.write_bytes(b'Foreign interpreter; must reject before import')
    return vendor


def test_prepare_rejects_foreign_python_before_freezing(tmp_path):
    with pytest.raises(RuntimeError, match='Python ABI mismatch'):
        bind_wandb_vendor({}, foreign_vendor(tmp_path))


@pytest.mark.parametrize('args', [[], ['--verify-only']])
def test_frozen_launcher_rejects_foreign_python_before_gpu_or_data(tmp_path, args):
    root = Path(__file__).resolve().parents[3]
    bundle = tmp_path/'bundle'
    source = bundle/'source'
    files = ('scripts/research/launch_bert_unbinding_v8.py',
             'scripts/research/diffusion_wandb_preflight.py')
    for name in files:
        target = source/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root/name, target)
    vendor = foreign_vendor(tmp_path)
    digest = lambda p: sha256(p.read_bytes()).hexdigest()
    plan = dict(source_root=str(source), wandb_vendor=str(vendor), wandb_runtime_preflight=True,
        sources={str(source/name): digest(source/name) for name in files},
        vendor_files={str(p): digest(p) for p in vendor.rglob('*') if p.is_file()})
    path = bundle/'plan.json'
    path.write_text(json.dumps(plan))
    (bundle/'direct_launch.json').write_text(json.dumps(dict(plan_sha256=digest(path))))
    result = subprocess.run([sys.executable, '-I', '-B', str(source/files[0]),
        '--bundle', str(bundle), *args], text=True, capture_output=True, timeout=30)
    assert result.returncode != 0
    assert 'W&B Python ABI mismatch' in result.stderr
    assert 'cpython-399' in result.stderr
    assert not (tmp_path/'profile').exists()
