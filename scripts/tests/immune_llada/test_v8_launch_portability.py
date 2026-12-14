"""Activate pllm; USE_TF=0 python -B -m pytest THIS_FILE -q.

Keep V8 data-gate imports portable and preserve distributed failure context.
"""
import subprocess
import sys
from pathlib import Path


def test_data_gate_import_without_legacy_mount():
    root = Path(__file__).resolve().parents[3]
    code = f"""
import sys
sys.path.insert(0, '/project_c20250601/251105016/project/dllm_test')
def deny_legacy(event, args):
    if event == 'open' and isinstance(args[0], str) and args[0].startswith('/vepfs'):
        raise FileNotFoundError(2, 'Legacy mount unavailable', args[0])
sys.addaudithook(deny_legacy)
from scripts.research.bert_mlm_v8_data import verify_binding
from scripts.data.dedup.build_downstream_banks import normalize_sequence
assert normalize_sequence(' a c ') == 'AC'
"""
    subprocess.run([sys.executable, '-I', '-B', '-c', code], check=True,
                   capture_output=True, text=True, timeout=60)


def test_rank_zero_error_preserves_missing_filename(monkeypatch):
    from scripts.research import run_bert_mlm
    import pytest
    monkeypatch.setattr(run_bert_mlm.torch.distributed, 'broadcast_object_list',
                        lambda packet, src: None)
    def fail():
        raise FileNotFoundError(2, 'No such file or directory', '/missing/data.json')
    with pytest.raises(RuntimeError, match='/missing/data.json') as error:
        run_bert_mlm.rank_zero(fail, 0)
    assert 'Traceback' in str(error.value)
