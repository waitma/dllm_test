"""Activate pllm; USE_TF=0 python -B -m pytest THIS_FILE -q.

Reproduce rank-zero probe errors with two real Gloo ranks; no GPUs or corpus.
Set BERT_VALIDATION_PREFLIGHT_PLAN to also exercise the actual isolated SDK.
"""
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.multiprocessing as mp

from scripts.research.bert_mlm_eval import probe_rank_zero


class VectorCollator:
    def __init__(self, config):
        pass

    def __call__(self, records):
        return {'vectors': torch.tensor(records, dtype=torch.float32).reshape(-1, 1)}


class VectorModel:
    training = True
    config = None

    def eval(self):
        self.training = False

    def train(self, mode):
        self.training = mode

    def receptor_vectors(self, batch):
        return batch['vectors']


def probe_worker(rank, directory, fail):
    import scripts.research.bert_mlm_eval as evaluation
    directory = Path(directory)
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo', init_method='file://'+str(directory/'rendezvous'),
        rank=rank, world_size=2, timeout=timedelta(seconds=15))
    evaluation.for_model = lambda model: (VectorCollator, None, None, None)
    evaluation.read_samples = lambda split: [dict(record=i) for i in range(4 if split == 'train' else 3)]
    def fit(vectors, samples):
        if fail:
            raise ModuleNotFoundError('synthetic missing sklearn')
        return {key: value[:, 0].tolist() for key, value in vectors.items()}
    evaluation.fit_relation_probes = fit
    model = VectorModel()
    try:
        try:
            value = evaluation.representation_validation(model,
                {'files': {'probe_train': 'train', 'probe_valid': 'valid'}}, torch.device('cpu'), rank, 2)
            assert not fail
            assert value == {'train': [0., 1., 2., 3.], 'valid': [0., 1., 2.]}
            result = dict(status='passed', result=value)
        except RuntimeError as error:
            assert fail and 'synthetic missing sklearn' in str(error)
            result = dict(status='error_propagated', error=str(error))
        assert model.training
        (directory/f'rank{rank}.json').write_text(json.dumps(result))
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize('fail', [False, True])
def test_two_rank_probe_success_and_rank_zero_exception(tmp_path, fail):
    mp.spawn(probe_worker, args=(str(tmp_path), fail), nprocs=2, join=True)
    results = [json.loads((tmp_path/f'rank{rank}.json').read_text()) for rank in range(2)]
    assert results[0] == results[1]


def test_single_rank_preserves_original_error_without_process_group():
    def fail():
        raise ModuleNotFoundError('missing validation dependency')
    with pytest.raises(ModuleNotFoundError, match='missing validation dependency'):
        probe_rank_zero(fail, 0, 1)


def test_real_probe_fit_preflight_without_network():
    path = os.environ.get('BERT_VALIDATION_PREFLIGHT_PLAN')
    if not path:
        pytest.skip('Set BERT_VALIDATION_PREFLIGHT_PLAN for the actual isolated runtime')
    root = Path(__file__).resolve().parents[3]
    code = '''import json, socket, sys
from pathlib import Path
def forbidden(*args, **kwargs):
    raise AssertionError('Validation preflight attempted network access')
socket.socket.connect = forbidden
socket.create_connection = forbidden
sys.path.insert(0, sys.argv[1])
plan = json.loads(Path(sys.argv[2]).read_text())
sys.path.insert(0, plan['wandb_vendor'])
from scripts.research.bert_validation_preflight import verify_validation_runtime
import torch
result = verify_validation_runtime(plan)
assert not torch.cuda.is_initialized()
print(json.dumps(result))
'''
    result = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(root), path],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt['status'] == 'passed'
    assert receipt['real_probe_fit']['macro_auroc'] == 1.
