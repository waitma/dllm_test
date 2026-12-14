"""Exercise the real validation probe before CUDA or process-group startup.

Activate pllm; prepend the bound vendor to sys.path and call
verify_validation_runtime(plan). Uses tiny synthetic vectors, no GPU or network.
"""
from hashlib import sha256
import importlib
import math
from pathlib import Path
import sys


def verify_validation_runtime(plan):
    vendor = Path(plan['wandb_vendor']).resolve()
    modules = {name: importlib.import_module(name)
               for name in ('sklearn', 'joblib', 'threadpoolctl', 'numpy', 'scipy')}
    origins = {}
    for name in ('sklearn', 'joblib', 'threadpoolctl'):
        path = Path(modules[name].__file__)
        if not path.resolve().is_relative_to(vendor):
            raise ValueError('Validation dependency resolved outside bound vendor: '+str(path))
        if plan['vendor_files'].get(str(path)) != sha256(path.read_bytes()).hexdigest():
            raise ValueError('Validation dependency absent or changed: '+str(path))
        origins[name] = str(path)
    versions = {name: module.__version__ for name, module in modules.items()}
    if plan.get('validation_runtime_versions', versions) != versions:
        raise ValueError('Validation runtime versions differ from the frozen plan')
    import numpy as np
    from scripts.research.bert_mlm_eval import fit_relation_probes
    vectors, samples = {}, {}
    for split, count in (('train', 16), ('valid', 8)):
        labels = np.arange(count) % 2
        vectors[split] = np.column_stack((2*labels-1, np.arange(count)/count))
        samples[split] = [dict(source_group='preflight',
            record=dict(labels=dict(relation='binding' if label else 'nonbinding'))) for label in labels]
    result = fit_relation_probes(vectors, samples)
    scores = result['sources']['preflight']
    if not all(math.isfinite(scores[key]) for key in ('auroc', 'auprc', 'shuffled_auroc')):
        raise ValueError('Validation preflight produced a nonfinite probe metric')
    if scores['auroc'] != 1. or scores['auprc'] != 1.:
        raise ValueError('Validation preflight failed its separable-vector oracle')
    # Native sklearn modules imported by actual fit must come from the pinned vendor.
    for name, module in tuple(sys.modules.items()):
        if name.startswith('sklearn.') and getattr(module, '__file__', None):
            path = Path(module.__file__)
            if (not path.resolve().is_relative_to(vendor)
                    or plan['vendor_files'].get(str(path)) != sha256(path.read_bytes()).hexdigest()):
                raise ValueError('Unbound validation module: '+str(path))
    return dict(status='passed', versions=versions, origins=origins,
                real_probe_fit=result, scope='synthetic dependency/ABI check; no corpus metrics',
                cuda_initialized=False)
