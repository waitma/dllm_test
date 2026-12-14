"""Run the exact-only LongAB stage independently of the slower near95 scan.

Activate /project_c20250601/251105016/conda/envs/pllm; from repository root run:
  USE_TF=0 python -m scripts.downstream.audit_tcr_longab_exact --workers 6
The output explicitly contains exact categories only; near95 is not evaluated.
Source data, checkpoints and the parallel full audit are never modified.
"""
import argparse
from functools import lru_cache
import json

from scripts.downstream import audit_tcr_longab_exposure as audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    audit.check()
    audit.OUT = audit.OUT / 'exact_stage'
    audit.OUT.mkdir(parents=True, exist_ok=True)
    audit.NEAR = ()
    audit.KINDS = tuple(audit.PARTS)
    audit.near_matches = lru_cache(maxsize=1)(lambda kind, sequence: ())
    audit.write(audit.OUT / 'stage.json', dict(scope='exact_only; near95 not evaluated',
        launcher=__file__, launcher_sha256=audit.sha(__file__)))
    audit.main(args.workers)
