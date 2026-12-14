"""Reuse existing ANARCI IMGT annotation for additional local VHH candidates.

Activate pllm; execute with the existing flow Python and flow/bin on PATH:
  /project_c20250601/251105016/conda/envs/flow/bin/python scripts/data/annotate_vhh_next.py INPUT OUTPUT --workers 16
Input columns are vhh_seq/source. Original raw sequences are retained alongside
the numbered domain; this script does not add binding labels or new residues.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import pandas as pd

ROOT = Path('/project_c20250601/251105016/project/dllm_test')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    module_path = ROOT / 'data/pipeline/step1_quality_align_nb.py'
    spec = importlib.util.spec_from_file_location('existing_vhh_annotation', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frame = pd.read_csv(args.input, keep_default_na=False).drop_duplicates('vhh_seq')
    results = []
    for start in range(0, len(frame), 10000):
        chunk = frame.iloc[start:start+10000].reset_index(drop=True)
        result = module.run_batch_anarci(chunk, 'vhh_seq', args.workers)
        results.append(result)
        print(json.dumps(dict(completed=min(start+10000,len(frame)), total=len(frame))), flush=True)
    result = pd.concat(results, ignore_index=True) if results else frame
    result.to_csv(args.output, index=False)
    print(json.dumps(dict(input_rows=len(frame), annotated=len(result), output=str(args.output))),flush=True)


if __name__ == '__main__':
    main()
