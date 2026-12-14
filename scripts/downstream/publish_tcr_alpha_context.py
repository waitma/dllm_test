"""Publish the independently verified local alpha-context TCR rerun.

Activate pllm; python -B THIS_FILE --run ABSOLUTE_RUN. Preserves old metrics and
labels old table rows explicitly; adds new protocol rows and a comparison JSON.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.publish_diffusion_edit_results import render_rows,number,table_bounds


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args();run=args.run
    binding=read(run/'manifest.json');verification=read(run/'verification.json')
    assert verification['status']=='passed' and verification['manifest_sha256']==sha(run/'manifest.json')
    assert binding['protocol']=='diffedit_beta167_missing_alpha135_native32_v2'
    assert all(sha(p)==digest for p,digest in binding['historical_files'].items())
    for item in verification['tasks']:
        folder=run/item['task']
        assert read(folder/'status.json')['status']=='success'
        assert all(sha(folder/name)==digest for name,digest in item['files'].items())
    label='Ours diffusion/edit V7 / 76500（BERT287000 起始），α MASK占位修正 / iter=32'
    rows=[];comparisons={};source=Path(binding['source_run'])
    for task,view,heading in [
        ('tcr-held20','held20','#### T4-2 held20：'),
        ('tcr-benchmark14','benchmark14','#### T4-1 benchmark14：'),
        ('tcr-benchmark14','paper_sparse13','#### 论文主视图 sparse13：'),
        ('tcr-benchmark14','historical_bioseq_unseen_common','#### common6：')]:
        path=run/task/'metrics.json';metrics=read(path);old=read(source/task/'metrics.json')
        assert metrics['identity']['model_sha256']==binding['model_sha256']
        s=metrics['summary'][view];previous=old['summary'][view]
        coverage=f"{s['n_pmhc_scored']}/{s['n_pmhc']}"
        prefix=([] if view.endswith('_common') else [f'≤100（覆盖{coverage}）']
                if view=='paper_sparse13' else [coverage])
        rows.append((heading,label,path,[*prefix,*[number(s[k]) for k in ('d_edit','seq_recovery','f1')]]))
        members=metrics['view_members'][view]
        valid=sum(metrics['per_pmhc'][k]['n_generated'] for k in members)
        old_valid=sum(old['per_pmhc'][k]['n_generated'] for k in members)
        comparisons[view]=dict(old={k:previous[k] for k in ('n_pmhc','n_pmhc_scored','d_edit','seq_recovery','f1')},
            corrected={k:s[k] for k in ('n_pmhc','n_pmhc_scored','d_edit','seq_recovery','f1')},
            old_valid_candidates=old_valid,corrected_valid_candidates=valid,
            requested_candidates=100*len(members),metrics=str(path))
    lock_path=ROOT/'output/downstream_generation/v5_native_best_20261008/results_update.lock'
    changes={}
    with lock_path.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name in ('RESULTS.md','RESULTS_SUMMARY.md'):
            path=ROOT/'downstream/benchmark'/name;original=path.read_text();text=original
            for heading,_,_,_ in rows:
                start,end=table_bounds(text,heading)
                lines=text[start:end].splitlines()
                for i,line in enumerate(lines):
                    if str(source/'tcr-') in line and 'native β EOS / iter=32]' in line:
                        lines[i]=line.replace('native β EOS / iter=32]', 'native β EOS / iter=32；旧输入无α占位]')
                text=text[:start]+'\n'.join(lines)+text[end:]
            text=render_rows(text,rows)
            assert text.count('['+label+']')==4
            if text!=original:
                backup=run/(name+'.before_publication');backup.write_text(original)
                tmp=path.with_suffix('.alpha_context.tmp');tmp.write_text(text);tmp.replace(path)
            changes[str(path)]=dict(before_sha256=hashlib.sha256(original.encode()).hexdigest(),after_sha256=sha(path))
    (run/'comparison.json').write_text(json.dumps(comparisons,indent=2,allow_nan=False)+'\n')
    (run/'publication.json').write_text(json.dumps(dict(status='published',at_utc=datetime.now(timezone.utc).isoformat(),
        tables=changes,views=list(comparisons),verification_sha256=sha(run/'verification.json'),
        metrics_sha256={str(run/t/'metrics.json'):sha(run/t/'metrics.json') for t in ('tcr-held20','tcr-benchmark14')},
        publisher_sha256=sha(Path(__file__))),indent=2)+'\n')
    print(json.dumps(comparisons,ensure_ascii=False))


if __name__=='__main__':
    main()
