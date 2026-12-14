"""Independently match candidate provenance to a fresh stream of original files.

Activate pllm; run python -m scripts.data.audit_tcrdesign_single_provenance --kind alpha
(or --kind beta). Read-only audit, writing a separate receipt; no dataset edits.
"""
import argparse
from collections import Counter
import json
import time
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from scripts.data import prepare_tcrdesign_single_v8 as b
from scripts.research.bert_mlm_data import sha,write_json


def main(kind):
    b.setup(kind)
    path=b.WORK/'candidates.json';spec=json.loads(path.read_text())
    for p,h in spec['raw_sha256'].items():assert sha(p)==h
    def candidates():
        for p,h in spec['chunks'].items():
            assert sha(p)==h
            with open(p) as f:
                for line in f:yield json.loads(line)
    records=iter(candidates());current=next(records,None);matched=raw_count=0
    raw_sources=Counter();candidate_sources=Counter()
    fields=('j','ep','mhc','label','file','row')
    for raw in b.raw_rows():
        raw_count+=1
        raw_sources[raw['file']]+=1
        if current is not None and (raw['file'],raw['row'])==(current['file'],current['row']):
            assert all(raw[k]==current[k] for k in fields)
            # Independently extract anchors; the accepted minimum length implies >=5
            # whenever an anchor is present in this source.
            j=raw['j'];start=int(j.startswith('C')) if len(j)>=5 else 0
            stop=len(j)-int(j.endswith(('F','W'))) if len(j)>=5 else len(j)
            assert current['core']==j[start:stop] and set(j)<=b.AA
            if kind=='beta':assert current['split']=='train'
            matched+=1;candidate_sources[raw['file']]+=1;current=next(records,None)
    assert current is None and matched==spec['counts']['candidate'] and raw_count==spec['counts']['raw_rows']
    extra={}
    if kind=='alpha':
        extra={str(p):sha(p) for p in (b.RAW/'tcrdesign_B').glob('*val.tsv')}
    else:
        extra={str(p):sha(p) for p in (b.ROOT/'data/tcr_repertoire_junc80/work').glob('*_reps.txt') if p.name in ('valid_reps.txt','holdout_reps.txt')}
        p=b.ROOT/'data/tcr_repertoire_junc80/work/blocked_cores.txt';extra[str(p)]=sha(p)
    write_json(b.WORK/'raw_provenance_progress.json',dict(status='raw_stream_passed',raw_rows=raw_count,candidate_rows=matched))
    # This read-only audit can run alongside filtering; flags are only consumed
    # once the filter stage's completed selection receipt binds their digest.
    while not (b.WORK/'selection.json').exists():time.sleep(5)
    selection=json.loads((b.WORK/'selection.json').read_text())
    assert sha(b.WORK/'flags.bin')==selection['flags_sha256']
    flags=np.fromfile(b.WORK/'flags.bin',dtype='u1')
    assert len(flags)==matched and set(np.unique(flags)) <= {0,1}
    indices=set(np.linspace(0,matched-1,min(1024,matched),dtype=np.int64).tolist())
    queries=[]; expected=[]
    with (b.WORK/'queries.txt').open() as f:
        for i,line in enumerate(f):
            if i in indices:queries.append(line.strip());expected.append(flags[i])
    refs=(b.WORK/'references.txt').read_text().splitlines()
    lengths=np.asarray(list(map(len,refs)))
    actual=[]
    for i in range(0,len(queries),128):
        q=queries[i:i+128]
        distance=process.cdist(q,refs,scorer=Levenshtein.distance,dtype=np.int16,workers=8)
        actual.extend((5*distance<=np.maximum(np.asarray(list(map(len,q)))[:,None],lengths[None,:])).any(1))
    assert np.array_equal(expected,actual)
    out=dict(status='passed',kind=kind,raw_rows=raw_count,candidate_rows=matched,candidates_sha256=sha(path),additional_protection_inputs=extra,
             raw_source_counts=dict(raw_sources),candidate_source_counts=dict(candidate_sources),
             filter_spread_sample=len(queries),filter_integer_distance_mismatches=0,filter_flags_sha256=sha(b.WORK/'flags.bin'))
    write_json(b.WORK/'raw_provenance_audit.json',out);print(out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kind',choices=['alpha','beta'],required=True);main(p.parse_args().kind)
