"""Validate exact edit80 filter against exhaustive integer Levenshtein distances.

Activate pllm; run python -m scripts.data.validate_tcrdesign_edit80 from the repo.
Requires the frozen benchmark refs/queries and compiled binary in output.
"""
from pathlib import Path
import numpy as np, json, random, subprocess
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
p=Path(__file__).resolve().parents[2]/'output/tcrdesign_full_v8_20261028'

def main():
    def check(r,q,flags):
     a=[];rl=np.array(list(map(len,r)))
     for i in range(0,len(q),512):
      qq=q[i:i+512];d=process.cdist(qq,r,scorer=Levenshtein.distance,workers=32,dtype=np.int16)
      a.extend((5*d<=np.maximum(np.array(list(map(len,qq)))[:,None],rl[None,:])).any(axis=1))
     assert np.array_equal(np.fromfile(flags,dtype='u1'),a)
    r=(p/'benchmark_refs.txt').read_text().splitlines();q=(p/'benchmark_queries.txt').read_text().splitlines();check(r,q,p/'benchmark_flags.bin')
    rng=random.Random(42);aa='ACDEFGHIKLMNPQRSTVWY'
    r=[''.join(rng.choices(aa,k=n)) for n in list(range(1,81))*4];q=list(r)
    for s in r:
     for count in (len(s)//5,max(1,len(s)//5+1)):
      for op in ('sub','ins','del'):
       t=list(s)
       for _ in range(count):
        if not t:break
        j=rng.randrange(len(t))
        if op=='sub':t[j]=rng.choice(aa)
        elif op=='ins':t.insert(j,rng.choice(aa))
        else:t.pop(j)
       if t:q.append(''.join(t))
    r+=['A'*n for n in range(1,81)];q+=['A'*n for n in range(1,101)]
    (p/'test_refs.txt').write_text('\n'.join(r)+'\n');(p/'test_queries.txt').write_text('\n'.join(q)+'\n')
    subprocess.run([str((p/'edit80_filter').resolve()),str(p/'test_refs.txt'),str(p/'test_queries.txt'),str(p/'test_flags.bin'),'8'],check=True)
    check(r,q,p/'test_flags.bin')
    report={'status':'passed','real_queries':10000,'real_references':114447,'adversarial_queries':len(q),'adversarial_references':len(r),'mismatches':0,'reference':'RapidFuzz integer Levenshtein.distance; distance*5<=max_length','cases':'length 1-100; substitutions insertions deletions, exact boundary, repeated residues, >63 fallback','legacy_cutoff_boundary':'normalized_similarity score_cutoff=0.8 can omit mathematical exact-80% hits; new filter excludes them'}
    (p/'filter_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report)

if __name__ == "__main__": main()
