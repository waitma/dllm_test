"""Activate pllm; run python -m pytest scripts/tests/immune_llada/test_vhh_indel.py -q.

Compare the lossless indel-aware index with an independent exhaustive RapidFuzz
greedy search, including differing lengths and exact threshold boundaries.
"""
from pathlib import Path
import random
import subprocess

import numpy as np
import pytest
from rapidfuzz.distance import Levenshtein

ROOT = Path('/project_c20250601/251105016/project/dllm_test')


@pytest.fixture(scope='module')
def binary(tmp_path_factory):
    path = tmp_path_factory.mktemp('vhh_edit')/'cluster'
    subprocess.run(['g++','-O2','-std=c++17','-fopenmp',str(ROOT/'scripts/data/cluster_vhh_cdr_edit.cpp'),
                    '-o',str(path)],check=True)
    return path


def run(binary, tmp_path, values, percent, threads=4):
    values=sorted(set(values))
    inp,out=tmp_path/'input.txt',tmp_path/'mapping.u32'
    inp.write_text('\n'.join(values)+'\n')
    subprocess.run([str(binary),str(inp),str(percent),str(out),str(threads)],check=True,capture_output=True)
    mapping=np.fromfile(out,dtype=np.uint32)
    kept=[]
    for i,value in enumerate(values):
        hits=[j for j in kept if all(100*Levenshtein.distance(a,b)<=(100-percent)*max(len(a),len(b))
              for a,b in zip(value.split('|'),values[j].split('|')))]
        if hits:
            assert int(mapping[i]) in hits,(percent,value,values[int(mapping[i])])
        else:
            assert mapping[i]==i,(percent,value)
            kept.append(i)
    assert list(np.flatnonzero(mapping==np.arange(len(mapping))))==kept
    assert np.array_equal(mapping[mapping],mapping)
    return values,mapping


@pytest.mark.parametrize('percent',[80,90,95,100])
@pytest.mark.parametrize('triple',[False,True])
def test_edit_clusters_against_exhaustive(binary,tmp_path,percent,triple):
    rng=random.Random(5405)
    values=set()
    for length in (4,5,7,8,9,10,15,19,20,21,30,40):
        for _ in range(3):
            h3=''.join(rng.choices('ACDEFGHIK',k=length))
            loops=['ACDEFGHI','KLMNPQR',h3] if triple else [h3]
            values.add('|'.join(loops))
            for region in range(len(loops)):
                for operation in ('insert','delete','substitute','rotate'):
                    modified=loops.copy();s=modified[region];pos=rng.randrange(len(s))
                    if operation=='insert':s=s[:pos]+'W'+s[pos:]
                    elif operation=='delete':s=s[:pos]+s[pos+1:]
                    elif operation=='substitute':s=s[:pos]+'Y'+s[pos+1:]
                    else:s=s[1:]+s[0]
                    modified[region]=s;values.add('|'.join(modified))
            if triple:
                values.add(loops[0]+'AA|'+loops[1][1:]+'|'+h3)
    run(binary,tmp_path,values,percent)


def test_indels_and_independent_regions(binary,tmp_path):
    values=['ACDEFGHI|KLMNPQR|ACDEFGHIKLMNPQR',
            'ACDEFGHIA|KLMNPQR|ACDEFGHIKLMNPQR',
            'ACDEFGHI|WWWWWWW|ACDEFGHIKLMNPQR']
    _,mapping=run(binary,tmp_path,values,80)
    assert len(set(mapping))==2


def test_integer_boundary_and_long_distance_fallback(binary,tmp_path):
    values=['A'*8,'A'*10,'A'*11,'A'*65,'A'*65+'C','A'*64+'CC',
            'ACDEFGHIKL','CDEFGHIKLA']
    seqs,mapping=run(binary,tmp_path,values,80)
    assert mapping[seqs.index('A'*8)]==mapping[seqs.index('A'*10)]
    assert mapping[seqs.index('ACDEFGHIKL')]==mapping[seqs.index('CDEFGHIKLA')]


def test_parallel_batches_preserve_sequential_decisions(binary,tmp_path):
    rng=random.Random(5406)
    values=[('ACDEFGHI' if i%2 else 'ACDEFGHIA')+'|KLMNPQR|'+
            ''.join(rng.choices('ACDEFGHIKLMNPQRSTVWY',k=15+i%3)) for i in range(800)]
    _,single=run(binary,tmp_path,values,80,threads=1)
    _,parallel=run(binary,tmp_path,values,80,threads=16)
    assert np.array_equal(single,parallel)
