"""Run in pllm: python -m pytest scripts/tests/immune_llada/test_vhh_next.py -q.

Exercise the biological data boundary and compare the compiled lossless CDR
clustering with an independent exhaustive greedy implementation.
"""
from pathlib import Path
import random
import subprocess

import numpy as np
import pandas as pd
import pytest

from scripts.data.audit_vhh_next import ROOT, REGIONS, quality


@pytest.fixture(scope='module')
def binary(tmp_path_factory):
    p = tmp_path_factory.mktemp('vhh_cluster') / 'cluster'
    subprocess.run(['g++', '-O2', '-std=c++17', '-fopenmp',
                    str(ROOT/'scripts/data/cluster_vhh_cdr.cpp'), '-o', str(p)], check=True)
    return p


@pytest.mark.parametrize('identity', [80, 90, 95, 100])
@pytest.mark.parametrize('mode', ['h3','three'])
def test_cluster_against_exhaustive(binary, tmp_path, identity, mode):
    rng = random.Random(4201)
    seqs = set()
    for length in (4, 5, 9, 10, 15, 19, 20, 21, 30, 40):
        for _ in range(10):
            seed = ''.join(rng.choices('ACDEFG', k=length))
            seqs.add(seed)
            for substitutions in range(1, 7):
                mutated = list(seed)
                for p in rng.sample(range(length), min(length, substitutions)):
                    mutated[p] = rng.choice([a for a in 'ACDEFG' if a != mutated[p]])
                seqs.add(''.join(mutated))
    if mode == 'three':
        seqs={('AAAAC' if i%2 else 'AAAAD')+'|'+('ACDEFGHIKL' if i%3 else 'ACDEFGHIKM')+'|'+s for i,s in enumerate(sorted(seqs))}
        seqs.update(['A'*20+'|'+'C'*8+'|'+'D'*15, 'A'*19+'C'+'|'+'C'*8+'|'+'D'*15])
    seqs = sorted(seqs)
    inp, out = tmp_path/'input.txt', tmp_path/'mapping.u32'
    inp.write_text('\n'.join(seqs)+'\n')
    subprocess.run([str(binary), str(inp), str(identity), str(out), '3'], check=True, capture_output=True)
    mapping = np.fromfile(out, dtype=np.uint32)
    kept = []
    for i, query in enumerate(seqs):
        hits = [j for j in kept if all(len(a)==len(b) and
                100*sum(x != y for x,y in zip(a,b)) <= (100-identity)*len(a)
                for a,b in zip(query.split('|'),seqs[j].split('|')))]
        if hits:
            assert int(mapping[i]) in hits
        else:
            assert mapping[i] == i
            kept.append(i)
    assert list(np.flatnonzero(mapping == np.arange(len(mapping)))) == kept


def test_quality_keeps_observed_regions_and_flags_fragments():
    r = dict(FR1='A'*19+'CAAAA', CDR1='AAAAAA', FR2='A'*14, CDR2='AAA',
             FR3='A'*29+'C', CDR3='AGAGAGAGAG', FR4='W'+'A'*8,
             anarci_chain_type='H')
    r['cleaned_seq'] = ''.join(r[k] for k in REGIONS)
    good = pd.DataFrame([r])
    assert all(bool(x.iloc[0]) for x in quality(good).values())
    bad = good.copy(); bad.loc[0, 'cleaned_seq'] += 'AA'
    assert not quality(bad)['region_reconstruction_exact'].iloc[0]
    bad = good.copy(); bad.loc[0, 'FR3'] = 'A'*30
    assert not quality(bad)['conserved_cysteine_context'].iloc[0]


def test_three_cdrs_must_all_match_and_framework_is_irrelevant(binary, tmp_path):
    seqs = sorted(['AAAAA|GGGGG|ACDEFGHIKLMNPQR',
                   'AAAAA|GGGGG|ACDEFGHIKLMNPQS',
                   'CCCCC|GGGGG|ACDEFGHIKLMNPQR',
                   'AAAAA|TTTTT|ACDEFGHIKLMNPQR',
                   'AAAAAA|GGGGG|ACDEFGHIKLMNPQR'])
    inp, out = tmp_path/'three.txt', tmp_path/'three.u32'
    inp.write_text('\n'.join(seqs)+'\n')
    subprocess.run([str(binary),str(inp),'90',str(out),'2'], check=True,capture_output=True)
    mapping=np.fromfile(out,dtype=np.uint32)
    assert len(set(mapping)) == 4
    for i, rep in enumerate(mapping):
        for a,b in zip(seqs[i].split('|'),seqs[int(rep)].split('|')):
            assert len(a)==len(b) and 10*sum(x!=y for x,y in zip(a,b))<=len(a)
