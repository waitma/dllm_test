"""Audit omitted TcrDesign alpha sources against the latest prepared V8 child.

Activate pllm; from /project_c20250601/251105016/project/dllm_test run:
  python -m scripts.data.audit_tcrdesign_alpha_v8
Read-only feasibility analysis; exact overlaps are not a training admission gate.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np
from scripts.data.prepare_tcrdiff_repertoire_v8 import raw_core
from scripts.data.rebuild_v7_from_v5 import keys_for_row
from scripts.research.bert_mlm_data import sha

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT/'data/tcr_papers/raw/tcrdesign2026'
INDEX = ROOT/'output/tcrdiff_repertoire_v8_20261028/data/index.json'
OUT = ROOT/'output/tcrdesign_alpha_v8_audit_20261028'
AA = set('ACDEFGHIKLMNPQRSTVWY')
WANTED = set()


def init(wanted):
    global WANTED
    WANTED = wanted


def scan(shard):
    found, counts = set(), Counter()
    with open(shard['path'], 'rb') as f:
        for offset in np.load(shard['index']):
            f.seek(int(offset)); row = json.loads(f.readline())
            source = row.get('metadata',{}).get('source', row['source'])
            if source.startswith('tcrdesign26'):
                counts[(source,row.get('labels',{}).get('relation','absent'))] += 1
            if 'tcr_alpha' in row['chain_roles']:
                keys,_ = keys_for_row(row)
                a = keys.get('cdr3a')
                if a in WANTED: found.add(a)
    return shard['split'], shard['source'], found, counts


def main():
    sets, report = {}, {}
    def add(name, seqs, rows):
        cores = {raw_core(s) for s in seqs if s and set(s) <= AA and len(raw_core(s)) >= 4}
        sets[name] = cores
        report[name] = dict(raw_rows=rows, unique_valid_alpha_cores=len(cores))
    for name in ('pretrain/aCDR3_train.csv','pretrain/aCDR3_val.csv'):
        seqs=(RAW/name).read_text().splitlines();add(name,seqs,len(seqs))
    for name in ('tcrdesign_G/alpha_VJ.csv','tcrdesign_G/antigen_alpha.csv'):
        with (RAW/name).open() as f: rows=list(csv.DictReader(f))
        add(name,[r['alphaCDR3'] for r in rows],len(rows))
    seqs=[]; labels=Counter();total=0
    with (RAW/'tcrdesign_B/pMHC_TCR_train.tsv').open() as f:
        for row in csv.reader(f,delimiter='\t'):
            total+=1
            if len(row)!=9: raise ValueError('Unexpected raw TSV schema')
            alpha,beta=row[2],row[5]
            if alpha and set(alpha)<=AA and (not beta or set(beta)<={'X'}):
                seqs.append(alpha);labels[row[8]]+=1
    add('tcrdesign_B/alpha_only_rows',seqs,len(seqs))
    report['tcrdesign_B/alpha_only_rows']['raw_file_rows']=total
    report['tcrdesign_B/alpha_only_rows']['labels']=dict(labels)
    wanted=set().union(*sets.values())
    banks_path=ROOT/'output/v7_from_v5_scaffold_20261015/test_scope_v2/banks.json'
    banks=json.loads(banks_path.read_text())
    protected=set().union(*(set(b.get('cdr3a',[])) for b in banks.values()))
    for bank in banks.values():
        protected.update(p.split('|')[0] for p in bank.get('ab',[]))
    index=json.loads(INDEX.read_text())
    found={'train':set(),'valid':set()};new_tcrdiff=set();counts=Counter()
    with ProcessPoolExecutor(max_workers=8,initializer=init,initargs=(wanted,)) as pool:
        for split,source,hits,c in pool.map(scan,index['shards']):
            found[split].update(hits)
            if source=='tcrdiff_repertoire_paired': new_tcrdiff.update(hits)
            counts.update({(split,*k):v for k,v in c.items()})
    for name,cores in sets.items():
        report[name].update(existing_train_exact_alpha=len(cores&found['train']),
                          existing_valid_exact_alpha=len(cores&found['valid']),
                          protected_test_exact_alpha=len(cores&protected),
                          in_new_tcrdiff_child=len(cores&new_tcrdiff),
                          remaining_after_exact_exclusions=len(cores-found['train']-found['valid']-protected))
    result=dict(status='exact_overlap_audit_only',index=str(INDEX),index_sha256=sha(INDEX),
                sources=report, raw_hashes={str(RAW/n):sha(RAW/n) for n in sets if (RAW/n).is_file()},
                current_tcrdesign_conditional_counts={'/'.join(k):v for k,v in counts.items()},
                limitations=['Single-alpha edit80 similarity filtering not performed; remaining counts are upper bounds.',
                             'Alpha sequence overlap does not establish overlap of antigen/alpha or pMHC/alpha interactions.',
                             'Latest prepared child is not automatically the dataset of previously trained checkpoints.'])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__': main()
