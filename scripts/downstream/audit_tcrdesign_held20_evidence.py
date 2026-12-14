"""Reproduce held20 overlap witnesses and audit exact epitope exposure in V9.

Activate pllm; from /project_c20250601/251105016/project/dllm_test run:
  python -m scripts.downstream.audit_tcrdesign_held20_evidence --workers 12
Read-only dataset audit; only output/tcrdesign_held20_evidence_20261029 is written.
Dataset membership does not establish checkpoint-level consumption.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path

from scripts.research.bert_mlm_data import sha,write_json
from scripts.data.prepare_tcrdiff_repertoire_v8 import raw_core

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'output/tcrdesign_held20_evidence_20261029'
EVAL=ROOT/'downstream/benchmark/data/tcr_generation_bench/eval_conditional.json'
TD=ROOT/'data/tcr_papers/raw/tcrdesign2026/tcrdesign_G/antigen_beta.csv'
INDEX=ROOT/'output/tcrdesign_clustered_v9_20261028/data/index.json'
ENTRIES=None

def init(entries):
    global ENTRIES
    ENTRIES=entries

def scan(spec):
    from scripts.data.rebuild_v7_from_v5 import keys_for_row
    wanted={e['epitope'] for e in ENTRIES.values()}
    references={(e['epitope'],raw_core(s)) for e in ENTRIES.values() for s in e['ref_binders']}
    counts=Counter();epitopes=set();pairs=set();positive_pairs=set();examples={};pair_examples=[]
    digest=hashlib.sha256();n=0;offset=0
    with open(spec['path'],'rb') as f:
        for line in f:
            digest.update(line);n+=1;position=offset;offset+=len(line)
            if b'"peptide"' not in line and b'"epitope"' not in line:continue
            row=json.loads(line);eps=set()
            for i,(role,seq) in enumerate(zip(row['chain_roles'],row['chains'])):
                if role not in ('peptide','epitope'):continue
                meta=row.get('chain_metadata',{}).get(str(i),{});mask=meta.get('synthetic_residue_mask')
                observed=seq if mask is None else ''.join(a for a,m in zip(seq,mask) if not m)
                if observed in wanted:eps.add(observed)
            # Identifiers alone are not counted as visible epitope inputs.
            if not eps:continue
            epitopes.update(eps);counts['rows_with_exact_epitope']+=1
            label=row.get('labels',{}).get('relation','absent');counts['relation/'+label]+=1
            keys,_=keys_for_row(row);core=keys.get('cdr3b')
            for ep in eps:
                counts['epitope/'+ep]+=1
                if ep not in examples:
                    examples[ep]=dict(epitope=ep,cdr3b_core=core,relation=label,path=spec['path'],line=n,byte_offset=position,source=spec['source'],split=spec['split'])
                pair=(ep,core)
                if core and pair in references:
                    pairs.add(pair);counts['rows_with_exact_epitope_beta_core']+=1
                    if label=='binding':positive_pairs.add(pair)
                    if len(pair_examples)<3:pair_examples.append(dict(examples[ep],cdr3b_core=core,line=n,byte_offset=position,relation=label))
    assert n==spec['records'] and digest.hexdigest()==spec['sha256'],spec['path']
    return dict(split=spec['split'],source=spec['source'],rows=n,counts=dict(counts),epitopes=epitopes,pairs=pairs,positive_pairs=positive_pairs,examples=examples,pair_examples=pair_examples)

def main(workers):
    OUT.mkdir(exist_ok=True)
    entries=json.loads(EVAL.read_text());pool={};pool_eps=set();rows=0
    with TD.open() as f:
        for line,r in enumerate(csv.DictReader(f),2):
            rows+=1;key=(r['antigen'],r['betaCDR3']);pool.setdefault(key,line);pool_eps.add(r['antigen'])
    reports={};witnesses=[];per_target=[]
    for view in ('held20','benchmark14'):
        targets={k:e for k,e in entries.items() if e['category']==view}
        ref_union=set();hit_union=set()
        for key,e in targets.items():
            refs=set(e['ref_binders']);hits={s for s in refs if (e['epitope'],s) in pool}
            ref_union.update((e['epitope'],s) for s in refs);hit_union.update((e['epitope'],s) for s in hits)
            per_target.append(dict(view=view,target=key,epitope=e['epitope'],reference=len(refs),exact_pair_overlap=len(hits),epitope_in_released_pool=e['epitope'] in pool_eps))
            for s in sorted(hits):
                witnesses.append(dict(view=view,target=key,epitope=e['epitope'],cdr3b=s,source_file=str(TD),source_line=pool[(e['epitope'],s)],reference_file=str(EVAL),reference_key=key))
        reports[view]=dict(targets=len(targets),epitope_targets_in_pool=sum(e['epitope'] in pool_eps for e in targets.values()),
            reference_pairs=len(ref_union),overlap_pairs=len(hit_union),fraction=len(hit_union)/len(ref_union),targets_with_pair_overlap=sum(r['exact_pair_overlap']>0 for r in per_target if r['view']==view))
    previous=json.loads((ROOT/'output/tcr_table_audit_20261028/release_reference_overlap.json').read_text())['TcrDesign_G_released_pool']
    assert sha(TD)==previous['source_sha256']
    for view in reports:
        for key in ('reference_pairs','overlap_pairs'):assert reports[view][key]==previous['views'][view][key]
        assert reports[view]['targets_with_pair_overlap']==previous['views'][view]['targets_with_overlap']
    with (OUT/'tcrdesign_exact_pair_witnesses.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(witnesses[0]),delimiter='\t');w.writeheader();w.writerows(witnesses)
    with (OUT/'tcrdesign_per_target.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(per_target[0]),delimiter='\t');w.writeheader();w.writerows(per_target)
    write_json(OUT/'tcrdesign_overlap.json',dict(status='reproduced',source=str(TD),source_sha256=sha(TD),source_rows=rows,source_unique_pairs=len(pool),
        reference=str(EVAL),reference_sha256=sha(EVAL),views=reports,proof_scope='exact public release pool overlap; checkpoint training split not established'))
    print('TcrDesign overlap reproduced',reports,flush=True)
    index=json.loads(INDEX.read_text());assert index['records']=={'train':9276575,'valid':79399}
    summary={s:dict(rows=0,counts=Counter(),epitopes=set(),pairs=set(),positive_pairs=set(),examples={},pair_examples=[]) for s in ('train','valid')}
    by_source=[]
    with ProcessPoolExecutor(max_workers=workers,initializer=init,initargs=(entries,)) as executor:
        for n,result in enumerate(executor.map(scan,index['shards']),1):
            dest=summary[result['split']];dest['rows']+=result['rows'];dest['counts'].update(result['counts'])
            for key in ('epitopes','pairs','positive_pairs'):dest[key].update(result[key])
            for ep,r in result['examples'].items():dest['examples'].setdefault(ep,r)
            dest['pair_examples'].extend(result['pair_examples'])
            if result['epitopes']:by_source.append({k:v for k,v in result.items() if k not in ('epitopes','pairs','positive_pairs','examples','pair_examples')})
            if n%25==0:print('V9 shards verified',n,'/',len(index['shards']),flush=True)
    rendered={}
    for split,d in summary.items():
        assert d['rows']==index['records'][split]
        views={}
        for view in ('held20','benchmark14'):
            targets={k:e for k,e in entries.items() if e['category']==view}
            refs={(e['epitope'],raw_core(s)) for e in targets.values() for s in e['ref_binders']}
            views[view]=dict(targets=len(targets),epitope_targets_seen=sum(e['epitope'] in d['epitopes'] for e in targets.values()),
                reference_unique_epitope_beta_core_pairs=len(refs),overlap_unique_epitope_beta_core_pairs=len(refs&d['pairs']),
                overlap_binding_core_pairs=len(refs&d['positive_pairs']),target_epitope_rows={k:d['counts']['epitope/'+e['epitope']] for k,e in targets.items()})
        rendered[split]=dict(rows=d['rows'],views=views,epitope_witnesses=list(d['examples'].values()),pair_witnesses=d['pair_examples'][:20])
    write_json(OUT/'v9_exposure.json',dict(status='passed',index=str(INDEX),index_sha256=sha(INDEX),all_220_shards_rows_and_sha_verified=True,
        overlap_type='exact observed peptide and exact normalized CDR3beta core pairs; no homology or checkpoint-consumption claim',splits=rendered,by_source=by_source))
    print('V9 exposure', {s:v['views'] for s,v in rendered.items()},flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=12);main(parser.parse_args().workers)
