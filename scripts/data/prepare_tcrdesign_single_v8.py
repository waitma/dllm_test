"""Add TcrDesign alpha, then full beta repertoire, without launching training.

Activate pllm; run from /project_c20250601/251105016/project/dllm_test:
  USE_TF=0 python -m scripts.data.prepare_tcrdesign_single_v8 --kind alpha --workers 32
  USE_TF=0 python -m scripts.data.prepare_tcrdesign_single_v8 --kind beta --workers 32
Stages resume from hash-bound receipts. No clustering, train cap, or random subsampling.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import shutil
import subprocess

import numpy as np
from scripts.data.prepare_tcrdiff_repertoire_v8 import raw_core, AA, PROFILE_FILE, BANKS
from scripts.data.rebuild_v7_from_v5 import keys_for_row
from scripts.research.bert_mlm_data import sha, write_json, scan_shard, receptor_key
from scripts.research.bert_mlm_v8_data import release_binding

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'output/tcrdesign_full_v8_20261028'
RAW = ROOT/'data/tcr_papers/raw/tcrdesign2026'
KIND = 'alpha'
BETA_SOURCE = 'tcrdesign_beta_repertoire_full'
WORK = PARENT = PARENT_INDEX = OUTPUT = None

def setup(kind):
    global KIND, WORK, PARENT, PARENT_INDEX, OUTPUT
    KIND=kind; WORK=BASE/kind
    if kind=='alpha':
        PARENT=ROOT/'data/prepared/immune_v8_tcrdiff_repertoire_20261028'
        PARENT_INDEX=ROOT/'output/tcrdiff_repertoire_v8_20261028/data/index.json'
    else:
        PARENT=ROOT/'data/prepared/immune_v8_tcrdesign_alpha_20261028'
        PARENT_INDEX=BASE/'alpha/data/index.json'
    OUTPUT=ROOT/('data/prepared/immune_v8_tcrdesign_'+('alpha' if kind=='alpha' else 'full')+'_20261028')
    WORK.mkdir(parents=True,exist_ok=True)

def dump(path,obj):
    with path.open('wb') as f:pickle.dump(obj,f,protocol=4)

def load(path):
    with path.open('rb') as f:return pickle.load(f)

def parent_scan(spec):
    assert sha(spec['path'])==spec['sha256']
    assert sha(spec['index'])==spec['index_sha256']
    out={'cdr3a':set(),'cdr3b':set()}; n=0
    with open(spec['path'],'rb') as f:
        for line in f:
            row=json.loads(line);n+=1
            if 'tcr_alpha' not in row['chain_roles'] and 'tcr_beta' not in row['chain_roles']:continue
            keys,_=keys_for_row(row)
            for key in out:
                if keys.get(key):out[key].add(keys[key])
    assert n==spec['records']
    return spec['split'],out

def protection(workers):
    path=BASE/'parent_protection.pkl'
    # Scan the paired parent once. Alpha additions do not change any observed beta.
    original=ROOT/'output/tcrdiff_repertoire_v8_20261028/data/index.json'
    if path.exists():
        obj=load(path);assert obj['index_sha256']==sha(original);return obj
    idx=json.loads(original.read_text())
    obj={'index_sha256':sha(original),'train':{'cdr3a':set(),'cdr3b':set()},'valid':{'cdr3a':set(),'cdr3b':set()},'held_keys':set()}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for split,sets in pool.map(parent_scan,idx['shards']):
            for key,values in sets.items():obj[split][key].update(values)
    for name in ('probe_train','probe_valid'):
        spec=idx['files'][name];assert sha(spec['path'])==spec['sha256']
        for line in Path(spec['path']).read_text().splitlines():
            r=json.loads(line)
            if name=='probe_valid':obj['held_keys'].add(r['receptor_key'])
            keys,_=keys_for_row(r['record'])
            for key in ('cdr3a','cdr3b'):
                if keys.get(key):obj['valid'][key].add(keys[key])
    dump(path,obj);print('parent protection complete',flush=True);return obj

def inputs():
    if KIND=='alpha':return ['pretrain/aCDR3_train.csv','pretrain/aCDR3_val.csv','tcrdesign_G/alpha_VJ.csv','tcrdesign_G/antigen_alpha.csv','tcrdesign_B/pMHC_TCR_train.tsv']
    return ['pretrain/bCDR3_train.csv','pretrain/bCDR3_val.csv','tcrdesign_G/beta_VJ.csv']

def raw_rows():
    names=inputs()
    for name in names:
        if KIND=='alpha' and name.endswith('aCDR3_val.csv'):continue
        with (RAW/name).open() as f:
            if name.startswith('pretrain/'):
                for i,line in enumerate(f):yield dict(j=line.strip(),file=name,row=i,ep='',mhc='',label='')
            elif name.endswith('_VJ.csv'):
                for i,r in enumerate(csv.DictReader(f)):yield dict(j=r[KIND+'CDR3'],file=name,row=i,ep='',mhc='',label='')
            elif name.endswith('antigen_alpha.csv'):
                for i,r in enumerate(csv.DictReader(f)):yield dict(j=r['alphaCDR3'],file=name,row=i,ep=r['antigen'],mhc='',label='binding')
            else:
                for i,r in enumerate(csv.reader(f,delimiter='\t')):
                    assert len(r)==9
                    if r[2] and set(r[2])<=AA and (not r[5] or set(r[5])<={'X'}):
                        assert r[8] in ('0','1')
                        yield dict(j=r[2],file=name,row=i,ep=r[6],mhc='' if set(r[7])<={'X'} else r[7],label='binding' if r[8]=='1' else 'nonbinding')

def candidates(workers):
    receipt=WORK/'candidates.json'
    if receipt.exists():return
    assert json.loads((BASE/'filter_validation.json').read_text())['status']=='passed'
    release_binding(PARENT)
    protect=protection(workers);key='cdr3a' if KIND=='alpha' else 'cdr3b'
    banks=json.loads(BANKS.read_text());refs=set()
    for bank in banks.values():
        refs.update(bank.get(key,[]))
        refs.update(p.split('|')[0 if KIND=='alpha' else 1] for p in bank.get('ab',[]))
        if KIND=='beta':refs.update(p.split('|')[0] for p in bank.get('bp',[]))
    excluded=set(protect['valid'][key])
    if KIND=='alpha':
        excluded.update(raw_core(s) for s in (RAW/'pretrain/aCDR3_val.csv').read_text().splitlines())
        # Author common/novel validation alpha sequences remain held out too.
        for path in sorted((RAW/'tcrdesign_B').glob('*val.tsv')):
            with path.open() as f:
                for r in csv.reader(f,delimiter='\t'):
                    if len(r)==9 and r[2] and set(r[2])<=AA:excluded.add(raw_core(r[2]))
    else:
        old=ROOT/'data/tcr_repertoire_junc80/work'
        refs.update((old/'blocked_cores.txt').read_text().splitlines())
        for name in ('valid_reps.txt','holdout_reps.txt'):
            excluded.update(raw_core(s) for s in (old/name).read_text().splitlines())
    refs={s for s in refs if s and set(s)<=AA}
    (WORK/'references.txt').write_text('\n'.join(sorted(refs))+'\n')
    peptides=set().union(*(set(b.get('peptide',[])) for b in banks.values()))
    (WORK/'peptide_references.txt').write_text('\n'.join(sorted(peptides))+'\n')
    counts=Counter();seen=set();chunks=[];handle=None;conditional={};conflicts=set()
    # De-duplicate conditional rows by the full interaction, not by an empty beta.
    if KIND=='alpha':
        for r in raw_rows():
            if not r['label']:continue
            k=(raw_core(r['j']),r['ep'],r['mhc'])
            if k in conditional and conditional[k]['label']!=r['label']:conflicts.add(k)
            conditional.setdefault(k,r)
    with (WORK/'queries.txt').open('w') as queries:
        for r in raw_rows():
            counts['raw_rows']+=1;j=r['j'];core=raw_core(j)
            if not j or set(j)-AA or len(core)<4:
                counts['invalid_cdr3']+=1;continue
            conditional_row=bool(r['label'])
            if conditional_row and (not 6<=len(r['ep'])<=25 or set(r['ep'])-AA or (r['mhc'] and (len(r['mhc'])!=34 or set(r['mhc'])-AA))):
                counts['invalid_condition']+=1;continue
            if conditional_row and (core,r['ep'],r['mhc']) in conflicts:
                counts['conflicting_relation']+=1;continue
            if core in excluded:counts['held_out_core']+=1;continue
            identity=(core,r['ep'],r['mhc'],r['label']) if conditional_row else core
            if identity in seen:counts['exact_duplicate']+=1;continue
            seen.add(identity)
            if not conditional_row and core in protect['train'][key]:
                counts['already_observed_parent_train']+=1;continue
            if KIND=='beta':
                bucket=int(hashlib.sha1(('42|junc80|'+j).encode()).hexdigest(),16)%1000000
                if bucket<10000:counts['legacy_hash_valid_holdout']+=1;continue
                split='train'
            else:
                split='train' if core in protect['train'][key] else ('valid' if int(hashlib.sha256(('alpha|'+core).encode()).hexdigest(),16)%100==0 else 'train')
            r.update(core=core,split=split)
            if counts['candidate']%100000==0:
                if handle:handle.close()
                path=WORK/f'candidates-{len(chunks):05d}.jsonl';chunks.append(str(path));handle=path.open('w')
            handle.write(json.dumps(r,separators=(',',':'))+'\n');queries.write(core+'\n');counts['candidate']+=1
            if counts['candidate']%1000000==0:print('candidate',counts['candidate'],flush=True)
    if handle:handle.close()
    write_json(receipt,dict(counts=dict(counts),chunks={p:sha(p) for p in chunks},raw_sha256={str(RAW/n):sha(RAW/n) for n in inputs()},
        parent_index_sha256=sha(PARENT_INDEX),banks_sha256=sha(BANKS),protection_sha256=sha(BASE/'parent_protection.pkl'),
        query_sha256=sha(WORK/'queries.txt'),references_sha256=sha(WORK/'references.txt'),peptide_references_sha256=sha(WORK/'peptide_references.txt'),
        test_rule='integer global Levenshtein distance * 5 <= max lengths; anchor-free CDR3',
        no_clustering=True,no_train_cap=True,conditional_conflict_keys=len(conflicts)))
    print('candidates',dict(counts),flush=True)

def filter_candidates(workers):
    if (WORK/'selection.json').exists():return
    c=json.loads((WORK/'candidates.json').read_text())
    assert sha(WORK/'queries.txt')==c['query_sha256'] and sha(WORK/'references.txt')==c['references_sha256']
    subprocess.run([str(BASE/'edit80_filter'),str(WORK/'references.txt'),str(WORK/'queries.txt'),str(WORK/'flags.bin'),str(workers)],check=True)
    flags=np.fromfile(WORK/'flags.bin',dtype='u1');assert len(flags)==c['counts']['candidate']
    bad_peptides=set()
    if KIND=='alpha':
        from rapidfuzz.distance import Levenshtein
        refs=(WORK/'peptide_references.txt').read_text().splitlines()
        peps={r['ep'] for r in raw_rows() if r['ep']}
        bad_peptides={p for p in peps if any(5*Levenshtein.distance(p,t)<=max(len(p),len(t)) for t in refs)}
    counts=Counter();pos=0;selected=[]
    for chunk,digest in c['chunks'].items():
        assert sha(chunk)==digest
        dest=WORK/Path(chunk).name.replace('candidates','selected')
        with open(chunk) as src,dest.open('w') as out:
            for line in src:
                r=json.loads(line);hit=flags[pos];pos+=1
                if hit:counts['test_cdr3_edit80']+=1;continue
                if r['ep'] in bad_peptides:counts['test_peptide_edit80']+=1;continue
                out.write(line);counts['selected_'+r['split']]+=1
        if dest.stat().st_size:selected.append(str(dest))
        else:dest.unlink()
    assert pos==len(flags)
    write_json(WORK/'selection.json',dict(counts=dict(counts),chunks={p:sha(p) for p in selected},candidates_sha256=sha(WORK/'candidates.json'),flags_sha256=sha(WORK/'flags.bin'),filter_binary_sha256=sha(BASE/'edit80_filter'),filter_source_sha256=sha(ROOT/'scripts/data/edit80_filter.cpp')))
    print('selection',dict(counts),flush=True)

@lru_cache(maxsize=1)
def modal_profile():
    p=deepcopy(json.loads(PROFILE_FILE.read_text())['tcr_region_profile']['profile'])
    for regions in p['region_distributions'].values():
        for region,hist in regions.items():
            mode=max(sorted(hist,key=int),key=lambda x:hist[x]);regions[region]={mode:1}
    return p

def record_source(r):
    if KIND == 'beta' and not r['ep']:
        return BETA_SOURCE
    return 'tcrdesign_'+KIND+('_pmhc' if r['mhc'] else '_epitope' if r['ep'] else '_repertoire')

def make_record(r,profile):
    from dllm.pipelines.immune_llada.data.sources import complete_tcr_chain
    from dllm.pipelines.immune_llada.data.records import BioSeqChain,BioSeqRecord
    role='tcr_'+KIND
    source=record_source(r)
    chains=[]
    if r['mhc']:chains.append(BioSeqChain(r['mhc'],'mhc',metadata={'sequence_scope':'mhc_pseudo','source_representation':'TcrDesign 34-residue pseudo; no allele inferred'}))
    if r['ep']:chains.append(BioSeqChain(r['ep'],'peptide'))
    for rr in ('tcr_beta','tcr_alpha'):
        observed=rr==role
        chains.append(complete_tcr_chain(rr,profile=profile,source=source,row_index=0,
            core=r['core'] if observed else '',leading_anchor='C' if observed and r['j'].startswith('C') else '',
            trailing_anchor=r['j'][-1] if observed and r['j'].endswith(('F','W')) else '',
            extra_metadata={'sequence_scope':'cdr3_with_synthetic_framework','receptor_completion':True}))
    row=BioSeqRecord(chains,'tcr_pmhc' if r['mhc'] else 'tcr_epitope' if r['ep'] else 'tcr',source,r['split'],
        metadata={'relation_supervised':bool(r['label']),'receptor_completion':True,'raw_file':str(RAW/r['file']),'raw_row':r['row'],'species':'unknown'},
        labels={'relation':r['label']} if r['label'] else {},identifiers={('cdr3a_core' if KIND=='alpha' else 'cdr3b_core'):r['core']}).to_dict()
    row['schema_version']='immune_llada.semantic.v1';return row

def assert_row(row,r):
    from dllm.pipelines.immune_llada.fixed_chain.v_family import family_targets
    assert row['split']==r['split'] and row['metadata']['raw_file']==str(RAW/r['file']) and row['metadata']['raw_row']==r['row']
    assert row['chain_roles'][-2:]==['tcr_beta','tcr_alpha']
    for i in range(len(row['chains'])-2,len(row['chains'])):
        seq=row['chains'][i];meta=row['chain_metadata'][str(i)];regions=row['regions'][str(i)]
        assert seq==''.join(regions[k] for k in ('FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4'))
        assert len(seq)==len(meta['synthetic_residue_mask'])
        assert all((a=='X')==bool(m) for a,m in zip(seq,meta['synthetic_residue_mask']))
        observed=''.join(a for a,m in zip(seq,meta['synthetic_residue_mask']) if not m)
        assert observed==(r['j'] if row['chain_roles'][i]=='tcr_'+KIND else '')
        if observed:assert regions['CDR3']==r['core']
    assert row.get('labels',{})==({'relation':r['label']} if r['label'] else {})
    targets,_=family_targets(row)
    assert targets[2 if KIND=='beta' else 3]=='unknown'
    assert targets[3 if KIND=='beta' else 2] is None

def export_chunk(path):
    import torch
    torch.set_num_threads(1)
    from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
    from dllm.pipelines.immune_llada.fixed_chain.unbinding_vhh import VHHUnbindingCollator
    from scripts.data.resize_v7_design_slots import overflows
    from dllm.pipelines.immune_llada.data.preprocessing.validators import validate_prepared_row
    collator=VHHUnbindingCollator(FixedChainConfig(**json.loads((PARENT/'immune_config.json').read_text())))
    profile=modal_profile();cache={};checked=set();handles={};counts=Counter();n=Path(path).stem.split('-')[-1]
    specs=[]
    with open(path) as f:
        for line in f:
            r=json.loads(line)
            geometry=(len(r['core']),r['j'].startswith('C'),r['j'][-1] if r['j'].endswith(('F','W')) else '',r['file'],r['split'])
            if not r['ep']:
                if geometry not in cache:
                    dummy=dict(r,core='A'*len(r['core']),j=('C' if geometry[1] else '')+'A'*len(r['core'])+geometry[2],row=-999)
                    template=make_record(dummy,profile)
                    if overflows(template):cache[geometry]=None
                    else:
                        for i,role in enumerate(template['chain_roles']):
                            if role=='tcr_'+KIND:
                                template['regions'][str(i)]['CDR3']='@CORE@'
                                reg=template['regions'][str(i)];template['chains'][i]=''.join(reg[k] for k in ('FR1','CDR1','FR2','CDR2','FR3','CDR3','FR4'))
                        template['identifiers'][('cdr3a_core' if KIND=='alpha' else 'cdr3b_core')]='@CORE@'
                        cache[geometry]=json.dumps(template,separators=(',',':')).replace('-999','@ROW@')+'\n'
                if cache[geometry] is None:counts['capacity_overflow']+=1;continue
                text=cache[geometry].replace('@CORE@',r['core']).replace('@ROW@',str(r['row']))
                row=json.loads(text) if geometry not in checked else None
            else:
                row=make_record(r,profile)
                if overflows(row):counts['capacity_overflow']+=1;continue
                text=json.dumps(row,separators=(',',':'))+'\n'
            if row is not None:
                validate_prepared_row(row);assert_row(row,r)
                batch=collator([row])
                if not r['label']:assert not batch['explicit_relation_mask'].any()
                else:assert batch['explicit_relation_mask'].any()
                checked.add(geometry)
            source=record_source(r)
            key=(r['split'],source)
            if key not in handles:
                dest=OUTPUT/r['split']/f'tdsingle-{KIND}-{source}-{n}.jsonl';dest.parent.mkdir(parents=True,exist_ok=True);handles[key]=dest.open('w')
            handles[key].write(text);counts[key]+=1
    for (split,source),f in handles.items():
        f.close();p=Path(f.name);specs.append(dict(path=str(p.relative_to(OUTPUT)),split=split,source=source,records=counts[(split,source)],sha256=sha(p),candidate_chunk=str(path)))
    return dict(shards=specs,capacity_overflow=counts['capacity_overflow'],collator_geometries=len(checked))

def export(workers):
    if (WORK/'export.json').exists():return
    selection=json.loads((WORK/'selection.json').read_text())
    OUTPUT.mkdir(parents=True,exist_ok=True);shutil.copy2(PARENT/'immune_config.json',OUTPUT/'immune_config.json')
    parent=json.loads((PARENT/'dataset_manifest.json').read_text())
    for block in parent['splits'].values():
        for s in block['shards']:
            dest=OUTPUT/s['path'];dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():dest.symlink_to(PARENT/s['path'])
            assert dest.resolve()==(PARENT/s['path']).resolve()
    for p,h in selection['chunks'].items():assert sha(p)==h
    results=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(export_chunk,selection['chunks']):
            results.append(r);print('export chunks',len(results),'records',sum(s['records'] for s in r['shards']),flush=True)
    specs=[s for r in results for s in r['shards']]
    manifest=deepcopy(parent)
    for key in ('four_relation_expansion','paired_repertoire_expansion','single_chain_expansion'):manifest.pop(key,None)
    manifest['dataset_version']=OUTPUT.name
    additions=[{k:v for k,v in s.items() if k!='candidate_chunk'} for s in specs]
    for split,block in manifest['splits'].items():
        block['shards'].extend(s for s in additions if s['split']==split)
        block['records']+=sum(s['records'] for s in additions if s['split']==split)
    manifest['sources']=sorted(set(manifest.get('sources',[]))|{s['source'] for s in additions})
    manifest['single_chain_expansion']=dict(parent=str(PARENT),parent_manifest_sha256=sha(PARENT/'dataset_manifest.json'),added_shards=additions,
        selection=str(WORK/'selection.json'),selection_sha256=sha(WORK/'selection.json'),profile_source=str(PROFILE_FILE),profile_sha256=sha(PROFILE_FILE),
        profile_policy='per-region parent modal lengths; synthetic X excluded from supervision',counts={s:sum(x['records'] for x in additions if x['split']==s) for s in ('train','valid')})
    write_json(OUTPUT/'dataset_manifest.json',manifest)
    write_json(WORK/'export.json',dict(shards=specs,capacity_overflow=sum(r['capacity_overflow'] for r in results),collator_geometries=sum(r['collator_geometries'] for r in results)))

def verify_chunk(spec):
    from scripts.data.resize_v7_design_slots import overflows
    assert sha(OUTPUT/spec['path'])==spec['sha256']
    n=0
    # Independent input-to-output replay: covers every row, synthetic mask, source and label.
    with open(spec['candidate_chunk']) as candidates,(OUTPUT/spec['path']).open() as output:
        for line in candidates:
            r=json.loads(line)
            source=record_source(r)
            if r['split']!=spec['split'] or source!=spec['source']:continue
            expected=make_record(r,modal_profile()) if KIND=='alpha' else None
            if expected is not None and overflows(expected):continue
            if expected is None:
                # Modal lengths are fixed; capacity depends only on observed CDR3 length.
                cap=_capacity_for_beta()
                if len(r['core'])>cap:continue
            row=json.loads(output.readline());assert row['source']==source;assert_row(row,r);n+=1
            if expected is not None:assert row==expected
        assert not output.read(1)
    assert n==spec['records'];return n

_BETA_CAP=None
def _capacity_for_beta():
    global _BETA_CAP
    if _BETA_CAP is None:
        r=dict(core='AAAA',j='CAAAAF',ep='',mhc='',label='',file='pretrain/bCDR3_train.csv',row=0,split='train')
        row=make_record(r,modal_profile());_BETA_CAP=166-(len(row['chains'][0])-4)
    return _BETA_CAP

def verify(workers):
    if (OUTPUT/'verification.json').exists():return
    c=json.loads((WORK/'candidates.json').read_text());sel=json.loads((WORK/'selection.json').read_text());exp=json.loads((WORK/'export.json').read_text())
    assert sha(PARENT_INDEX)==c['parent_index_sha256'] and sha(BANKS)==c['banks_sha256']
    for p,h in c['raw_sha256'].items():assert sha(p)==h
    for p,h in sel['chunks'].items():assert sha(p)==h
    assert sha(WORK/'candidates.json')==sel['candidates_sha256'] and sha(WORK/'flags.bin')==sel['flags_sha256']
    # Reconstruct the selected stream from the pre-filter stream and flags independently.
    flags=np.fromfile(WORK/'flags.bin',dtype='u1');pos=0
    from rapidfuzz.distance import Levenshtein
    refs=(WORK/'peptide_references.txt').read_text().splitlines();pep_cache={}
    for path in c['chunks']:
        selected=WORK/Path(path).name.replace('candidates','selected');f=selected.open() if selected.exists() else None
        with open(path) as stream:
            for line in stream:
                r=json.loads(line);hit=flags[pos];pos+=1
                ep=r['ep']
                if ep not in pep_cache:pep_cache[ep]=bool(ep) and any(5*Levenshtein.distance(ep,t)<=max(len(ep),len(t)) for t in refs)
                if not hit and not pep_cache[ep]:assert f is not None and f.readline()==line
        if f:assert not f.read(1);f.close()
    assert pos==len(flags)
    with ProcessPoolExecutor(max_workers=workers) as pool:total=sum(pool.map(verify_chunk,exp['shards']))
    assert total+exp['capacity_overflow']==sum(v for k,v in sel['counts'].items() if k.startswith('selected_'))
    evidence=dict(status='passed',dataset_manifest_sha256=sha(OUTPUT/'dataset_manifest.json'),config_sha256=sha(OUTPUT/'immune_config.json'),new_records=total,
        all_new_rows_independent_sequence_mask_check=True,actual_collator='every unconditional geometry and every conditional record at export',
        all_new_rows_actual_collator=False,collator_geometries=exp['collator_geometries'],selection_replay=True,raw_input_sha256_checked=True,
        limitations=['Parent records inherited unchanged, not re-filtered by the corrected exact-80% boundary.','MHC pseudo-sequences remain source pseudo-sequences; no allele inferred.'])
    for key,name in (('collator_sha256','layout.py'),('objective_sha256','unbinding_mlm.py'),('vhh_objective_sha256','unbinding_vhh.py')):evidence[key]=sha(ROOT/'dllm/pipelines/immune_llada/fixed_chain'/name)
    for name in ('verification.json','reader_acceptance.json','independent_acceptance.json'):write_json(OUTPUT/name,evidence)
    release_binding(OUTPUT);print('verified',total,flush=True)

def index(workers):
    if (WORK/'data/index.json').exists():return
    bound=release_binding(OUTPUT);old=json.loads(PARENT_INDEX.read_text());directory=WORK/'data';directory.mkdir(exist_ok=True)
    write_json(directory/'binding.json',bound);results=[]
    for s in old['shards']:results.append(dict(s,path=str(OUTPUT/Path(s['path']).relative_to(PARENT))))
    added=json.loads((OUTPUT/'dataset_manifest.json').read_text())['single_chain_expansion']['added_shards']
    held=load(BASE/'parent_protection.pkl')['held_keys'];valid=[]
    roles=('antibody_heavy','antibody_light','tcr_beta','tcr_alpha','nanobody_vhh')
    jobs=[(str(OUTPUT),dict(s,receptor_roles=roles,receptor_capacities={'tcr_beta':167,'tcr_alpha':135}),str(directory),held) for s in added]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(scan_shard,jobs):
            assert not result['excluded'] and not result.pop('overlap')
            valid.extend(json.loads(s) for _,s in result.pop('validation'));result.pop('probe');results.append(result)
    files=deepcopy(old['files'])
    for spec in files.values():assert sha(spec['path'])==spec['sha256']
    token=directory/'token_valid.jsonl';token.write_text(Path(files['token_valid']['path']).read_text()+''.join(json.dumps(r)+'\n' for r in valid))
    files['token_valid']=dict(path=str(token),sha256=sha(token),records=files['token_valid']['records']+len(valid))
    idx=deepcopy(old);idx.update(data_dir=str(OUTPUT),manifest=bound['manifest'],manifest_sha256=bound['manifest_sha256'],binding=str(directory/'binding.json'),binding_sha256=sha(directory/'binding.json'),shards=sorted(results,key=lambda s:(s['split'],s['path'])),files=files,records=bound['records'],parent_index=str(PARENT_INDEX),parent_index_sha256=sha(PARENT_INDEX))
    write_json(directory/'index.json',idx)
    from scripts.research.run_bert_mlm import data_gate
    gate=data_gate(dict(data_index=str(directory/'index.json'),data_index_sha256=sha(directory/'index.json'),model=json.loads((OUTPUT/'immune_config.json').read_text()),objective='binding_mlm_nonbinding_relation_only_vhh'))
    write_json(WORK/'release_receipt.json',dict(status='passed',data_gate=gate,index=str(directory/'index.json'),index_sha256=sha(directory/'index.json'),records=bound['records'],training_started=False))
    print('RELEASE',bound['records'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--kind',choices=['alpha','beta'],required=True);p.add_argument('--workers',type=int,default=32);p.add_argument('--stage',choices=['all','candidates','filter','export','verify','index'],default='all');args=p.parse_args();setup(args.kind)
    if (OUTPUT/'SUPERSEDED.json').exists():
        raise SystemExit('Superseded unclustered release. Use scripts.data.prepare_tcrdesign_clustered_v8 instead.')
    for name,fn in [('candidates',candidates),('filter',filter_candidates),('export',export),('verify',verify),('index',index)]:
        if args.stage in ('all',name):fn(args.workers)
