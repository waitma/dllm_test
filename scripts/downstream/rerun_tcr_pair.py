"""Local TCR joint alpha/beta exploratory rerun and unchanged frozen sampling.

Activate pllm and use protenix_abtcr's python/hmmscan for ANARCI. Run this file
with --source-run ABS --output ABS --phase check, then generate, then verify.
Each phase checks immutable code/data bindings. Existing predictions are never
overwritten. STOP in the output directory stops before the next candidate.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
import types
import torch

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from downstream.tcr_pair_generation import PROTOCOL, beta_batch, generate_beta, annotate_alpha
from downstream.v7_native import input_fingerprint


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def manifest(source):
    plan = read(source/'plan.json')
    assert plan['step'] == 76500
    files = [Path(__file__), ROOT/'downstream/tcr_pair_generation.py',
             ROOT/'downstream/diffusion_edit_eval.py', ROOT/'downstream/fixed_chain_eval.py',
             ROOT/'downstream/bert_full_token_eval.py', ROOT/'downstream/v7_native.py',
             ROOT/'downstream/v7_tcr_scoring.py',
             ROOT/'downstream/benchmark/tcr_generation_bench/scoring.py',
             ROOT/'downstream/benchmark/common/metrics.py',
             ROOT/'downstream/benchmark/common/leakage.py']
    data = Path(plan['tcr']['data'])
    files += [data, data.parent/'train_binders.csv', data.parent/'bioseq_unseen_pmhc.json',
              source/'checkpoint/checkpoint_receipt.json',source/'checkpoint/vocabulary.json']
    historical = {}
    for task in ('tcr-held20','tcr-benchmark14'):
        for name in ('designs.jsonl','metrics.json'):
            p=source/task/name;historical[str(p)]=sha(p)
    control=ROOT/'output/downstream_generation/diffusion_edit_v7_76500_alpha_context_local_20261027'
    for task in ('tcr-held20','tcr-benchmark14'):
        p=control/task/'metrics.json';historical[str(p)]=sha(p)
    return dict(protocol=PROTOCOL,source_run=str(source),checkpoint=str(source/'checkpoint'),
                step=76500,model_sha256=plan['model_sha256'],data=str(data),
                files={str(p):sha(p) for p in files},historical_files=historical,
                settings=dict(tasks=['tcr-held20','tcr-benchmark14'],beta_capacity=167,
                    alpha_capacity=135,alpha_observed_residues=0,
                    target_roles=['tcr_beta','tcr_alpha'],temperature=1.,greedy_temperature=0.,
                    steps=32,cfg_scale=0.,candidate_batch_size=1,stochastic_per_target=100,
                    independent_greedy_per_target=1,seed_assignment='42 + candidate_index, per target',
                    mhc='unchanged provided 34-residue pseudo',binding='unchanged desired binding',
                    sampler='unchanged checkpoint-bound native multinomial/confidence',
                    output_success='beta-only benchmark validity; alpha and joint validity reported separately',
                    extraction='unchanged ANARCI IMGT104:118 with legacy regex fallback',
                    precision='fp32 parameters, CUDA bf16 autocast',
                    reference_target_input=False,retries_or_repair=False))


def load_model(source):
    provenance = read(source/'checkpoint/run_provenance.json')
    for name in ('scripts','scripts.research'):
        if name in sys.modules:
            raise RuntimeError('Fresh process required before binding frozen training code')
        module=types.ModuleType(name)
        module.__path__=[str(Path(provenance['source_root']).joinpath(*name.split('.')))]
        sys.modules[name]=module
    from downstream.diffusion_edit_eval import load
    model,identity=load(source/'checkpoint','cuda:0')
    assert model.config.first_chain_capacity==167 and model.config.second_chain_capacity==135
    identity['generation_input_protocol']=PROTOCOL
    return model,identity


def check(source,out,binding):
    import anarci
    assert shutil.which('hmmscan')
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from downstream.fixed_chain_eval import generate
    model,identity=load_model(source)
    from dllm.pipelines.immune_llada.data.records import BioSeqChain
    entries=read(binding['data'])
    checks=[]
    with sequence_vocabulary(model):
        for key in ('EAAGIGILTV_HLA-A*02:01','FTDALGIDEY_HLA-A*01:01'):
            e=entries[key];batch=beta_batch(model,e['epitope'],e['mhc_pseudo'])
            a=generate_beta(model,batch,42)
            b=generate_beta(model,batch,42)
            assert a==b
            conditions=[BioSeqChain(e['mhc_pseudo'],'mhc'),BioSeqChain(e['epitope'],'peptide')]
            old=generate(model,conditions,['tcr_beta','tcr_alpha'],42,steps=32,greedy=False,single_chain=False)
            assert old['raw_input_ids']==a['raw_input_ids'] and old['chain_details']==a['chain_details']
            annotate([a])
            checks.append(dict(alpha_anarci_type=a['alpha_anarci_type'],alpha_cdr3_valid=a['alpha_cdr3_valid'],target=key,deterministic=True,raw_native_sampler_parity=True,
                               input_sha256=a['input_sha256'],beta_status=a['beta_status'],alpha_status=a['alpha_status']))
    assert manifest(source)==binding
    write(out/'cuda_checks.json',dict(status='passed',at_utc=now(),identity=identity,checks=checks,
          manifest_sha256=sha(out/'manifest.json'),anarci_module=anarci.__file__,hmmscan=shutil.which('hmmscan')))


def annotate(raw):
    from downstream.benchmark.tcr_generation_bench.scoring import extract_cdr3b_anarci,is_valid_cdr3b
    extracted=extract_cdr3b_anarci([r['chains'][0] if r['status']=='ok' else '' for r in raw])
    for item,seq in zip(raw,extracted):
        valid=bool(seq and is_valid_cdr3b(seq))
        reason=('beta_decode_'+item['beta_status'] if item['status']!='ok' else
                'no_cdr3_extracted' if not seq else 'cdr3_failed_syntax' if not valid else None)
        item.update(extracted_cdr3=seq,sequence=seq if valid else '',valid=valid,failure_reason=reason)
    annotate_alpha(raw)


def score(rows,entries,identity,binding):
    from downstream.v7_tcr_scoring import score_saved_candidates
    designs={r['pmhc']:r['sequences'] for r in rows}
    greedy={r['pmhc']:r['greedy'] for r in rows}
    metrics=score_saved_candidates(designs,greedy,entries)
    metrics.update(identity=identity,protocol=binding['settings'],protocol_id=PROTOCOL,
                   generation_validity={r['pmhc']:dict(requested=100,valid=r['n_valid']) for r in rows},
                   pretraining_overlap_audit='not established for this checkpoint')
    metrics['evaluation_semantics']['upstream_policy']='Full beta -> ANARCI/regex -> syntactic filter; failures become empty scoring strings, all raw attempts retained'
    return metrics


def generate(source,out,binding):
    gate=read(out/'cuda_checks.json')
    assert gate['status']=='passed' and gate['manifest_sha256']==sha(out/'manifest.json')
    from downstream.diffusion_edit_eval import sequence_vocabulary
    model,identity=load_model(source)
    assert identity==gate['identity'] and identity['model_sha256']==binding['model_sha256']
    all_entries=read(binding['data'])
    with sequence_vocabulary(model):
        for task in binding['settings']['tasks']:
            folder=out/task;folder.mkdir(exist_ok=False)
            write(folder/'status.json',dict(status='running',started_utc=now()))
            write(folder/'model_identity.json',identity)
            entries={k:v for k,v in all_entries.items() if v['category']==task.removeprefix('tcr-')}
            assert len(entries)==(20 if task=='tcr-held20' else 14)
            rows=[]
            with (folder/'raw_candidates.jsonl').open('x') as stream, (folder/'inputs.jsonl').open('x') as inputs, (folder/'designs.jsonl').open('x') as designs:
                for key,e in entries.items():
                    batch=beta_batch(model,e['epitope'],e['mhc_pseudo'])
                    inputs.write(json.dumps(dict(pmhc=key,input_sha256=input_fingerprint(model.feature_args(batch)),
                        features={k:v.tolist() for k,v in model.feature_args(batch).items()}))+'\n');inputs.flush()
                    raw=[]
                    for n in range(101):
                        if (out/'STOP').exists():raise RuntimeError('STOP requested')
                        result=generate_beta(model,batch,42+n,greedy=n==100)
                        result.update(candidate_index=n,pmhc=key,candidate_kind='greedy' if n==100 else 'stochastic')
                        raw.append(result);stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush()
                        if n%10==9 or n==100:
                            write(out/'progress.json',dict(task=task,target=key,targets_completed=len(rows),targets=len(entries),candidate=n+1,updated_utc=now()))
                    annotate(raw)
                    row=dict(pmhc=key,sequences=[r['sequence'] for r in raw[:100]],greedy=raw[100]['sequence'],
                             candidates=raw[:100],greedy_raw=raw[100],n_requested=100,n_valid=sum(r['valid'] for r in raw[:100]))
                    rows.append(row);designs.write(json.dumps(row,allow_nan=False)+'\n');designs.flush()
                    print(json.dumps(dict(task=task,completed=len(rows),targets=len(entries),pmhc=key,valid=row['n_valid'],at_utc=now())),flush=True)
            metrics=score(rows,entries,identity,binding)
            write(folder/'metrics.json',metrics)
            write(folder/'status.json',dict(status='generated_scoring_complete_verification_pending',finished_utc=now()))
            assert manifest(source)==binding


def verify(source,out,binding):
    vocab=read(source/'checkpoint/vocabulary.json');eos=vocab.index('<eos>');mask=vocab.index('<mask>')
    all_entries=read(binding['data']);receipts=[]
    for task in binding['settings']['tasks']:
        folder=out/task
        rows=[json.loads(s) for s in (folder/'designs.jsonl').read_text().splitlines()]
        raw=[json.loads(s) for s in (folder/'raw_candidates.jsonl').read_text().splitlines()]
        inputs={r['pmhc']:r for r in map(json.loads,(folder/'inputs.jsonl').read_text().splitlines())}
        entries={k:v for k,v in all_entries.items() if v['category']==task.removeprefix('tcr-')}
        assert [r['pmhc'] for r in rows]==list(entries) and len(raw)==101*len(entries)
        for i,row in enumerate(rows):
            key=row['pmhc'];features={k:torch.tensor(v,dtype=torch.bool if k in ('attention_mask','target_slot_mask') else torch.long)
                                    for k,v in inputs[key]['features'].items()}
            assert input_fingerprint(features)==inputs[key]['input_sha256']
            originals=raw[i*101:(i+1)*101];saved=row['candidates']+[row['greedy_raw']]
            assert len(saved)==101
            for n,(r,s) in enumerate(zip(originals,saved)):
                assert all(s[k]==v for k,v in r.items())
                assert r['pmhc']==key and r['candidate_index']==n and r['seed']==42+n
                assert r['input_sha256']==inputs[key]['input_sha256']
                assert r['candidate_kind']==('greedy' if n==100 else 'stochastic')
                ids=torch.tensor(r['raw_input_ids']).reshape_as(features['input_ids'])
                target=features['target_slot_mask'];assert int(target.sum())==302
                assert torch.equal(ids[~target],features['input_ids'][~target])
                start=r['raw_input_ids'].index(vocab.index('<tcr>'))+1
                positions=[(start,start+167),(start+168,start+303)]
                statuses=[]
                for chain_index,(a,b) in enumerate(positions):
                    assert features['target_slot_mask'][0,a:b].all()
                    assert features['input_ids'][0,a:b].eq(mask).all()
                    chain_ids=r['raw_input_ids'][a:b]
                    stop=chain_ids.index(eos) if eos in chain_ids else None
                    if stop is None:status='capacity_exhausted';sequence=None
                    elif stop==0:status='empty_chain';sequence=None
                    elif mask in chain_ids[:stop]:status='incomplete';sequence=None
                    elif any(vocab[t] not in set('LAGVSERTIDPKQNFYMHWCXBUZO') for t in chain_ids[:stop]):status='invalid_token';sequence=None
                    else:status='ok';sequence=''.join(vocab[t] for t in chain_ids[:stop])
                    role=['tcr_beta','tcr_alpha'][chain_index]
                    detail=r['chain_details'][chain_index]
                    assert detail['role']==role and detail['target'] and detail['status']==status
                    assert detail['sequence']==sequence and r['chains'][chain_index]==(sequence or '')
                    assert r[['beta_status','alpha_status'][chain_index]]==status
                    statuses.append(status)
                assert r['status']==('ok' if statuses[0]=='ok' else 'invalid')
                assert r['pair_decode_valid']==all(s=='ok' for s in statuses)
                assert r['native_whole_result_status']==('ok' if r['pair_decode_valid'] else 'invalid')
            annotate(originals)
            assert originals==saved
            assert row['sequences']==[r['sequence'] for r in originals[:100]]
            assert row['greedy']==originals[100]['sequence']
            assert row['n_valid']==sum(r['valid'] for r in originals[:100])
        metrics=score(rows,entries,read(folder/'model_identity.json'),binding)
        assert metrics==read(folder/'metrics.json')
        receipt=dict(status='passed',at_utc=now(),raw_candidates=len(raw),
                     targets=len(entries),raw_token_replay=True,context_unchanged=True,
                     annotation_replay=True,all_metrics_recomputed=True,
                     files={p.name:sha(p) for p in (folder/'raw_candidates.jsonl',folder/'inputs.jsonl',folder/'designs.jsonl',folder/'metrics.json')})
        write(folder/'verification.json',receipt)
        write(folder/'status.json',dict(status='success',finished_utc=now()))
        receipts.append(dict(task=task,**receipt))
        print(json.dumps(dict(task=task,verification='passed',summary=metrics['summary'][task.removeprefix('tcr-')])),flush=True)
    compare(out)
    assert manifest(source)==binding
    write(out/'verification.json',dict(status='passed',tasks=receipts,manifest_sha256=sha(out/'manifest.json'),historical_artifacts_unchanged=True))


def compare(out):
    from collections import Counter
    control=ROOT/'output/downstream_generation/diffusion_edit_v7_76500_alpha_context_local_20261027'
    report={}
    for task in ('tcr-held20','tcr-benchmark14'):
        folder=out/task
        rows=[json.loads(line) for line in (folder/'designs.jsonl').read_text().splitlines()]
        candidates=[c for row in rows for c in row['candidates']]
        metrics=read(folder/'metrics.json');old=read(control/task/'metrics.json')
        report[task]=dict(requested=len(candidates),beta_cdr3_valid=sum(c['valid'] for c in candidates),
            alpha_decode_valid=sum(c['alpha_status']=='ok' for c in candidates),
            alpha_cdr3_valid=sum(c['alpha_cdr3_valid'] for c in candidates),
            pair_decode_valid=sum(c['pair_decode_valid'] for c in candidates),
            pair_cdr3_valid=sum(c['pair_cdr3_valid'] for c in candidates),
            alpha_anarci_types=dict(Counter(str(c['alpha_anarci_type']) for c in candidates)),
            short_beta=sum(len(c['chains'][0])<60 for c in candidates),
            short_alpha=sum(len(c['chains'][1])<60 for c in candidates),
            per_target={row['pmhc']:dict(beta_valid=row['n_valid'],
                alpha_valid=sum(c['alpha_cdr3_valid'] for c in row['candidates']),
                pair_valid=sum(c['pair_cdr3_valid'] for c in row['candidates'])) for row in rows},
            views={view:dict(alpha_placeholder=old['summary'][view],joint_generation=metrics['summary'][view])
                for view in metrics['summary'] if view in ('held20','benchmark14','paper_sparse13','historical_bioseq_unseen_common')},
            control_metrics=str(control/task/'metrics.json'),control_metrics_sha256=sha(control/task/'metrics.json'))
    write(out/'comparison.json',report)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source-run',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--phase',choices=('check','generate','verify'),required=True)
    args=ap.parse_args();source=args.source_run;out=args.output
    assert source.is_absolute() and out.is_absolute() and out!=source
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    binding=manifest(source)
    if not out.exists():
        assert args.phase=='check';out.mkdir(parents=True,exist_ok=False);write(out/'manifest.json',binding)
    else:assert read(out/'manifest.json')==binding, 'Code/data/old artifacts changed since the check'
    write(out/(args.phase+'_status.json'),dict(status='running',pid=os.getpid(),started_utc=now()))
    try:
        globals()[args.phase](source,out,binding)
        write(out/(args.phase+'_status.json'),dict(status='success',finished_utc=now()))
    except BaseException as error:
        write(out/(args.phase+'_status.json'),dict(status='failed',error=repr(error),traceback=traceback.format_exc(),finished_utc=now()))
        raise


if __name__=='__main__':
    main()
