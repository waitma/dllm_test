"""Audit completed V12 benchmark artifacts against original data, without sampling.

Activate pllm; protenix_abtcr/bin/python -B THIS_FILE --run ABS.
Incomplete tasks are reported as pending; FINAL_VERIFIED requires all tasks.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, pstdev
import sys

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as runner


def close(a, b, tolerance=1e-10):
    assert a is not None and b is not None and abs(a-b) < tolerance, (a,b)


def candidate(raw, vocabulary):
    ids = raw['raw_token_ids']
    eos = vocabulary.index('<eos>')
    assert raw['eos_found'] == (eos in ids)
    prefix = ids[:ids.index(eos)] if eos in ids else ids
    decoded = ''.join(vocabulary[t] for t in prefix)
    valid = bool(decoded) and set(decoded) <= set('ACDEFGHIKLMNPQRSTVWY')
    assert raw['canonical'] == valid
    return decoded if valid else ''


def audit_cdr(rows, predictions, metrics, task):
    refs = {(r['mode'],r['fold'],r['row']):r for r in rows}
    assert len(predictions)==len(refs)
    observed = [(r['mode'],r['fold'],r['row']) for r in predictions]
    assert len(set(observed))==len(observed) and set(observed)==set(refs)
    folds = defaultdict(lambda:defaultdict(list))
    for p in predictions:
        r = refs[(p['mode'],p['fold'],p['row'])]
        assert p['key']==r['key'] and p['mask_h']==r['mask_h'] and p['mask_l']==r['mask_l']
        reference = ''.join(r['gold_h'][i] for i in r['mask_h']) + ''.join(r['gold_l'][i] for i in r['mask_l'])
        assert p['reference']==reference and len(p['sequence'])==len(reference)
        assert set(p['sequence']) <= set('ACDEFGHIKLMNPQRSTVWY')
        value = sum(a==b for a,b in zip(reference,p['sequence']))/len(reference)
        close(value,p['aar'])
        folds[p['mode']][p['fold']].append(value)
    for name, groups in folds.items():
        values = [v for fold in groups.values() for v in fold]
        fold_scores = [mean(groups[k])*100 for k in sorted(groups)]
        m = metrics['modes'][name]
        assert m['n_sequences']==len(values)
        close(mean(values)*100,m['mean_sequence_aar_percent'])
        if task=='kong':
            close(mean(fold_scores),m['airgen_aar_percent'])
            close(pstdev(fold_scores),m['airgen_sd'])
        else:
            close(round(mean(values),4)*100,m['airgen_aar_percent'])
            close(round(pstdev(values),4)*100,m['airgen_sd'])
    return dict(original_reference_and_position_checks=True, independent_aar_aggregation=True, attempts=len(predictions))


def audit_pairing(rows, predictions, metrics, out, vocabulary):
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    assert len(rows)==500 and len(predictions)==metrics['total_pairs']==4000
    assert [(r['row_index'],r['variant_idx']) for r in predictions]==[(i,v) for i in range(500) for v in range(8)]
    groups=defaultdict(list)
    lengths=[]
    early=0
    for p in predictions:
        row=rows[p['row_index']]
        heavy, ref=row['h_sequence'].replace('-',''),row['l_sequence'].replace('-','')
        assert p['h_sequence']==heavy and p['raw_l_sequence']==ref
        raw=p['raw']
        assert candidate(raw,vocabulary)==p['gen_l_sequence']==raw['sequence']
        ids=raw['raw_token_ids']
        assert len(ids)==135 and ids[len(ref)]==vocabulary.index('<eos>')
        assert all(t==vocabulary.index('<mask>') for t in ids[len(ref)+1:])
        early+=ids.index(vocabulary.index('<eos>')) < len(ref)
        lengths.append(len(p['gen_l_sequence']))
        groups[heavy].append(p['gen_l_sequence'])
    details=metrics['detailed_results']
    assert len(details)==4000 and [d['index'] for d in details]==list(range(4000))
    assert [d['gen_length'] for d in details]==lengths
    for key,field in [('gen_valid_rate','gen_valid'),('overall_chain_match_rate','chain_match')]:
        close(sum(bool(d[field]) for d in details)/4000,metrics[key])
    close(mean(independent_diversity(g) for g in groups.values()),metrics['diversity_mean'])
    scores=runner.read(out/'immunomatch_scores.json')
    for column,key in [('gen_l_sequence','gen_immunomatch_mean'),('raw_l_sequence','ref_immunomatch_mean')]:
        assert len(scores[column])==4000 and all(math.isfinite(v) and 0<=v<=1 for v in scores[column])
        close(mean(scores[column]),metrics[key])
    return dict(attempts=4000,original_rows_and_all_variants=True,raw_tokens_and_known_eos=True,early_eos=early,independent_aggregation=True,immunomatch='Original model predictions retained; aggregation independently checked, no surrogate scorer')


def audit_tcr(rows,predictions,metrics,vocabulary):
    from downstream.v7_tcr_scoring import score_saved_candidates
    from downstream.benchmark.tcr_generation_bench.scoring import extract_cdr3b_anarci,is_valid_cdr3b
    entries={r['key']:{k:v for k,v in r.items() if k!='key'} for r in rows}
    assert [p['pmhc'] for p in predictions]==list(entries)
    designs,greedy={},{}
    for p in predictions:
        raw=p['candidates']+[p['greedy_raw']]
        assert len(raw)==101 and [c['candidate_index'] for c in raw]==list(range(101))
        full=[candidate(c,vocabulary) for c in raw]
        assert full==[c['full_sequence'] for c in raw]
        extracted=extract_cdr3b_anarci([s if c['eos_found'] else '' for s,c in zip(full,raw)])
        expected=[s if s and is_valid_cdr3b(s) else '' for s in extracted]
        assert expected==[c['sequence'] for c in raw]
        assert expected[:100]==p['sequences'] and expected[100]==p['greedy']
        assert p['n_requested']==100 and p['n_valid']==sum(bool(s) for s in expected[:100])
        designs[p['pmhc']],greedy[p['pmhc']]=expected[:100],expected[100]
    recomputed=score_saved_candidates(designs,greedy,entries)
    for key in ('summary','per_pmhc','view_members','metric_availability','evaluation_semantics'):
        assert recomputed[key]==metrics[key], 'TCR rescore mismatch: '+key
    return dict(attempts=len(rows)*101,original_targets=True,all_candidates_and_failures_retained=True,raw_token_decoding=True,independent_anarci_extraction_and_original_rescore=True)


def audit_chimera(rows,predictions,metrics):
    from downstream.benchmark.ab_antigen.chimera_h3 import score
    assert len(predictions)==len(rows)==292
    refs={r['complex_id']:r for r in rows}
    per={p['complex_id']:p for p in metrics['per_complex']}
    aar,caar=[],[]
    for p in predictions:
        r=refs[p['complex_id']]
        assert p['candidate']==0 and p['status']=='ok'
        seq=p['pred_sequence']
        assert len(seq)==len(r['native_h3']) and set(seq)<=set('ACDEFGHIKLMNPQRSTVWY')
        hits=[a==b for a,b in zip(seq,r['native_h3'])]
        a=mean(hits)
        c=mean(hits[i] for i in r['h3_contact_indices']) if r['h3_contact_indices'] else 0.
        close(a,per[p['complex_id']]['best_aar'])
        close(c,per[p['complex_id']]['best_caar'])
        aar.append(a);caar.append(c)
    recomputed=score(rows,predictions,candidates=1)
    assert recomputed['summary']==metrics['summary'] and recomputed['per_complex']==metrics['per_complex']
    return dict(attempts=292,original_test_ids=True,independent_positionwise_aar_caar=True,official_rescore=True,empty_contact_count=sum(not r['h3_contact_indices'] for r in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    run=args.run.resolve()
    plan=runner.verify(run)
    data,_=runner.datasets()
    vocabulary=runner.read(run/'checkpoint/vocabulary.json')
    report=dict(status='pending',verified={},pending=[],verifier_sha256=runner.sha(__file__),plan_sha256=runner.sha(run/'plan.json'),updated_utc=runner.now())
    for task in runner.TASKS:
        for mode in runner.MODES:
            out=run/mode/task
            if not (out/'verification.json').exists():
                report['pending'].append(mode+'/'+task)
                continue
            local=runner.read(out/'verification.json')
            assert local['status']=='passed'
            assert runner.sha(out/'predictions.jsonl')==local['predictions_sha256']
            assert runner.sha(out/'metrics.json')==local['metrics_sha256']
            predictions=[json.loads(line) for line in (out/'predictions.jsonl').read_text().splitlines()]
            metrics=runner.read(out/'metrics.json')
            assert metrics['checkpoint_sha256']==plan['checkpoint_sha256']
            assert metrics['plan_sha256']==runner.sha(run/'plan.json')
            if task in ('kong','sab23'):
                receipt=audit_cdr(data[task],predictions,metrics,task)
            elif task=='pairing':
                receipt=audit_pairing(data[task],predictions,metrics,out,vocabulary)
            elif task.startswith('tcr-'):
                receipt=audit_tcr(data[task],predictions,metrics,vocabulary)
            else:
                receipt=audit_chimera(data[task],predictions,metrics)
            report['verified'][mode+'/'+task]=dict(receipt,predictions_sha256=local['predictions_sha256'],metrics_sha256=local['metrics_sha256'])
            print('VERIFIED',mode,task,flush=True)
    if not report['pending']:
        complete=runner.read(run/'COMPLETE.json')
        assert complete['status']=='success'
        for name,digest in complete['artifacts'].items():
            assert runner.sha(run/name)==digest
        report['status']='passed'
        report['complete_sha256']=runner.sha(run/'COMPLETE.json')
        runner.write(run/'FINAL_VERIFIED.json',report)
    runner.write(run/'independent_verification.json',report)
    print(report['status'], 'pending=',len(report['pending']),flush=True)


if __name__=='__main__':
    main()
