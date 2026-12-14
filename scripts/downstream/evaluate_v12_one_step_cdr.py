"""After activating pllm, run with protenix_abtcr/bin/python -B this_file.

Full Kong/SAb23H2 one-step evaluation; reuse frozen CADD inputs and seeds.
No training or remote jobs. Writes an independent, resumable evaluation run.
"""
import json
import sys
from pathlib import Path
import statistics
ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
from scripts.downstream import evaluate_v12_generation_benchmark as b
from downstream.v12_diffusion_eval import load
RUN = ROOT/'output/downstream_generation/v12_diffusion18000_one_step_cdr_20261119'
OLD = ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    b.verify(OLD)
    reader = b.reader()
    data, hashes = {}, {}
    for task in ('kong', 'sab23'):
        data[task], files = reader.records(task)
        hashes.update(files)
        assert all('antigen' not in r for r in data[task])
    plan = dict(checkpoint=str(b.SNAPSHOT), checkpoint_sha256=b.EXPECTED_SHA,
        steps=1, tasks=list(data), modes=list(b.MODES), decoders=['argmax','stochastic'],
        seeds='identical to frozen CADD64 batches', precision='Kong bf16; SAb23H2 fp32',
        source_sha256={str(p):b.sha(p) for p in [Path(__file__),Path(b.__file__),b.CDR_READER]},
        data_sha256=hashes, baseline_plan_sha256=b.sha(OLD/'plan.json'),
        note='One forward pass at t=1. Continuous on injects initial noise; no later refinement. Argmax replaces categorical proposals only.')
    if (RUN/'plan.json').exists():
        assert b.read(RUN/'plan.json') == plan
    else:
        b.write(RUN/'plan.json',plan)
    model, identity = load(b.SNAPSHOT)
    b.write(RUN/'model_identity.json',identity)
    artifacts = {}
    for task, rows in data.items():
        for mode in b.MODES:
            for decoder in plan['decoders']:
                out = RUN/mode/decoder/task
                out.mkdir(parents=True, exist_ok=True)
                predictions=[]
                batches=list(b.units(task, rows))
                for index,(name, batch, seed) in enumerate(batches):
                    path=out/'batches'/f'{name}.json'
                    if path.exists():
                        saved=b.read(path)
                        assert saved['plan_sha256']==b.sha(RUN/'plan.json')
                        pred=saved['records']
                    else:
                        features, scope, refs=b.input_cdr(model,batch)
                        ids=b.infer(model,features,scope,mode,seed,fp32=task=='sab23',greedy=decoder=='argmax',steps=1)
                        pred=[]
                        for j,(row,ref) in enumerate(zip(batch,refs)):
                            seq=''.join(model.tokenizer.token(t) for t in ids[j,scope[j]].tolist())
                            assert len(seq)==len(ref) and set(seq)<=set('ACDEFGHIKLMNPQRSTVWY')
                            pred.append(dict(mode=row['mode'],fold=row['fold'],row=row['row'],key=row['key'],reference=ref,sequence=seq,batch_seed=seed))
                        b.write(path,dict(plan_sha256=b.sha(RUN/'plan.json'),records=pred))
                    predictions.extend(pred)
                    b.write(RUN/'status.json',dict(status='running',task=task,mode=mode,decoder=decoder,batches_completed=index+1,batches_total=len(batches),updated_utc=b.now()))
                assert len(predictions)==len(rows)
                truth={(r['mode'],r['fold'],r['row']):r for r in rows}
                assert len({(p['mode'],p['fold'],p['row']) for p in predictions})==len(rows)
                values={}
                for p in predictions:
                    row=truth[p['mode'],p['fold'],p['row']]
                    ref=''.join(row['gold_'+k][i] for k in ('h','l') for i in row['mask_'+k])
                    assert ref==p['reference'] and row['key']==p['key']
                    values[p['mode'],p['fold'],p['row']]=sum(x==y for x,y in zip(ref,p['sequence']))/len(ref)
                metrics={}
                for cdr in reader.MODES[task]:
                    vals=[v for (m,f,r),v in values.items() if m==cdr]
                    folds=[statistics.mean(v for (m,f,r),v in values.items() if m==cdr and f==fold)*100 for fold in sorted({f for m,f,r in values if m==cdr})]
                    metrics[cdr]=dict(airgen_aar_percent=statistics.mean(folds) if task=='kong' else round(statistics.mean(vals),4)*100,n_sequences=len(vals),fold_means=folds)
                (out/'predictions.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in predictions))
                b.write(out/'metrics.json',dict(modes=metrics,steps=1,decoder=decoder,continuous=mode,checkpoint_step=18000,checkpoint_sha256=b.EXPECTED_SHA,plan_sha256=b.sha(RUN/'plan.json')))
                for filename in ('metrics.json','predictions.jsonl'):
                    artifacts[str(out/filename)]=b.sha(out/filename)
                print(task,mode,decoder,json.dumps(metrics),flush=True)
    for group in ('source_sha256','data_sha256'):
        for path,expected in plan[group].items():
            assert b.sha(path)==expected
    assert b.sha(b.SNAPSHOT/'model.safetensors')==b.EXPECTED_SHA
    b.write(RUN/'FINAL_VERIFIED.json',dict(status='passed',completed_utc=b.now(),checks=['original IDs and reference positions','full coverage','prediction vocabulary and lengths','independent reference-based AAR recomputation','frozen sources/data/checkpoint'],artifacts=artifacts,plan_sha256=b.sha(RUN/'plan.json')))
    b.write(RUN/'status.json',dict(status='success',updated_utc=b.now()))

if __name__=='__main__':
    main()
