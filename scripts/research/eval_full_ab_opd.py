"""After the epoch, run in pllm: python -m scripts.research.eval_full_ab_opd --run /absolute/run.

Score the original parent and final checkpoint on identical parent-generated corruptions.
The paired 512-record panel uses the frozen order and seed from earlier OPD comparisons.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from dllm.pipelines.immune_llada.data.records import BioSeqRecord
from scripts.research.bert_mlm_data import IndexedPreparedDataset, sha, write_json
from scripts.research.gdpa1_reference import DATA
from scripts.research.opd_edit_gate import edit_log_odds
from scripts.research.prepare_full_ab_opd import receptor_key, REFERENCE
from scripts.research.train_bert_onestep_opd import AMINO_ACIDS, OPDRecipe, load_student_and_data_tools, one_step_state, visible_correct_mask
from scripts.research.train_full_ab_opd import antibody_view


def correction_panel(parent, final, collator, records, seed):
    return score_correction_models(parent, {'parent':parent, 'final':final}, collator, records, seed)


def edit_average_precision(labels, scores):
    """Accumulate precision by distinct score thresholds, including ties together."""
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite edit scores')
    if not labels.any():
        return None
    order=np.argsort(-scores,kind='stable')
    ends=np.r_[np.flatnonzero(np.diff(scores[order])),len(scores)-1]
    tp=np.cumsum(labels[order],dtype=np.int64)[ends]
    return float(np.diff(np.r_[0,tp]) @ (tp/(ends+1)) / tp[-1])


@torch.inference_mode()
def score_correction_models(parent, models, collator, records, seed, *, paired_reference=None, paired_comparisons=(),
                            score_edit_ranking=False):
    names=('mask','error','visible_correct')
    rows={k:{n:[] for n in names} for k in models}
    ranked={k:[] for k in models}
    alternative_correct={k:0 for k in models}
    edit_labels=[]
    device=next(parent.parameters()).device
    aa=torch.tensor(parent.tokenizer.encode_residues(AMINO_ACIDS),device=device)
    gen=torch.Generator(device=device).manual_seed(seed)
    for start in range(0,len(records),16):
        recs=antibody_view([records[i] for i in range(start,min(start+16,len(records)))])
        state,clean,mask,errors=one_step_state(parent,collator(recs),aa,gen,.25,.5)
        visible=visible_correct_mask(state,clean,aa)
        if score_edit_ranking:
            sites=visible|errors
            observed=state['input_ids'][sites][:,None].eq(aa)
            edit_labels.append(errors[sites].cpu().numpy())
        for model_name,model in models.items():
            z=model.denoise(**model.feature_args(state))[0].float()
            if score_edit_ranking:
                residue_logits=z[sites].index_select(-1,aa)
                odds=edit_log_odds(residue_logits,observed)
                ranked[model_name].append(odds.cpu().numpy())
                alt=residue_logits[errors[sites]].masked_fill(observed[errors[sites]],-torch.inf)
                alternative_correct[model_name]+=int((aa[alt.argmax(-1)]==clean[errors]).sum())
            losses=F.cross_entropy(z.flatten(0,1),clean.flatten(),reduction='none').view_as(clean)
            correct=z.argmax(-1).eq(clean)
            for name,group in zip(names,(mask,errors,visible)):
                values=torch.stack([group.sum(1),(correct&group).sum(1),losses.masked_fill(~group,0).sum(1)],1)
                rows[model_name][name].extend(values.double().cpu().tolist())
    scores={}
    for k,groups in rows.items():
        scores[k]={}
        for n,records_in_group in groups.items():
            count,correct,loss=np.asarray(records_in_group).sum(0)
            scores[k][n]=dict(sites=int(count),correct=int(correct),accuracy=correct/count if count else None,
                              nll=loss/count if count else None)
        counted=sum(v['sites'] for v in scores[k].values())
        scores[k]['overall_accuracy']=sum(v['correct'] for v in scores[k].values())/counted if counted else None
    result=dict(seed=seed,records=len(records),scores=scores)
    if score_edit_ranking:
        labels=np.concatenate(edit_labels)
        result['edit_ranking']=dict(visible_sites=len(labels),errors=int(labels.sum()),
                                   prevalence=float(labels.mean()),average_precision={
            k:edit_average_precision(labels,np.concatenate(v)) for k,v in ranked.items()})
        result['replacement_on_known_errors']=dict(sites=int(labels.sum()),correct=alternative_correct)
    comparisons=list(paired_comparisons)
    if paired_reference is not None:
        comparisons.extend((k,paired_reference) for k in models if k!=paired_reference)
    intervals={}
    for candidate,reference in dict.fromkeys(comparisons):
        # Resample whole records, keeping each input and all its positions paired across models.
        baseline=rows[reference]
        counts=np.stack([np.asarray(baseline[n])[:,0] for n in names],axis=1)
        counts=np.column_stack((counts,counts.sum(1)))
        diffs=np.stack([np.asarray(rows[candidate][n])[:,1]-np.asarray(baseline[n])[:,1] for n in names],axis=1)
        diffs=np.column_stack((diffs,diffs.sum(1)))
        rng=np.random.default_rng(seed)
        draws=[]
        for _ in range(1000):
            idx=rng.integers(0,len(records),size=len(records))
            num,den=diffs[idx].sum(0),counts[idx].sum(0)
            draws.append(np.divide(num,den,out=np.full(den.shape,np.nan),where=den>0))
        limits=np.nanquantile(draws,[.025,.975],axis=0).T
        intervals.setdefault(reference,{})[candidate]=dict(zip((*names,'overall_accuracy'),limits.tolist()))
    if paired_reference is not None:
        result['paired_accuracy_delta_95ci']=dict(reference=paired_reference,resamples=1000,intervals=intervals.get(paired_reference,{}))
    if paired_comparisons:
        result['paired_comparisons_95ci']=intervals
    return result


def write_report(out, state):
    lines=['# BERT 完整抗体集 OPD 终评','',
           f"全参数微调覆盖 {state['records_seen']:,} 条训练记录，AdamW 共更新 {state['optimizer_updates']:,} 次。"
           f"比较原始 BERT 与[最终断点]({state['checkpoint']})。",'',
           '| 留出集 | 位置 | 位点数 | 父模型 Top-1 | 微调后 Top-1 | 变化（百分点） | 父模型 NLL | 微调后 NLL |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for name, panel in [('correction_512','固定配对'),('correction_full_valid','完整验证集')]:
        result=json.loads((out/(name+'.json')).read_text())
        p,f=(result['scores'][k] for k in ('parent','final'))
        cohort=f"{panel}（{result['records']:,} 条）"
        for key,label in [('mask','仍为 mask'),('error','可见错填'),('visible_correct','原本正确的可见位')]:
            before,after=p[key],f[key]
            lines.append(f"| {cohort} | {label} | {before['sites']:,} | {before['accuracy']:.2%} | "
                         f"{after['accuracy']:.2%} | {100*(after['accuracy']-before['accuracy']):+.2f} | "
                         f"{before['nll']:.4f} | {after['nll']:.4f} |")
        delta=100*(f['overall_accuracy']-p['overall_accuracy'])
        sites=sum(p[k]['sites'] for k in ('mask','error','visible_correct'))
        lines.append(f"| {cohort} | 全部计分位点 | {sites:,} | {p['overall_accuracy']:.2%} | "
                     f"{f['overall_accuracy']:.2%} | {delta:+.2f} | — | — |")
    lines+=['','## GDPa1 常规五折','',
            '每项先取五折 Spearman 算术均值，最后四项等权。','',
            '| 属性 | 父模型 | 微调后 | 变化 |','|---|---:|---:|---:|']
    scores=json.loads((out/'gdpa1.json').read_text())
    for key,label in [('AC-SINS_pH7.4','AC-SINS pH 7.4'),('HIC','HIC'),('PR_CHO','PR_CHO'),
                      ('Titer','Titer'),('gdpa1_paper_main4','四项均值')]:
        before,after=(scores[k][key] for k in ('parent','final'))
        lines.append(f'| {label} | {before:.4f} | {after:.4f} | {after-before:+.4f} |')
    for label,file in [('固定 512 对','correction_512.json'),('完整验证集','correction_full_valid.json'),
                       ('GDPa1 评分明细','gdpa1.json')]:
        lines+=['',f'[{label}]({out/file})']
    pending=out/'RESULTS.md.tmp'
    pending.write_text('\n'.join(lines)+'\n')
    pending.replace(out/'RESULTS.md')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--benchmark-run',type=Path,
                        help='Use this full run’s frozen dataset and corruption generator for matched questions')
    args=parser.parse_args()
    run=args.run.resolve()
    plan=json.loads((run/'plan.json').read_text())
    if plan.get('epochs') != 1:
        raise ValueError('Full-epoch evaluation requires a complete pass over the source training split')
    state=json.loads((run/'training_complete.json').read_text())
    ckpt=Path(state['checkpoint'])
    final_state=json.loads((ckpt/'state.json').read_text())
    if (state['records_seen']!=plan['records'] or state['batch_cursor']!=plan['total_batches']
            or state['optimizer_updates']<1 or state['plan_hash']!=final_state['plan_hash']
            or any(state[k]!=final_state[k] for k in ('records_seen','batch_cursor','optimizer_updates'))):
        raise RuntimeError('Final checkpoint does not certify a completed epoch')
    out=run/'final_eval'
    out.mkdir(exist_ok=True)
    benchmark=args.benchmark_run.resolve() if args.benchmark_run else run
    bench_plan=json.loads((benchmark/'plan.json').read_text())
    data=benchmark/'data'
    generator_path=Path(bench_plan['parent'])
    audit=json.loads((data/'audit.json').read_text())
    for path,digest in [(data/'index.json',plan['index_sha256']),
                        (data/'heldout_512.json',audit['heldout_sha256']), (DATA,audit['gdpa1_sha256']),
                        (Path(plan['parent'])/'model.safetensors',plan['parent_sha256']),
                        (generator_path/'model.safetensors',bench_plan['parent_sha256'])]:
        if sha(path)!=digest:
            raise RuntimeError(f'Frozen input changed: {path}')
    device=torch.device('cuda')
    parent,collator,_,_=load_student_and_data_tools(Path(plan['parent']),OPDRecipe(),device)
    final,_,_,_=load_student_and_data_tools(ckpt,OPDRecipe(),device)
    parent.eval().requires_grad_(False)
    final.eval().requires_grad_(False)
    generator=parent
    if generator_path.resolve()!=Path(plan['parent']).resolve():
        generator=load_student_and_data_tools(generator_path,OPDRecipe(),device)[0].eval().requires_grad_(False)
    def paired_panel(records,seed):
        result=score_correction_models(generator,{'parent':parent,'final':final},collator,records,seed)
        result['corruption_parent']=str(generator_path)
        return result
    raw=json.loads((data/'heldout_512.json').read_text())
    expected=json.loads(REFERENCE.read_text())
    assert [receptor_key(r['chain_roles'],r['chains']) for r in raw]==expected['fresh_hashes']
    pairs=[BioSeqRecord.from_prepared_dict(r) for r in raw]
    if not (out/'correction_512.json').exists():
        write_json(out/'status.json',dict(stage='correction_512',started=time.time()))
        result=paired_panel(pairs,20261231)
        historical=expected['metrics']['fresh']['parent']
        if generator is parent:
            result['previous_parent']=historical
        for name in ['mask','error','visible_correct']:
            if result['scores']['parent'][name]['sites']!=historical[name]['sites']:
                raise ValueError('Fixed evaluation corruption does not match the historical panel')
        write_json(out/'correction_512.json',result)
    if not (out/'correction_full_valid.json').exists():
        write_json(out/'status.json',dict(stage='correction_full_valid',started=time.time()))
        full=IndexedPreparedDataset(data/'index.json',split='valid')
        write_json(out/'correction_full_valid.json',paired_panel(full,20261233))
    del generator,parent,final
    torch.cuda.empty_cache()
    gdp=out/'gdpa1.json'
    if not gdp.exists():
        write_json(out/'status.json',dict(stage='gdpa1',started=time.time()))
        temporary=out/'gdpa1.pending.json'
        with (out/'gdpa1.log').open('a') as log:
            subprocess.run([sys.executable,'-Bu','-m','scripts.research.eval_ab_opd_multi',
                            '--ckpt','parent='+plan['parent'],'--ckpt','final='+str(ckpt),'--out',str(temporary)],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        if set(json.loads(temporary.read_text()))!={'parent','final'}:
            raise RuntimeError('Missing downstream comparison')
        temporary.replace(gdp)
    write_report(out,state)
    write_json(out/'complete.json',dict(checkpoint=str(ckpt),records_seen=state['records_seen'],
               optimizer_updates=state['optimizer_updates'],artifacts=['correction_512.json','correction_full_valid.json','gdpa1.json','RESULTS.md']))
    write_json(out/'status.json',dict(stage='complete',finished=time.time()))


if __name__=='__main__':
    main()
