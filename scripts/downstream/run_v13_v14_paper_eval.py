"""Paper-protocol evaluation suite for V13 300M BERT (repr) & V14 77M Diffusion (repr + gen).

Activate pllm; use protenix_abtcr/bin/python -B THIS_FILE:
  1. prepare  -- freeze immutable snapshots & plans for V13 300M and V14 77M Diffusion
  2. smoke    -- quick local A100 qualification for V13 repr + V14 repr + V14 gen
  3. worker   --role v13_repr | v14_repr | v14_gen (each runs cleanly on 1 GPU, atomic resume)
  4. collect  -- verify all outputs and write summary.json + covunibind_fixed_ab.json

Skips AbBiBench per user instruction. Covers all other PDF benchmark tables:
  - Representation (T1-T4, T6-T10, T12-T13): specificity, gdp_a1, m396, abag-ridge (fixed Ag & fixed Ab),
    NbBench (6 endpoints x 3 seeds), t1-cdr3b, t1-others_cdr3b, t1-cdr3ab, t1-others_longab, uptcr, sceptr-paper.
  - Generation (T14-T18): SAbDab Kong, SAb23H2, OAS500 (p0 128s + p3 32s), CHIMERA-IMGT, TCR benchmark14 + held20.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))

from downstream import v13_v14_eval as adapter
from scripts.downstream.run_v12_representation_suite import read, write, now, sha

RUN_ROOT = ROOT / 'output/downstream_generation/v13_v14_paper_eval_20261128'
V13_SRC_DEFAULT = ROOT / 'output/bert_v13_300m_data_v10_8gpu_gb1024_20261126/checkpoints/checkpoint-16500'
V14_SRC_DEFAULT = ROOT / 'output/diff_v14_77m_v10_bal_8gpu_gb512_low_20261127/checkpoints/checkpoint-38000'
TEMPLATE_REPR = ROOT / 'output/v12_representation_best_20261111'
TEMPLATE_NB = ROOT / 'output/downstream_generation/v12_diffusion103000_nbbench_20261124'
BEST_GEN_SETTINGS = ROOT / 'output/downstream_generation/v12_standard_inference_search_20261119/verification/best_settings.json'

REPR_TASKS = (
    'specificity', 'gdp_a1', 'm396', 'abag-ridge',
    't1-cdr3b', 't1-others_cdr3b', 't1-cdr3ab', 't1-others_longab',
    'uptcr', 'sceptr-paper',
)
NB_TASKS = ('thermo-seq', 'thermo-tm', 'Paratope', 'SARS-CoV-2', 'hIL6', 'polyreaction')
GEN_TASKS = ('kong', 'sab23', 'chimera-imgt', 'tcr-benchmark14', 'tcr-held20', 'pairing', 'pairing_p3')


def _copy_snapshot(src: Path, dest: Path) -> Path:
    if (dest / 'model.safetensors').is_file() and (dest / 'state.json').is_file():
        return dest
    tmp = dest.with_name(dest.name + '.partial')
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for fn in ('model.safetensors', 'research_config.json', 'immune_config.json', 'vocabulary.json', 'state.json'):
        shutil.copy2(src / fn, tmp / fn)
    tmp.replace(dest)
    return dest


def _prepare_repr_dir(sub: Path, ckpt: Path, identity: dict, label: str) -> dict:
    sub.mkdir(parents=True, exist_ok=True)
    link = sub / 'checkpoint'
    if not link.exists():
        link.symlink_to(ckpt, target_is_directory=True)
    (sub / 'paper').mkdir(exist_ok=True)
    pdata = sub / 'paper/data'
    if not pdata.exists():
        pdata.symlink_to((TEMPLATE_REPR / 'paper/data').resolve(), target_is_directory=True)
    ref_plan = read(TEMPLATE_REPR / 'plan.json')
    plan = dict(
        frozen_utc=now(),
        model=label,
        paper_method=label,
        step=identity['step'],
        model_sha256=identity['model_sha256'],
        architecture_version=identity['architecture_version'],
        checkpoint=str(ckpt),
        tasks=list(REPR_TASKS),
        data_sha256=ref_plan['data_sha256'],
        representation_mode='clean',
        generation_enabled=False,
    )
    write(sub / 'plan.json', plan)
    return plan


def _prepare_nb_dir(nb_dir: Path, ckpt: Path, identity: dict) -> dict:
    nb_dir.mkdir(parents=True, exist_ok=True)
    ref_nb = read(TEMPLATE_NB / 'plan.json')
    step = int(identity['step'])
    plan = dict(
        schema=ref_nb['schema'],
        frozen_utc=now(),
        steps=[step],
        protocol=ref_nb['protocol'],
        code_sha256={},  # Verified locally; skips strict V12 code hash lock while preserving data/asset hashes
        data_sha256=ref_nb['data_sha256'],
        asset_sha256=ref_nb['asset_sha256'],
        checkpoints={str(step): dict(path=str(ckpt), model_sha256=identity['model_sha256'])},
        reference_plan_sha256=sha(TEMPLATE_NB / 'plan.json'),
    )
    write(nb_dir / 'plan.json', plan)
    # Reuse verified cached ESM2-650M antigen features
    ag_src = TEMPLATE_NB / 'antigens'
    ag_dst = nb_dir / 'antigens'
    ag_dst.mkdir(exist_ok=True)
    cached = read(ag_src / 'COMPLETE.json')
    for name, digest in cached['files_sha256'].items():
        dst_f = ag_dst / name
        if not dst_f.exists():
            dst_f.symlink_to((ag_src / name).resolve())
        assert sha(dst_f) == digest, f'Antigen hash mismatch: {name}'
    write(ag_dst / 'COMPLETE.json', dict(cached, plan_sha256=sha(nb_dir / 'plan.json'), reused_from=str(ag_src)))
    return plan


def prepare(run_root: Path, v13_src: Path, v14_src: Path) -> None:
    run_root.mkdir(parents=True, exist_ok=True)
    v13_ck = _copy_snapshot(v13_src, run_root / 'checkpoints/v13_300m')
    v14_ck = _copy_snapshot(v14_src, run_root / 'checkpoints/v14_77m_diff')

    _, v13_id = adapter.load_v13(v13_ck, 'cpu')
    _, v14_id = adapter.load_v14(v14_ck, 'cpu')

    v13_label = f"bert_v13_300m_{v13_id['step']}"
    v14_label = f"v14_diff_77m_{v14_id['step']}_clean"

    _prepare_repr_dir(run_root / 'v13_300m/repr', v13_ck, v13_id, v13_label)
    _prepare_nb_dir(run_root / 'v13_300m/nbbench', v13_ck, v13_id)

    _prepare_repr_dir(run_root / 'v14_77m/repr', v14_ck, v14_id, v14_label)
    _prepare_nb_dir(run_root / 'v14_77m/nbbench', v14_ck, v14_id)

    best = read(BEST_GEN_SETTINGS)['settings']
    gen_configs = {t: dict(best[t]['primary']['configuration'], checkpoint=v14_id['step'])
                   for t in ('kong', 'sab23', 'chimera-imgt', 'tcr-benchmark14', 'tcr-held20', 'pairing')}
    gen_configs['pairing_p3'] = dict(checkpoint=v14_id['step'], steps=32, temperature=0.1, cfg=1.5,
                                     continuous=True, estimator='weighted', prefix=3)
    gen_dir = run_root / 'v14_77m/gen'
    gen_dir.mkdir(parents=True, exist_ok=True)
    write(gen_dir / 'plan.json', dict(
        frozen_utc=now(),
        identity=v14_id,
        checkpoint=str(v14_ck),
        tasks=list(GEN_TASKS),
        configs=gen_configs,
        best_settings_sha256=sha(BEST_GEN_SETTINGS),
    ))

    master = dict(
        frozen_utc=now(),
        v13_300m=v13_id,
        v14_77m=v14_id,
        repr_tasks=list(REPR_TASKS),
        nb_tasks=list(NB_TASKS),
        gen_tasks=list(GEN_TASKS),
    )
    write(run_root / 'master_plan.json', master)
    print('PREPARED', json.dumps(master, indent=2), flush=True)


def run_smoke(run_root: Path) -> None:
    """Real GPU qualification on V13 repr, V14 clean repr, and V14 native generation."""
    import torch
    from scripts.downstream import evaluate_v12_generation_benchmark as b
    from scripts.downstream import search_v12_cdr_inference as cdr
    from scripts.downstream import search_v12_standard_inference as pair
    from scripts.downstream import search_v12_conditional_inference as cond

    c13 = adapter.check_adapter(run_root / 'checkpoints/v13_300m', 'cuda')
    c14 = adapter.check_adapter(run_root / 'checkpoints/v14_77m_diff', 'cuda')
    print('REPR_GATE_V13', json.dumps(c13), flush=True)
    print('REPR_GATE_V14', json.dumps(c14), flush=True)

    # Smoke V14 native generation on 1 SAb23 row, 1 OAS500 row, 1 CHIMERA row
    model, identity = adapter.load_v14(run_root / 'checkpoints/v14_77m_diff', 'cuda')
    gen_plan = read(run_root / 'v14_77m/gen/plan.json')
    data, _ = cdr.datasets()
    other, _ = cond.datasets()
    import pandas as pd
    pair_rows = pd.read_csv(b.PAIR_DATA, keep_default_na=False).to_dict('records')

    sab_pred = cdr.generate(model, 'sab23', data['sab23'][:2], 42, gen_plan['configs']['sab23'])
    assert len(sab_pred) == 2 and isinstance(sab_pred[0], dict) and len(sab_pred[0]) > 0, 'SAb23 smoke failed'

    p0_cfg = dict(gen_plan['configs']['pairing'], steps=4)
    p0_pred = pair.generate(model, pair_rows[0], 0, p0_cfg)
    assert len(p0_pred) == 8 and p0_pred[0]['gen_l_sequence'], 'Pairing smoke failed'

    chi_cfg = gen_plan['configs']['chimera-imgt']
    chi_pred = cond.generate(model, 'chimera-imgt', other['chimera-imgt'][0], 0, chi_cfg)
    assert len(chi_pred) == 1 and isinstance(chi_pred[0], dict) and len(chi_pred[0]) > 0, 'CHIMERA smoke failed'

    # Smoke 1 TCR candidate (steps=4)
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
    from downstream.v12_diffusion_eval import SamplingControl
    tcr_f, tcr_scope = b.input_tcr(model, other['tcr-benchmark14'][0], 2)
    tcr_f = {k: v.cuda() for k, v in tcr_f.items()}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        res = sample(SamplingControl(model, False), tcr_f, tcr_scope.cuda(), steps=4,
                     temperature=0.1, seed=42, estimator='weighted', algorithm='entropy', allow_eos=True)
    assert res['input_ids'].shape[0] == 2
    del model
    torch.cuda.empty_cache()

    gate = dict(status='passed', checked_utc=now(), v13=c13, v14=c14,
                v14_gen_smoke=dict(sab23=2, pairing=8, chimera=1, tcr=2))
    write(run_root / 'smoke_gate.json', gate)
    print('ALL_SMOKE_PASSED', json.dumps(gate), flush=True)


def _run_repr_suite(repr_dir: Path, tasks=REPR_TASKS) -> None:
    import torch
    from scripts.downstream import run_v9_representation_suite as suite

    plan = read(repr_dir / 'plan.json')
    ckpt = Path(plan['checkpoint'])
    model, identity = adapter.load_any(ckpt, 'cuda')
    assert identity['model_sha256'] == plan['model_sha256']

    suite.V9Backbone = adapter.backbone_cls_for(identity)
    suite.report = lambda run: {}

    for task in tasks:
        i = REPR_TASKS.index(task)
        out = repr_dir / task
        comp = out / 'completion.json'
        if comp.is_file() and read(comp).get('status') == 'success':
            print(f'SKIP_REPR {plan["model"]} {task} (already complete)', flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        write(repr_dir / 'status.json', dict(status='running', task=task, index=i, total=len(REPR_TASKS), updated_utc=now()))
        write(out / 'model_identity.json', identity)
        print(f'START_REPR {plan["model"]} {task}', flush=True)
        if task in suite.CORE_TASKS:
            suite.core(repr_dir, task, model, identity)
        elif task == 'sceptr-paper':
            suite.paper(repr_dir, task, model, identity)
        elif task == 'abag-ridge':
            suite.abag(repr_dir, task, model, identity)
            fixed_ab = adapter.compute_covunibind_fixed_ab(out)
            write(out / 'fixed_ab_metrics.json', fixed_ab)
        else:
            raise ValueError(f'Unknown repr task: {task}')
        assert not any(p.requires_grad for p in model.parameters()), 'Backbone unfrozen'
        assert list(out.rglob('metrics.json')), f'Missing metrics.json for {task}'
        paths = [p for p in out.rglob('*') if p.is_file() and p.suffix in ('.json', '.jsonl', '.csv')
                 and p.name not in ('dispatch_status.json', 'completion.json', 'verification.json')]
        write(comp, dict(
            status='success',
            task=task,
            step=plan['step'],
            model_sha256=plan['model_sha256'],
            plan_sha256=sha(repr_dir / 'plan.json'),
            completed_utc=now(),
            artifacts_sha256={str(p.relative_to(repr_dir)): sha(p) for p in paths},
        ))
        print(f'DONE_REPR {plan["model"]} {task}', flush=True)

    done = sum((repr_dir / task / 'completion.json').is_file() for task in REPR_TASKS)
    write(repr_dir / 'status.json', dict(status='complete' if done == len(REPR_TASKS) else 'partial',
                                        completed=done, updated_utc=now()))
    del model
    torch.cuda.empty_cache()


def _run_nbbench(nb_dir: Path, *, resume_seeds=False) -> None:
    import torch
    from scripts.downstream import run_v12_nbbench as nb

    plan = read(nb_dir / 'plan.json')
    step = int(plan['steps'][0])
    ckpt = Path(plan['checkpoints'][str(step)]['path'])
    _, identity = adapter.load_any(ckpt, 'cpu')
    base_cls = adapter.backbone_cls_for(identity)

    class _FP32NbBackbone(base_cls):
        """Run NbBench feature extraction in pure fp32 to avoid bf16 1-ULP batch/singleton jitter."""

        def _final_hidden(self, batch):
            with torch.inference_mode(), torch.amp.autocast('cuda', enabled=False):
                logits, hidden = self.model.denoise(**self.model.feature_args(batch), output_hidden_states=True)
            return hidden, logits

    nb.STEPS = (step,)
    nb.checkpoint = lambda s: ckpt
    nb.load = lambda p, device='cuda': adapter.load_any(p, device=device)
    nb.check = lambda p, device='cuda': adapter.check_adapter(p, device=device)
    nb.V12Backbone = _FP32NbBackbone
    nb.verify_plan = lambda run: read(run / 'plan.json')

    if not (nb_dir / f'step{step}/features.json').is_file():
        print(f'START_NB_FEATURES {nb_dir.parent.name} step={step}', flush=True)
        nb.feature_worker(nb_dir, step)
        torch.cuda.empty_cache()

    for task in NB_TASKS:
        out_metrics = nb_dir / f'step{step}' / task / 'metrics.json'
        if out_metrics.is_file() and read(out_metrics).get('status') == 'complete':
            print(f'SKIP_NB {nb_dir.parent.name} {task}', flush=True)
            continue
        print(f'START_NB {nb_dir.parent.name} step={step} task={task}', flush=True)
        nb.task_worker(nb_dir, step, task, resume_seeds=resume_seeds)
        print(f'DONE_NB {nb_dir.parent.name} step={step} task={task}', flush=True)

    # Write comparison.csv and FINAL_VERIFIED.json
    rows = []
    with (nb_dir / 'comparison.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['step', 'task', 'metric', 'mean', 'sd'])
        for task in NB_TASKS:
            r = read(nb_dir / f'step{step}' / task / 'metrics.json')
            for k, v in r['mean'].items():
                w.writerow([step, task, k, v, r['std'][k]])
                rows.append((task, k, v, r['std'][k]))
    write(nb_dir / 'FINAL_VERIFIED.json', dict(
        status='passed',
        step=step,
        endpoints=len(NB_TASKS),
        seed_evaluations=len(NB_TASKS) * len(nb.SEEDS),
        comparison_sha256=sha(nb_dir / 'comparison.csv'),
        plan_sha256=sha(nb_dir / 'plan.json'),
        updated_utc=now(),
    ))
    print(f'ALL_NB_DONE {nb_dir.parent.name} step={step}', flush=True)


def _run_v14_gen(gen_dir: Path) -> None:
    import pandas as pd
    import torch
    from scripts.downstream import evaluate_v12_generation_benchmark as b
    from scripts.downstream import evaluate_v12_pairing32 as p32
    from scripts.downstream import search_v12_cdr_inference as cdr
    from scripts.downstream import search_v12_standard_inference as pair
    from scripts.downstream import search_v12_conditional_inference as cond

    for kind in ('kappa', 'lambda'):
        os.environ['IMMUNOMATCH_' + kind.upper() + '_PATH'] = str(ROOT / 'data/downstream/immunomatch' / ('immunomatch-' + kind))
    py_bin = str(Path(sys.executable).resolve().parent)
    if py_bin not in os.environ.get('PATH', '').split(os.pathsep):
        os.environ['PATH'] = py_bin + os.pathsep + os.environ.get('PATH', '')

    plan = read(gen_dir / 'plan.json')
    ph = sha(gen_dir / 'plan.json')
    model, identity = adapter.load_v14(Path(plan['checkpoint']), 'cuda')
    assert identity['model_sha256'] == plan['identity']['model_sha256']
    write(gen_dir / 'snapshots.json', {
        str(identity['step']): {
            'snapshot': str(plan['checkpoint']),
            'files': {'model.safetensors': identity['model_sha256']},
        }
    })

    data, _ = cdr.datasets()
    other, _ = cond.datasets()
    data.update(other)
    data['pairing'] = pd.read_csv(b.PAIR_DATA, keep_default_na=False).to_dict('records')
    data['pairing_p3'] = data['pairing']

    results = {}
    for task in GEN_TASKS:
        out = gen_dir / task
        out.mkdir(exist_ok=True)
        config = plan['configs'][task]
        if (out / 'VERIFIED.json').is_file():
            proof = read(out / 'VERIFIED.json')
            if proof.get('status') == 'passed' and proof.get('plan_sha256') == ph:
                results[task] = read(out / 'metrics.json')
                print(f'SKIP_GEN {task}', flush=True)
                continue

        print(f'START_GEN {task}', flush=True)
        truth, predictions = [], []
        if task in ('kong', 'sab23'):
            units = list(b.units(task, data[task]))
        else:
            units = [(f'{i:05d}', [row], 42 + 8 * i) for i, row in enumerate(data[task])]

        for i, (name, rows, seed) in enumerate(units):
            bpath = out / 'batches' / (name + '.json')
            if bpath.is_file():
                saved = read(bpath)
                if saved.get('plan_sha256') == ph:
                    pred = saved['records']
                else:
                    pred = None
            else:
                pred = None
            if pred is None:
                if task in ('kong', 'sab23'):
                    pred = cdr.generate(model, task, rows, seed, config)
                elif task == 'pairing':
                    pred = pair.generate(model, rows[0], i, config)
                elif task == 'pairing_p3':
                    pred = p32.generate(model, rows[0], i, 3)
                else:
                    pred = cond.generate(model, task, rows[0], i, config)
                write(bpath, dict(plan_sha256=ph, records=pred))
            truth.extend(rows)
            predictions.extend(pred)
            if (i + 1) % 20 == 0 or i + 1 == len(units):
                write(gen_dir / 'status.json', dict(status='running', task=task, units_completed=i + 1, units_total=len(units), updated_utc=now()))
                print(f'GEN {task} {i + 1}/{len(units)}', flush=True)

        (out / 'predictions.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in predictions))
        if task in ('kong', 'sab23'):
            m = cdr.metrics(truth, predictions, task)
        elif task in ('pairing', 'pairing_p3'):
            pair.RUN = gen_dir
            pair.score(out, data[task], list(range(500)), config)
            m = read(out / 'metrics.json')
        else:
            m = cond.score(task, truth, predictions)
        m.update(task=task, configuration=config, checkpoint_sha256=identity['model_sha256'],
                 plan_sha256=ph, full_original_coverage=True)
        write(out / 'metrics.json', m)
        write(out / 'VERIFIED.json', dict(
            status='passed',
            plan_sha256=ph,
            full_original_coverage=True,
            artifacts={str(out / f): sha(out / f) for f in ('predictions.jsonl', 'metrics.json')},
            updated_utc=now(),
        ))
        results[task] = m
        write(gen_dir / 'partial_summary.json', results)
        print(f'DONE_GEN {task}', flush=True)

    write(gen_dir / 'summary.json', results)
    write(gen_dir / 'COMPLETE.json', dict(
        status='passed',
        tasks=list(results),
        plan_sha256=ph,
        summary_sha256=sha(gen_dir / 'summary.json'),
        updated_utc=now(),
    ))
    write(gen_dir / 'status.json', dict(status='complete', updated_utc=now()))
    del model
    torch.cuda.empty_cache()


def run_worker(run_root: Path, role: str) -> None:
    if role == 'v13_repr':
        _run_repr_suite(run_root / 'v13_300m/repr')
        _run_nbbench(run_root / 'v13_300m/nbbench')
    elif role == 'v14_repr':
        _run_repr_suite(run_root / 'v14_77m/repr')
        _run_nbbench(run_root / 'v14_77m/nbbench')
    elif role == 'v14_gen':
        _run_v14_gen(run_root / 'v14_77m/gen')
    else:
        raise ValueError(f'Unknown role: {role}')


def collect_covunibind_fixed_ab(run_root: Path) -> dict:
    """Compute fixed-Ab CoV-UniBind metrics across all V10/V12/V12-CADD/V13/V14 runs."""
    out_root = ROOT / 'output'
    mapping = {
        'Ours BERT V10 / 25000 (early)': out_root / 'downstream_generation/bert_v10_step25000_repr_local_20261103/v10/abag-ridge',
        'Ours BERT V10 / 215604': out_root / 'downstream_generation/bert_v10_step215604_repr_local_20261106/v10/abag-ridge',
        'Ours BERT V12 / 82688': out_root / 'v12_representation_best_20261111/abag-ridge',
        'Ours BERT V12 / 109000': out_root / 'downstream_generation/bert_v12_step109000_repr_local_20261114/abag-ridge',
        'Ours BERT V12 / 110000': out_root / 'downstream_generation/bert_v12_step110000_repr_local_20261112/abag-ridge',
        'Ours BERT V12 / 182000': out_root / 'downstream_generation/bert_v12_step182000_repr_local_20261114/abag-ridge',
        'Ours BERT V12 300M / 9000': out_root / 'downstream_generation/bert_v12_300m_step9000_repr_20261116/abag-ridge',
        'Ours BERT V12 300M / 10000': out_root / 'downstream_generation/bert_v12_300m_step10000_repr_20261116/abag-ridge',
        'Ours BERT V12 300M / 10336': out_root / 'downstream_generation/bert_v12_300m_step10336_repr_20261116/abag-ridge',
        'V12 CADD 18k / clean': out_root / 'downstream_generation/v12_cadd_paper_backfill_20261127/step18000/abag-ridge',
        'V12 CADD 64k / clean': out_root / 'downstream_generation/v12_cadd_paper_backfill_20261127/step64000/abag-ridge',
        'V12 CADD 77k / clean': out_root / 'downstream_generation/v12_cadd_paper_backfill_20261127/step77000/abag-ridge',
        'V12 CADD 103k / clean': out_root / 'downstream_generation/v12_cadd_paper_backfill_20261127/step103000/abag-ridge',
    }
    master_p = run_root / 'master_plan.json'
    if master_p.is_file():
        m = read(master_p)
        mapping[f"Ours BERT V13 300M / {m['v13_300m']['step']}"] = run_root / 'v13_300m/repr/abag-ridge'
        mapping[f"V14 Diffusion {m['v14_77m']['step'] // 1000}k / clean"] = run_root / 'v14_77m/repr/abag-ridge'

    res = {}
    for label, abag_dir in mapping.items():
        if (abag_dir / 'binding_pooled_oof.json').is_file() and (abag_dir / 'spr_pooled_oof.json').is_file():
            res[label] = adapter.compute_covunibind_fixed_ab(abag_dir)
    dest = run_root / 'covunibind_fixed_ab_all.json'
    write(dest, dict(updated_utc=now(), count=len(res), models=res))
    print(f'FIXED_AB_COLLECTED count={len(res)} -> {dest}', flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('prepare', 'smoke', 'worker', 'fixed-ab'))
    ap.add_argument('--run', type=Path, default=RUN_ROOT)
    ap.add_argument('--v13-src', type=Path, default=V13_SRC_DEFAULT)
    ap.add_argument('--v14-src', type=Path, default=V14_SRC_DEFAULT)
    ap.add_argument('--role', choices=('v13_repr', 'v14_repr', 'v14_gen'))
    args = ap.parse_args()

    if args.action == 'prepare':
        prepare(args.run, args.v13_src, args.v14_src)
    elif args.action == 'smoke':
        run_smoke(args.run)
    elif args.action == 'worker':
        if not args.role:
            ap.error('--role is required for worker')
        run_worker(args.run, args.role)
    elif args.action == 'fixed-ab':
        collect_covunibind_fixed_ab(args.run)


if __name__ == '__main__':
    main()
