"""Sequential Local A100 Multi-Family Antibody OPD Campaign (Wave-11: Local-6 .. Local-13).

Executes fast, zero-preemption 400-step OPD runs across ALL 4 target checkpoint families
while adapting teacher pool & anchor strictly by parent quality tier (100% pure main-line OPD):
  - Tier-3 Super-Strong Focal CADD Parents (V12 CADD 104k [0.4703], V12 CADD 25637 [0.4734], V14.1 Diff 28k [0.4400]):
      Elite high-Titer paired teachers (Ophiuchus-Ab [0.4700, Titer=0.359] + AbLang2 [0.4200])
      + Pure CADD Continuous Parent-KL (0.50-0.60, lambda_mlm=0.0) so gamma=0 hard CE and low-Titer
      single-chain/AR teachers never drag CADD's gamma=2.0 focal posterior downward.
  - Tier-2 Strong Pretrained 77M BERT Parents (V13 77M 206k [0.4315], V12 77M 82688 [0.4250]):
      6 Paired Antibody Teachers weighted toward Ophiuchus-Ab & AbLang2 + Parent-KL (0.35-0.40) + MLM 0.20.
  - Tier-1 Moderate / 300M Parents (Latest V14.1 BERT 77M 57k [0.3890], V14.1 300M 5k [0.3722], V12 300M 10336 [0.3755]):
      Full 8-Teacher 3-Paradigm Pool + Forward-KL + MLM 0.5 + Clean DAgger + Parent-KL (0.25-0.30).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
PY_BIN = Path('/project_c20250601/251105016/conda/envs/pllm/bin/python')
DATA_INDEX = ROOT / 'output/immune_v11_unified_20261130/data/index.json'
P_IGGEN_DIR = ROOT / 'model_weights/ab_ar_teachers_20261201/p-IgGen'


@dataclass(frozen=True)
class LocalRunSpec:
    run_id: str
    family_tag: str
    run_dir_name: str
    parent_ckpt: Path
    parent_label: str
    teachers: str
    teacher_weights: str
    use_piggen: bool
    lr: float
    lambda_mlm: float
    lambda_parent_kl: float
    cadd_continuous_prob: float
    cdr_weight: float
    cdr_oversample: float
    batch_size: int
    grad_accum: int
    grad_checkpoint: bool
    ema_decay: float
    ema_no_warmup: bool
    max_steps: int
    save_every: int
    check_cadd_sample: bool


RUNS: tuple[LocalRunSpec, ...] = (
    # 1. Family D: V12 CADD ckpt-104000 (0.4703) - Elite Ophiuchus+AbLang2 + Pure CADD Parent-KL
    LocalRunSpec(
        run_id='local6_v12_cadd_104k',
        family_tag='D_v12_cadd',
        run_dir_name='ab_opd_v12_cadd_104k_local6_ophi_ablang_purepkl060_20261202',
        parent_ckpt=ROOT / 'output/v12_diffusion_resume25637_8gpu_20261119/train/checkpoint-104000',
        parent_label='parent_v12_cadd_104k',
        teachers='ophiuchus_ab,ablang2',
        teacher_weights='0.75,0.25',
        use_piggen=False,
        lr=4e-6,
        lambda_mlm=0.0,
        lambda_parent_kl=0.60,
        cadd_continuous_prob=0.5,
        cdr_weight=1.2,
        cdr_oversample=1.2,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_decay=0.99,
        ema_no_warmup=True,
        max_steps=400,
        save_every=100,
        check_cadd_sample=True,
    ),
    # 2. Family D: V12 CADD ckpt-25637 (0.4734) - Elite Ophiuchus+AbLang2 + Pure CADD Parent-KL
    LocalRunSpec(
        run_id='local7_v12_cadd_25637',
        family_tag='D_v12_cadd',
        run_dir_name='ab_opd_v12_cadd_25637_local7_ophi_ablang_purepkl060_20261202',
        parent_ckpt=ROOT / 'output/v12_diffusion_resume10000_4gpu_20261118/train/checkpoint-25637',
        parent_label='parent_v12_cadd_25637',
        teachers='ophiuchus_ab,ablang2',
        teacher_weights='0.75,0.25',
        use_piggen=False,
        lr=4e-6,
        lambda_mlm=0.0,
        lambda_parent_kl=0.60,
        cadd_continuous_prob=0.5,
        cdr_weight=1.2,
        cdr_oversample=1.2,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_decay=0.99,
        ema_no_warmup=True,
        max_steps=400,
        save_every=100,
        check_cadd_sample=True,
    ),
    # 3. Family A: Latest V14.1 BERT 77M ckpt-57000 (0.3890: HIC=0.4611, PR_CHO=0.3127, Titer=0.3070)
    LocalRunSpec(
        run_id='local8_v14_1_bert_77m_57k',
        family_tag='A_latest_v14_1',
        run_dir_name='ab_opd_v14_1_77m_57k_local8_8t_fwdkl_dag_pkl030_20261202',
        parent_ckpt=ROOT / 'output/bert_v14_1_77m_v11_gb1024_low_20261130/auto_eval_snapshots/checkpoint-57000',
        parent_label='parent_v14_1_77m_57k',
        teachers='ablang2,currab,igbert,balm_paired,antiberta2,ophiuchus_ab,dplm_650m',
        teacher_weights='',
        use_piggen=True,
        lr=1.5e-5,
        lambda_mlm=0.5,
        lambda_parent_kl=0.30,
        cadd_continuous_prob=0.0,
        cdr_weight=2.0,
        cdr_oversample=2.0,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_decay=0.995,
        ema_no_warmup=False,
        max_steps=400,
        save_every=100,
        check_cadd_sample=False,
    ),
    # 4. Family A: Latest V14.1 Diffusion 77M ckpt-28000 (0.4400)
    LocalRunSpec(
        run_id='local9_v14_1_diff_77m_28k',
        family_tag='A_latest_v14_1',
        run_dir_name='ab_opd_v14_1_diff_28k_local9_4t_purepkl050_20261202',
        parent_ckpt=ROOT / 'output/diff_v14_1_77m_v11_gb1024_low_20261130/auto_eval_snapshots/checkpoint-28000',
        parent_label='parent_v14_1_diff_28k',
        teachers='ophiuchus_ab,ablang2,currab,igbert',
        teacher_weights='0.55,0.25,0.10,0.10',
        use_piggen=False,
        lr=6e-6,
        lambda_mlm=0.0,
        lambda_parent_kl=0.50,
        cadd_continuous_prob=0.5,
        cdr_weight=1.5,
        cdr_oversample=1.5,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_decay=0.99,
        ema_no_warmup=True,
        max_steps=400,
        save_every=100,
        check_cadd_sample=True,
    ),
    # 5. Family B: Larger 300M - V14.1 BERT 300M ckpt-5000 (0.3722, 304.8M params)
    LocalRunSpec(
        run_id='local10_v14_1_bert_300m_5k',
        family_tag='B_larger_300m',
        run_dir_name='ab_opd_v14_1_300m_5k_local10_8t_fwdkl_dag_pkl025_20261202',
        parent_ckpt=ROOT / 'output/bert_v14_1_300m_v11_gb1024_low_20261130/auto_eval_snapshots/checkpoint-5000',
        parent_label='parent_v14_1_300m_5k',
        teachers='ablang2,currab,igbert,balm_paired,antiberta2,ophiuchus_ab,dplm_650m',
        teacher_weights='',
        use_piggen=True,
        lr=1.2e-5,
        lambda_mlm=0.5,
        lambda_parent_kl=0.25,
        cadd_continuous_prob=0.0,
        cdr_weight=2.0,
        cdr_oversample=2.0,
        batch_size=8,
        grad_accum=8,
        grad_checkpoint=True,
        ema_decay=0.995,
        ema_no_warmup=False,
        max_steps=400,
        save_every=100,
        check_cadd_sample=False,
    ),
    # 6. Family B: Larger 300M - V12 BERT 300M ckpt-10336 (0.3755, 304.7M params)
    LocalRunSpec(
        run_id='local11_v12_bert_300m_10336',
        family_tag='B_larger_300m',
        run_dir_name='ab_opd_v12_300m_10336_local11_8t_fwdkl_dag_pkl025_20261202',
        parent_ckpt=ROOT / 'output/bert_v12_300m_16gpu_gb2048_runtimefix_20261115/train/checkpoint-10336',
        parent_label='parent_v12_300m_10336',
        teachers='ablang2,currab,igbert,balm_paired,antiberta2,ophiuchus_ab,dplm_650m',
        teacher_weights='',
        use_piggen=True,
        lr=1.2e-5,
        lambda_mlm=0.5,
        lambda_parent_kl=0.25,
        cadd_continuous_prob=0.0,
        cdr_weight=2.0,
        cdr_oversample=2.0,
        batch_size=8,
        grad_accum=8,
        grad_checkpoint=True,
        ema_decay=0.995,
        ema_no_warmup=False,
        max_steps=400,
        save_every=100,
        check_cadd_sample=False,
    ),
    # 7. Family C: Previously Trained V13 BERT 77M ckpt-206000 (0.4315)
    LocalRunSpec(
        run_id='local12_v13_bert_77m_206k',
        family_tag='C_previous_77m',
        run_dir_name='ab_opd_v13_77m_206k_local12_6t_wtd_fwdkl_pkl040_20261202',
        parent_ckpt=ROOT / 'output/bert_v13_77m_v12lr_v10_8gpu_gb512_low_20261127/checkpoints/checkpoint-206000',
        parent_label='parent_v13_77m_206k',
        teachers='ophiuchus_ab,ablang2,currab,igbert,balm_paired,antiberta2',
        teacher_weights='0.45,0.20,0.10,0.10,0.075,0.075',
        use_piggen=False,
        lr=8e-6,
        lambda_mlm=0.20,
        lambda_parent_kl=0.40,
        cadd_continuous_prob=0.0,
        cdr_weight=1.5,
        cdr_oversample=1.5,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_decay=0.99,
        ema_no_warmup=True,
        max_steps=400,
        save_every=100,
        check_cadd_sample=False,
    ),
    # 8. Family C: Previously Trained V12 BERT 77M ckpt-82688 (0.4250)
    LocalRunSpec(
        run_id='local13_v12_bert_77m_82688',
        family_tag='C_previous_77m',
        run_dir_name='ab_opd_v12_77m_82688_local13_6t_wtd_fwdkl_pkl035_20261202',
        parent_ckpt=ROOT / 'output/v12_checkpoint_transfer_20261111/train/checkpoint-82688',
        parent_label='parent_v12_77m_82688',
        teachers='ophiuchus_ab,ablang2,currab,igbert,balm_paired,antiberta2',
        teacher_weights='0.45,0.20,0.10,0.10,0.075,0.075',
        use_piggen=False,
        lr=1.0e-5,
        lambda_mlm=0.20,
        lambda_parent_kl=0.35,
        cadd_continuous_prob=0.0,
        cdr_weight=1.5,
        cdr_oversample=1.5,
        batch_size=16,
        grad_accum=4,
        grad_checkpoint=False,
        ema_decay=0.99,
        ema_no_warmup=True,
        max_steps=400,
        save_every=100,
        check_cadd_sample=False,
    ),
)


def main() -> None:
    env = dict(os.environ)
    env.update({
        'PYTHONPATH': str(ROOT),
        'USE_TF': '0',
        'TOKENIZERS_PARALLELISM': 'false',
        'OMP_NUM_THREADS': '4',
        'OPENBLAS_NUM_THREADS': '4',
        'MKL_NUM_THREADS': '4',
        'NUMEXPR_NUM_THREADS': '4',
    })
    status_path = ROOT / 'output/diagnostics/opd_wave11_local_campaign_status.json'
    campaign = {'started_at_utc': datetime.now(timezone.utc).isoformat(), 'runs': {}}

    for spec in RUNS:
        run_dir = ROOT / 'output' / spec.run_dir_name
        train_dir = run_dir / 'train'
        eval_json = run_dir / 'eval_comparison.json'
        run_dir.mkdir(parents=True, exist_ok=True)
        if eval_json.exists():
            print(f'[skip] {spec.run_id} already finished -> {eval_json}', flush=True)
            campaign['runs'][spec.run_id] = json.loads(eval_json.read_text())
            continue

        t0 = time.time()
        print(f'\n=== [START {spec.run_id}] ({datetime.now(timezone.utc).isoformat()}) ===', flush=True)
        cmd = [
            str(PY_BIN), '-B', str(ROOT / 'scripts/research/train_ab_opd_simple_v1.py'),
            '--parent-dir', str(spec.parent_ckpt),
            '--data-index', str(DATA_INDEX),
            '--out-dir', str(train_dir),
            '--teachers', spec.teachers,
            '--teacher-sampling', 'random',
            '--loss-type', 'forward_kl',
            '--temperature', '1.5',
            '--lambda-opd', '1.0',
            '--lambda-mlm', str(spec.lambda_mlm),
            '--lambda-parent-kl', str(spec.lambda_parent_kl),
            '--lambda-iso', '0.05',
            '--rollout-steps', '3',
            '--rollout-temp', '0.55',
            '--mask-ratio-min', '0.10',
            '--mask-ratio-max', '0.30',
            '--on-policy-prob', '0.5',
            '--cdr-weight', str(spec.cdr_weight),
            '--cdr-oversample', str(spec.cdr_oversample),
            '--ema-decay', str(spec.ema_decay),
            '--max-steps', str(spec.max_steps),
            '--batch-size', str(spec.batch_size),
            '--grad-accum', str(spec.grad_accum),
            '--lr', str(spec.lr),
            '--calibrate-samples', '256',
            '--eval-every', '100',
            '--save-every', str(spec.save_every),
            '--seed', '20261201',
        ]
        if spec.teacher_weights:
            cmd.extend(['--teacher-weights', spec.teacher_weights])
        if spec.use_piggen:
            cmd.extend(['--ar-teacher', f'p_iggen={P_IGGEN_DIR}', '--ar-max-sites', '12'])
        if spec.cadd_continuous_prob > 0.0:
            cmd.extend(['--cadd-continuous-prob', str(spec.cadd_continuous_prob)])
        if spec.ema_no_warmup:
            cmd.append('--ema-no-warmup')
        if spec.grad_checkpoint:
            cmd.append('--grad-checkpoint')

        with (run_dir / 'train.log').open('w') as logf:
            subprocess.run(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT, check=True)

        eval_cmd = [
            str(PY_BIN), '-B', str(ROOT / 'scripts/research/eval_ab_opd_multi.py'),
            '--ckpt', f'{spec.parent_label}={spec.parent_ckpt}',
        ]
        for s in range(spec.save_every, spec.max_steps + 1, spec.save_every):
            eval_cmd.extend(['--ckpt', f'opd_step{s}={train_dir / f"checkpoint-{s}"}'])
        if spec.check_cadd_sample:
            eval_cmd.append('--check-cadd-sample')
        eval_cmd.extend(['--out', str(eval_json)])
        subprocess.run(eval_cmd, env=env, check=True)

        res = json.loads(eval_json.read_text())
        campaign['runs'][spec.run_id] = {
            'family_tag': spec.family_tag,
            'elapsed_sec': round(time.time() - t0, 1),
            'results': res,
        }
        status_path.write_text(json.dumps(campaign, indent=2) + '\n')
        print(f'=== [DONE {spec.run_id}] in {time.time() - t0:.1f}s ===', flush=True)


if __name__ == '__main__':
    main()
