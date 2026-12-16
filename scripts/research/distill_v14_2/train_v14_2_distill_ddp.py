"""V14.2 77M Noise- & Domain-Aware Multi-Teacher CrossDLM DDP Trainer.

Starts from the frozen active V14.2 CADD fixed-context diffusion weights (`parent_ckpt`)
and jointly optimizes:
  L_total = lambda_dlm * L_DLM (native V14.2 CADD complementary diffusion, fixed context)
          + lambda_mlm * L_MLM (low/mid-noise pure absorbing KD from domain-routed MLM teachers)
          + lambda_ar  * L_AR  (mid-noise CrossDLM Taylor-suffix + IS AR KD from domain-routed AR teachers)
          + lambda_anchor * L_anchor (frozen parent V14.2 self-anchor KL on AA20)
          + lambda_iso * L_iso (`ln_f` anti-anisotropy regularizer)

Covers all V11 domains (`ab_full`, `ab_ag`, `tcr_full`, `tcr_short` [TCR-beta],
`tcr_pmhc_full`, `tcr_pmhc_short`, `nb_vhh`, `nb_ag`, `nb_vnar`) with zero edits
to frozen V10-V14.2 model/collator/trainer source files. Saved checkpoints are 100%
standard `V142FixedContextDiffusionModel` weights with zero teacher dependency.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from dllm.pipelines.immune_llada.fixed_chain.v14_1 import corrupt_views_v141
from dllm.pipelines.immune_llada.fixed_chain.v14_2 import (
    V142DiffusionCollator,
    V142FixedContextDiffusionModel,
)
from dllm.pipelines.immune_llada.fixed_chain.v14_2_distill import (
    RepKDProjectorBank,
    V142DistillRecipe,
    V142_DISTILL_DOMAIN_WEIGHTS,
    aa20_forward_kl_loss,
    build_absorbing_kd_view,
    build_clean_repkd_view,
    clean_repkd_loss,
    extract_row_chains,
    gate_ar,
    gate_mlm,
    ln_f_isotropy_loss,
    ln_f_norm_anchor_loss,
    ln_f_seq_isotropy_loss,
    self_anchor_kl_loss,
    student_aa20_token_ids,
)
from scripts.research.bert_mlm_data import (
    IndexedPreparedDataset,
    V141_V11_DOMAIN_WEIGHTS,
    WeightedDomainBatchSampler,
    write_json,
)
from scripts.research.distill_v14_2.domain_teachers import DomainTeacherRouter
from scripts.research.v14_diffusion_gen_eval import generative_validation

V11_DATA_INDEX = Path('/project_c20250601/251105016/project/dllm_test/output/immune_v11_unified_20261130/data/index.json')
DEFAULT_PARENT_CKPT = Path('/project_c20250601/251105016/project/dllm_test/output/v14_2_distill_20261215/parent_ckpt')
DEFAULT_CALIBRATION = Path('/project_c20250601/251105016/project/dllm_test/output/v14_2_distill_20261215/m0_audit/teacher_calibration.json')

DEFAULT_MLM_NAMES = (
    'ophiuchus_ab',
    'ablang2',
    'decodertcr_600m',
    'decodertcr_650m',
    'sccvc',
    'tcr_bert_mlm',
    'bert_tcrb_02',
    'evonb_1',
    'nanobert_large',
    'esm2_650m',
)

DEFAULT_AR_NAMES = (
    'progen2_oas',
    'p_iggen',
    'p_iggen_dev',
    'mage_v1',
    'progen2_base',
    'pep2tcr_tcrgen',
)


class V142DistillWrapper(nn.Module):
    """Transparent DDP wrapper exposing `dlm`, absorbing `kd`, and clean-view `repkd` forwards."""

    def __init__(self, model: V142FixedContextDiffusionModel, projector_bank: RepKDProjectorBank | None = None):
        super().__init__()
        self.model = model
        self.projector_bank = projector_bank

    def forward(self, mode: str, batch: dict, **kwargs):
        if mode == 'dlm':
            return self.model(**batch)
        if mode == 'kd':
            return self.model.denoise(**self.model.feature_args(batch), output_hidden_states=True)
        if mode == 'repkd':
            logits, hidden = self.model.denoise(**self.model.feature_args(batch), output_hidden_states=True)
            assert self.projector_bank is not None
            rep_loss, rep_diag = clean_repkd_loss(
                hidden,
                kwargs['targets'],
                self.projector_bank,
                w_tok=kwargs['w_tok'],
                w_chain=kwargs['w_chain'],
                w_rel=kwargs['w_rel'],
                centered=bool(kwargs.get('centered', False)),
                align_mode=str(kwargs.get('align_mode', 'cos_l1')),
                rel_mode=str(kwargs.get('rel_mode', 'gram_mse')),
            )
            return logits, hidden, rep_loss, rep_diag
        raise ValueError(f'Unknown forward mode: {mode}')


def sync_module_state_from_rank0(module: nn.Module, world: int) -> tuple[int, int, str]:
    """Broadcast every parameter and buffer (notably `orthogonal.base`) from rank 0 and return digest.

    Fixes DDP `broadcast_buffers=False` desynchronization on parametrized orthogonal projectors, where
    `nn.utils.parametrizations.orthogonal` stores the reference orthogonal basis `base` as a buffer.
    """
    n_params = 0
    n_bufs = 0
    h = hashlib.sha256()
    with torch.no_grad():
        for name, p in sorted(module.named_parameters()):
            if world > 1 and dist.is_initialized():
                buf = p.data.contiguous()
                dist.broadcast(buf, src=0)
                p.data.copy_(buf)
            h.update(name.encode('utf-8'))
            h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
            n_params += 1
        for name, b in sorted(module.named_buffers()):
            if world > 1 and dist.is_initialized():
                buf = b.data.contiguous()
                dist.broadcast(buf, src=0)
                b.data.copy_(buf)
            h.update(name.encode('utf-8'))
            h.update(b.detach().float().cpu().contiguous().numpy().tobytes())
            n_bufs += 1
    return n_params, n_bufs, h.hexdigest()[:16]


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://', timeout=timedelta(minutes=30))
        return rank, world, local_rank, torch.device('cuda', local_rank)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return 0, 1, 0, device


def make_cosine_scheduler(optimizer, max_steps: int, warmup_steps: int, min_ratio: float = 0.10):
    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def save_full_checkpoint(
    out_dir: Path,
    model: V142FixedContextDiffusionModel,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    state: dict,
    rank: int,
    world: int,
    projector_bank: RepKDProjectorBank | None = None,
) -> Path:
    ckpt_dir = out_dir / 'checkpoints' / f"checkpoint-{state['step']}"
    if rank == 0:
        tmp = ckpt_dir.with_name(ckpt_dir.name + '.tmp')
        if tmp.exists():
            shutil.rmtree(tmp)
        # Strictly pure Student weights (zero teacher or RepKD projector weights in model.safetensors!)
        model.save_pretrained(tmp)
        torch.save(optimizer.state_dict(), tmp / 'optimizer.pt')
        torch.save(scheduler.state_dict(), tmp / 'scheduler.pt')
        if projector_bank is not None:
            torch.save(projector_bank.state_dict(), tmp / 'projectors.pt')
        write_json(tmp / 'state.json', state)
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        tmp.replace(ckpt_dir)
        write_json(out_dir / 'latest_checkpoint.json', dict(step=state['step'], path=str(ckpt_dir)))
    if world > 1:
        dist.barrier()
    return ckpt_dir


def prune_checkpoints(out_dir: Path, keep_steps: set[int], rank: int) -> None:
    if rank != 0:
        return
    ckpt_root = out_dir / 'checkpoints'
    if not ckpt_root.exists():
        return
    for d in sorted(ckpt_root.glob('checkpoint-*')):
        try:
            s = int(d.name.split('-')[1])
        except (IndexError, ValueError):
            continue
        if s not in keep_steps:
            shutil.rmtree(d, ignore_errors=True)


@torch.no_grad()
def stratified_validation(
    model: V142FixedContextDiffusionModel,
    index: dict,
    device: torch.device,
    rank: int,
    world: int,
    recipe: V142DistillRecipe,
    *,
    max_records: int = 192,
    trailing_eos_total_weight: float = 2.0,
) -> dict:
    """Evaluate native CADD val_loss/val_ce/val_acc + noise-stratified pure absorbing AA20 NLL."""
    rows = [
        json.loads(line)['record']
        for line in Path(index['files']['token_valid']['path']).read_text().splitlines()
        if line.strip()
    ]
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(1701))[:max_records]
    collator = V142DiffusionCollator(model.config)
    aa20_ids = torch.tensor(student_aa20_token_ids(model.tokenizer), device=device, dtype=torch.long)
    # totals: [dlm_loss_sum, dlm_ce_sum, dlm_toks, dlm_corr, dlm_views,
    #          low_nll, low_toks, med_nll, med_toks, high_nll, high_toks]
    totals = torch.zeros(11, device=device, dtype=torch.float64)
    was_training = model.training
    model.eval()
    try:
        for idx in order[rank::world].tolist():
            raw = collator([rows[idx]])
            # 1. Native V14.2 fixed-context CADD validation
            dlm_batch = corrupt_views_v141(
                raw, model.tokenizer, torch.Generator().manual_seed(7000 + idx), model.diffusion_recipe,
                trailing_eos_total_weight=trailing_eos_total_weight,
            )
            with (torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()):
                res = model(**{k: v.to(device) for k, v in dlm_batch.items()})
            totals[0] += res['loss_sum'].double()
            totals[1] += res['ce_sum'].double()
            totals[2] += res['tokens'].double()
            totals[3] += res['correct'].double()
            totals[4] += len(dlm_batch['input_ids'])

            # 2. Noise-regime stratified absorbing AA20 NLL (low=0.15, med=0.40, high=0.75)
            for reg_i, ratio in enumerate((0.15, 0.40, 0.75)):
                kd_v = build_absorbing_kd_view(
                    raw, model.tokenizer, torch.Generator().manual_seed(9000 + 3 * idx + reg_i),
                    recipe, force_regime=reg_i, force_mask_ratio=ratio,
                )
                kdm = kd_v['kd_mask']
                if not kdm.any():
                    continue
                dev_kd = {k: v.to(device) for k, v in kd_v.items()}
                with (torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()):
                    logits, _ = model.denoise(**model.feature_args(dev_kd), output_hidden_states=False)
                aa_logits = logits.index_select(-1, aa20_ids).float()
                clean_ids = dev_kd['clean_input_ids']
                # Map student vocab clean_ids -> 0..19 AA20 class index
                kdm_dev = dev_kd['kd_mask']
                sel_logits = aa_logits[kdm_dev]
                sel_clean = clean_ids[kdm_dev]
                # Lookup table vocab->aa20
                lut = torch.full((model.tokenizer.vocab_size,), -1, dtype=torch.long, device=device)
                lut[aa20_ids] = torch.arange(20, device=device, dtype=torch.long)
                sel_y = lut[sel_clean]
                valid = sel_y >= 0
                if valid.any():
                    nll_sum = F.cross_entropy(sel_logits[valid], sel_y[valid], reduction='sum').double()
                    totals[5 + 2 * reg_i] += nll_sum
                    totals[6 + 2 * reg_i] += valid.sum().double()

        if world > 1:
            dist.all_reduce(totals)
        return dict(
            val_loss=float(totals[0] / totals[4].clamp_min(1)),
            val_ce=float(totals[1] / totals[2].clamp_min(1)),
            val_acc=float(totals[3] / totals[2].clamp_min(1)),
            val_tokens=int(totals[2]),
            val_low_nll=float(totals[5] / totals[6].clamp_min(1)),
            val_med_nll=float(totals[7] / totals[8].clamp_min(1)),
            val_high_nll=float(totals[9] / totals[10].clamp_min(1)),
        )
    finally:
        model.train(was_training)


def write_distill_board(board_path: Path, eval_log_path: Path, title: str) -> None:
    rows = []
    if eval_log_path.exists():
        for ln in eval_log_path.read_text().splitlines():
            if ln.strip():
                rows.append(json.loads(ln))
    lines = [
        f'# {title} Distillation Evaluation Board',
        '',
        f'Last updated (UTC): {datetime.now(timezone.utc).isoformat()}',
        '',
        '| Step | `val_loss` | `val_ce` | `val_acc` | `low/med/high NLL` | `Ab H3` | `Ab 6-CDR` | `H->L EOS/Len/AAR` | `TCR β3/α3` |',
        '| ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for r in rows:
        lines.append(
            f"| **{r['step']}** | {r['val_loss']:.4f} | {r['val_ce']:.4f} | {r['val_acc']*100:.2f}% "
            f"| {r.get('val_low_nll', 0):.3f}/{r.get('val_med_nll', 0):.3f}/{r.get('val_high_nll', 0):.3f} "
            f"| {r.get('gen/ab_cdrh3_aar', 0)*100:.2f}% "
            f"| {r.get('gen/ab_6cdr_macro_aar', 0)*100:.2f}% "
            f"| {r.get('gen/ab_h2l_eos_rate', 0)*100:.0f}%/{r.get('gen/ab_h2l_len_err', 0):.1f}/{r.get('gen/ab_h2l_aar', 0)*100:.1f}% "
            f"| {r.get('gen/tcr_cdr_beta3_aar', 0)*100:.2f}%/{r.get('gen/tcr_cdr_alpha3_aar', 0)*100:.2f}% |"
        )
    tmp = board_path.with_suffix('.md.tmp')
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(board_path)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--parent-ckpt', type=Path, default=DEFAULT_PARENT_CKPT)
    p.add_argument('--data-index', type=Path, default=V11_DATA_INDEX)
    p.add_argument('--calibration', type=Path, default=DEFAULT_CALIBRATION)
    p.add_argument('--name', type=str, default='v14_2_distill_e4_multi_teacher_8gpu_low')
    p.add_argument(
        '--mode',
        type=str,
        default='e4_multi_teacher',
        choices=(
            'e1_dlm_only',
            'e2_mlm_only',
            'e3_ar_crossdlm',
            'e3_ar_causal',
            'e4_multi_teacher',
            'm4_repkd_crossdlm',
            'm4_1_centered_repkd',
            'm4_2_cka_balanced',
            'm4_3_ortho_procrustes',
            'm4_4_synced_ortho_iso',
        ),
    )
    p.add_argument('--pool-preset', type=str, default='e4', choices=('e4', 'm4', 'm4_3'))
    p.add_argument('--domain-weights', type=str, default='v11_distill', choices=('v11_distill', 'v11_native'))
    p.add_argument('--mlm-teachers', nargs='*', default=list(DEFAULT_MLM_NAMES))
    p.add_argument('--ar-teachers', nargs='*', default=list(DEFAULT_AR_NAMES))
    p.add_argument('--repkd-teachers', nargs='*', default=None)
    p.add_argument('--global-batch', type=int, default=256)
    p.add_argument('--micro-records', type=int, default=8)
    p.add_argument('--peak-lr', type=float, default=1.5e-5)
    p.add_argument('--projector-lr-mult', type=float, default=None)
    p.add_argument('--projector-weight-decay', type=float, default=None)
    p.add_argument('--min-lr-ratio', type=float, default=0.10)
    p.add_argument('--warmup-steps', type=int, default=200)
    p.add_argument('--max-steps', type=int, default=5000)
    p.add_argument('--beta2', type=float, default=0.98)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--trailing-eos-weight', type=float, default=2.0)
    # Distillation weights & CrossDLM knobs
    p.add_argument('--lambda-dlm', type=float, default=1.0)
    p.add_argument('--lambda-mlm', type=float, default=0.50)
    p.add_argument('--lambda-ar', type=float, default=0.35)
    p.add_argument('--lambda-anchor', type=float, default=0.20)
    p.add_argument('--lambda-iso', type=float, default=0.05)
    p.add_argument('--lambda-repkd', type=float, default=0.0)
    p.add_argument('--repkd-w-tok', type=float, default=0.35)
    p.add_argument('--repkd-w-chain', type=float, default=0.45)
    p.add_argument('--repkd-w-rel', type=float, default=0.20)
    p.add_argument('--repkd-centered', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--repkd-projector-mode', type=str, default=None, choices=('linear', 'orthogonal'))
    p.add_argument('--repkd-align-mode', type=str, default=None, choices=('cos_l1', 'procrustes'))
    p.add_argument('--repkd-rel-mode', type=str, default=None, choices=('gram_mse', 'cka', 'cos_cka'))
    p.add_argument('--repkd-warmup-steps', type=int, default=0)
    p.add_argument('--iso-tau', type=float, default=0.82)
    p.add_argument('--lambda-seq-iso', type=float, default=None)
    p.add_argument('--seq-iso-tau', type=float, default=None)
    p.add_argument('--seq-iso-per-domain', action=argparse.BooleanOptionalAction, default=None)
    p.add_argument('--lambda-norm-anchor', type=float, default=None)
    p.add_argument('--lambda-clean-anchor', type=float, default=None)
    p.add_argument('--kd-temp', type=float, default=1.5)
    p.add_argument('--crossdlm-k', type=int, default=4)
    p.add_argument('--crossdlm-beta', type=float, default=0.5)
    p.add_argument('--crossdlm-gamma-sfx', type=float, default=1.0)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--eval-every', type=int, default=200)
    p.add_argument('--val-records', type=int, default=192)
    p.add_argument('--gen-steps', type=int, default=32)
    p.add_argument('--skip-gen-eval', action='store_true')
    p.add_argument('--skip-init-eval', action='store_true')
    p.add_argument('--num-workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if not args.output.is_absolute():
        raise ValueError('Use an absolute --output directory')

    rank, world, local_rank, device = setup_distributed()
    if args.global_batch % world != 0:
        raise ValueError(f'global_batch={args.global_batch} not divisible by world={world}')
    per_rank_batch = args.global_batch // world

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    # Configure recipe according to mode
    is_m4_family = args.mode in (
        'm4_repkd_crossdlm',
        'm4_1_centered_repkd',
        'm4_2_cka_balanced',
        'm4_3_ortho_procrustes',
        'm4_4_synced_ortho_iso',
    )
    is_m4_2 = args.mode == 'm4_2_cka_balanced'
    is_m4_3 = args.mode == 'm4_3_ortho_procrustes'
    is_m4_4 = args.mode == 'm4_4_synced_ortho_iso'
    is_m4_ortho = is_m4_3 or is_m4_4
    use_mlm = args.mode in (
        'e2_mlm_only',
        'e4_multi_teacher',
        'm4_repkd_crossdlm',
        'm4_1_centered_repkd',
        'm4_2_cka_balanced',
        'm4_3_ortho_procrustes',
        'm4_4_synced_ortho_iso',
    )
    use_ar = args.mode in (
        'e3_ar_crossdlm',
        'e3_ar_causal',
        'e4_multi_teacher',
        'm4_repkd_crossdlm',
        'm4_1_centered_repkd',
        'm4_2_cka_balanced',
        'm4_3_ortho_procrustes',
        'm4_4_synced_ortho_iso',
    )
    use_repkd = is_m4_family or (args.lambda_repkd > 0)
    eff_lambda_repkd = (
        args.lambda_repkd
        if args.lambda_repkd > 0
        else (0.85 if is_m4_4 else (0.50 if (is_m4_2 or is_m4_3) else (0.60 if is_m4_family else 0.0)))
    )
    eff_repkd_centered = (
        bool(args.repkd_centered)
        if args.repkd_centered is not None
        else (args.mode in ('m4_1_centered_repkd', 'm4_2_cka_balanced', 'm4_3_ortho_procrustes', 'm4_4_synced_ortho_iso'))
    )
    eff_repkd_projector_mode = args.repkd_projector_mode if args.repkd_projector_mode is not None else ('orthogonal' if is_m4_ortho else 'linear')
    eff_repkd_align_mode = args.repkd_align_mode if args.repkd_align_mode is not None else ('procrustes' if is_m4_ortho else 'cos_l1')
    eff_repkd_rel_mode = args.repkd_rel_mode if args.repkd_rel_mode is not None else ('cos_cka' if is_m4_ortho else ('cka' if is_m4_2 else 'gram_mse'))
    eff_lambda_seq_iso = (
        float(args.lambda_seq_iso)
        if args.lambda_seq_iso is not None
        else (0.60 if is_m4_4 else (0.25 if (is_m4_2 or is_m4_3) else (1.0 if args.mode == 'm4_1_centered_repkd' else 0.0)))
    )
    eff_seq_iso_tau = (
        float(args.seq_iso_tau)
        if args.seq_iso_tau is not None
        else (0.58 if is_m4_4 else (0.80 if (is_m4_2 or is_m4_3) else 0.72))
    )
    eff_seq_iso_per_domain = bool(args.seq_iso_per_domain) if args.seq_iso_per_domain is not None else (is_m4_2 or is_m4_ortho)
    eff_lambda_norm_anchor = (
        float(args.lambda_norm_anchor)
        if args.lambda_norm_anchor is not None
        else (0.10 if is_m4_4 else (0.05 if (is_m4_2 or is_m4_3) else 0.0))
    )
    eff_lambda_clean_anchor = (
        float(args.lambda_clean_anchor)
        if args.lambda_clean_anchor is not None
        else (0.0 if is_m4_4 else (0.10 if (is_m4_2 or is_m4_3) else 0.0))
    )
    eff_projector_lr_mult = float(args.projector_lr_mult) if args.projector_lr_mult is not None else (20.0 if is_m4_ortho else (3.0 if is_m4_2 else 10.0))
    eff_projector_wd = float(args.projector_weight_decay) if args.projector_weight_decay is not None else (0.0 if is_m4_ortho else (0.10 if is_m4_2 else args.weight_decay))
    pool_preset = 'm4_3' if (is_m4_ortho and args.pool_preset == 'e4') else ('m4' if (is_m4_family and args.pool_preset == 'e4') else args.pool_preset)
    ar_mode = 'causal' if args.mode == 'e3_ar_causal' else ('crossdlm' if use_ar else 'none')
    use_kd_branch = use_mlm or use_ar or (args.lambda_anchor > 0) or (args.lambda_iso > 0)

    recipe = V142DistillRecipe(
        lambda_dlm=args.lambda_dlm,
        lambda_mlm=args.lambda_mlm if use_mlm else 0.0,
        lambda_ar=args.lambda_ar if use_ar else 0.0,
        lambda_anchor=args.lambda_anchor,
        lambda_iso=args.lambda_iso,
        iso_tau=args.iso_tau,
        lambda_repkd=eff_lambda_repkd if use_repkd else 0.0,
        repkd_w_tok=args.repkd_w_tok,
        repkd_w_chain=args.repkd_w_chain,
        repkd_w_rel=args.repkd_w_rel,
        repkd_centered=eff_repkd_centered,
        repkd_projector_mode=eff_repkd_projector_mode,
        repkd_align_mode=eff_repkd_align_mode,
        repkd_rel_mode=eff_repkd_rel_mode,
        lambda_seq_iso=eff_lambda_seq_iso,
        seq_iso_tau=eff_seq_iso_tau,
        seq_iso_per_domain=eff_seq_iso_per_domain,
        lambda_norm_anchor=eff_lambda_norm_anchor,
        lambda_clean_anchor=eff_lambda_clean_anchor,
        kd_temp=args.kd_temp,
        crossdlm_k=args.crossdlm_k,
        crossdlm_beta=args.crossdlm_beta,
        crossdlm_gamma_sfx=args.crossdlm_gamma_sfx,
        ar_mode=ar_mode,
    )

    torch.manual_seed(args.seed + rank)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed + rank)

    # 1. Load student model from frozen active V14.2 diffusion parent checkpoint
    model = V142FixedContextDiffusionModel.from_pretrained(args.parent_ckpt).to(device)
    if device.type == 'cuda':
        for blk in model.backbone.transformer.blocks:
            blk.sdpa_backend = 'efficient'

    # 2. Load frozen self-anchor copy of parent_ckpt (bf16, ~155 MB VRAM)
    anchor_model = None
    if recipe.lambda_anchor > 0 or recipe.lambda_norm_anchor > 0 or recipe.lambda_clean_anchor > 0:
        anchor_model = V142FixedContextDiffusionModel.from_pretrained(args.parent_ckpt)
        anchor_model = anchor_model.to(device=device, dtype=torch.bfloat16 if device.type == 'cuda' else torch.float32)
        anchor_model.eval().requires_grad_(False)
        if device.type == 'cuda':
            for blk in anchor_model.backbone.transformer.blocks:
                blk.sdpa_backend = 'efficient'

    # 3. Load domain-routed frozen MLM + AR teachers on local GPU (bf16)
    mlm_names = args.mlm_teachers if (use_mlm or use_repkd) else []
    ar_names = args.ar_teachers if use_ar else []
    if rank == 0:
        print(f'[INIT] Loading teachers: MLM={mlm_names}, AR={ar_names}, pool={pool_preset}, repkd={use_repkd}', flush=True)
    router = DomainTeacherRouter.from_names(
        mlm_names,
        ar_names,
        device=device,
        bf16=(device.type == 'cuda'),
        calibration_path=args.calibration if args.calibration.is_file() else None,
        pool_preset=pool_preset,
        seed=args.seed + 1000 * rank,
    )
    projector_bank = None
    repkd_teacher_dims: dict[str, int] = {}
    if use_repkd:
        repkd_teacher_dims = router.repkd_teacher_dims(allowed_names=args.repkd_teachers)
        if not repkd_teacher_dims:
            raise ValueError('M4 RepKD enabled but no RepKD-capable MLM teachers are loaded')
        # CRITICAL: initialize RepKDProjectorBank under a deterministic rank-invariant seed AND
        # broadcast all parameters + buffers (notably `parametrizations.weight.0.base`!) from rank 0
        # so DDP (`broadcast_buffers=False`) never desynchronizes orthogonal bases across GPUs.
        with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
            torch.manual_seed(args.seed + 7919)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(args.seed + 7919)
            projector_bank = RepKDProjectorBank(
                model.config.d_model,
                repkd_teacher_dims,
                projector_mode=recipe.repkd_projector_mode,
            ).to(device)
        n_synced_params, n_synced_bufs, proj_digest = sync_module_state_from_rank0(projector_bank, world)
        if rank == 0:
            print(
                f'[INIT] RepKDProjectorBank ({recipe.repkd_projector_mode}) dims: {repkd_teacher_dims} '
                f'synced_params={n_synced_params} synced_buffers={n_synced_bufs} digest={proj_digest}',
                flush=True,
            )
    if world > 1:
        dist.barrier()

    wrapper = V142DistillWrapper(model, projector_bank=projector_bank)
    ddp = DistributedDataParallel(
        wrapper,
        device_ids=[local_rank],
        broadcast_buffers=False,
        find_unused_parameters=False,
        gradient_as_bucket_view=True,
    ) if world > 1 else wrapper

    param_groups = [{'params': list(model.parameters()), 'lr': args.peak_lr, 'weight_decay': args.weight_decay}]
    if projector_bank is not None:
        param_groups.append({
            'params': list(projector_bank.parameters()),
            'lr': args.peak_lr * eff_projector_lr_mult,
            'weight_decay': eff_projector_wd,
        })
    optimizer = torch.optim.AdamW(
        param_groups,
        lr=args.peak_lr,
        betas=(0.9, args.beta2),
        eps=1e-8,
        weight_decay=args.weight_decay,
    )
    scheduler = make_cosine_scheduler(optimizer, args.max_steps, args.warmup_steps, min_ratio=args.min_lr_ratio)

    state = dict(step=0, seen_records=0, best_checkpoints=[])
    latest_ptr = args.output / 'latest_checkpoint.json'
    resumed = False
    if latest_ptr.exists():
        ckpt_dir = Path(json.loads(latest_ptr.read_text())['path'])
        if (ckpt_dir / 'model.safetensors').exists():
            from safetensors.torch import load_file
            model.load_state_dict(load_file(str(ckpt_dir / 'model.safetensors')), strict=True)
            if projector_bank is not None and (ckpt_dir / 'projectors.pt').exists():
                projector_bank.load_state_dict(torch.load(ckpt_dir / 'projectors.pt', map_location=device, weights_only=False))
                sync_module_state_from_rank0(projector_bank, world)
            optimizer.load_state_dict(torch.load(ckpt_dir / 'optimizer.pt', map_location=device, weights_only=False))
            scheduler.load_state_dict(torch.load(ckpt_dir / 'scheduler.pt', map_location='cpu', weights_only=False))
            state = json.loads((ckpt_dir / 'state.json').read_text())
            resumed = True
            if rank == 0:
                print(f'RESUMED from {ckpt_dir} at step={state["step"]}', flush=True)

    index = json.loads(args.data_index.read_text())
    domain_weights = V142_DISTILL_DOMAIN_WEIGHTS if args.domain_weights == 'v11_distill' else V141_V11_DOMAIN_WEIGHTS
    dataset = IndexedPreparedDataset(args.data_index, split='train')
    collator = V142DiffusionCollator(model.config)
    aa20_ids = torch.tensor(student_aa20_token_ids(model.tokenizer), device=device, dtype=torch.long)

    run_config = dict(
        name=args.name,
        mode=args.mode,
        parent_ckpt=str(args.parent_ckpt),
        data_index=str(args.data_index),
        calibration=str(args.calibration) if args.calibration.is_file() else None,
        domain_weights=domain_weights,
        mlm_teachers=list(mlm_names),
        ar_teachers=list(ar_names),
        pool_preset=pool_preset,
        repkd_teachers=repkd_teacher_dims,
        repkd_warmup_steps=args.repkd_warmup_steps if use_repkd else 0,
        projector_lr_mult=eff_projector_lr_mult if use_repkd else None,
        projector_weight_decay=eff_projector_wd if use_repkd else None,
        teacher_temperatures=dict(router.temperatures),
        world_size=world,
        global_batch=args.global_batch,
        per_rank_batch=per_rank_batch,
        micro_records=args.micro_records,
        peak_lr=args.peak_lr,
        min_lr_ratio=args.min_lr_ratio,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        beta2=args.beta2,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        eval_every=args.eval_every,
        log_every=args.log_every,
        recipe=recipe.to_dict(),
        seed=args.seed,
        device=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        started_utc=datetime.now(timezone.utc).isoformat(),
    )
    if rank == 0:
        write_json(args.output / 'train_config.json', run_config)
        print('CONFIG ' + json.dumps(run_config), flush=True)

    train_log = (args.output / 'train_log.jsonl').open('a') if rank == 0 else None
    eval_log_path = args.output / 'eval_log.jsonl'
    eval_log = eval_log_path.open('a') if rank == 0 else None
    board_path = args.output / 'AUTO_DISTILL_BOARD.md'
    t_start = time.time()

    def run_eval_and_save() -> None:
        t0 = time.time()
        val_m = stratified_validation(
            model, index, device, rank, world, recipe,
            max_records=args.val_records,
            trailing_eos_total_weight=args.trailing_eos_weight,
        )
        gen_m = None
        if not args.skip_gen_eval:
            gen_m = generative_validation(model, device, rank=rank, world=world, steps=args.gen_steps)
        entry = dict(
            step=state['step'],
            lr=float(optimizer.param_groups[0]['lr']),
            **val_m,
            eval_seconds=round(time.time() - t0, 2),
            elapsed_seconds=round(time.time() - t_start, 1),
        )
        if gen_m is not None:
            entry.update(gen_m['flat'])

        best = [x for x in state['best_checkpoints'] if x['step'] != state['step']]
        best.append(dict(step=state['step'], val_loss=val_m['val_loss']))
        best.sort(key=lambda x: (x['val_loss'], x['step']))
        state['best_checkpoints'] = best[:3]

        save_full_checkpoint(
            args.output, model, optimizer, scheduler, state, rank, world, projector_bank=projector_bank
        )
        keep = {x['step'] for x in state['best_checkpoints']} | {state['step']}
        prune_checkpoints(args.output, keep, rank)

        if rank == 0:
            if gen_m is not None:
                write_json(args.output / f"gen_eval_step{state['step']}.json", gen_m)
            eval_log.write(json.dumps(entry) + '\n')
            eval_log.flush()
            write_distill_board(board_path, eval_log_path, title=f'V14.2 77M {args.mode}')
            print('EVAL ' + json.dumps(entry), flush=True)

    if not resumed and not args.skip_init_eval:
        run_eval_and_save()

    sampler = WeightedDomainBatchSampler(
        dataset,
        args.global_batch,
        rank,
        world,
        args.seed,
        num_batches=args.max_steps,
        start_batch=state['step'],
        domain_weights=domain_weights,
    )
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=lambda batch: batch,
        pin_memory=False,
        persistent_workers=(args.num_workers > 0),
    )

    model.train()
    if projector_bank is not None:
        projector_bank.train()
    acc_metrics = Counter()
    acc_ess, acc_max_alpha, acc_uniq = [], [], []
    dom_mlm_sites = Counter()
    dom_ar_sites = Counter()
    dom_rep_rows = Counter()
    win_steps = 0
    t_window = time.time()

    for records in loader:
        if state['step'] >= args.max_steps:
            break
        step_id = state['step'] + 1
        optimizer.zero_grad(set_to_none=True)

        # Split per-rank records into micro-batches
        chunks = [
            records[i:i + args.micro_records]
            for i in range(0, len(records), args.micro_records)
        ]
        n_chunks = len(chunks)

        step_dlm = 0.0
        step_mlm = 0.0
        step_ar = 0.0
        step_anc = 0.0
        step_iso = 0.0
        step_repkd = 0.0
        step_rep_tok = 0.0
        step_rep_chain = 0.0
        step_rep_rel = 0.0
        step_seq_iso = 0.0
        step_seq_cos_off = 0.0
        step_dom_cos_off = 0.0
        step_seq_cos_max = 0.0
        step_seq_norm = 0.0
        step_seq_mu_std = 0.0
        step_norm_anc = 0.0
        step_clean_anc = 0.0
        step_tot = 0.0
        step_mlm_sites = 0
        step_ar_sites = 0
        step_rep_rows = 0

        for ci, sub_recs in enumerate(chunks):
            is_last_chunk = (ci == n_chunks - 1)
            raw = collator(sub_recs)
            sources = [getattr(rec, 'source', '') for rec in sub_recs]
            row_infos = extract_row_chains(raw, model.tokenizer, sources=sources)

            # ---- Pass 1: Native V14.2 Fixed-Context CADD Diffusion Loss ----
            dlm_gen = torch.Generator().manual_seed(args.seed + 1000003 * step_id + 97 * rank + ci)
            dlm_views = corrupt_views_v141(
                raw, model.tokenizer, dlm_gen, model.diffusion_recipe,
                trailing_eos_total_weight=args.trailing_eos_weight,
            )
            dlm_dev = {k: v.to(device, non_blocking=True) for k, v in dlm_views.items()}
            sync_on_dlm = is_last_chunk and (not use_kd_branch) and (not use_repkd)
            dlm_ctx = nullcontext() if (world == 1 or sync_on_dlm) else ddp.no_sync()
            with dlm_ctx:
                with (torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()):
                    dlm_out = ddp('dlm', dlm_dev)
                l_dlm = dlm_out['loss_sum'] / max(1, len(dlm_dev['input_ids']))
                ((recipe.lambda_dlm * l_dlm) / n_chunks).backward()
            step_dlm += float(l_dlm.detach().item()) / n_chunks
            step_tot += float((recipe.lambda_dlm * l_dlm).detach().item()) / n_chunks

            if not use_kd_branch:
                continue

            # ---- Pass 2: Pure Discrete Absorbing KD View (MLM + CrossDLM AR + Anchor + Isotropy) ----
            kd_gen = torch.Generator().manual_seed(args.seed + 2000003 * step_id + 131 * rank + ci)
            kd_view = build_absorbing_kd_view(raw, model.tokenizer, kd_gen, recipe)
            kd_dev = {k: v.to(device, non_blocking=True) for k, v in kd_view.items()}
            kd_mask_dev = kd_dev['kd_mask']
            mask_ratio_dev = kd_dev['mask_ratio']

            g_mlm = gate_mlm(mask_ratio_dev, recipe)
            g_ar = gate_ar(mask_ratio_dev, recipe)

            sync_on_kd = is_last_chunk and (not use_repkd)
            kd_ctx = nullcontext() if (world == 1 or sync_on_kd) else ddp.no_sync()
            with kd_ctx:
                with (torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()):
                    kd_logits, kd_hidden = ddp('kd', kd_dev)

                zero_loss = kd_logits.index_select(-1, aa20_ids).sum() * 0.0
                l_mlm = zero_loss
                l_ar = zero_loss
                l_anc = zero_loss
                l_iso = zero_loss

                # 2a. MLM teacher targets (low & decaying medium noise)
                if recipe.lambda_mlm > 0:
                    mlm_probs, mlm_valid, d_sites = router.compute_mlm_targets(
                        row_infos,
                        kd_mask_dev,
                        row_active_mask=(g_mlm > 0),
                        kd_temp=recipe.kd_temp,
                        device=device,
                    )
                    l_mlm, n_mlm = aa20_forward_kl_loss(
                        kd_logits, mlm_probs, mlm_valid, aa20_ids,
                        row_weights=g_mlm, temp=recipe.kd_temp,
                    )
                    step_mlm_sites += n_mlm
                    dom_mlm_sites.update(d_sites)

                # 2b. CrossDLM AR teacher targets (medium noise, detached 1-step student proposal)
                if recipe.lambda_ar > 0:
                    with torch.no_grad():
                        stu_aa_p = F.softmax(kd_logits.detach().index_select(-1, aa20_ids).float(), dim=-1)
                    prop_gen = torch.Generator().manual_seed(args.seed + 3000007 * step_id + 173 * rank + ci)
                    ar_probs, ar_valid, ar_diag = router.compute_ar_crossdlm_targets(
                        row_infos,
                        kd_mask_dev,
                        row_active_mask=(g_ar > 0),
                        student_aa20_probs=stu_aa_p,
                        k=recipe.crossdlm_k,
                        beta=recipe.crossdlm_beta,
                        gamma_sfx=recipe.crossdlm_gamma_sfx,
                        kd_temp=recipe.kd_temp,
                        proposal_temp=recipe.crossdlm_proposal_temp,
                        ar_mode=recipe.ar_mode,
                        generator=prop_gen,
                        device=device,
                    )
                    l_ar, n_ar = aa20_forward_kl_loss(
                        kd_logits, ar_probs, ar_valid, aa20_ids,
                        row_weights=g_ar, temp=recipe.kd_temp,
                    )
                    step_ar_sites += n_ar
                    dom_ar_sites.update(ar_diag['domain_sites'])
                    if ar_diag['ess_values']:
                        acc_ess.append(torch.cat(ar_diag['ess_values']))
                    if ar_diag['max_alpha_values']:
                        acc_max_alpha.append(torch.cat(ar_diag['max_alpha_values']))
                    acc_uniq.extend(ar_diag['unique_fracs'])

                # 2c. Frozen V14.2 Self-Anchor KL
                if anchor_model is not None and recipe.lambda_anchor > 0:
                    with torch.no_grad():
                        with (torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()):
                            anc_logits, _ = anchor_model.denoise(
                                **anchor_model.feature_args(kd_dev), output_hidden_states=False
                            )
                    l_anc, _ = self_anchor_kl_loss(
                        kd_logits, anc_logits, kd_mask_dev, aa20_ids, temp=recipe.anchor_temp
                    )

                # 2d. ln_f Anti-Anisotropy Regularizer
                if recipe.lambda_iso > 0 and kd_hidden is not None:
                    res_m = kd_dev['residue_mask'].bool() & kd_dev['attention_mask'].bool()
                    l_iso = ln_f_isotropy_loss(kd_hidden, res_m, tau=recipe.iso_tau)

                kd_total = (
                    recipe.lambda_mlm * l_mlm
                    + recipe.lambda_ar * l_ar
                    + recipe.lambda_anchor * l_anc
                    + recipe.lambda_iso * l_iso
                )
                (kd_total / n_chunks).backward()

            step_mlm += float(l_mlm.detach().item()) / n_chunks
            step_ar += float(l_ar.detach().item()) / n_chunks
            step_anc += float(l_anc.detach().item()) / n_chunks
            step_iso += float(l_iso.detach().item()) / n_chunks
            step_tot += float(kd_total.detach().item()) / n_chunks

        # ---- Pass 3 (M4): Clean-View (`t=0`) AM-RADIO Multi-Teacher RepKD + Raw-Space Kernel Matching ----
        if use_repkd and projector_bank is not None and recipe.lambda_repkd > 0:
            raw_full = collator(records)
            full_sources = [getattr(rec, 'source', '') for rec in records]
            full_row_infos = extract_row_chains(raw_full, model.tokenizer, sources=full_sources)
            clean_view = build_clean_repkd_view(raw_full, model.tokenizer)
            clean_dev = {k: v.to(device, non_blocking=True) for k, v in clean_view.items()}
            rep_targets = router.compute_clean_repkd_targets(
                full_row_infos,
                allowed_teachers=list(repkd_teacher_dims.keys()),
                batch_size=16,
            )
            rep_scale = recipe.lambda_repkd
            if args.repkd_warmup_steps > 0 and step_id <= args.repkd_warmup_steps:
                rep_scale = recipe.lambda_repkd * (step_id / float(args.repkd_warmup_steps))
            # Final synchronized DDP backward across all student + projector parameters
            with (torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()):
                clean_logits, clean_hidden, l_repkd, rep_diag = ddp(
                    'repkd',
                    clean_dev,
                    targets=rep_targets,
                    w_tok=recipe.repkd_w_tok,
                    w_chain=recipe.repkd_w_chain,
                    w_rel=recipe.repkd_w_rel,
                    centered=recipe.repkd_centered,
                    align_mode=recipe.repkd_align_mode,
                    rel_mode=recipe.repkd_rel_mode,
                )
            # Also apply clean-view ln_f token & cross-sequence isotropy guards + norm/logit anchor + AA20 zero touch
            zero_clean = clean_logits.index_select(-1, aa20_ids).sum() * 0.0
            clean_iso = zero_clean
            if recipe.lambda_iso > 0 and clean_hidden is not None:
                clean_res_m = clean_dev['residue_mask'].bool() & clean_dev['attention_mask'].bool()
                clean_iso = clean_iso + ln_f_isotropy_loss(clean_hidden, clean_res_m, tau=recipe.iso_tau)
            l_seq_iso = zero_clean
            l_norm_anc = zero_clean
            l_clean_anc = zero_clean
            seq_iso_diag = dict(seq_cos_off=0.0, dom_cos_off=0.0, seq_cos_max=0.0, seq_norm=0.0, seq_mu_over_std=0.0)
            if clean_hidden is not None:
                clean_rec_m = (
                    clean_dev['residue_mask'].bool()
                    & clean_dev['attention_mask'].bool()
                    & clean_dev['target_slot_mask'].bool()
                )
                iso_domains = [info.domain for info in full_row_infos] if recipe.seq_iso_per_domain else None
                if recipe.lambda_seq_iso > 0:
                    l_seq_iso, seq_iso_diag = ln_f_seq_isotropy_loss(
                        clean_hidden, clean_rec_m, tau_seq=recipe.seq_iso_tau, domain_labels=iso_domains,
                    )
                else:
                    with torch.no_grad():
                        _, seq_iso_diag = ln_f_seq_isotropy_loss(
                            clean_hidden.detach(), clean_rec_m, tau_seq=recipe.seq_iso_tau, domain_labels=iso_domains,
                        )
                if anchor_model is not None and (recipe.lambda_norm_anchor > 0 or recipe.lambda_clean_anchor > 0):
                    with torch.no_grad():
                        with (torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()):
                            anc_clean_logits, anc_clean_hidden = anchor_model.denoise(
                                **anchor_model.feature_args(clean_dev), output_hidden_states=True,
                            )
                    if recipe.lambda_norm_anchor > 0 and anc_clean_hidden is not None:
                        l_norm_anc = ln_f_norm_anchor_loss(clean_hidden, anc_clean_hidden, clean_rec_m)
                    if recipe.lambda_clean_anchor > 0:
                        l_clean_anc, _ = self_anchor_kl_loss(
                            clean_logits, anc_clean_logits, clean_rec_m, aa20_ids, temp=recipe.anchor_temp,
                        )
            rep_total = (
                rep_scale * l_repkd
                + recipe.lambda_iso * clean_iso
                + recipe.lambda_seq_iso * l_seq_iso
                + recipe.lambda_norm_anchor * l_norm_anc
                + recipe.lambda_clean_anchor * l_clean_anc
            )
            rep_total.backward()
            step_repkd = float(l_repkd.detach().item())
            step_rep_tok = float(rep_diag['loss_tok'])
            step_rep_chain = float(rep_diag['loss_chain'])
            step_rep_rel = float(rep_diag['loss_rel'])
            step_seq_iso = float(l_seq_iso.detach().item())
            step_seq_cos_off = float(seq_iso_diag['seq_cos_off'])
            step_dom_cos_off = float(seq_iso_diag['dom_cos_off'])
            step_seq_cos_max = float(seq_iso_diag['seq_cos_max'])
            step_seq_norm = float(seq_iso_diag['seq_norm'])
            step_seq_mu_std = float(seq_iso_diag['seq_mu_over_std'])
            step_norm_anc = float(l_norm_anc.detach().item())
            step_clean_anc = float(l_clean_anc.detach().item())
            step_rep_rows = int(rep_diag['n_rows'])
            dom_rep_rows.update(rep_diag['domains'])
            step_tot += float(rep_total.detach().item())

        all_trainable_params = list(model.parameters()) + (list(projector_bank.parameters()) if projector_bank is not None else [])
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable_params, args.grad_clip).item())
        local_bad = 0 if (math.isfinite(grad_norm) and math.isfinite(step_tot)) else 1
        if world > 1:
            bad_t = torch.tensor([local_bad], dtype=torch.int32, device=device)
            dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)
            any_bad = int(bad_t.item()) > 0
        else:
            any_bad = local_bad > 0
        if any_bad:
            if local_bad:
                print(
                    f'[rank{rank}] Non-finite training state at step {step_id}: total={step_tot} '
                    f'dlm={step_dlm} mlm={step_mlm} ar={step_ar} anc={step_anc} iso={step_iso} '
                    f'grad_norm={grad_norm}',
                    flush=True,
                )
            if world > 1:
                dist.barrier()
            raise RuntimeError(f'Non-finite training state detected at step {step_id} (local_bad={local_bad})')

        optimizer.step()
        scheduler.step()
        state['step'] = step_id
        state['seen_records'] += args.global_batch

        acc_metrics['total'] += step_tot
        acc_metrics['dlm'] += step_dlm
        acc_metrics['mlm'] += step_mlm
        acc_metrics['ar'] += step_ar
        acc_metrics['anc'] += step_anc
        acc_metrics['iso'] += step_iso
        acc_metrics['repkd'] += step_repkd
        acc_metrics['rep_tok'] += step_rep_tok
        acc_metrics['rep_chain'] += step_rep_chain
        acc_metrics['rep_rel'] += step_rep_rel
        acc_metrics['seq_iso'] += step_seq_iso
        acc_metrics['seq_cos_off'] += step_seq_cos_off
        acc_metrics['dom_cos_off'] += step_dom_cos_off
        acc_metrics['seq_cos_max'] += step_seq_cos_max
        acc_metrics['seq_norm'] += step_seq_norm
        acc_metrics['seq_mu_std'] += step_seq_mu_std
        acc_metrics['norm_anc'] += step_norm_anc
        acc_metrics['clean_anc'] += step_clean_anc
        acc_metrics['gnorm'] += grad_norm
        acc_metrics['mlm_sites'] += step_mlm_sites
        acc_metrics['ar_sites'] += step_ar_sites
        acc_metrics['rep_rows'] += step_rep_rows
        win_steps += 1

        if step_id % args.log_every == 0 or step_id == 1 or step_id == args.max_steps:
            dt = max(1e-6, time.time() - t_window)
            # Reduce core loss stats across ranks for clean global telemetry
            stat_vec = torch.tensor(
                [
                    acc_metrics['total'] / win_steps,
                    acc_metrics['dlm'] / win_steps,
                    acc_metrics['mlm'] / win_steps,
                    acc_metrics['ar'] / win_steps,
                    acc_metrics['anc'] / win_steps,
                    acc_metrics['iso'] / win_steps,
                    acc_metrics['gnorm'] / win_steps,
                    acc_metrics['repkd'] / win_steps,
                    acc_metrics['rep_tok'] / win_steps,
                    acc_metrics['rep_chain'] / win_steps,
                    acc_metrics['rep_rel'] / win_steps,
                    acc_metrics['seq_iso'] / win_steps,
                    acc_metrics['seq_cos_off'] / win_steps,
                    acc_metrics['dom_cos_off'] / win_steps,
                    acc_metrics['seq_cos_max'] / win_steps,
                    acc_metrics['seq_norm'] / win_steps,
                    acc_metrics['seq_mu_std'] / win_steps,
                    acc_metrics['norm_anc'] / win_steps,
                    acc_metrics['clean_anc'] / win_steps,
                    float(acc_metrics['mlm_sites']),
                    float(acc_metrics['ar_sites']),
                    float(acc_metrics['rep_rows']),
                ],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(stat_vec)
                stat_vec[:19] /= world
            if rank == 0:
                ess_cat = torch.cat(acc_ess) if acc_ess else None
                ma_cat = torch.cat(acc_max_alpha) if acc_max_alpha else None
                row_log = dict(
                    step=step_id,
                    seen_records=state['seen_records'],
                    lr=float(optimizer.param_groups[0]['lr']),
                    loss_total=round(float(stat_vec[0].item()), 5),
                    loss_dlm=round(float(stat_vec[1].item()), 5),
                    loss_mlm=round(float(stat_vec[2].item()), 5),
                    loss_ar=round(float(stat_vec[3].item()), 5),
                    loss_anchor=round(float(stat_vec[4].item()), 5),
                    loss_iso=round(float(stat_vec[5].item()), 5),
                    loss_repkd=round(float(stat_vec[7].item()), 5),
                    loss_rep_tok=round(float(stat_vec[8].item()), 5),
                    loss_rep_chain=round(float(stat_vec[9].item()), 5),
                    loss_rep_rel=round(float(stat_vec[10].item()), 5),
                    loss_seq_iso=round(float(stat_vec[11].item()), 5),
                    seq_cos_off=round(float(stat_vec[12].item()), 4),
                    dom_cos_off=round(float(stat_vec[13].item()), 4),
                    seq_cos_max=round(float(stat_vec[14].item()), 4),
                    seq_norm=round(float(stat_vec[15].item()), 2),
                    seq_mu_std=round(float(stat_vec[16].item()), 3),
                    loss_norm_anc=round(float(stat_vec[17].item()), 5),
                    loss_clean_anc=round(float(stat_vec[18].item()), 5),
                    grad_norm=round(float(stat_vec[6].item()), 4),
                    mlm_sites=int(stat_vec[19].item()),
                    ar_sites=int(stat_vec[20].item()),
                    rep_rows=int(stat_vec[21].item()),
                    ess_mean=round(float(ess_cat.mean().item()), 3) if ess_cat is not None else None,
                    ess_min=round(float(ess_cat.min().item()), 3) if ess_cat is not None else None,
                    max_alpha_mean=round(float(ma_cat.mean().item()), 3) if ma_cat is not None else None,
                    unique_prop_frac=round(sum(acc_uniq) / len(acc_uniq), 3) if acc_uniq else None,
                    rank0_mlm_domains=dict(dom_mlm_sites),
                    rank0_ar_domains=dict(dom_ar_sites),
                    rank0_rep_domains=dict(dom_rep_rows),
                    steps_per_sec=round(win_steps / dt, 3),
                    max_vram_gb=round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == 'cuda' else 0.0,
                    elapsed_s=round(time.time() - t_start, 1),
                )
                train_log.write(json.dumps(row_log) + '\n')
                train_log.flush()
                print('TRAIN ' + json.dumps(row_log), flush=True)
            acc_metrics.clear()
            acc_ess.clear()
            acc_max_alpha.clear()
            acc_uniq.clear()
            dom_mlm_sites.clear()
            dom_ar_sites.clear()
            dom_rep_rows.clear()
            win_steps = 0
            t_window = time.time()

        if step_id % args.eval_every == 0 or step_id == args.max_steps:
            run_eval_and_save()
            model.train()
            if projector_bank is not None:
                projector_bank.train()

    if rank == 0:
        if train_log is not None:
            train_log.close()
        if eval_log is not None:
            eval_log.close()
        print(f'COMPLETE step={state["step"]}', flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
