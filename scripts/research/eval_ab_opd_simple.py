"""Evaluate V14.1 checkpoints in pllm: python -m scripts.research.eval_ab_opd_simple --ckpt LABEL=PATH --out JSON."""
import argparse
import json
from pathlib import Path

import torch
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import V141BERTModel
from scripts.research.train_ab_opd_simple_v1 import run_fast_ab_eval


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ckpt', action='append', required=True, help='label=/abs/checkpoint_dir')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=32)
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    summary = {}
    for spec in args.ckpt:
        label, path_str = spec.split('=', 1)
        ckpt_dir = Path(path_str)
        if not ckpt_dir.is_dir():
            print(f'[eval] Skip missing checkpoint {label}: {ckpt_dir}', flush=True)
            continue
        model = V141BERTModel.from_pretrained(ckpt_dir).to(device).eval().requires_grad_(False)
        metrics = run_fast_ab_eval(model, device, batch_size=args.batch_size)
        entry = {
            'checkpoint': str(ckpt_dir),
            'gdpa1_paper_main4': metrics.pop('gdpa1_main4'),
            'sab23h2_cdrh3_aar': metrics.pop('sab23h2_cdrh3'),
            'sab23h2_macro_aar': metrics.pop('sab23h2_macro'),
            **metrics,
        }
        summary[label] = entry
        print(f'[eval] {label}: ' + json.dumps({
            k: entry[k] for k in (
                'gdpa1_paper_main4', 'gdpa1_all5', 'specificity_acc',
                'm396_spearman', 'abag_auroc', 'sab23h2_cdrh3_aar', 'sab23h2_macro_aar'
            )
        }), flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'[eval] Saved summary -> {args.out}', flush=True)


if __name__ == '__main__':
    main()
