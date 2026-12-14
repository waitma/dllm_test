"""Run train-only last-block overfit checks for the V8 binding debug.

Activate pllm, then use protenix_abtcr/bin/python SCRIPT --out NEW_ABSOLUTE_DIR.
The first seven frozen blocks are cached for 32 training examples. Cache/full
forward equivalence and real gradient/parameter changes are explicitly checked.
No test data, benchmark writes, or modifications to the active queue.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from scripts.downstream import run_v8_binding_ablation as a
from scripts.downstream.debug_v8_binding_ablation import score, RUN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(1)
    model, identity = a.load(a.REFERENCE/'checkpoint', 'cuda')
    initial = a.model_state(model)
    plan = a.read(RUN/'plan.json')
    configs = [('production', False, .001, .00001),
               ('fp32_readout', True, .001, .00001),
               ('balanced_lr_fp32', True, .0001, .0001)]
    a.write(args.out/'plan.json', dict(created_utc=a.now(), identity=identity,
        source_sha256=a.sha(__file__), source_plan_sha256=a.sha(RUN/'plan.json'),
        configs=configs, max_steps=300, n_training_examples=32, batch_size=32,
        criterion='train CE < 0.05 and train accuracy = 1; diagnostic only'))
    results = {}
    for task in ('t1-others_cdr3b', 't1-cdr3ab'):
        model.load_state_dict(initial, strict=True)
        model.eval().requires_grad_(False)
        protocol, cases, pairs, _ = a.task_data(task)
        case = cases['fold_1']
        # Distinct positive/negative input tuples from original training only.
        seen, selected, labels = set(), [], []
        for label in (0, 1):
            count = 0
            for row in np.flatnonzero(case['labels']['train'] == label):
                ix = int(case['indices']['train'][row])
                if ix in seen:
                    continue
                seen.add(ix); selected.append(ix); labels.append(label); count += 1
                if count == 16:
                    break
            assert count == 16
        tokens = torch.load(RUN/task/'tokens.pt', weights_only=True)
        batch, query = a.batch_tokens(tokens, selected, 'cuda')
        labels_t = torch.tensor(labels, device='cuda')
        ids = a.token_ids(model)
        block = model.backbone.transformer.blocks[-1]
        captured = []
        hook = block.register_forward_pre_hook(lambda module, inputs: captured.append(tuple(x.detach() for x in inputs)))
        with torch.no_grad(), a.autocast('cuda'):
            original_logits, _ = model.denoise(**batch)
        hook.remove()
        prefix, bias, positions = captured[0]

        def forward(fp32):
            with a.autocast('cuda'):
                h = block(prefix, bias, positions)
                h = model.backbone.transformer.ln_f(h)
                qh = h[torch.arange(len(query), device='cuda'), query]
                if not fp32:
                    # Preserve the production GEMM shape: BF16 projection of
                    # only query positions can round differently from all tokens.
                    return model.backbone.transformer.ff_out(h)[torch.arange(len(query), device='cuda'), query][:, ids].float()
            return F.linear(qh.float(), model.backbone.transformer.ff_out.weight[ids].float())

        with torch.no_grad():
            expected = original_logits[torch.arange(len(query),device='cuda'),query][:,ids].float()
            error = float((forward(False)-expected).abs().max())
            assert error < .02, error
        observed = batch['target_slot_mask'] & batch['attention_mask']
        # All observed residues, including CDR3, must be visible to the query.
        visible = bias[torch.arange(len(query),device='cuda'),:,query,:] > -1e20
        assert visible[observed[:,None,:].expand_as(visible)].all()
        task_results = dict(n=32, source='fold_1 original train only', unique_inputs=selected,
                            labels=labels, cached_prefix_max_logit_error=error,
                            last_block_query_can_attend_receptor=True, variants={})
        for name, fp32, head_lr, block_lr in configs:
            model.load_state_dict(initial, strict=True)
            optimizer, handles, manifest = a.configure(model, 'last_block_token_head',
                {**plan, 'head_lr':head_lr,'block_lr':block_lr})
            model.train()
            history, gradient = [], {}
            start = time.monotonic()
            for step in range(301):
                z = forward(fp32)
                loss = F.cross_entropy(z, labels_t)
                if step % 20 == 0 or step == 300 or float(loss) < .05:
                    s = score(np.array(labels), (z[:,1]-z[:,0]).detach().cpu().numpy())
                    history.append(dict(step=step, seconds=time.monotonic()-start, **s))
                    print(task, name, history[-1], flush=True)
                    if s['ce'] < .05 and s['accuracy'] == 1.:
                        break
                if step == 300:
                    break
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if step == 0:
                    gradient = {n: float(p.grad.norm()) for n,p in model.named_parameters()
                                if p.requires_grad and p.grad is not None}
                    assert any(v>0 for n,v in gradient.items() if 'blocks.7.' in n)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                optimizer.step()
            changed = a.assert_updates(model, initial, 'last_block_token_head')
            assert any('blocks.7.' in n for n in changed)
            model.eval()
            with torch.no_grad():
                local_logits = forward(fp32)
                with a.autocast('cuda'):
                    logits, full_hidden = model.denoise(**batch,output_hidden_states=True)
                if fp32:
                    full_logits = F.linear(full_hidden[torch.arange(32,device='cuda'),query].float(),
                                           model.backbone.transformer.ff_out.weight[ids].float())
                else:
                    full_logits = logits[torch.arange(32,device='cuda'),query][:,ids].float()
                final_error = float((full_logits-local_logits).abs().max())
                assert final_error < .02, final_error
            for hook in handles:
                hook.remove()
            task_results['variants'][name] = dict(history=history, initial_gradient_norms=gradient,
                changed_parameters=changed, full_model_final_logit_max_error=final_error,
                trainable=manifest, final=history[-1])
            a.write(args.out/(task+'.json'), task_results)
        results[task] = task_results
    a.write(args.out/'summary.json', dict(status='complete', completed_utc=a.now(), tasks=results))


if __name__ == '__main__':
    main()
