"""Trace a frozen checkpoint's native EOS decisions on CPU; no score updates.

Activate conda pllm; python -B THIS_FILE --run ABSOLUTE_RUN --output ABSOLUTE_JSON.
Uses original held20 conditions, native greedy decoding, and read-only denoise
instrumentation. CPU float32 traces are diagnostics, not the historical GPU run.
"""
import argparse
import json
from pathlib import Path
import sys
import types
import torch

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))


def load_cpu(run):
    """Load the source-verified model in a fresh diagnostic process."""
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    # The frozen training snapshot predates live scripts/__init__.py. Bind its
    # namespace explicitly so the newer regular package cannot shadow it.
    provenance = json.loads((run / 'checkpoint/run_provenance.json').read_text())
    for name in ('scripts', 'scripts.research'):
        assert name not in sys.modules
        package = types.ModuleType(name)
        package.__path__ = [str(Path(provenance['source_root']).joinpath(*name.split('.')))]
        sys.modules[name] = package
    from downstream.diffusion_edit_eval import load
    return load(run / 'checkpoint', 'cpu')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--alpha-canvas', action='store_true',
                        help='Diagnostic only: retain a completely masked non-target alpha canvas')
    args = parser.parse_args()
    model, identity = load_cpu(args.run)
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from downstream.fixed_chain_eval import generate
    from dllm.pipelines.immune_llada.data.records import BioSeqChain
    plan = json.loads((args.run / 'plan.json').read_text())
    entries = json.loads(Path(plan['tcr']['data']).read_text())
    saved = {r['pmhc']: r for r in map(json.loads, (args.run / 'tcr-held20/designs.jsonl').read_text().splitlines())}
    results = []
    original = model.denoise
    active = []

    def traced(*positional, **features):
        logits, hidden = original(*positional, **features)
        target = features['target_slot_mask'] & features['attention_mask']
        ids = features['input_ids'][target].detach().cpu()
        probs = logits[target].float().softmax(-1)
        best = probs.argmax(-1)
        active.append(dict(iteration=len(active)+1, input_ids=ids.tolist(),
                           eos_probability=probs[:, model.tokenizer.eos_token_id].tolist(),
                           argmax_ids=best.tolist(), argmax_probability=probs.max(-1).values.tolist()))
        return logits, hidden

    model.denoise = traced
    try:
        with sequence_vocabulary(model):
            for key, row in saved.items():
                entry = entries[key]
                active = []
                conditions = [BioSeqChain(entry['mhc_pseudo'], 'mhc'),
                              BioSeqChain(entry['epitope'], 'peptide')]
                if args.alpha_canvas:
                    conditions.append(BioSeqChain('X','tcr_alpha',metadata={'synthetic_residue_mask':[1]}))
                result = generate(model, conditions,
                                  ['tcr_beta'], 142, steps=32, greedy=True,
                                  single_chain=not args.alpha_canvas)
                eos = model.tokenizer.eos_token_id
                ids = result['raw_input_ids']
                start = ids.index(model.tokenizer.special_id('<tcr>')) + 1
                final = ids[start:start+identity['first_chain_capacity']]
                assert len(final) == identity['first_chain_capacity']
                end = final.index(eos) if eos in final else None
                for i, step in enumerate(active):
                    after = active[i+1]['input_ids'] if i+1 < len(active) else final
                    changed = [j for j, (a, b) in enumerate(zip(step['input_ids'], after)) if a != b]
                    assert all(step['input_ids'][j] == model.tokenizer.mask_token_id for j in changed)
                    step['newly_committed_positions_1based'] = [j+1 for j in changed]
                    step['new_eos_positions_1based'] = [j+1 for j in changed if after[j] == eos]
                    step['final_first_eos_probability'] = step['eos_probability'][end] if end is not None else None
                historical = row['greedy_raw']
                item = dict(target=key, final_length=end,
                            whole_result_status=result['status'], chain_details=result['chain_details'],
                            historical_greedy_length=len(historical['chains'][0]),
                            exact_raw_match_to_historical=ids == historical['raw_input_ids'],
                            steps=result['steps'], trace=active)
                results.append(item)
                print(json.dumps({k:v for k,v in item.items() if k != 'trace'}), flush=True)
    finally:
        model.denoise = original
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(dict(identity=identity, device='cpu', precision='float32',
                       masked_alpha_canvas=args.alpha_canvas,
                       protocol='native greedy32 seed142; read-only forward trace',
                       results=results), stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
