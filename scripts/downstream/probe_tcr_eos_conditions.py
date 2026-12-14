"""Factorial first-forward EOS diagnostic, never a benchmark generation result.

Activate pllm; python -B THIS_FILE --run ABS --training-audit ABS --output ABS.
For five A*02:01 cases, vary only MHC representation, missing-alpha layout,
and relation visibility. No reference beta residues or lengths enter the model.
"""
import argparse
import itertools
import json
from pathlib import Path
import torch
from trace_tcr_eos import load_cpu


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--training-audit', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    model, identity = load_cpu(args.run)
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
    from dllm.pipelines.immune_llada.fixed_chain.layout import FixedChainCollator
    from dllm.pipelines.immune_llada.data.grammar import GRAMMAR_RELATION_TOKENS
    train = json.loads(args.training_audit.read_text())
    record = train['representative_records']['EAAGIGILTV::full']['record']
    mhcs = [s for r,s in zip(record['chain_roles'], record['chains']) if r == 'mhc']
    assert record['chain_metadata']['0']['mhc_allele'] == 'A*02:01'
    assert [len(s) for s in mhcs] == [365,99]
    plan = json.loads((args.run/'plan.json').read_text())
    entries = json.loads(Path(plan['tcr']['data']).read_text())
    rows = []
    with torch.inference_mode(), sequence_vocabulary(model):
        for ep in ('EAAGIGILTV','LLLDRLNQL','YLQPRTFLL','ELAGIGILTV','NLVPMVATV'):
            key = ep+'_HLA-A*02:01'; entry = entries[key]
            for full_mhc, alpha_canvas, mask_relation in itertools.product((False,True), repeat=3):
                conditions = [BioSeqChain(s,'mhc') for s in (mhcs if full_mhc else [entry['mhc_pseudo']])]
                conditions.append(BioSeqChain(ep,'peptide'))
                if alpha_canvas:
                    conditions.append(BioSeqChain('X','tcr_alpha',metadata={'synthetic_residue_mask':[1]}))
                # GenerationRequest rejects repeated MHC roles. The native
                # record path accepts the training heavy-MHC + B2M layout;
                # generation mode hides the dummy beta before rendering.
                request = BioSeqRecord(conditions+[BioSeqChain('X','tcr_beta')],
                                       task_type='tcr',source='eos_condition_diagnostic')
                batch = FixedChainCollator.from_config(
                    model.config,mode='generation',target_roles=('tcr_beta',))([request])
                ids = batch['input_ids']
                ids[ids == model.tokenizer.special_id('<unknown>')] = model.tokenizer.special_id('<binding>')
                relation = torch.zeros_like(ids,dtype=torch.bool)
                for token in GRAMMAR_RELATION_TOKENS:
                    relation |= ids.eq(model.tokenizer.special_id(token))
                assert relation.any()
                if mask_relation:
                    ids.masked_fill_(relation,model.tokenizer.mask_token_id)
                target = batch['target_slot_mask'] & batch['attention_mask']
                assert int(target.sum()) == 167 and ids[target].eq(model.tokenizer.mask_token_id).all()
                logits,_ = model.denoise(**model.feature_args(batch))
                probs = logits[target].float().softmax(-1)
                eos = probs[:,model.tokenizer.eos_token_id]
                predicted = probs.argmax(-1).eq(model.tokenizer.eos_token_id).nonzero().flatten().tolist()
                row = dict(target=key,full_mhc=full_mhc,masked_alpha_canvas=alpha_canvas,
                           masked_relation=mask_relation, input_length=ids.shape[1],
                           relation_positions=relation[0].nonzero().flatten().tolist(),
                           first_argmax_eos_position_1based=predicted[0]+1 if predicted else None,
                           max_eos_p_first60=float(eos[:60].max()),
                           eos_p_at_positions={str(p):float(eos[p-1]) for p in (28,29,47)},
                           eos_probability=eos.tolist())
                rows.append(row)
                print(json.dumps({k:v for k,v in row.items() if k!='eos_probability'}),flush=True)
    with args.output.open('x') as stream:
        json.dump(dict(identity=identity,protocol='CPU float32, single forward, 2x2x2 conditions; no generation/scoring',
                       full_mhc_source=train['representative_records']['EAAGIGILTV::full']['path'],
                       rows=rows),stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
