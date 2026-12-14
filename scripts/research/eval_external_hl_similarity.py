"""In pllm run python -Bu -m scripts.research.eval_external_hl_similarity on a local GPU."""
from dataclasses import replace
import json

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from dllm.pipelines.immune_llada.data.preprocessing.validators import validate_prepared_row
from scripts.research import train_v141_hl_similarity_pilot as pilot
from scripts.research.ab_vesm_teachers import OPHIUCHUS_AB_CKPT, TEACHER_WEIGHTS_ROOT, load_teacher_by_name
from scripts.research.bert_mlm_data import sha, write_json
from scripts.research.eval_gdpa1_protein_teachers import MODELS, chain_vectors

OUT = pilot.ROOT / 'output/diagnostics/external_hl_similarity_20261203'
WEIGHTS = {
    'V14.1 BERT 77M 62k': pilot.PARENT / 'model.safetensors',
    'BALM-paired': TEACHER_WEIGHTS_ROOT / 'BALM-paired/model.safetensors',
    'DPLM-650M': MODELS['DPLM-650M'] / 'pytorch_model.bin',
    'Ophiuchus-Ab': OPHIUCHUS_AB_CKPT,
}


def heldout_and_shuffles():
    path = pilot.DATA_DIR / 'heldout_512.json'
    digest = sha(path)
    assert digest == pilot.read(pilot.DATA_DIR / 'audit.json')['heldout_sha256']
    rows = [validate_prepared_row(r) for r in pilot.read(path) if r['source'] == 'oas_paired'][:256]
    assert len(rows) == 256 and all(r.split == 'valid' and r.chain_roles == pilot.ROLES for r in rows)
    assert all(not any(c.metadata.get('synthetic_residue_mask', [])) for r in rows for c in r.chains)
    observed = {tuple(r.sequences) for r in rows}
    assert len(observed) == len(rows)
    # A light sequence can occur twice. Exclude every known pair, even under a different row ID.
    used = [set() for _ in rows]
    rng = np.random.default_rng(pilot.SEED)
    shuffles = []
    while len(shuffles) < 4:
        perm = rng.permutation(len(rows)).tolist()
        lights = [rows[j].chains[1].sequence for j in perm]
        if any((r.chains[0].sequence, l) in observed or l in prior for r, l, prior in zip(rows, lights, used)):
            continue
        shuffles.append(perm)
        for prior, light in zip(used, lights):
            prior.add(light)
    return rows, shuffles, digest


def paired_vectors(teacher, batch):
    ophiuchus = teacher.name == 'ophiuchus_ab'
    encoded = [teacher._encode_pair(*r.sequences) for r in batch]
    pad = teacher.pad_id if ophiuchus else teacher.tokenizer.pad_token_id
    tokens = pad_sequence([torch.tensor(row[0]) for row in encoded], batch_first=True, padding_value=pad).cuda()
    if ophiuchus:
        chain_ids = pad_sequence([torch.tensor(row[1]) for row in encoded], batch_first=True).cuda()
        layer = teacher.model.num_layers
        hidden = teacher.model(tokens, chain_ids, repr_layers=[layer])['representations'][layer]
    else:
        hidden = teacher.model.base_model(input_ids=tokens, attention_mask=tokens.ne(pad)).last_hidden_state
    pooled = []
    for chain in (0, 1):
        vectors = []
        for index, (record, row) in enumerate(zip(batch, encoded)):
            seq = record.chains[chain].sequence
            positions = row[-2 + chain]
            assert row[0][positions] == [teacher.aa_tok_map[aa] for aa in seq]
            vectors.append(hidden[index, positions].float().mean(dim=0))
        pooled.append(F.normalize(torch.stack(vectors), dim=1).cpu())
    return pooled


@torch.inference_mode()
def collect(name, rows, shuffles):
    if name == 'DPLM-650M':
        chains = [c.sequence for r in rows for c in r.chains]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            by_seq = chain_vectors(name, MODELS[name], chains, 'cuda', pilot.BATCH)
        h, l = [F.normalize(torch.from_numpy(np.stack([by_seq[r.chains[i].sequence] for r in rows])), dim=1)
                for i in (0, 1)]
        return h, l, torch.stack([(h * l[perm]).sum(1) for perm in shuffles])

    if name == 'V14.1 BERT 77M 62k':
        model = pilot.load_model(pilot.PARENT).eval()
        collator = pilot.V141BERTCollator(model.config)

        def encode(batch):
            return pilot.chain_vectors(model, collator(batch))
    else:
        teacher = load_teacher_by_name({'Ophiuchus-Ab': 'ophiuchus_ab', 'BALM-paired': 'balm_paired'}[name])

        def encode(batch):
            return paired_vectors(teacher, batch)

    groups = []
    identity = list(range(len(rows)))
    for perm in [identity, *shuffles]:
        inputs = [replace(r, chains=[r.chains[0], rows[j].chains[1]]) for r, j in zip(rows, perm)]
        hs, ls = [], []
        for start in range(0, len(rows), pilot.BATCH):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                h, l = encode(inputs[start:start + pilot.BATCH])
            hs.append(h.cpu())
            ls.append(l.cpu())
        groups.append((torch.cat(hs), torch.cat(ls)))
    h, l = groups[0]
    return h, l, torch.stack([(a*b).sum(1) for a, b in groups[1:]])


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    rows, shuffles, digest = heldout_and_shuffles()
    plan = dict(heldout_sha256=digest, selection='first 256 oas_paired in audited heldout_512',
                n=len(rows), permutations=shuffles, seed=pilot.SEED,
                pooling='clean last-layer residue mean per chain; L2 normalize; cosine')
    write_json(OUT / 'plan.json', plan)
    results = {}
    for name, path in WEIGHTS.items():
        print('Evaluating', name, flush=True)
        h, l, permuted = collect(name, rows, shuffles)
        assert h.shape == l.shape and h.shape[0] == len(rows) and permuted.shape == (4, len(rows))
        sims = h @ l.T
        assert torch.isfinite(sims).all() and torch.isfinite(permuted).all()
        matched = sims.diag()
        off = sims[~torch.eye(len(rows), dtype=torch.bool)]
        gaps = matched.mean() - permuted.mean(dim=1)
        metrics = dict(matched_cos=matched.mean().item(), mismatched_posthoc=off.mean().item(),
                       posthoc_gap=(matched.mean()-off.mean()).item(), mismatched_input=permuted.mean().item(),
                       input_gap=gaps.mean().item(), gap_per_input_shuffle=gaps.tolist(),
                       matched_wins=int((matched > permuted).sum()), comparisons=permuted.numel())
        if name == 'V14.1 BERT 77M 62k':
            ref = pilot.read(pilot.OUT / 'parent/geometry.json')
            assert abs(ref['matched_cos'] - metrics['matched_cos']) < 2e-4
            assert abs(ref['mismatched_cos'] - metrics['mismatched_posthoc']) < 2e-4
        np.savez_compressed(OUT / (name + '.npz'), matched_cos=matched.numpy(),
                            posthoc_matrix=sims.numpy(), permuted_input_cos=permuted.numpy())
        results[name] = dict(input_mode='independent chains' if name == 'DPLM-650M' else 'joint chains',
                             weights=str(path), sha256=sha(path), **metrics)
        write_json(OUT / 'results.json', dict(plan=str(OUT / 'plan.json'), models=results))
        print(name, json.dumps(metrics), flush=True)
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
