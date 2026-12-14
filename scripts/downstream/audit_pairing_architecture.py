"""Read-only pairing diagnosis on original OAS validation records.

Activate pllm and protenix_abtcr; python -B ABS_FILE --action prepare, then
--action oas / --action ophiuchus in separate processes. No optimizer or sampling.
Native model contexts differ; common-alphabet CE is diagnostic, not a benchmark.
"""
import argparse
import hashlib
import json
import random
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
RUN = ROOT / 'output/downstream_generation/pairing_architecture_diagnosis_20261028'
OAS = ROOT / 'output/downstream_generation/oas_only_75m_step300000_pairing_free_eos_20261028'
AIR = ROOT.parent / 'airgen/AirGen-Dev'
AA = 'ACDEFGHIKLMNPQRSTVWY'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def prepare():
    RUN.mkdir(exist_ok=False)
    path = ROOT / 'data/prepared/immune_v5_receptor_completion/valid/oas-00000.jsonl'
    records = [json.loads(line) for line in path.open()]
    indices = random.Random(3401).sample(range(len(records)), 512)
    examples = []
    for i in indices[:64]:
        r = records[i]
        h, l = r['chains']
        candidates = [j for j in indices if j != i and len(records[j]['chains'][0]) == len(h)
                      and records[j]['chains'][0] != h and records[j]['chains'][1] != l]
        assert candidates
        # Exact length preserves all EOS/tail positions. Closest N-terminal
        # framework discourages using a gross length/framework mismatch.
        j = max(candidates, key=lambda j: sum(a == b for a, b in zip(h[:25], records[j]['chains'][0][:25])))
        cdr3 = r['regions']['1']['CDR3']
        start = l.index(cdr3)
        examples.append(dict(validation_index=i, record=r, matched_index=j,
                             matched_heavy=records[j]['chains'][0],
                             framework25_identity=sum(a == b for a, b in zip(h[:25], records[j]['chains'][0][:25])) / 25,
                             cdr3_start=start, cdr3_end=start + len(cdr3)))
    sources = [Path(__file__), ROOT / 'downstream/fixed_chain_eval.py',
               AIR / 'src/byprot/models/lm/modules/mint/modules.py',
               AIR / 'src/byprot/models/lm/modules/mint/model/esm2.py',
               AIR / 'src/byprot/models/lm/mint_dplm.py',
               AIR / 'src/byprot/models/lm/dplm_multichain.py', AIR / 'run/train.sh']
    sources += list((ROOT / 'dllm/pipelines/bioseq/ophiuchus').rglob('*.py'))
    write(RUN / 'plan.json', dict(created_utc=datetime.now(timezone.utc).isoformat(),
        data=str(path), data_sha256=sha(path), validation_records=len(records),
        selection_seed=3401, examples=examples, source_sha256={str(p): sha(p) for p in sources},
        prefix=[0, 3], light_noise=[.15, .5, .9, 1.], batch_size=4,
        conditions=['correct', 'matched_heavy', 'masked_heavy', 'cut_cross_chain'],
        score='natural-log CE on masked true light residues, normalized over 20 AA + EOS; CDR3 separately',
        caveats=['No training or generation. Shuffled heavies are counterfactuals, not experimentally verified negatives.',
                 'Native layout, initialization and objective remain different across models.',
                 'True light endpoints only locate offline training masks and diagnostics, never a generation protocol.']))
    print('PREPARED', len(examples), flush=True)


@contextmanager
def cut_cross(model, kind, features=None):
    if kind == 'oas':
        old_key, old_allowed = model.mask_key, model.layer_allowed
        from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
        heavy = features['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])
        def key(self, layer):
            return ('diagnostic_cut', layer)
        def allowed(self, layer, chains, positions, attention):
            base = old_allowed(layer, chains, positions, attention)
            return base & heavy[:, :, None].eq(heavy[:, None, :])
        model.mask_key = MethodType(key, model)
        model.layer_allowed = MethodType(allowed, model)
        try:
            yield
        finally:
            model.mask_key, model.layer_allowed = old_key, old_allowed
    else:
        def remove_cross(module, args, result):
            scores, values = result
            return scores.new_full(scores.shape, float('-inf')), values
        handles = [layer.multimer_attn.register_forward_hook(remove_cross) for layer in model.net.model.layers]
        try:
            yield
        finally:
            for h in handles:
                h.remove()


def setup(kind):
    import torch
    if kind == 'oas':
        from downstream.fixed_chain_eval import load
        model, identity = load(OAS / 'checkpoint', 'cuda')
    else:
        from dllm.pipelines.bioseq import MultiChainOphiuchusAbModel, load_ophiuchus_checkpoint
        ckpt = ROOT / 'model_weights/ophiuchus_ab/Ophiuchus-Ab/Ophiuchus-Ab.ckpt'
        model = MultiChainOphiuchusAbModel()
        missing, unexpected = load_ophiuchus_checkpoint(model, ckpt, device='cpu', strict=True)
        assert not missing and not unexpected
        model = model.eval().requires_grad_(False).cuda()
        identity = dict(checkpoint=str(ckpt), model_sha256=sha(ckpt), strict_load=True)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    identity['parameters'] = sum(p.numel() for p in model.parameters())
    common = model.tokenizer.encode_residues(AA)
    eos = model.tokenizer.eos_token_id if kind == 'oas' else model.eos_id
    return model, identity, common + [eos]


def inputs(model, kind, examples, prefix, rate):
    import torch
    hs = [x['record']['chains'][0] for x in examples]
    ls = [x['record']['chains'][1] for x in examples]
    selected, cdrs = [], []
    for ex, l in zip(examples, ls):
        gen = torch.Generator().manual_seed(991 + ex['validation_index'])
        sel = torch.rand(len(l), generator=gen) < rate
        sel[:prefix] = False
        selected.append(sel)
        cdrs.append(torch.arange(len(l)).ge(ex['cdr3_start']) & torch.arange(len(l)).lt(ex['cdr3_end']))
    if kind == 'oas':
        from dllm.pipelines.immune_llada.fixed_chain.layout import FixedChainCollator
        from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
        native = FixedChainCollator(model.config, mode='train')([x['record'] for x in examples])
        features = {k: v.cuda() for k, v in model.feature_args(native).items()}
        positions = features['role_ids'][0].eq(CHAIN_ROLE_TO_ID['antibody_light']).nonzero().flatten()
        hpos = features['role_ids'][0].eq(CHAIN_ROLE_TO_ID['antibody_heavy']).nonzero().flatten()
        ids = features['input_ids']; maskid = model.tokenizer.mask_token_id
        for b, (l, sel, ex) in enumerate(zip(ls, selected, examples)):
            gen = torch.Generator().manual_seed(1991 + ex['validation_index'])
            if float(torch.rand((), generator=gen)) < rate:
                ids[b, positions[len(l)]] = maskid
            ids[b, positions[:len(l)][sel.cuda()]] = maskid
        labels = native['input_ids'].cuda()[:, positions]  # features IDs have independent CUDA storage
        lpos = positions[None].expand(len(examples), -1)
    else:
        maskid = model.mask_id
        ids = torch.full((len(examples), 278), model.eos_id, device='cuda', dtype=torch.long)
        ids[:, 0] = ids[:, 150] = model.bos_id
        positions = torch.arange(151, 278, device='cuda'); hpos = torch.arange(1, 150, device='cuda')
        for b, (h, l) in enumerate(zip(hs, ls)):
            ids[b, 1:len(h)+1] = torch.tensor(model.tokenizer.encode_residues(h), device='cuda')
            ids[b, 151:151+len(l)] = torch.tensor(model.tokenizer.encode_residues(l), device='cuda')
        labels = ids[:, positions].clone()
        for b, (l, sel, ex) in enumerate(zip(ls, selected, examples)):
            gen = torch.Generator().manual_seed(1991 + ex['validation_index'])
            tail_sel = torch.rand(127-len(l), generator=gen).lt(rate).cuda()
            ids[b, positions[len(l):][tail_sel]] = maskid
            ids[b, positions[:len(l)][sel.cuda()]] = maskid
        chains = torch.cat([torch.zeros(150, dtype=torch.long), torch.ones(128, dtype=torch.long)]).cuda()
        features = dict(input_ids=ids, chain_ids=chains[None].expand(len(examples), -1))
        lpos = positions[None].expand(len(examples), -1)
    select_mask = torch.zeros_like(labels, dtype=torch.bool)
    cdr_mask = torch.zeros_like(select_mask)
    for b, (sel, cdr) in enumerate(zip(selected, cdrs)):
        select_mask[b, :len(sel)] = sel.cuda()
        cdr_mask[b, :len(sel)] = (sel & cdr).cuda()
    return features, labels, select_mask, cdr_mask, lpos, hpos


def forward(model, kind, features):
    return model.denoise(**features)[0] if kind == 'oas' else model(**features)


def metrics(logits, labels, selected, cdr, common, lpos):
    import torch
    v = logits.gather(1, lpos[:, :, None].expand(-1, -1, logits.shape[-1])).float()
    # Normalizing over identical symbols avoids comparing two different softmax alphabets.
    common = torch.tensor(common, device=v.device)
    p = v[:, :, common].log_softmax(-1)
    targets = labels[:, :, None].eq(common).long().argmax(-1)
    assert labels[selected][:, None].eq(common).any(-1).all()
    nll = -p.gather(-1, targets[:, :, None]).squeeze(-1)
    accuracy = p.argmax(-1).eq(targets)
    rows = []
    for b in range(len(labels)):
        rows.append(dict(nll_sum=float(nll[b][selected[b]].sum()), tokens=int(selected[b].sum()),
            correct=int(accuracy[b][selected[b]].sum()), cdr3_nll_sum=float(nll[b][cdr[b]].sum()),
            cdr3_tokens=int(cdr[b].sum()), cdr3_correct=int(accuracy[b][cdr[b]].sum())))
    return rows, p


def oas_attention(model, features, selected):
    """Observe exact native Q/K/V and outputs without replacing model forward."""
    import torch
    from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
    captured = []
    handles = []
    for index, block in enumerate(model.backbone.transformer.blocks):
        def pre(module, args, index=index):
            x, bias, pos, _ = args
            base = module.base; norm = base.attn_norm(x)
            q, k, v = base.q_proj(norm), base.k_proj(norm), base.v_proj(norm)
            if base.q_norm is not None: q, k = base.q_norm(q), base.k_norm(k)
            b, length, width = q.shape; heads = base.config.n_heads
            q, k = [a.view(b, length, heads, width // heads).transpose(1, 2) for a in (q, k)]
            if base.config.rope:q, k = base.rotary_emb(q, k, position_ids=pos)
            attn = (q.float() @ k.float().transpose(-1, -2) / (width // heads)**.5 + bias.float()).softmax(-1)
            hp = features['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])
            lp = features['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light'])
            mask = features['input_ids'].eq(model.tokenizer.mask_token_id)
            def mass(key):
                value = (attn * key[:, None, None, :]).sum(-1).mean(1)
                return float(value[selected].mean())
            captured.append(dict(layer=index+1, topology='intra' if index % 2 == 0 else 'global',
                heavy_mass=mass(hp), heavy_residue_mass=mass(hp & ~mask & features['input_ids'].ne(model.tokenizer.eos_token_id)),
                heavy_mask_tail_mass=mass(hp & mask), light_mass=mass(lp),
                same_light_mask_mass=mass(lp & mask), input_rms=float(x.float().square().mean().sqrt())))
            module._diagnostic_x = x.detach()
        def post(module, args, result, index=index):
            x = module._diagnostic_x
            captured[index]['block_update_over_input_rms'] = float((result[0].float()-x.float()).square().mean().sqrt() / x.float().square().mean().sqrt())
            del module._diagnostic_x
        handles.extend([block.register_forward_pre_hook(pre), block.register_forward_hook(post)])
    try:
        forward(model, 'oas', features)
    finally:
        for h in handles:h.remove()
    return captured


def run(kind):
    import torch
    from contextlib import nullcontext
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    plan = json.loads((RUN / 'plan.json').read_text())
    for path, expected in plan['source_sha256'].items():assert sha(path) == expected
    assert sha(plan['data']) == plan['data_sha256']
    model, identity, common = setup(kind)
    rows = []; gates = {}; extra = {}
    print('LOADED', kind, identity['parameters'], flush=True)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for prefix in plan['prefix']:
            for rate in plan['light_noise']:
                for start in range(0, len(plan['examples']), plan['batch_size']):
                    examples = plan['examples'][start:start+plan['batch_size']]
                    f, labels, selected, cdr, lpos, hpos = inputs(model, kind, examples, prefix, rate)
                    baseline = None
                    for condition in plan['conditions']:
                        feat = {k:v.clone() for k,v in f.items()}
                        if condition == 'matched_heavy':
                            for b, ex in enumerate(examples):
                                h = ex['matched_heavy']
                                tokens = model.tokenizer.encode_residues(h)
                                feat['input_ids'][b,hpos[:len(h)]] = torch.tensor(tokens, device='cuda')
                        if condition == 'masked_heavy':
                            for b, ex in enumerate(examples):
                                feat['input_ids'][b,hpos[:len(ex['record']['chains'][0])]] = model.tokenizer.mask_token_id
                        ctx = cut_cross(model, kind, feat) if condition == 'cut_cross_chain' else nullcontext()
                        with ctx:logits = forward(model, kind, feat)
                        per, probs = metrics(logits, labels, selected, cdr, common, lpos)
                        if condition == 'correct':baseline = probs.detach()
                        for j, result in enumerate(per):
                            result.update(validation_index=examples[j]['validation_index'],prefix=prefix,noise=rate,condition=condition)
                            result['mean_abs_probability_change'] = float((probs[j].exp()-baseline[j].exp()).abs()[selected[j]].mean()) if selected[j].any() else 0.
                            rows.append(result)
                    if prefix == 0 and rate == 1. and start == 0:
                        # Causal-cut correctness: same-length heavy substitutions must
                        # have no remaining route into the target light chain.
                        original = forward(model, kind, f)
                        changed = {k:v.clone() for k,v in f.items()}
                        for b,ex in enumerate(examples):
                            h=ex['matched_heavy'];tokens=model.tokenizer.encode_residues(h)
                            changed['input_ids'][b,hpos[:len(h)]]=torch.tensor(tokens,device='cuda')
                        with cut_cross(model, kind, f):a=forward(model,kind,f);b=forward(model,kind,changed)
                        delta=(a[:,lpos[0]][:,:,common]-b[:,lpos[0]][:,:,common]).abs().max()
                        assert float(delta) == 0.,float(delta)
                        gates['cross_cut_removes_heavy_dependency_max_logit_delta']=float(delta)
                        gates['native_heavy_dependency_max_logit_delta']=float((original[:,lpos[0]][:,:,common]-forward(model,kind,changed)[:,lpos[0]][:,:,common]).abs().max())
                        if kind=='oas':
                            from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
                            qmask=torch.zeros_like(f['attention_mask'])
                            for j,ex in enumerate(examples):qmask[j,lpos[j,:len(ex['record']['chains'][1])]]=True
                            extra['native_attention_full_mask_first4']=oas_attention(model,f,qmask)
                            shift={k:v.clone() for k,v in f.items()};receptor=shift['chain_ids'].ge(0)
                            shift['position_ids'][receptor]+=32
                            shifted=forward(model,kind,shift)
                            extra['all_chain_position_shift_max_logit_delta']=float((original[:,lpos[0]][:,:,common]-shifted[:,lpos[0]][:,:,common]).abs().max())
                            shift={k:v.clone() for k,v in f.items()};heavy=shift['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])
                            shift['position_ids'][heavy]+=32
                            shifted=forward(model,kind,shift)
                            extra['heavy_only_position_shift_max_logit_delta']=float((original[:,lpos[0]][:,:,common]-shifted[:,lpos[0]][:,:,common]).abs().max())
                print(kind,'DONE',prefix,rate,flush=True)
                write(RUN/f'{kind}_progress.json',dict(prefix=prefix,noise=rate,rows=len(rows)))
    if kind=='oas':
        extra['chain_bias_same_minus_cross']= (model.chain_bias[1]-model.chain_bias[0]).detach().float().cpu().tolist()
        # Exercise the ACTUAL inherited training corrupt() on real layouts.
        from dllm.pipelines.immune_llada.fixed_chain.layout import FixedChainCollator
        from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
        batch=FixedChainCollator(model.config)([e['record'] for e in plan['examples']])
        torch.manual_seed(3401);model.train();conditions=[]
        for _ in range(64):
            noised,targets,mask=model.corrupt(batch)
            hp=batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy'])&batch['eligible_mask']
            lp=batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light'])&batch['eligible_mask']
            ht=(mask&hp).sum(1)/hp.sum(1);lt=(mask&lp).sum(1)/lp.sum(1)
            conditions.extend(zip(ht.tolist(),lt.tolist()))
        model.eval()
        extra['training_corruption']=dict(samples=len(conditions),heavy_lt10_light_gt90=sum(h<.1 and l>.9 for h,l in conditions),
            heavy_clean_light_gt90=sum(h==0 and l>.9 for h,l in conditions),
            heavy_light_mask_fraction_correlation=float(torch.corrcoef(torch.tensor(conditions).T)[0,1]))
    groups=[]
    for prefix in plan['prefix']:
        for rate in plan['light_noise']:
            for condition in plan['conditions']:
                subset=[r for r in rows if (r['prefix'],r['noise'],r['condition'])==(prefix,rate,condition)]
                n=sum(r['tokens'] for r in subset);c=sum(r['cdr3_tokens'] for r in subset)
                groups.append(dict(prefix=prefix,noise=rate,condition=condition,
                    aa_nll=sum(r['nll_sum'] for r in subset)/n,aa_accuracy=sum(r['correct'] for r in subset)/n,
                    cdr3_nll=sum(r['cdr3_nll_sum'] for r in subset)/c,cdr3_accuracy=sum(r['cdr3_correct'] for r in subset)/c,
                    tokens=n,cdr3_tokens=c))
    write(RUN/f'{kind}_results.json',dict(status='complete',identity=identity,gates=gates,groups=groups,rows=rows,diagnostics=extra,
          script_sha256=sha(Path(__file__)),plan_sha256=sha(RUN/'plan.json')))
    print('COMPLETE',kind,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--action',required=True,choices=['prepare','oas','ophiuchus']);a=p.parse_args()
    prepare() if a.action=='prepare' else run(a.action)
