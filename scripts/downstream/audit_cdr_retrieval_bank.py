"""Independently check raw training labels, visible features and bank exclusions.

Activate pllm; python THIS_FILE --run ABS_RETRIEVAL_RUN. This audit performs
no model queries or parameter selection and retains an explicit source receipt.
"""
import argparse
import ast
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream.run_cdr_edit_rounds import sha,write
from scripts.downstream.prepare_cdr_edit_rounds import receptor_key
from downstream.cdr_retrieval import encode_strings,REGIONS,ALPHABET


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);args=p.parse_args();folder=args.run/'retrieval_search'
    audit=json.loads((folder/'data_audit.json').read_text());bank=dict(np.load(folder/'bank.npz'))
    assert sha(folder/'bank.npz')==audit['bank_sha'] and len(bank['keys'])==audit['bank_records']
    valid_source=Path(audit['valid_source']);train_source=Path(audit['train_source'])
    assert sha(valid_source)==audit['valid_sha'] and sha(train_source)==audit['train_sha']
    valid=[json.loads(l) for l in valid_source.read_text().splitlines()]
    h={r['chains'][0] for r in valid};h3={r['regions']['0']['CDR3'] for r in valid}
    clusters={ast.literal_eval(r['metadata']['ab_cluster_key'])[0] for r in valid}
    origin=(folder/'bank.npz').resolve().parent.parent
    cases_path=origin/'sab23/cases.json'
    for r in json.loads(cases_path.read_text()):
        h.add(r['gold_h'])
        if r['mode']=='H3':h3.add(''.join(r['gold_h'][i] for i in r['mask_h']))
    requested={int(n):i for i,n in enumerate(bank['source_rows'])};assert len(requested)==len(bank['keys'])
    checked=0;last_requested=max(requested)
    for i,line in enumerate(train_source.open()):
        if i>last_requested:break
        if i not in requested:continue
        j=requested[i];r=json.loads(line);heavy,light=r['chains'];region=r['regions']['0']
        assert receptor_key(r)==bank['keys'][j] and heavy not in h
        loop=region['CDR3'];assert loop==bank['loops'][j] and loop not in h3
        assert ast.literal_eval(r['metadata']['ab_cluster_key'])[0] not in clusters
        assert set(heavy+light)<=set(ALPHABET) and len(loop)==int(bank['lengths'][j])
        assert ''.join(region[n] for n in REGIONS)==heavy
        begin=sum(len(region[n]) for n in REGIONS[:5]);end=begin+len(loop)
        assert heavy[begin:end]==loop
        a,b=encode_strings(heavy,light,begin,end)
        assert np.array_equal(a,bank['heavy'][j]) and np.array_equal(b,bank['light'][j])
        checked+=1
    assert checked==len(bank['keys'])
    previous=[]
    for p in [origin/'cohorts.json',origin/'round3_transition/cohorts.json',origin/'continuation_control/heldout.json',origin/'extended_1024/continuation_control/heldout.json']:
        previous.extend(json.loads(p.read_text()))
    prior_groups={x['group'] for x in previous};assert len(prior_groups)==2304
    held=json.loads((folder/'confirmation.json').read_text());assert len(held)==512
    assert not prior_groups&{x['group'] for x in held}
    for c in held:assert c['record']==valid[c['source_row']] and receptor_key(c['record'])==c['key']
    write(folder/'independent_bank_audit.json',dict(status='passed',bank_records=checked,source_rows_and_labels_replayed=True,
        visible_context_features_replayed_from_chain_strings=True,valid_and_sab23_full_heavy_and_h3_overlap=0,
        valid_heavy_cluster_overlap=0,confirmation_groups_disjoint_from_previous2304=True,
        bank_sha=audit['bank_sha'],sab23_cases_sha=sha(cases_path),source_sha=sha(__file__),
        limitations='Bank decontamination does not erase historical pretraining exposures or prove homology-unseen generalization'))
    print('INDEPENDENT BANK AUDIT PASSED',checked,flush=True)


if __name__=='__main__':main()
