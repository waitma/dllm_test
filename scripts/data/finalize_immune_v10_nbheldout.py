"""Activate pllm; run this module after the heldout V10 build and independent audit.

Publish only the qualified candidate, preserving the previous release and all
training bindings. A changed live pointer requires investigation, not overwrite.
"""
import json
from pathlib import Path

from scripts.data.build_immune_v10_nbheldout import ROOT, WORK, sha, stamp, write


def main():
    candidate = json.loads((WORK / 'candidate_release.json').read_text())
    audit_path = WORK / 'independent_nbbench_audit/audit.json'
    audit = json.loads(audit_path.read_text())
    previous_path = WORK / 'previous_release_pointer.json'
    previous = json.loads(previous_path.read_text())
    assert sha(previous_path) == (WORK / 'previous_release_pointer.sha256').read_text().strip()
    assert audit['status'] == candidate['status'] == 'passed'
    assert audit['release_pointer_sha256'] == sha(WORK / 'candidate_release.json')
    assert audit['index_sha256'] == candidate['index_sha256'] == sha(candidate['index'])
    assert audit['records_scanned'] == candidate['records']
    index = json.loads(Path(candidate['index']).read_text())
    for field in ('manifest', 'binding', 'family_spec', 'mix_policy', 'verification'):
        assert sha(index[field]) == index[field + '_sha256'], field
    bank = json.loads((WORK / 'nbbench_bank.json').read_text())
    assert bank['files'] and all(Path(p).stem in ('val', 'test') for p in bank['files'])
    policy = json.loads(Path(index['mix_policy']).read_text())
    for path, digest in policy['inputs'].items():
        assert sha(path) == digest, path
        if '/nbbench/hf_data/' in path:
            assert Path(path).stem in ('val', 'test'), path
    for path, digest in json.loads((WORK / 'original_binding_controls.json').read_text()).items():
        assert sha(path) == digest, path
    assert sha(previous['index']) == previous['index_sha256']
    assert sha(previous['release_receipt']) == previous['release_receipt_sha256']
    assert sha(previous['verification']) == previous['verification_sha256']
    for path, digest in previous['source_snapshots'].items():
        assert sha(path) == digest, path
    for path, digest in audit['files'].items():
        assert sha(path) == digest, path
    pointer = ROOT / 'data/prepared/LATEST_V10.json'
    assert sha(pointer) == sha(previous_path), 'Live V10 pointer changed during rebuild'
    delivery = dict(status='passed', timestamp=stamp(),
        scope='NbBench val/test only; train overlap permitted; other protections inherited',
        candidate_release_sha256=sha(WORK / 'candidate_release.json'),
        index=candidate['index'], index_sha256=candidate['index_sha256'],
        independent_audit=str(audit_path), independent_audit_sha256=sha(audit_path),
        previous_pointer_snapshot=str(previous_path), previous_pointer_sha256=sha(previous_path),
        previous_records=previous['records'], records=candidate['records'],
        net_record_delta={s: candidate['records'][s] - previous['records'][s]
                          for s in ('train', 'valid')},
        base_removed=candidate['base_removed'], candidate_filters=candidate['candidate_filters'],
        protected_NbBench_files=len(bank['files']),
        protected_splits=['val', 'test'], excluded_protection_splits=['train'],
        downstream_files_unchanged=True, previous_release_preserved=True,
        training_bindings_unchanged=True, training_started=False)
    path = WORK / 'delivery_verification.json'
    write(path, delivery)
    write(pointer, dict(**candidate, delivery_verification=str(path),
                        delivery_verification_sha256=sha(path)))
    assert json.loads(pointer.read_text())['index_sha256'] == candidate['index_sha256']
    print(json.dumps(delivery, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
