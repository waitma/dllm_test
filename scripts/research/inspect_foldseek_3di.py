"""Inspect actual Foldseek 3Di on a fixed small sample of experimental Fabs.

Activate pllm, then run with a Python containing Biopython and matplotlib:
/project_c20250601/251105016/miniforge3/bin/python -B /project_c20250601/251105016/project/dllm_test/scripts/research/inspect_foldseek_3di.py --foldseek ABS_BINARY --output ABS_NEW_DIRECTORY
Reads the existing validated inventory and raw archive. No model training or
benchmark evaluation is performed. Source mmCIFs, per-chain mmCIFs, raw FASTAs,
residue mappings, descriptive statistics and plots are retained for inspection.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tarfile

from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB import MMCIFIO, MMCIFParser, Select
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np


ROOT = Path('/project_c20250601/251105016/project/dllm_test')
REGIONS = ['FR1', 'CDR1', 'FR2', 'CDR2', 'FR3', 'CDR3', 'FR4']
ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def region(key):
    n = int(key.split(':')[1])
    for upper, label in zip([26, 38, 55, 65, 104, 117], REGIONS):
        if n <= upper:
            return label
    return 'FR4'


class OnlyChain(Select):
    def __init__(self, model_id, chain_id):
        self.model_id, self.chain_id = model_id, chain_id

    def accept_model(self, model):
        return model.id == self.model_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return residue.id[0] == ' '


def fasta(path):
    records = {}
    key = None
    for line in path.read_text().splitlines():
        if line.startswith('>'):
            key = line[1:].split()[0]
            assert key not in records, key
            records[key] = ''
        else:
            assert key is not None
            records[key] += line.strip().upper()
    return records


def summarize(chains):
    result = []
    for role in ['h', 'l']:
        cohort = [c for c in chains if c['role'] == role]
        positions = defaultdict(Counter)
        for c in cohort:
            for key, token, valid in zip(c['keys'], c['three_di'], c['descriptor_valid']):
                if valid:
                    positions[key][token] += 1
        for label in REGIONS:
            counts = Counter()
            total = correct = covered = 0
            for c in cohort:
                for key, token, valid in zip(c['keys'], c['three_di'], c['descriptor_valid']):
                    if region(key) != label:
                        continue
                    total += 1
                    if not valid:
                        continue
                    counts[token] += 1
                    others = positions[key].copy()
                    others[token] -= 1
                    others += Counter()  # Discard zero counts after holding out this Fab.
                    if others:
                        prediction = sorted(others, key=lambda x: (-others[x], x))[0]
                        covered += 1
                        correct += prediction == token
            valid = sum(counts.values())
            entropy = -sum(n / valid * math.log2(n / valid) for n in counts.values()) if valid else None
            result.append(dict(role=role, region=label, residues=total, valid=valid,
                               masked=total-valid, distinct_states=len(counts), counts=dict(sorted(counts.items())),
                               marginal_entropy_bits=entropy,
                               position_baseline_covered=covered,
                               position_baseline_correct=correct,
                               position_baseline_accuracy=correct/covered if covered else None))
    return result


def plot(chains, output):
    cmap = ListedColormap(['#aaaaaa'] + [plt.get_cmap('tab20')(i) for i in range(20)])
    cmap.set_bad('white')
    fig, axes = plt.subplots(2, 1, figsize=(17, 12), constrained_layout=True)
    for ax, role in zip(axes, ['h', 'l']):
        cohort = [c for c in chains if c['role'] == role]
        keys = sorted({k for c in cohort for k in c['keys']}, key=lambda k: (int(k.split(':')[1]), k.split(':')[2]))
        indexes = {k: i for i, k in enumerate(keys)}
        arr = np.full((len(cohort), len(keys)), np.nan)
        for row, c in enumerate(cohort):
            for key, token, valid in zip(c['keys'], c['three_di'], c['descriptor_valid']):
                arr[row, indexes[key]] = 0 if not valid else 1 + ALPHABET.index(token)
        im = ax.imshow(arr, aspect='auto', interpolation='nearest', cmap=cmap, norm=BoundaryNorm(np.arange(-.5, 21.5), 21))
        for label in REGIONS:
            cols = [i for i, k in enumerate(keys) if region(k) == label]
            ax.text(np.mean(cols), -1.6, label, ha='center', fontsize=10)
            ax.axvline(min(cols)-.5, color='black', linewidth=.5)
        tick = [i for i, k in enumerate(keys) if int(k.split(':')[1]) % 10 == 0 and not k.split(':')[2]]
        ax.set_xticks(tick, [keys[i].split(':')[1] for i in tick])
        ax.set_yticks(range(len(cohort)), [c['instance'].removeprefix('pdb_0000').removesuffix('_H_L') for c in cohort], fontsize=7)
        ax.set_xlabel('IMGT residue number (insertions occupy additional columns)')
        ax.set_ylabel(role.upper() + ' chain: one row per Fab')
        ax.set_title('Experimental single-chain 3Di states: ' + role.upper(), pad=27)
    bar = fig.colorbar(im, ax=axes, fraction=.018, pad=.015, ticks=range(21))
    bar.ax.set_yticklabels(['invalid'] + list(ALPHABET))
    bar.set_label('3Di states (letters are not amino acid identities); white = no residue')
    fig.savefig(output/'imgt_3di_states.png', dpi=180)
    fig.savefig(output/'imgt_3di_states.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--foldseek', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sample-size', type=int, default=32)
    args = parser.parse_args()
    assert args.output.is_absolute() and args.foldseek.is_absolute()
    out = args.output
    if out.exists():
        raise FileExistsError(out)
    inventory = ROOT/'output/stage1_downstream_9770_20261025/experimental_structure/structures.json'
    archive = ROOT/'data/sabdab2_ml/raw/splits.tar.gz'
    records = json.loads(inventory.read_text())
    records = sorted(records, key=lambda r: hashlib.sha256(('20261109:' + r['instance']).encode()).hexdigest())[:args.sample_size]
    assert len(records) == args.sample_size
    out.mkdir(parents=True)
    for name in ['source_cif', 'chain_cif', 'db']:
        (out/name).mkdir()
    plan = dict(created_utc=datetime.now(timezone.utc).isoformat(), status='extracting',
                inventory=str(inventory), inventory_sha256=sha(inventory), archive=str(archive),
                archive_sha256=sha(archive), script_sha256=sha(__file__),
                foldseek_binary=str(args.foldseek), foldseek_binary_sha256=sha(args.foldseek),
                foldseek_version=subprocess.check_output([str(args.foldseek), 'version'], text=True).strip(),
                selection='First N sorted by SHA256(20261109:instance), before looking at 3Di',
                sample_size=len(records), threads=2, model_inference_executed=False,
                limitations=['Small descriptive sample of previously selected experimental Fabs; no held-out claim.',
                             'H and L extracted and encoded separately with original observed atoms; no complex/interface labels.',
                             'Unobserved residues are not reconstructed; endpoints and X states excluded from distribution and baseline.',
                             'Pinned encoder maps invalid descriptors to state 2 (D). All sampled N/CA/C atoms are finite and present, so only the first/last residues need descriptor masking.',
                             'B-factors are experimental, not pLDDT; no B-factor threshold applied.',
                             'Position-only leave-one-Fab-out baseline is descriptive within this sample, not a generalization result.'])
    write(out/'provenance.json', plan)
    write(out/'selected_records.json', records)
    wanted = {r['archive_member']: (i, r) for i, r in enumerate(records)}
    chains = []
    with tarfile.open(archive, 'r|gz') as tar:
        for member in tar:
            if member.name not in wanted:
                continue
            i, record = wanted.pop(member.name)
            raw = tar.extractfile(member).read()
            assert hashlib.sha256(raw).hexdigest() == record['cif_sha256']
            (out/'source_cif'/f'{i:03d}.cif').write_bytes(raw)
            structure = MMCIFParser(QUIET=True).get_structure(record['instance'], io.StringIO(raw.decode()))
            first = next(structure.get_models())
            for role in ['h', 'l']:
                residues = [r for r in first[record[role+'_chain']] if r.id[0] == ' ']
                seq = ''.join(protein_letters_3to1[r.resname] for r in residues)
                keys = [f'{role}:{r.id[1]}:{r.id[2].strip()}' for r in residues]
                assert seq == record[role] and keys == record[role+'_keys']
                assert np.allclose([r['CA'].coord for r in residues], record[role+'_ca'], atol=1e-5)
                # The pinned encoder requires complete N/CA/C neighborhoods. Do not
                # silently treat its default coil state as an observed descriptor.
                assert all(all(atom in r and np.isfinite(r[atom].coord).all() for atom in ['N', 'CA', 'C']) for r in residues)
                filename = f's{i:03d}{role}'
                writer = MMCIFIO()
                writer.set_structure(structure)
                writer.save(str(out/'chain_cif'/f'{filename}.cif'), OnlyChain(first.id, record[role+'_chain']))
                chains.append(dict(file_id=filename, instance=record['instance'], role=role, keys=keys, aa=seq,
                                   missing_backbone_atoms=sum(any(atom not in r for atom in ['N', 'CA', 'C']) for r in residues)))
            if len(chains) % 16 == 0:
                print(json.dumps(dict(phase='extracted', fabs=len(chains)//2)), flush=True)
            if not wanted:
                break
    assert not wanted, wanted
    commands = [
        [str(args.foldseek), 'createdb', str(out/'chain_cif'), str(out/'db/structure'), '--threads', '2', '--chain-name-mode', '1', '--coord-store-mode', '1', '-v', '2'],
        [str(args.foldseek), 'convert2fasta', str(out/'db/structure'), str(out/'aa.fasta'), '-v', '1'],
        [str(args.foldseek), 'lndb', str(out/'db/structure_h'), str(out/'db/structure_ss_h'), '-v', '1'],
        [str(args.foldseek), 'convert2fasta', str(out/'db/structure_ss'), str(out/'3di.fasta'), '-v', '1'],
    ]
    with (out/'foldseek.log').open('w') as log:
        for cmd in commands:
            print(json.dumps(cmd), flush=True)
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    aa, three = fasta(out/'aa.fasta'), fasta(out/'3di.fasta')
    assert aa.keys() == three.keys() and len(aa) == len(chains)
    for c in chains:
        candidates = [key for key in aa if key == c['file_id'] or key.startswith(c['file_id']+'_')]
        assert len(candidates) == 1, (c['file_id'], candidates)
        header = candidates[0]
        assert aa[header] == c['aa'], (header, aa[header], c['aa'])
        c.update(fasta_header=header, three_di=three[header])
        assert len(c['aa']) == len(c['three_di']) and not set(c['three_di'])-set(ALPHABET+'X')
        c['descriptor_valid'] = [0 < i < len(c['aa'])-1 and token != 'X' for i, token in enumerate(c['three_di'])]
    chains.sort(key=lambda c: c['file_id'])
    write(out/'chains.json', chains)
    with (out/'residues.tsv').open('w') as handle:
        handle.write('instance\trole\tseq_index\timgt_key\tregion\taa\tthree_di\tdescriptor_valid\n')
        for c in chains:
            for i, (key, aa, token) in enumerate(zip(c['keys'], c['aa'], c['three_di'])):
                handle.write(f"{c['instance']}\t{c['role']}\t{i}\t{key}\t{region(key)}\t{aa}\t{token}\t{int(c['descriptor_valid'][i])}\n")
    stats = summarize(chains)
    write(out/'region_statistics.json', stats)
    plot(chains, out)
    plan.update(status='complete', commands=commands, chains=len(chains), residues=sum(len(c['aa']) for c in chains),
                unknown_states=sum(c['three_di'].count('X') for c in chains),
                invalid_descriptor_positions=sum(sum(not valid for valid in c['descriptor_valid']) for c in chains),
                residues_missing_backbone_atoms=sum(c['missing_backbone_atoms'] for c in chains),
                aa_roundtrip_exact=True, source_cif_hashes_exact=True, source_ca_mapping_exact=True,
                artifact_sha256={name: sha(out/name) for name in ['selected_records.json', 'aa.fasta', '3di.fasta', 'chains.json', 'residues.tsv', 'region_statistics.json', 'imgt_3di_states.png', 'imgt_3di_states.pdf']})
    write(out/'provenance.json', plan)
    print(json.dumps({k: plan[k] for k in ['status', 'chains', 'residues', 'unknown_states', 'residues_missing_backbone_atoms']}), flush=True)


if __name__ == '__main__':
    main()
