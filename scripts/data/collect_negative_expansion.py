"""Collect traceable four-relation candidates without the historical 10x cap.

Activate pllm; run USE_TF=0 python -B -m scripts.data.collect_negative_expansion.
This writes candidates, not an accepted training release. Source negatives and
published inferred negatives retain distinct evidence types. VHH benchmark
train/validation/test partitions stay separate. Missing assays are not negatives.
"""
from collections import Counter, defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import re

from scripts.data.explore_negative_sources import ROOT, WORK, RAW, csv_rows
from scripts.data.rebuild_v7_from_v5 import sha, write, keys_for_row
from scripts.data.tcr_native.common import cdr3_core, norm_allele
from scripts.data.complete_v7_mhc import FASTA, B2M, PSEUDO, b2m_reference, resolve_context
from scripts.data.mhc_reference_resolution import HLAReference
from dllm.pipelines.immune_llada.data.records import BioSeqChain, BioSeqRecord
from dllm.pipelines.immune_llada.data.sources import _h3_core_from_chain
from dllm.pipelines.immune_llada.data.preprocessing.validators import add_schema_version
from dllm.pipelines.immune_llada.data.mhc import PseudoTable

AA = set('ACDEFGHIKLMNPQRSTVWY')
TRUE = {'true', '1', '1.0', 'yes'}
FALSE = {'false', '0', '0.0', 'no'}
PARENT = ROOT / 'data/prepared/immune_v8_unbinding_slots167_135_mhc_ab_expanded_20261026'


def valid_seq(seq):
    return bool(seq) and set(seq) <= AA


def task_family(row):
    roles = set(row['chain_roles'])
    if 'nanobody_vhh' in roles:
        return 'antigen_nb'
    if roles & {'antibody_heavy', 'antibody_light'}:
        return 'antigen_antibody'
    return 'tcr_pmhc' if 'mhc' in roles else 'tcr_peptide'


def audit_keys(row):
    """VHH uses the same heavy/H3 leakage checks while keeping its stored type."""
    view = dict(row, chain_roles=['antibody_heavy' if r == 'nanobody_vhh' else r for r in row['chain_roles']])
    return keys_for_row(view)


def receptor_identity(row):
    keys, _ = audit_keys(row)
    if keys.get('heavy'):
        return ('nb', normalized_vhh(keys['heavy'])) if 'nanobody_vhh' in row['chain_roles'] else ('ab', keys['heavy'])
    return ('tcr', keys.get('cdr3a', ''), keys.get('cdr3b', ''))


def interaction_identity(row):
    keys, _ = audit_keys(row)
    context = tuple((role, sequence) for role, sequence in zip(row['chain_roles'], row['chains'])
                    if role in ('antigen', 'peptide', 'mhc', 'antibody_light'))
    return receptor_identity(row) + (context,)


def normalized_vhh(sequence):
    """Match the supplied benchmark representation, with source substring evidence."""
    leader = 'MKYLLPTAAAGLLLLAAQPAMA'
    if sequence.startswith(leader):
        sequence = sequence[len(leader):]
    return re.sub(r'(?:QVTVSS|QVTSS)$', '', sequence.removesuffix('HHHHHH'))


class Collector:
    def __init__(self):
        self.files, self.counts, self.contexts = {}, defaultdict(Counter), {}
        self.reference, self.b2m, self.pseudo = HLAReference.from_fasta(FASTA), b2m_reference(), PseudoTable(PSEUDO)
        for path in (FASTA, B2M, PSEUDO):
            self.pin(path)

    def pin(self, path):
        path = Path(path)
        if str(path) not in self.files:
            self.files[str(path)] = sha(path)
        return self.files[str(path)]

    def mhc(self, allele):
        if not allele:
            return []
        allele = norm_allele(allele)
        if allele not in self.contexts:
            resolved = resolve_context(allele, self.reference, self.b2m)
            if resolved['accepted']:
                self.contexts[allele] = [BioSeqChain(e['sequence'], 'mhc', metadata=e['metadata'])
                                        for e in resolved['entries']]
            else:
                sequence, _ = self.pseudo.lookup(allele)
                self.contexts[allele] = ([BioSeqChain(sequence, 'mhc', metadata=dict(
                    mhc_allele=allele, mhc_representation='pseudo', resolution_status=resolved['status']))]
                    if valid_seq(sequence) else [])
        return self.contexts[allele]

    def tcr(self, a, b, peptide, allele, label, source, meta, split='candidate'):
        if not valid_seq(peptide) or not valid_seq(b) or (a and not valid_seq(a)):
            self.counts[source]['invalid_sequence'] += 1
            return None
        chains = list(self.mhc(allele)) + [BioSeqChain(peptide, 'peptide')]
        for sequence, role in ((b, 'tcr_beta'), (a, 'tcr_alpha')):
            if sequence:
                chains.append(BioSeqChain(sequence, role, {'CDR3': sequence},
                                         {'sequence_scope': 'core', 'observed_only': True}))
        meta = dict(meta, mhc_allele=allele, receptor_observation='CDR3_core_only',
                    relation_supervised=True, task_family='tcr_pmhc' if chains[0].role == 'mhc' else 'tcr_peptide')
        return add_schema_version(BioSeqRecord(chains, 'tcr_pmhc' if chains[0].role == 'mhc' else 'tcr_epitope',
            source, split, metadata=meta, labels={'relation': 'binding' if label else 'nonbinding'}).to_dict())

    def tenx(self):
        source, interactions = 'tenx_panel_expanded', {}
        for path in sorted((ROOT / 'data/tcr_native/10x').glob('*binarized_matrix.csv')):
            self.pin(path)
            with path.open() as stream:
                reader = csv.DictReader(stream)
                definitions = {}
                for column in reader.fieldnames:
                    match = re.match(r'^([ABC])(\d{2})(\d{2})_([ACDEFGHIKLMNPQRSTVWY]{7,20})_.+_binder$', column)
                    if match and '_NC_' not in column:
                        definitions[column] = (match[4], 'HLA-' + match[1] + '*' + match[2] + ':' + match[3])
                for number, raw in enumerate(reader, 2):
                    self.counts[source]['cells'] += 1
                    chains = defaultdict(list)
                    for part in raw['cell_clono_cdr3_aa'].split(';'):
                        if ':' in part:
                            role, seq = part.strip().split(':', 1)
                            chains[role].append(seq)
                    if len(chains['TRA']) != 1 or len(chains['TRB']) != 1:
                        self.counts[source]['ambiguous_or_missing_chain'] += 1
                        continue
                    if not any(raw[c].strip().lower() in TRUE for c in definitions):
                        self.counts[source]['no_positive_panel_control'] += 1
                        continue
                    a, b = (cdr3_core(chains[r][0], has_anchors=True) for r in ('TRA', 'TRB'))
                    for column, (peptide, allele) in definitions.items():
                        value = raw[column].strip().lower()
                        if value not in TRUE | FALSE:
                            self.counts[source]['missing_assay'] += 1
                            continue
                        label = value in TRUE
                        key = (a, b, peptide, allele)
                        if key not in interactions:
                            interactions[key] = [0, str(path), number, column, 0]
                        interactions[key][0] |= 2 if label else 1
                        interactions[key][4] += 1
        for (a, b, peptide, allele), (bits, path, number, column, count) in sorted(interactions.items()):
            if bits == 3:
                self.counts[source]['discordant_clone_target'] += 1
                continue
            row = self.tcr(a, b, peptide, allele, bits == 2, source, dict(
                evidence_kind='screen_panel_label', source_file=path, source_row=number,
                assay_column=column, observed_cells=count, qc='unique_TRA_TRB; panel_positive_control; no_conflict',
                source_release='https://zenodo.org/records/6952657'))
            if row:
                yield row

    def vhh(self):
        for target, directory, filename in (('hIL6', 'avida_hil6', 'AVIDa-hIL6.csv'),
                                             ('hTNFa', 'avida_htnfa', 'AVIDa-hTNFa.csv')):
            original = ROOT / 'data/nanobody_raw' / directory / filename
            mapping = original.parent / 'antigen_sequences.csv'
            self.pin(original); self.pin(mapping)
            antigens = {r['Ag_label']: r['Ag_sequence'].removesuffix('HHHHHH') for r in csv_rows(mapping)}
            lineage, labels = {}, defaultdict(set)
            for number, raw in enumerate(csv_rows(original), 2):
                key = (normalized_vhh(raw['VHH_sequence']), raw['Ag_label'])
                labels[key].add(raw['label'])
                lineage.setdefault(key + (raw['label'],), number)
            # Freeze source test pairs; a VHH can intentionally recur against
            # held-out antigen variants in the source's antigen-split benchmark.
            folder = ROOT / 'data/nanobody_raw/nbbench/hf_data' / target
            protected = set()
            for split in ('val', 'test'):
                path = folder / (split + '.csv'); self.pin(path)
                protected.update((normalized_vhh(r['VHH_sequence']), r['Ag_label']) for r in csv_rows(path))
            path = folder / 'train.csv'; self.pin(path)
            source = 'avida_' + target.lower()
            for number, raw in enumerate(csv_rows(path), 2):
                self.counts[source]['train_rows'] += 1
                sequence, antigen, label = raw['VHH_sequence'], antigens.get(raw['Ag_label']), raw['label']
                key = (normalized_vhh(sequence), raw['Ag_label'])
                if key in protected:
                    self.counts[source]['source_heldout_pair'] += 1
                    continue
                if key + (label,) not in lineage or labels[key] != {label}:
                    self.counts[source]['source_conflict_or_missing'] += 1
                    continue
                if not valid_seq(sequence) or not valid_seq(antigen or '') or raw.get('Ag_sequence', antigen) != antigen:
                    self.counts[source]['invalid_or_mismatched_sequence'] += 1
                    continue
                h3 = _h3_core_from_chain(sequence)
                if not h3:
                    self.counts[source]['unresolved_h3'] += 1
                    continue
                yield add_schema_version(BioSeqRecord(
                    [BioSeqChain(antigen, 'antigen'), BioSeqChain(sequence, 'nanobody_vhh')],
                    'nanobody_antigen', source, 'train', metadata=dict(relation_supervised=True,
                        task_family='antigen_nb', evidence_kind='screen_enrichment_label',
                        source_file=str(original), source_row=lineage[key + (label,)],
                        source_split_file=str(path), source_split_row=number,
                        source_split='train', antigen_label=raw['Ag_label'],
                        sequence_provenance='exact source substring; benchmark removes secretion leader and terminal tags',
                        split_protocol='NbBench supplied split; heldout antigen-VHH pairs protected'),
                    labels={'relation': 'binding' if label == '1' else 'nonbinding'},
                    identifiers={'heavy_h3_core': h3}).to_dict())

    def weber(self):
        path = ROOT / 'data/ppi_task_raw/raw/tdc_tcr_epitope/tdc_weber_tcr_epitope.csv'
        self.pin(path)
        for number, raw in enumerate(csv_rows(path), 2):
            label = raw['label'] == '1'
            row = self.tcr('', cdr3_core(raw['tcr'], has_anchors=True), raw['epitope_aa'], '', label,
                'tdc_weber_expanded', dict(source_file=str(path), source_row=number,
                    evidence_kind='source_positive' if label else 'published_inferred_negative',
                    negative_method='source_provided; not treated as direct negative binding assay'))
            if row:
                yield row


def collect():
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / 'candidate_records.jsonl'
    if path.exists():
        raise FileExistsError('Candidate output exists')
    collector, totals = Collector(), Counter()
    with path.open('w') as stream:
        for producer in (collector.tenx, collector.weber, collector.vhh):
            for row in producer():
                totals[(row['source'], row['labels']['relation'])] += 1
                stream.write(json.dumps(row, separators=(',', ':')) + '\n')
            print(json.dumps(dict(completed=producer.__name__, records=sum(totals.values()))), flush=True)
    write(WORK / 'candidates.json', dict(status='complete', records=sum(totals.values()),
        counts={s: dict(c) for s, c in collector.counts.items()},
        labels={s: {label: totals[s, label] for label in ('binding', 'nonbinding')}
                for s, _ in totals}, files=collector.files, records_sha256=sha(path),
        parent=str(PARENT), parent_manifest_sha256=sha(PARENT / 'dataset_manifest.json')))


if __name__ == '__main__':
    collect()
