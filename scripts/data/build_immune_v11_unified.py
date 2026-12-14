"""Build immutable V11 unified immune training overlay from V10 + v10_clean_unified parquets.

Usage:
  PYTHONPATH=/project_c20250601/251105016/project/dllm_test USE_TF=0 \
    /project_c20250601/251105016/conda/envs/pllm/bin/python -B \
    /project_c20250601/251105016/project/dllm_test/scripts/data/build_immune_v11_unified.py

Design guarantees:
  1. Never modifies V10 shards, V10 index.json, or V10 validation/probe files.
  2. References all immutable V10 train & valid shards in-place and appends 6 clean V11 train shards.
  3. Independently verifies ZERO exact receptor overlap against ALL V10 valid shards (87,315 rows)
     plus token_valid and probe_valid.
  4. Resolves TCR-pMHC `mhc_allele` via V10's exact IMGT/HLA full-chain reference -> NetMHCpan
     34-aa pseudo fallback -> peptide-only fallback.
  5. Caps single-clone `prp2026` yeast-display negatives (`194,942` rows from 1 single TCR clone)
     deterministically at `--prp2026-neg-cap` (default 2,340 = 4x its 585 positives) so 1 clone
     does not hijack 83% of new TCR-pMHC complexes.
  6. Smoke-tests all 6 new shards through V141BERTCollator and V141DiffusionCollator before writing
     the final index.json.
"""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow.parquet as pq
import torch

from dllm.pipelines.immune_llada.data.mhc import PseudoTable, chain_entry
from dllm.pipelines.immune_llada.data.records import BioSeqRecord
from dllm.pipelines.immune_llada.fixed_chain.model import FixedChainConfig
from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import DiffusionRecipe
from dllm.pipelines.immune_llada.fixed_chain.v14_1 import (
    V141BERTCollator,
    V141DiffusionCollator,
    corrupt_views_v141,
    v141_bert_corrupt,
)
from dllm.pipelines.immune_llada.release_versions import DATA_INDEX as V10_INDEX_PATH
from scripts.data.complete_v7_mhc import FASTA, PSEUDO, b2m_reference, resolve_context
from scripts.data.mhc_reference_resolution import HLAReference
from scripts.data.resolve_v11_antigens import (
    BISPECIFIC_RE,
    OUT_CACHE as ANTIGEN_CACHE_PATH,
    extract_single_target_accession,
    norm_name,
)
from scripts.research.bert_mlm_data import sha, write_json

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
UNIFIED_DIR = Path('/projects/c20250601/buckets/c20250601/mj/immune_data/filtered/v10_clean_unified')
OUT_DATA_DIR = ROOT / 'data/prepared/immune_v11_unified_20261130'
OUT_INDEX_DIR = ROOT / 'output/immune_v11_unified_20261130/data'

STANDARD_AA = frozenset('ACDEFGHIKLMNPQRSTVWY')
RECEPTOR_ROLES = ('antibody_heavy', 'antibody_light', 'nanobody_vhh', 'nanobody_vnar', 'tcr_beta', 'tcr_alpha')


def clean_aa(seq: str | None) -> str | None:
    if not seq or not isinstance(seq, str):
        return None
    s = ''.join(seq.split()).upper()
    if not s or not set(s) <= STANDARD_AA:
        return None
    return s


def receptor_signature_from_chains(roles: list[str], chains: list[str], chain_meta: dict | None = None) -> tuple:
    parts = []
    meta = chain_meta or {}
    for i, (role, seq) in enumerate(zip(roles, chains)):
        if role in RECEPTOR_ROLES:
            syn = meta.get(str(i), {}).get('synthetic_residue_mask') or []
            obs = ''.join(aa for j, aa in enumerate(seq) if not syn or not syn[j])
            parts.append((role, obs))
    return tuple(sorted(parts))


def collect_v10_valid_receptor_keys(v10_index: dict) -> set[tuple]:
    keys: set[tuple] = set()
    for shard in v10_index['shards']:
        if shard['split'] != 'valid':
            continue
        with open(shard['path'], 'r') as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                rec = json.loads(ln)
                sig = receptor_signature_from_chains(rec['chain_roles'], rec['chains'], rec.get('chain_metadata'))
                if sig:
                    keys.add(sig)
    for fname in ('token_valid', 'probe_valid'):
        fpath = v10_index['files'].get(fname, {}).get('path')
        if fpath and Path(fpath).exists():
            with open(fpath, 'r') as fh:
                for ln in fh:
                    if not ln.strip():
                        continue
                    rec = json.loads(ln)['record']
                    sig = receptor_signature_from_chains(rec['chain_roles'], rec['chains'], rec.get('chain_metadata'))
                    if sig:
                        keys.add(sig)
    return keys


def relation_from_label(lbl: str | None) -> str | None:
    if lbl == 'Positive':
        return 'binding'
    if lbl == 'Negative':
        return 'nonbinding'
    return None


def make_record(
    *,
    task_type: str,
    chains: list[str],
    chain_roles: list[str],
    source: str,
    labels: dict | None = None,
    metadata: dict | None = None,
    chain_metadata: dict | None = None,
) -> dict:
    return {
        'task_type': task_type,
        'chains': chains,
        'chain_roles': chain_roles,
        'labels': labels or {},
        'metadata': metadata or {},
        'chain_metadata': chain_metadata or {},
        'source': source,
    }


def write_jsonl_and_offsets(records: list[dict], jsonl_path: Path, npy_path: Path, source: str) -> dict:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    offsets = array('Q')
    digest = hashlib.sha256()
    pos = 0
    with jsonl_path.open('wb') as fh:
        for rec in records:
            line = (json.dumps(rec, ensure_ascii=False, separators=(',', ':')) + '\n').encode('utf-8')
            offsets.append(pos)
            fh.write(line)
            digest.update(line)
            pos += len(line)
    arr = np.asarray(offsets, dtype=np.uint64)
    np.save(npy_path, arr)
    return {
        'path': str(jsonl_path.resolve()),
        'resolved_path': str(jsonl_path.resolve()),
        'source': source,
        'split': 'train',
        'sha256': digest.hexdigest(),
        'index': str(npy_path.resolve()),
        'index_sha256': sha(npy_path),
        'records': len(records),
        'original_records': len(records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prp2026-neg-cap', type=int, default=2340,
                        help='Deterministic cap for single-TCR prp2026 Negative rows (default 2340 = 4x its 585 Pos)')
    parser.add_argument('--max-antigen-len', type=int, default=1700)
    args = parser.parse_args()

    v10_index = json.loads(V10_INDEX_PATH.read_text())
    base_cfg = FixedChainConfig(**json.loads((Path(v10_index['data_dir']) / 'immune_config.json').read_text()))
    cap1 = base_cfg.first_chain_capacity - 1   # 166
    cap2 = base_cfg.second_chain_capacity - 1  # 134

    print('1. Loading V10 valid receptor keys for independent zero-leakage check...', flush=True)
    valid_keys = collect_v10_valid_receptor_keys(v10_index)
    print(f'   Loaded {len(valid_keys):,} V10 valid/probe receptor signatures.', flush=True)

    print('2. Loading IMGT/HLA + B2M + NetMHCpan pseudo MHC resolvers & antigen resolution cache...', flush=True)
    hla_ref = HLAReference.from_fasta(FASTA)
    b2m = b2m_reference()
    pseudo_table = PseudoTable(PSEUDO)
    mhc_cache: dict[str, tuple[str, list[dict]]] = {}

    ag_cache = json.loads(ANTIGEN_CACHE_PATH.read_text()) if ANTIGEN_CACHE_PATH.exists() else {}
    self_uid_map = ag_cache.get('self_uid_map', {})
    self_name_map = ag_cache.get('self_name_map', {})
    api_uid_map = ag_cache.get('api_uid_map', {})
    multiobj_map = ag_cache.get('multiobj_map', {})
    sars_wt_map = ag_cache.get('sars_wt_map', {})

    def resolve_antigen_seq(r: dict) -> tuple[str | None, str]:
        ts = clean_aa(r.get('target_sequence'))
        if ts:
            return ts, 'provided'
        uid = (r.get('uniprot_id') or '').strip().upper()
        if uid in self_uid_map:
            return self_uid_map[uid], 'self_table_uniprot'
        tn_raw = (r.get('target_name') or '').strip()
        tn = norm_name(tn_raw)
        if tn in multiobj_map:
            return multiobj_map[tn], 'author_notebook_multiobjective2026'
        if tn in self_name_map:
            return self_name_map[tn], 'self_table_norm_name'
        if uid in api_uid_map:
            return api_uid_map[uid], 'uniprot_accession_api'
        up = tn_raw.upper()
        if 'SARS-COV-2' in up and not BISPECIFIC_RE.search(tn_raw):
            if ('RBD' in up) and sars_wt_map.get('rbd'):
                return sars_wt_map['rbd'], 'verified_sars2_wt_rbd'
            if ('S1' in up) and sars_wt_map.get('s1'):
                return sars_wt_map['s1'], 'verified_sars2_wt_s1'
            if ('NTD' in up) and sars_wt_map.get('ntd'):
                return sars_wt_map['ntd'], 'verified_sars2_wt_ntd'
            if ('S2' in up) and sars_wt_map.get('s2'):
                return sars_wt_map['s2'], 'verified_sars2_wt_s2'
            if ('TRIMER' in up or 'SPIKE' in up) and sars_wt_map.get('spike'):
                return sars_wt_map['spike'], 'verified_sars2_wt_spike'
        acc, _ = extract_single_target_accession(tn_raw, r.get('source_db') or '')
        if acc:
            seq = self_uid_map.get(acc) or api_uid_map.get(acc)
            if seq:
                return seq, 'verified_target_name_uniprot'
        return None, 'unmatched'

    def resolve_mhc_entries(allele: str | None) -> tuple[str, list[dict]]:
        a = (allele or '').strip()
        if not a:
            return 'empty', []
        if a not in mhc_cache:
            res = resolve_context(a, hla_ref, b2m)
            if res['accepted']:
                mhc_cache[a] = ('full_hla', res['entries'])
            else:
                seq, status = pseudo_table.lookup(a)
                if seq:
                    entry = chain_entry(seq, representation='allele_pseudo34', origin='DTU_NetMHCpan_4.1')
                    entry['metadata']['mhc_allele'] = a
                    entry['metadata']['resolution_status'] = status
                    mhc_cache[a] = ('pseudo34', [entry])
                else:
                    mhc_cache[a] = ('unresolved', [])
        return mhc_cache[a]

    stats: dict[str, Counter] = {
        'ab_ag': Counter(),
        'ab_patent': Counter(),
        'nb_ag': Counter(),
        'nb_vhh': Counter(),
        'tcr_full': Counter(),
        'tcr_cdr3': Counter(),
    }

    # --- 1. Antibody-Antigen & Paired Patent/Curated Antibodies ---
    ab_ag_records: list[dict] = []
    ab_patent_records: list[dict] = []
    seen_ab_ag: set[tuple] = set()
    seen_ab_patent: set[tuple] = set()

    for r in pq.read_table(UNIFIED_DIR / 'antibody_antigen_v10_clean.parquet').to_pylist():
        vh = clean_aa(r.get('vh_sequence'))
        vl = clean_aa(r.get('vl_sequence'))
        if not (vh and vl and len(vh) <= cap1 and len(vl) <= cap2):
            stats['ab_ag']['skip_invalid_or_overcap'] += 1
            continue
        sig = receptor_signature_from_chains(['antibody_heavy', 'antibody_light'], [vh, vl])
        if sig in valid_keys:
            stats['ab_ag']['skip_valid_overlap'] += 1
            continue
        ag, ag_method = resolve_antigen_seq(r)
        rel = relation_from_label(r.get('binding_label'))
        if ag is not None and rel is not None:
            if len(ag) > args.max_antigen_len:
                stats['ab_ag']['skip_ag_too_long'] += 1
                continue
            dedup_key = (vh, vl, ag, rel)
            if dedup_key in seen_ab_ag:
                stats['ab_ag']['skip_dup'] += 1
                continue
            seen_ab_ag.add(dedup_key)
            ab_ag_records.append(make_record(
                task_type='antibody_antigen',
                chains=[ag, vh, vl],
                chain_roles=['antigen', 'antibody_heavy', 'antibody_light'],
                source='v11_ab_ag_complex',
                labels={'relation': rel},
                metadata={
                    'relation_supervised': True,
                    'task_family': 'antigen_antibody',
                    'antigen_resolution_method': ag_method,
                    'source_db': r.get('source_db'),
                    'sub_source': r.get('sub_source'),
                    'target_name': r.get('target_name'),
                    'uniprot_id': r.get('uniprot_id'),
                    'assay_type': r.get('assay_type'),
                    'v11_origin': 'antibody_antigen_v10_clean.parquet',
                },
            ))
            stats['ab_ag'][f'kept_{rel}'] += 1
            stats['ab_ag'][f'method_{ag_method}'] += 1
        else:
            # High-value paired therapeutic/patent/literature antibody without antigen sequence
            if (vh, vl) in seen_ab_patent:
                stats['ab_patent']['skip_dup'] += 1
                continue
            seen_ab_patent.add((vh, vl))
            ab_patent_records.append(make_record(
                task_type='antibody',
                chains=[vh, vl],
                chain_roles=['antibody_heavy', 'antibody_light'],
                source='v11_ab_patent_paired',
                labels={},
                metadata={
                    'relation_supervised': False,
                    'source_db': r.get('source_db'),
                    'sub_source': r.get('sub_source'),
                    'v11_origin': 'antibody_antigen_v10_clean.parquet',
                },
            ))
            stats['ab_patent']['kept'] += 1

    # --- 2. Nanobody-Antigen & Curated VHH ---
    nb_ag_records: list[dict] = []
    nb_vhh_records: list[dict] = []
    seen_nb_ag: set[tuple] = set()
    seen_nb_vhh: set[str] = set()

    for r in pq.read_table(UNIFIED_DIR / 'nanobody_antigen_v10_clean.parquet').to_pylist():
        vhh = clean_aa(r.get('vhh_sequence'))
        if not (vhh and len(vhh) <= cap1):
            stats['nb_ag']['skip_invalid_or_overcap'] += 1
            continue
        sig = receptor_signature_from_chains(['nanobody_vhh'], [vhh])
        if sig in valid_keys:
            stats['nb_ag']['skip_valid_overlap'] += 1
            continue
        ag, ag_method = resolve_antigen_seq(r)
        rel = relation_from_label(r.get('binding_label'))
        if ag is not None and rel is not None:
            if len(ag) > args.max_antigen_len:
                stats['nb_ag']['skip_ag_too_long'] += 1
                continue
            dedup_key = (vhh, ag, rel)
            if dedup_key in seen_nb_ag:
                stats['nb_ag']['skip_dup'] += 1
                continue
            seen_nb_ag.add(dedup_key)
            nb_ag_records.append(make_record(
                task_type='nanobody_antigen',
                chains=[ag, vhh],
                chain_roles=['antigen', 'nanobody_vhh'],
                source='v11_nb_ag_complex',
                labels={'relation': rel},
                metadata={
                    'relation_supervised': True,
                    'task_family': 'antigen_nb',
                    'antigen_resolution_method': ag_method,
                    'source_db': r.get('source_db'),
                    'sub_source': r.get('sub_source'),
                    'target_name': r.get('target_name'),
                    'assay_type': r.get('assay_type'),
                    'v11_origin': 'nanobody_antigen_v10_clean.parquet',
                },
            ))
            stats['nb_ag'][f'kept_{rel}'] += 1
            stats['nb_ag'][f'method_{ag_method}'] += 1
        else:
            if vhh in seen_nb_vhh:
                stats['nb_vhh']['skip_dup'] += 1
                continue
            seen_nb_vhh.add(vhh)
            nb_vhh_records.append(make_record(
                task_type='nanobody',
                chains=[vhh],
                chain_roles=['nanobody_vhh'],
                source='v11_nb_curated_vhh',
                labels={},
                metadata={
                    'relation_supervised': False,
                    'source_db': r.get('source_db'),
                    'sub_source': r.get('sub_source'),
                    'v11_origin': 'nanobody_antigen_v10_clean.parquet',
                },
            ))
            stats['nb_vhh']['kept'] += 1

    # --- 3. Full-length paired TCR-pMHC ---
    tcr_full_records: list[dict] = []
    seen_tcr_full: set[tuple] = set()
    for r in pq.read_table(UNIFIED_DIR / 'tcr_pmhc_fullchain_v10_clean.parquet').to_pylist():
        trb = clean_aa(r.get('trb_sequence'))
        tra = clean_aa(r.get('tra_sequence'))
        pep = clean_aa(r.get('peptide_sequence'))
        rel = relation_from_label(r.get('binding_label'))
        if not (trb and tra and pep and rel and len(trb) <= cap1 and len(tra) <= cap2 and len(pep) <= 64):
            stats['tcr_full']['skip_invalid_or_overcap'] += 1
            continue
        sig = receptor_signature_from_chains(['tcr_beta', 'tcr_alpha'], [trb, tra])
        if sig in valid_keys:
            stats['tcr_full']['skip_valid_overlap'] += 1
            continue
        mhc_kind, mhc_entries = resolve_mhc_entries(r.get('mhc_allele'))
        chains, roles, cmeta = [], [], {}
        for entry in mhc_entries:
            cmeta[str(len(chains))] = dict(entry['metadata'])
            chains.append(entry['sequence'])
            roles.append('mhc')
        chains.extend([pep, trb, tra])
        roles.extend(['peptide', 'tcr_beta', 'tcr_alpha'])
        if sum(len(x) for x in chains) + 320 > base_cfg.max_length:
            stats['tcr_full']['skip_budget'] += 1
            continue
        dedup_key = (tuple(chains), rel)
        if dedup_key in seen_tcr_full:
            stats['tcr_full']['skip_dup'] += 1
            continue
        seen_tcr_full.add(dedup_key)
        tcr_full_records.append(make_record(
            task_type='tcr_pmhc' if mhc_entries else 'tcr_epitope',
            chains=chains,
            chain_roles=roles,
            source='v11_tcr_pmhc_fullchain',
            labels={'relation': rel},
            metadata={
                'relation_supervised': True,
                'task_family': 'tcr_pmhc' if mhc_entries else 'tcr_peptide',
                'mhc_allele': r.get('mhc_allele') or '',
                'mhc_resolution': mhc_kind,
                'source_db': r.get('source_db'),
                'sub_source': r.get('sub_source'),
                'assay_type': r.get('assay_type'),
                'v11_origin': 'tcr_pmhc_fullchain_v10_clean.parquet',
            },
            chain_metadata=cmeta,
        ))
        stats['tcr_full'][f'kept_{rel}_{mhc_kind}'] += 1

    # --- 4. Compact CDR3 TCR-pMHC (from tcr_pmhc_all_v10_clean.parquet, with deterministic prp2026 neg cap) ---
    tcr_cdr3_records: list[dict] = []
    prp_neg_candidates: list[dict] = []
    seen_tcr_cdr3: set[tuple] = set()

    def build_tcr_cdr3_row(r: dict) -> tuple[str | None, dict | None]:
        trb = clean_aa(r.get('cdr3_trb'))
        tra = clean_aa(r.get('cdr3_tra'))
        pep = clean_aa(r.get('peptide_sequence'))
        rel = relation_from_label(r.get('binding_label'))
        if not (trb and pep and rel and len(trb) <= 40 and (tra is None or len(tra) <= 40) and len(pep) <= 64):
            return 'skip_invalid_or_overcap', None
        rec_roles = ['tcr_beta'] + (['tcr_alpha'] if tra else [])
        rec_seqs = [trb] + ([tra] if tra else [])
        sig = receptor_signature_from_chains(rec_roles, rec_seqs)
        if sig in valid_keys:
            return 'skip_valid_overlap', None
        mhc_kind, mhc_entries = resolve_mhc_entries(r.get('mhc_allele'))
        chains, roles, cmeta = [], [], {}
        for entry in mhc_entries:
            cmeta[str(len(chains))] = dict(entry['metadata'])
            chains.append(entry['sequence'])
            roles.append('mhc')
        chains.append(pep)
        roles.append('peptide')
        for rname, rseq in zip(rec_roles, rec_seqs):
            cmeta[str(len(chains))] = {'sequence_scope': 'cdr3_only', 'observed_only': True}
            chains.append(rseq)
            roles.append(rname)
        if sum(len(x) for x in chains) + 64 > base_cfg.max_length:
            return 'skip_budget', None
        dedup_key = (tuple(chains), rel)
        if dedup_key in seen_tcr_cdr3:
            return 'skip_dup', None
        seen_tcr_cdr3.add(dedup_key)
        rec = make_record(
            task_type='tcr_pmhc' if mhc_entries else 'tcr_epitope',
            chains=chains,
            chain_roles=roles,
            source='v11_tcr_pmhc_cdr3',
            labels={'relation': rel},
            metadata={
                'relation_supervised': True,
                'task_family': 'tcr_pmhc' if mhc_entries else 'tcr_peptide',
                'receptor_observation': 'CDR3_core_only',
                'mhc_allele': r.get('mhc_allele') or '',
                'mhc_resolution': mhc_kind,
                'source_db': r.get('source_db'),
                'sub_source': r.get('sub_source'),
                'v11_origin': 'tcr_pmhc_all_v10_clean.parquet',
            },
            chain_metadata=cmeta,
        )
        return f'kept_{rel}_{mhc_kind}', rec

    for r in pq.read_table(UNIFIED_DIR / 'tcr_pmhc_all_v10_clean.parquet').to_pylist():
        if r.get('sub_source') == 'prp2026' and r.get('binding_label') == 'Negative':
            prp_neg_candidates.append(r)
            continue
        status, rec = build_tcr_cdr3_row(r)
        stats['tcr_cdr3'][status] += 1
        if rec is not None:
            tcr_cdr3_records.append(rec)

    # Deterministically subsample prp2026 single-clone negatives to --prp2026-neg-cap
    prp_neg_candidates.sort(key=lambda x: hashlib.sha256(
        f"{x.get('cdr3_trb')}|{x.get('peptide_sequence')}".encode()
    ).hexdigest())
    prp_kept = 0
    for r in prp_neg_candidates:
        if prp_kept >= args.prp2026_neg_cap:
            stats['tcr_cdr3']['prp2026_neg_capped_out'] += 1
            continue
        status, rec = build_tcr_cdr3_row(r)
        stats['tcr_cdr3'][status] += 1
        if rec is not None:
            tcr_cdr3_records.append(rec)
            prp_kept += 1

    new_groups = [
        ('v11_ab_ag_complex', ab_ag_records),
        ('v11_ab_patent_paired', ab_patent_records),
        ('v11_nb_ag_complex', nb_ag_records),
        ('v11_nb_curated_vhh', nb_vhh_records),
        ('v11_tcr_pmhc_fullchain', tcr_full_records),
        ('v11_tcr_pmhc_cdr3', tcr_cdr3_records),
    ]

    # --- 5. Smoke-validate samples from EVERY new group through V14.1 BERT & Diffusion collators ---
    print('3. Smoke-validating samples from all 6 new groups through V14.1 collators & corruptors...', flush=True)
    bert_col = V141BERTCollator(base_cfg)
    diff_col = V141DiffusionCollator(base_cfg)
    recipe = DiffusionRecipe()
    for src_name, recs in new_groups:
        assert len(recs) > 0, f'Empty group {src_name}'
        sample = [BioSeqRecord.from_prepared_dict(x) for x in recs[:min(16, len(recs))]]
        b_bert = bert_col(sample)
        v141_bert_corrupt(b_bert, bert_col.tokenizer, torch.Generator().manual_seed(42))
        b_diff = diff_col(sample)
        corrupt_views_v141(b_diff, diff_col.tokenizer, torch.Generator().manual_seed(42), recipe)
        print(f'   [OK] {src_name:24s}: {len(recs):7,d} rows | bert_seq={tuple(b_bert["input_ids"].shape)} | diff_seq={tuple(b_diff["input_ids"].shape)}', flush=True)

    # --- 6. Write immutable V11 shards + offsets + index.json ---
    print('4. Writing V11 shards, .npy offsets, and index.json...', flush=True)
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(v10_index['data_dir']) / 'immune_config.json', OUT_DATA_DIR / 'immune_config.json')

    new_shards = []
    for src_name, recs in new_groups:
        jpath = OUT_DATA_DIR / 'train' / f'{src_name}-00000.jsonl'
        npath = OUT_INDEX_DIR / f'train_{src_name}-00000.npy'
        entry = write_jsonl_and_offsets(recs, jpath, npath, src_name)
        new_shards.append(entry)

    v11_shards = list(v10_index['shards']) + new_shards
    total_train = sum(s['records'] for s in v11_shards if s['split'] == 'train')
    total_valid = sum(s['records'] for s in v11_shards if s['split'] == 'valid')
    added_train = sum(s['records'] for s in new_shards)

    v11_index = dict(
        schema='immune.v11_unified_overlay.v1',
        release_label='V11',
        revision='unified_20261130',
        built_utc=datetime.now(timezone.utc).isoformat(),
        parent_index=str(V10_INDEX_PATH),
        parent_index_sha256=sha(V10_INDEX_PATH),
        data_dir=str(OUT_DATA_DIR),
        shards=v11_shards,
        files=v10_index['files'],  # identical token_valid / probe_train / probe_valid for apples-to-apples comparison
        records={'train': total_train, 'valid': total_valid},
        added_train_records=added_train,
        added_by_source={src: len(recs) for src, recs in new_groups},
        prp2026_neg_cap=args.prp2026_neg_cap,
        max_antigen_len=args.max_antigen_len,
    )
    index_path = OUT_INDEX_DIR / 'index.json'
    write_json(index_path, v11_index)

    summary = dict(
        status='passed',
        built_utc=v11_index['built_utc'],
        index_path=str(index_path),
        index_sha256=sha(index_path),
        v10_train_records=v10_index['records']['train'],
        v11_added_train_records=added_train,
        v11_total_train_records=total_train,
        v11_valid_records=total_valid,
        added_by_source=v11_index['added_by_source'],
        prp2026_neg_cap=args.prp2026_neg_cap,
        stats={k: dict(v) for k, v in stats.items()},
    )
    write_json(OUT_INDEX_DIR / 'build_summary.json', summary)
    print('\nBUILD_SUMMARY:', json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
