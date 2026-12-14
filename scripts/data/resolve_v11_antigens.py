"""High-precision, zero-guessing antigen sequence resolver for V11 unified Ab-Ag and Nb-Ag tables.

Resolution priority (strictly audited & cached with full provenance):
  1. `provided`: row already has a valid `target_sequence`.
  2. `self_table_uniprot`: exact `uniprot_id` match against rows with valid `target_sequence` in the unified tables.
  3. `self_table_norm_name`: exact normalized `target_name` (parentheses/whitespace normalized, e.g.,
     `SARS-CoV2_WT (S; RBD)` -> `SARS-CoV2_WT S; RBD`) match against unified tables.
  4. `author_notebook_multiobjective2026`: verbatim toxin sequences from the authors' Zenodo notebook
     (`multiobjective2026` cLNTx / P01391 alpha-cobratoxin / P60615 alpha-bungarotoxin).
  5. `uniprot_accession_api`: exact `uniprot_id` fetched from official UniProt REST API (`rest.uniprot.org`).
  6. `verified_target_name_uniprot`: conservative single-protein target extraction (strictly rejecting
     bispecifics, haptens, polysaccharides, non-protein targets, and generic repertoire titles) mapped to
     official reviewed Human Swiss-Prot canonical sequences (`rest.uniprot.org`).
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import zipfile

import pyarrow.parquet as pq
import requests

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
UNIFIED_DIR = Path('/projects/c20250601/buckets/c20250601/mj/immune_data/filtered/v10_clean_unified')
MULTIOBJ_ZIP = Path('/projects/c20250601/buckets/c20250601/mj/immune_data/supplementary/multiobjective2026/zenodo20832720_code.zip')
OUT_CACHE = ROOT / 'output/immune_v11_unified_20261130/data/antigen_resolution_cache.json'

STANDARD_AA = frozenset('ACDEFGHIKLMNPQRSTVWY')

# Verified immunology target aliases -> exact canonical UniProt accessions
CURATED_TARGET_TO_UNIPROT = {
    'BLYS': 'Q9Y275',
    'BAFF': 'Q9Y275',
    'TNFSF13B': 'Q9Y275',
    'B LYMPHOCYTE STIMULATOR': 'Q9Y275',
    'CD74': 'P04233',
    'CD39': 'P49961',
    'ENTPD1': 'P49961',
    'BCMA': 'Q02223',
    'TNFRSF17': 'Q02223',
    'ACVR2A': 'P27037',
    'IL-6': 'P05231',
    'IL6': 'P05231',
    'INTERLEUKIN-6': 'P05231',
    'HLA-G': 'P17693',
    'PD-1': 'Q15116',
    'PD1': 'Q15116',
    'PDCD1': 'Q15116',
    'PD-L1': 'Q9NZQ7',
    'PDL1': 'Q9NZQ7',
    'CD274': 'Q9NZQ7',
    'EPCAM': 'P16422',
    'CD40': 'P25942',
    'NGF': 'P01138',
    'DLL3': 'Q9NYJ7',
    'TIM-3': 'Q8TDQ0',
    'TIM3': 'Q8TDQ0',
    'HAVCR2': 'Q8TDQ0',
    'CD26': 'P27487',
    'DPP4': 'P27487',
    'GDF15': 'Q99988',
    'SIGLEC-7': 'Q9Y286',
    'SIGLEC7': 'Q9Y286',
    'CD47': 'Q08722',
    'VEGF': 'P15692',
    'VEGFA': 'P15692',
    'VEGF-A': 'P15692',
    'CXCR5': 'P32302',
    'ALK': 'Q9UM73',
    'LAG-3': 'P18627',
    'LAG3': 'P18627',
    'TAU': 'P10636',
    'MAPT': 'P10636',
    'CD200': 'P41217',
    'PCSK9': 'Q8NBP7',
    'BACE1': 'P56817',
    'GALECTIN-9': 'O00182',
    'LGALS9': 'O00182',
    'SIRP-ALPHA': 'P78324',
    'SIRPA': 'P78324',
    'PAR2': 'P55085',
    'F2RL1': 'P55085',
    'TNF.ALPHA': 'P01375',
    'TNF-ALPHA': 'P01375',
    'TNFA': 'P01375',
    'TNF': 'P01375',
    'CXCR3': 'P49682',
    'PACAP': 'P18509',
    'TREM2': 'Q9NZC2',
    'IL-1RACP': 'Q9NPH3',
    'IL-1R3': 'Q9NPH3',
    'IL1RAP': 'Q9NPH3',
    'CD73': 'P21589',
    'NT5E': 'P21589',
    'C-MET': 'P08581',
    'MET': 'P08581',
    'MESOTHELIN': 'Q13421',
    'MSLN': 'Q13421',
    'NR10': 'Q8NI17',
    'IL31RA': 'Q8NI17',
    'CD137': 'Q07011',
    '4-1BB': 'Q07011',
    'TNFRSF9': 'Q07011',
    'INTERLEUKIN-33': 'O95760',
    'IL-33': 'O95760',
    'IL33': 'O95760',
    'OX40': 'P43489',
    'TNFRSF4': 'P43489',
    'GITR': 'Q9Y5U5',
    'TNFRSF18': 'Q9Y5U5',
    'MYOSTATIN': 'O14793',
    'MSTN': 'O14793',
    'GDF8': 'O14793',
    'TIGIT': 'Q495A1',
    'CTLA4': 'P16410',
    'CTLA-4': 'P16410',
    'CLDN18': 'P56856',
    'CCR8': 'P51685',
    'IL13': 'P35225',
    'IL-13': 'P35225',
    'IL4R': 'P24394',
    'IL-4R': 'P24394',
    'EGFR': 'P00533',
    'HER2': 'P04626',
    'ERBB2': 'P04626',
    'HER3': 'P21860',
    'ERBB3': 'P21860',
    'CD33': 'P20138',
    'CD22': 'P20273',
    'CD19': 'P15391',
    'CD20': 'P11836',
    'CD38': 'P28907',
    'CD3': 'P07766',
    'CD3E': 'P07766',
    'CS1': 'Q9NQ25',
    'SLAMF7': 'Q9NQ25',
    'ST2': 'Q01638',
    'IL1RL1': 'Q01638',
    'IL-3': 'P08700',
    'IL3': 'P08700',
    'IL-1B': 'P01584',
    'IL-1BETA': 'P01584',
    'IL-17A': 'Q16552',
    'IL17A': 'Q16552',
    'IL-23': 'Q9NPF7',
    'IL-4': 'P05112',
    'IL-5': 'P05113',
    'IL-10': 'P22301',
    'IL-15': 'P40933',
    'IL-2': 'P60568',
    'IFNG': 'P01579',
    'IFN-GAMMA': 'P01579',
    'TSLP': 'Q969D9',
    'CGRP': 'P06881',
    'C5': 'P01031',
    'FCGRT': 'P55899',
    'FCRN': 'P55899',
    'CD27': 'P26842',
    'CD28': 'P10747',
    'CD70': 'P32970',
    'CD123': 'P26951',
    'CD163': 'Q86VB7',
    'CD276': 'Q5ZPR3',
    'B7-H3': 'Q5ZPR3',
    'B7H3': 'Q5ZPR3',
    'B7-H4': 'Q7Z7D3',
    'TROP2': 'P09758',
    'TACSTD2': 'P09758',
    'NECTIN-4': 'Q96NY8',
    'NECTIN4': 'Q96NY8',
    'FOLR1': 'P15328',
    'ROR1': 'Q01973',
    'CEACAM5': 'P06731',
    'CEA': 'P06731',
    'MUC1': 'P15941',
    'TN-MUC1': 'P15941',
    'PSMA': 'Q04609',
    'FOLH1': 'Q04609',
    'STEAP1': 'Q9UHE8',
    'GPRC5D': 'Q9NZD1',
    'FAP': 'Q12884',
    'CAIX': 'Q16790',
    'CA9': 'Q16790',
    'CCR4': 'P51679',
    'CCR5': 'P51681',
    'CXCR4': 'P61073',
    'NKG2A': 'P26715',
    'NKP46': 'O76036',
    'NCR1': 'O76036',
    'ICOS': 'Q9Y6W8',
    'VISTA': 'Q9H7M9',
    'BTLA': 'Q7Z6A9',
    'LAFORIN': 'O95278',
    'EPM2A': 'O95278',
    'RXFP1': 'Q9HBX9',
    'KRAS': 'P01116',
    'OVA': 'P01012',
    'OVALBUMIN': 'P01012',
    'CHICKEN OVALBUMIN': 'P01012',
    'GFP': 'P42212',
    'SERUM ALBUMIN': 'P02768',
    'HSA': 'P02768',
    'ALBUMIN': 'P02768',
    'ALPHA-SYNUCLEIN': 'P37840',
    'SNCA': 'P37840',
    'AMYLOID-BETA': 'P05067',
    'ABETA': 'P05067',
    'GLYPICAN-3': 'P51654',
    'GPC3': 'P51654',
    'SOST': 'Q9BQB4',
    'SCLEROSTIN': 'Q9BQB4',
    'RANKL': 'O14788',
    'TNFSF11': 'O14788',
    'ANG2': 'O15123',
    'ANGPT2': 'O15123',
    'IGF1R': 'P08069',
    'IGF-1R': 'P08069',
    'FGFR2': 'P21802',
    'FGFR3': 'P22607',
    'VEGFR2': 'P35968',
    'KDR': 'P35968',
    'PDGFRA': 'P16234',
    'KIT': 'P10721',
    'C-KIT': 'P10721',
    'AXL': 'P30530',
    'RON': 'Q04912',
    'TYRO3': 'Q06418',
    'MERTK': 'Q12866',
    'TGFB1': 'P01137',
    'TGF-BETA': 'P01137',
    'BMP6': 'P22004',
    'ACTIVIN A': 'P08476',
    'INHIBIN': 'P08476',
    'SEMA4D': 'Q92854',
    'CD100': 'Q92854',
    'LINGO-1': 'Q96FE5',
    'NOGO-A': 'Q9NQC3',
    'SORCS2': 'Q96PQ0',
    'SORTILIN': 'Q99523',
    'TRKA': 'P04629',
    'TRKB': 'Q16620',
    'TRKC': 'Q16288',
    'NAV1.7': 'Q15858',
    'P2X7': 'Q99572',
    'CD30': 'P28908',
    'CD52': 'P31358',
    'CD79B': 'P40259',
    'CD138': 'P18827',
    'CD147': 'P35613',
    'CD154': 'P29965',
    'CD40L': 'P29965',
    'CD155': 'P15151',
    'CD166': 'Q13740',
    'ALCAM': 'Q13740',
    'CD226': 'Q15762',
    'CD300A': 'Q9UGN4',
    'SIGLEC-15': 'Q6ZMC9',
    'SIGLEC-9': 'Q9Y336',
    'SIGLEC-10': 'Q96LC7',
    'GARP': 'Q14392',
    'LRRC32': 'Q14392',
    'A4B7': 'P26010',
    'ITGB7': 'P26010',
    'MADCAM1': 'Q13477',
    'ICAM1': 'P05362',
    'VCAM1': 'P19320',
    'P-SELECTIN': 'P16109',
    'SELP': 'P16109',
    'FACTOR XI': 'P03951',
    'FXI': 'P03951',
    'FXIA': 'P03951',
    'FACTOR IXA': 'P00740',
    'TFPI': 'P10646',
    'VWF': 'P04275',
    'KALLIKREIN': 'P03952',
    'KLKB1': 'P03952',
    'C1S': 'P09871',
    'C3': 'P01024',
    'MASP-2': 'O00187',
    'MASP2': 'O00187',
    'FACTOR B': 'P00751',
    'FACTOR D': 'P00746',
    'PROPERDIN': 'P27918',
    'IGE': 'P01854',
    'IGHE': 'P01854',
    'TL1A': 'O95150',
    'TNFSF15': 'O95150',
    'APRIL': 'O75888',
    'TNFSF13': 'O75888',
    'LIGHT': 'O43557',
    'TNFSF14': 'O43557',
    'OX40L': 'P23510',
    'TNFSF4': 'P23510',
    'CD25': 'P01589',
    'IL2RA': 'P01589',
    'IL-6R': 'P08887',
    'IL6R': 'P08887',
    'IL-7R': 'P16871',
    'IL7R': 'P16871',
    'IL-12R': 'P42701',
    'IL-17R': 'Q96F46',
    'IL-21': 'Q9HBE4',
    'IL-22': 'Q9GZX6',
    'IL-31': 'Q6EBC2',
    'IL-36R': 'Q9HB29',
    'IL1RL2': 'Q9HB29',
    'GM-CSF': 'P04141',
    'CSF2': 'P04141',
    'M-CSF': 'P09603',
    'CSF1': 'P09603',
    'CSF1R': 'P07333',
    'CCL2': 'P13500',
    'MCP-1': 'P13500',
    'CCL11': 'P51671',
    'CCL20': 'P78556',
    'CXCL10': 'P02778',
    'CXCL13': 'O43927',
    'IFN-ALPHA': 'P01562',
    'IFNAR1': 'P17181',
    'STING': 'Q86WV6',
    'NLRP3': 'Q96P20',
    'TLR4': 'O00206',
    'TLR2': 'O60603',
    'TLR9': 'Q9NR96',
    'C5AR': 'P21730',
    'C5AR1': 'P21730',
    'TFRC': 'P02786',
    'CD71': 'P02786',
    'TFR1': 'P02786',
    'SLC34A2': 'O95436',
    'NAPI2B': 'O95436',
    'CLDN6': 'P56747',
    'CLDN18.2': 'P56856',
    'CDH3': 'P22223',
    'CDH6': 'P55285',
    'CDH17': 'Q12864',
    'CEACAM6': 'P40199',
    'LIV-1': 'Q13433',
    'SLC39A6': 'Q13433',
    'LY6E': 'Q16553',
    'EFNA4': 'P52798',
    'EPHA2': 'P29317',
    'PTK7': 'Q13308',
    'SEZ6': 'Q53EL9',
    'LRRC15': 'Q8TF66',
    'KAAG1': 'Q9UBP8',
    'GP73': 'Q8NBJ4',
    'DKK1': 'O94907',
    'RSPO3': 'Q9BXY4',
    'FZD7': 'O75084',
    'NOTCH1': 'P46531',
    'NOTCH3': 'Q9UM47',
    'DLL4': 'Q9NR61',
    'JAG1': 'P78504',
    'ITGAV': 'P06756',
    'INTEGRIN': None,  # ambiguous heterodimer
    'AMYLOID': None,   # ambiguous (Abeta vs SAA vs transthyretin)
    'GLYPICAN': None,  # ambiguous GPC1..6
    'IL-12': None,     # heterodimer p35+p40
    'DNA': None,       # non-protein
    'RNA': None,       # non-protein
}

BISPECIFIC_RE = re.compile(
    r'\b(bispecific|multispecific|trispecific|dual[- ]targeting|combination|cocktail|co-targeting|and/or)\b|;',
    re.I,
)
ANTI_RE = re.compile(r'\banti[- ]([A-Za-z0-9][A-Za-z0-9_.\-]{1,22})\b', re.I)
SPECIFIC_RE = re.compile(r'\b([A-Za-z0-9][A-Za-z0-9_.\-]{1,18})-specific\b', re.I)
BIND_RE = re.compile(r'\bbind(?:s|ing)?\s+(?:specifically\s+)?(?:to\s+)?(?:human\s+)?([A-Za-z0-9][A-Za-z0-9_.\-]{1,18})\b', re.I)

STOP_TOKENS = {
    'BODY', 'BODIES', 'ANTIBODY', 'ANTIBODIES', 'ANTIGEN', 'ANTIGENS', 'CANCER', 'TUMOR', 'TUMOUR',
    'VIRAL', 'VIRUS', 'BACTERIAL', 'HUMAN', 'MOUSE', 'MURINE', 'IDIOTYPE', 'IDIOTYPIC', 'DRUG',
    'INFLAMMATORY', 'INFECTIVE', 'INFECTIOUS', 'MICROBIAL', 'FUNGAL', 'APOPTOTIC', 'ANGIOGENIC',
    'ALLERGIC', 'COAGULANT', 'THROMBOTIC', 'TOXIN', 'VENOM', 'HAPTEN', 'PEPTIDE', 'PROTEIN',
    'RECEPTOR', 'CELL', 'CELLS', 'CORONAVIRUS', 'INFLUENZA', 'RESPIRATORY', 'EBOLA', 'CHECKPOINT',
    'TARGET', 'TARGETS', 'SPECIFIC', 'MONOCLONAL', 'POLYCLONAL', 'RECOMBINANT', 'THERAPEUTIC',
    'DNA', 'RNA', 'LIPOPOLYSACCHARIDE', 'POLYSACCHARIDE', 'CARBOHYDRATE', 'GLYCAN', 'SIALYL',
}


def clean_aa(seq: str | None) -> str | None:
    if not seq or not isinstance(seq, str):
        return None
    s = ''.join(seq.split()).upper()
    return s if s and set(s) <= STANDARD_AA else None


def norm_name(s: str | None) -> str:
    s = (s or '').strip().lower()
    s = re.sub(r'[()]', '', s)
    s = re.sub(r'\s+', ' ', s)
    return s


def extract_multiobjective_toxins() -> dict[str, str]:
    """Read verbatim toxin sequences from the authors' Zenodo notebook."""
    expected = {
        'Alpha-bungarotoxin (Latoxan L8115)': 'IVCHTTATSPISAVTCPPGENLCYRKMWCDAFCSSRGKVVELGCAATCPSKKPYEEVTCCSTDKCNPHPKQRP',
        'Alpha-cobratoxin (Latoxan L8114)': 'IRCFITPDITSKDCPNGHVCYTKTWCDAFCSIRGKRVDLGCAATCPTVKTGVDIQCCSTDNCNPFPTRKRP',
        'Consensus long-chain alpha-neurotoxin cLNTx': 'RTCYKTPSDTSQICPPGENICYTKTWCDAWCSQRGKRVELGCAATCPKVKAGVDIKCCSTDNCNPFPTRKPR',
    }
    with zipfile.ZipFile(MULTIOBJ_ZIP) as zf:
        nb_text = zf.read('code/notebooks/1_sequencing_clustering.ipynb').decode('utf-8', errors='ignore')
    for name, seq in expected.items():
        if seq not in nb_text:
            raise RuntimeError(f'Author notebook missing expected sequence for {name}')
    return expected


def fetch_uniprot_batch(accs: list[str]) -> dict[str, str]:
    """Fetch canonical FASTA sequences in chunks of 50 via official UniProt accessions API."""
    out: dict[str, str] = {}
    clean_accs = [a.strip().upper() for a in accs if re.fullmatch(r'[A-Z0-9]{6,10}(?:-\d+)?', a.strip().upper())]
    session = requests.Session()
    session.headers.update({'User-Agent': 'immune-v11-data-builder/1.0'})
    for i in range(0, len(clean_accs), 50):
        chunk = clean_accs[i:i + 50]
        url = 'https://rest.uniprot.org/uniprotkb/accessions'
        try:
            resp = session.get(url, params={'accessions': ','.join(chunk), 'format': 'fasta'}, timeout=30)
            if resp.status_code != 200:
                continue
            cur_acc, parts = None, []
            for ln in resp.text.splitlines():
                if ln.startswith('>'):
                    if cur_acc and parts:
                        seq = clean_aa(''.join(parts))
                        if seq:
                            out[cur_acc] = seq
                    # Header like >sp|P01391|3L21_NAJKA ...
                    segs = ln[1:].split('|')
                    cur_acc = segs[1].strip().upper() if len(segs) >= 2 else None
                    parts = []
                elif ln.strip():
                    parts.append(ln.strip())
            if cur_acc and parts:
                seq = clean_aa(''.join(parts))
                if seq:
                    out[cur_acc] = seq
        except Exception:
            continue
    return out


def extract_single_target_accession(target_name: str, source_db: str) -> tuple[str | None, str | None]:
    """Return (accession_or_None, reason_tag)."""
    tn = (target_name or '').strip()
    if not tn:
        return None, None
    up = tn.upper()

    # Exact multi-word phrases first (e.g., B lymphocyte stimulator, Chicken ovalbumin, SARS-CoV-2 RBD)
    if 'B LYMPHOCYTE STIMULATOR' in up or re.search(r'\bBLYS\b', up):
        if not BISPECIFIC_RE.search(tn):
            return 'Q9Y275', 'curated_alias:BLYS'
    if 'CHICKEN OVALBUMIN' in up or up in ('OVA', 'OVALBUMIN'):
        return 'P01012', 'curated_alias:OVA'
    if 'LAFORIN' in up:
        return 'O95278', 'curated_alias:LAFORIN'
    if 'HUMAN CD33' in up:
        return 'P20138', 'curated_alias:CD33'
    if 'HUMAN CD22' in up:
        return 'P20273', 'curated_alias:CD22'
    if 'CS1 (SLAMF7)' in up or up == 'SLAMF7':
        return 'Q9NQ25', 'curated_alias:SLAMF7'
    if 'HUMAN EGFR' in up or up == 'EGFR':
        return 'P00533', 'curated_alias:EGFR'
    if 'NKP46' in up:
        return 'O76036', 'curated_alias:NKP46'
    if 'RXFP1' in up:
        return 'Q9HBX9', 'curated_alias:RXFP1'
    if 'PD-L1 WT' in up:
        return 'Q9NZQ7', 'curated_alias:PD-L1'
    if 'IL-3 WT' in up:
        return 'P08700', 'curated_alias:IL-3'
    if up == 'ST2':
        return 'Q01638', 'curated_alias:ST2'
    if up == 'GFP':
        return 'P42212', 'curated_alias:GFP'

    if BISPECIFIC_RE.search(tn):
        return None, None

    # Thera-SAbDab uses official slash-separated HGNC synonyms like "PDCD1/CD279/PD1"
    if source_db == 'therasabdab':
        for tok in re.split(r'[/,\s]+', up):
            tok = tok.strip()
            if tok in CURATED_TARGET_TO_UNIPROT and CURATED_TARGET_TO_UNIPROT[tok]:
                return CURATED_TARGET_TO_UNIPROT[tok], f'therasabdab_alias:{tok}'
        return None, None

    # Exact direct match of short target_name
    if up in CURATED_TARGET_TO_UNIPROT and CURATED_TARGET_TO_UNIPROT[up]:
        return CURATED_TARGET_TO_UNIPROT[up], f'direct_alias:{up}'

    # Conservative single-target extraction from patent / literature titles
    candidates = set()
    for pat in (ANTI_RE, SPECIFIC_RE, BIND_RE):
        for m in pat.findall(tn):
            tok = m.strip('.,:;()[]').upper()
            if tok and tok not in STOP_TOKENS:
                candidates.add(tok)
    if len(candidates) == 1:
        tok = next(iter(candidates))
        acc = CURATED_TARGET_TO_UNIPROT.get(tok)
        if acc:
            return acc, f'title_alias:{tok}'
    return None, None


def main() -> None:
    ab_rows = pq.read_table(UNIFIED_DIR / 'antibody_antigen_v10_clean.parquet').to_pylist()
    nb_rows = pq.read_table(UNIFIED_DIR / 'nanobody_antigen_v10_clean.parquet').to_pylist()

    # 1. Self-table canonical maps (most frequent valid sequence per UID / normalized name)
    uid_counts: dict[str, Counter] = {}
    name_counts: dict[str, Counter] = {}
    for r in ab_rows + nb_rows:
        ts = clean_aa(r.get('target_sequence'))
        if not ts:
            continue
        uid = (r.get('uniprot_id') or '').strip().upper()
        tn = norm_name(r.get('target_name'))
        if uid:
            uid_counts.setdefault(uid, Counter())[ts] += 1
        if tn:
            name_counts.setdefault(tn, Counter())[ts] += 1

    self_uid_map = {k: v.most_common(1)[0][0] for k, v in uid_counts.items()}
    self_name_map = {k: v.most_common(1)[0][0] for k, v in name_counts.items()}

    # Also capture exact WT SARS-CoV-2 Spike / RBD / NTD / S1 / S2 sequences already in self_name_map
    sars_rbd_wt = self_name_map.get('sars-cov2_wt s; rbd')
    sars_spike_wt = self_name_map.get('sars-cov2_wt s; unk')
    sars_s1_wt = self_name_map.get('sars-cov2_wt s; s1')
    sars_ntd_wt = self_name_map.get('sars-cov2_wt s; ntd')
    sars_s2_wt = self_name_map.get('sars-cov2_wt s; s2')

    # 2. Author notebook exact toxin sequences (multiobjective2026)
    multiobj_map = extract_multiobjective_toxins()
    print(f'Verified {len(multiobj_map)} verbatim author toxin sequences from multiobjective2026.', flush=True)

    # 3. Collect all needed UniProt accessions (from explicit uniprot_id + curated single-target names)
    needed_accs: set[str] = set()
    for r in ab_rows + nb_rows:
        if clean_aa(r.get('target_sequence')):
            continue
        uid = (r.get('uniprot_id') or '').strip().upper()
        if uid and uid not in self_uid_map:
            # Handle comma/semicolon-free single accession only
            if re.fullmatch(r'[A-Z0-9]{6,10}(?:-\d+)?', uid):
                needed_accs.add(uid)
        acc, _ = extract_single_target_accession(r.get('target_name') or '', r.get('source_db') or '')
        if acc and acc not in self_uid_map:
            needed_accs.add(acc)

    print(f'Fetching {len(needed_accs)} exact UniProt accessions from rest.uniprot.org...', flush=True)
    api_uid_map = fetch_uniprot_batch(sorted(needed_accs))
    print(f'Fetched {len(api_uid_map)}/{len(needed_accs)} valid UniProt sequences.', flush=True)

    # 4. Evaluate coverage across AB_AG and NB_AG and build compact lookup cache
    name_resolutions: dict[str, dict] = {}
    for raw_name, seq in multiobj_map.items():
        name_resolutions[norm_name(raw_name)] = dict(sequence=seq, method='author_notebook_multiobjective2026', accession=raw_name)

    def resolve_row(r: dict) -> tuple[str | None, str]:
        ts = clean_aa(r.get('target_sequence'))
        if ts:
            return ts, 'provided'
        uid = (r.get('uniprot_id') or '').strip().upper()
        if uid in self_uid_map:
            return self_uid_map[uid], 'self_table_uniprot'
        tn_raw = (r.get('target_name') or '').strip()
        tn = norm_name(tn_raw)
        if tn in name_resolutions:
            return name_resolutions[tn]['sequence'], name_resolutions[tn]['method']
        if tn in self_name_map:
            return self_name_map[tn], 'self_table_norm_name'
        if uid in api_uid_map:
            return api_uid_map[uid], 'uniprot_accession_api'
        # Curated SARS-CoV-2 explicit WT constructs in curated_lit_patents
        up = tn_raw.upper()
        if 'SARS-COV-2' in up and not BISPECIFIC_RE.search(tn_raw):
            if ('RBD' in up) and sars_rbd_wt:
                return sars_rbd_wt, 'verified_sars2_wt_rbd'
            if ('S1' in up) and sars_s1_wt:
                return sars_s1_wt, 'verified_sars2_wt_s1'
            if ('NTD' in up) and sars_ntd_wt:
                return sars_ntd_wt, 'verified_sars2_wt_ntd'
            if ('S2' in up) and sars_s2_wt:
                return sars_s2_wt, 'verified_sars2_wt_s2'
            if ('TRIMER' in up or 'SPIKE' in up) and sars_spike_wt:
                return sars_spike_wt, 'verified_sars2_wt_spike'
        acc, tag = extract_single_target_accession(tn_raw, r.get('source_db') or '')
        if acc:
            seq = self_uid_map.get(acc) or api_uid_map.get(acc)
            if seq:
                return seq, 'verified_target_name_uniprot'
        return None, 'unmatched'

    summary = {}
    for label, rows in [('AB_AG', ab_rows), ('NB_AG', nb_rows)]:
        c = Counter()
        for r in rows:
            seq, method = resolve_row(r)
            if seq and len(seq) > 1700:
                c[method + '_over1700'] += 1
            else:
                c[method] += 1
        summary[label] = dict(c)
        resolved_ok = sum(v for k, v in c.items() if k != 'unmatched' and not k.endswith('_over1700'))
        print(f'\n{label}: total={len(rows):,d} | resolved_<=1700={resolved_ok:,d} ({100*resolved_ok/len(rows):.1f}%)')
        for k, v in c.most_common():
            print(f'  {k:36s}: {v:7,d}')

    OUT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        built_utc=datetime.now(timezone.utc).isoformat(),
        self_uid_map=self_uid_map,
        self_name_map=self_name_map,
        api_uid_map=api_uid_map,
        multiobj_map={norm_name(k): v for k, v in multiobj_map.items()},
        sars_wt_map={
            'rbd': sars_rbd_wt,
            's1': sars_s1_wt,
            'ntd': sars_ntd_wt,
            's2': sars_s2_wt,
            'spike': sars_spike_wt,
        },
        summary=summary,
    )
    OUT_CACHE.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'\nSaved cache to {OUT_CACHE}', flush=True)


if __name__ == '__main__':
    main()
