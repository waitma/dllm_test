"""Build manuscript tables from the canonical benchmark ledger, with provenance.

Run after activating pllm:
python /project_c20250601/251105016/project/dllm_test/scripts/research/sync_paper_results.py
Requires the verified_results.json receipt created by publish_diffusion_edit_results.collect.
Does not run evaluations or change the canonical ledger. Refuses inconsistent cells.
"""
import hashlib
import json
import re
from decimal import Decimal, ROUND_HALF_UP, localcontext
from pathlib import Path

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
PAPER = ROOT / 'paper'
AUDIT = ROOT / 'output/paper_results_update_20261026'
SOURCE = ROOT / 'downstream/benchmark/RESULTS.md'
TEXT = SOURCE.read_text()
VERIFIED = json.loads((AUDIT / 'verified_results.json').read_text())
REPORT = ROOT / 'PPT/20261027_项目进度汇报'
BERT_AUDIT_PATH = REPORT / 'data/bert_result_availability.json'
BERT = json.loads(BERT_AUDIT_PATH.read_text())
OUR_BERT = 'Ours BERT-247k [L]'
OUR_DIFFUSION = 'Ours Diffusion-76.5k [L]'
HISTORICAL_ONLY = {'t2a', 't3-broad-current', 't3-deep-paper', 't3-deep-current'}
BASELINES = {
    'kong': ['AntiBERTy [P]', 'Ophiuchus-Ab [P]'],
    'sab23': ['Ophiuchus-Ab [P]', 'IgGM (IgFold) [P]'],
    'pairing': ['Ophiuchus-Ab, prefix 3 [P]', 'Ophiuchus-Ab, prefix 0 [P]'],
    'specificity': ['Ophiuchus-Ab [P]', 'Ophiuchus-Ab, current eval [L]'],
    'gdp': ['Ophiuchus-Ab [P]', 'Ophiuchus-Ab, reference CV [R]'],
    'm396': ['Ophiuchus-Ab [P]', 'Ophiuchus-Ab, current eval [L]'],
    'm396-grouped': ['Ophiuchus-Ab, current eval [L]'],
    't1-1': ['epiTCR [P]', 'TEIM [P]'],
    't1-2': ['TEPCAM [P]', 'TCRGP [P]', 'TCR-H [P]'],
    't1-3': ['TCRGP-AB [P]', 'NetTCR-AB [P]'],
    't1-4': ['TCRconv-fullAB [P]', 'TCRconv-fullA [P]'],
    'uptcr-paper': ['EPACT [P]', 'UpTCR [P]'],
    'uptcr-local': [],
    't4-sparse13': ['TCRT5 [A]', 'GRATCR [A]'],
    't4-held20': ['TcrDesign [R]', 'TCRDiff [R]'],
}
SELECTION_REASONS = {
    'kong': 'Retain the strongest published H1/H2 reference and the strongest H3 reference.',
    'sab23': 'Retain the all-column published leader and the next strongest H3 structural baseline.',
    'pairing': 'Retain both published prefix conditions; do not rank across prefix protocols.',
    'specificity': 'Retain the published reference and the audited current official-weight local control; remove duplicate historical rerun.',
    'gdp': 'Retain the published reference and reference-CV rerun; their pooling differs from Ours.',
    'm396': 'Retain the published missing-value row and current official-weight local control; remove duplicate historical local run.',
    'm396-grouped': 'Retain the available official-weight local control for the grouped protocol.',
    't1-1': 'epiTCR leads published seen-test/seen-independent AUROC; TEIM leads unseen-independent AUROC.',
    't1-2': 'TEPCAM, TCRGP and TCR-H lead published AUROC in seen-test, seen-independent and unseen-independent, respectively.',
    't1-3': 'TCRGP-AB leads seen splits; NetTCR-AB supplies the strongest reported unseen AUROC.',
    't1-4': 'Retain the full-AB baseline and one tied single-chain reference; fullA/fullB reported values are identical.',
    'uptcr-paper': 'Retain UpTCR and EPACT, the two strongest reported AUROC references across the shown splits.',
    'uptcr-local': 'Own released-package results only; keep separate from the published split table.',
    't4-sparse13': 'Retain TCRT5 (sequence recovery/F1) and GRATCR (edit distance); both official artifacts use 1000 candidates per target.',
    't4-held20': 'Retain both available historical reference methods, with coverage visible.',
}
TABLES = []
DECIMAL_TOKEN = re.compile(
    r'(?:(?<![\w.])|(?<=\\pm))'
    r'[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+)'
    r'(?:[eE][+-]?\d+)?(?![\w.])'
)


def two_decimal_cell(value):
    """Round displayed metric tokens; leave counts, coverage and labels intact."""
    def replace(match):
        with localcontext() as context:
            context.prec = max(50, len(match[0]) + abs(Decimal(match[0]).adjusted()) + 10)
            rounded = Decimal(match[0]).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
        if rounded == 0:
            rounded = abs(rounded)
        return format(rounded, '.2f')
    return DECIMAL_TOKEN.sub(replace, str(value))


def two_decimal_rows(rows):
    # Column zero is always a model/task identifier, never a metric.
    return [[row[0], *[two_decimal_cell(value) for value in row[1:]]] for row in rows]


def format_frozen_reference_tables():
    """Keep the five published appendix tables reproducible at raw precision."""
    source = PAPER / 'tables/frozen_reference_raw.json'
    original = json.loads(source.read_text())
    appendix = PAPER / 'sections/A_appendix.tex'
    content = appendix.read_text()
    tables = []
    for table in original['tables']:
        label = r'\label{tab:' + table['key'] + '}'
        blocks = [block for block in re.findall(r'\\begin\{table\}.*?\\end\{table\}', content, re.S) if label in block]
        assert len(blocks) == 1, table['key']
        block = blocks[0]
        rows = two_decimal_rows(table['raw_rendered_rows'])
        prefix, rest = block.split('\\midrule\n', 1)
        _, suffix = rest.split('\\bottomrule', 1)
        body = '\n'.join(' & '.join(row) + r' \\' for row in rows) + '\n'
        replacement = prefix + '\\midrule\n' + body + '\\bottomrule' + suffix
        content = content.replace(block, replacement)
        tables.append({**table, 'rendered_rows': rows})
    appendix.write_text(content)
    return tables, source


def plain(text):
    return re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text).replace('`', '').strip()


def source_table(heading, occurrence=0):
    start = re.search('^' + re.escape(heading), TEXT, re.M).start()
    for _ in range(occurrence + 1):
        start = TEXT.index('\n|', start) + 1
        end = TEXT.find('\n\n', start)
        if _ < occurrence:
            start = end
    rows = [[c.strip() for c in line.split('|')[1:-1]] for line in TEXT[start:end].splitlines()]
    assert all(len(row) == len(rows[0]) for row in rows), heading
    return rows[0], rows[2:], TEXT[:start].count('\n') + 1


def ours(name):
    return 'diffusion/edit V7 / 76500' in plain(name)


def tex(text):
    # Only human-visible labels are translated; numeric cells are never inferred.
    text = plain(str(text))
    if text in ('未报告', '未获取', '—', '--'):
        return r'\textemdash{}'
    mapping = {'≤': r'$\leq$', '↑': r'$\uparrow$', '↓': r'$\downarrow$',
               'β': r'$\beta$', 'α': r'$\alpha$', '–': '--', '—': '---'}
    return ''.join(mapping.get(c, {'&': r'\&', '%': r'\%', '_': r'\_', '#': r'\#'}.get(c, c)) for c in text)


def name(row, heading):
    text = plain(row[0])
    if ours(text):
        if '作者发布包' in heading:
            return r'\OursCkpt{} / ' + tex(text.rsplit(' / ', 1)[1]) + ' [L]'
        return r'\OursCkpt{} [L]'
    if 'Ophiuchus-Ab' in text:
        if '2026-10-26' in text:
            return 'Ophiuchus-Ab, current eval [L]'
        if '前三残基' in text:
            return 'Ophiuchus-Ab, prefix 3 [P]'
        if '无前缀' in text:
            return 'Ophiuchus-Ab, prefix 0 [P]'
        if '历史本地' in text:
            return 'Ophiuchus-Ab, historical [L]'
        if '[R]' in text or '官方 checkpoint' in text:
            return 'Ophiuchus-Ab, historical [R]'
    text = re.sub(r'，历史.*$', '', text)
    if re.search(r'[\u4e00-\u9fff]', text):
        raise ValueError(('untranslated name', text))
    tags = re.findall(r'\[([PRALC])\]', ' '.join(row))
    if not re.search(r'\[[PRALC]\]', text):
        text += ' [' + (tags[0] if tags else 'P') + ']'
    return tex(text)


def published_highlights(key, rows):
    """Shade metric-leading published references, never mix provenance groups.

    AAR/correlation/classification columns are considered separately; T1 and
    UpTCR use AUROC (the first component) as their primary discrimination metric.
    Prefix-conditioned generation and retention-matched clustering are not ranked.
    Tables without a published numeric baseline remain unshaded.
    """
    excluded = {'pairing', 't2a', 'm396', 'm396-grouped', 'uptcr-local'}
    if key in excluded or key.startswith('t4-'):
        return [], []
    eligible = [i for i, row in enumerate(rows) if '[P]' in row[0]]
    columns = range(2 if key == 'specificity' else 1, len(rows[0]))
    winners, decisions = set(), []
    for col in columns:
        values = {}
        for i in eligible:
            first = rows[i][col].split(' / ')[0]
            if re.fullmatch(r'-?\d+(?:\.\d+)?', first):
                values[i] = Decimal(first)
        if not values:
            continue
        best = max(values.values())
        tied = [i for i, value in values.items() if value == best]
        winners.update(tied)
        decisions.append({'column_index': col, 'direction': 'higher',
                          'component': 'AUROC' if key.startswith('t1-') or key == 'uptcr-paper' else 'reported metric',
                          'row_indexes': tied})
    return sorted(winners), decisions


def compact_dual_table(key, headers, rows):
    """Keep representative strong references plus two fixed-checkpoint rows."""
    if key in HISTORICAL_ONLY:
        return headers, rows, {'policy': 'Historical supplementary table retained; excluded from current report.'}
    original_rows = [list(row) for row in rows]
    selected = []
    for label in BASELINES[key]:
        matched = [row for row in rows if row[0] == label]
        assert len(matched) == 1, (key, label)
        selected.append(list(matched[0]))
    baseline_names = [row[0] for row in selected]
    for row in selected:
        row[0] = (row[0].replace(', current eval', '').replace(', reference CV', ''))
    bert = BERT['tables'].get(key)
    if key == 'uptcr-local':
        headers = ['Model / source', 'Majority', 'Few-shot', 'Zero-shot']
        assert len(rows) == 3
        by_split = {row[0].split(' / ', 1)[1].split(' [L]')[0]: row for row in rows}
        b_by_split = {r['split']: r for r in bert['rows']}
        splits = ['majority', 'few-shot', 'zero-shot']
        drow = [OUR_DIFFUSION] + [' / '.join(by_split[s][2:4]) for s in splits]
        brow = [OUR_BERT] + [' / '.join(b_by_split[s]['formatted_row'][2:4]) for s in splits]
        for split in splits:
            assert int(by_split[split][1]) == b_by_split[split]['n_test']
    else:
        diffusion = [row for row in rows if r'\OursCkpt' in row[0]]
        assert len(diffusion) <= 1, key
        drow = [OUR_DIFFUSION] + (diffusion[0][1:] if diffusion else [r'\textemdash{}'] * (len(headers)-1))
        if bert is not None and 'formatted_row' in bert:
            brow = [OUR_BERT] + [tex(value) for value in bert['formatted_row'][1:]]
        else:
            assert key == 'uptcr-paper'
            brow = [OUR_BERT] + [r'\textemdash{}'] * (len(headers)-1)
    selected += [brow, drow]
    assert all(len(row) == len(headers) for row in selected), (key, selected, headers)
    metadata = {
        'policy': 'Representative strong references, followed by fixed BERT-247000 and Diffusion-76500 rows.',
        'reason': SELECTION_REASONS[key],
        'retained_baselines': baseline_names,
        'removed_baselines': [r[0] for r in original_rows if r'\OursCkpt' not in r[0] and r[0] not in baseline_names],
        'original_rows_before_selection': original_rows,
        'bert_status': bert['status'] if bert else 'not_evaluated_under_published_splits',
        'bert_evidence': bert or {'reason': 'No own model evaluated under the exact published UpTCR splits; released-package results are separate.'},
        'diffusion_status': 'not_evaluated_under_published_splits' if key == 'uptcr-paper' else 'available',
    }
    return headers, selected, metadata


def make_table(key, heading, caption, headers, indexes=None, occurrence=0, special=None):
    rawheaders, rawrows, line = source_table(heading, occurrence)
    # The fixed BERT audit and the canonical numerical owner must agree by row.
    bert_reference = BERT['tables'].get(key, {})
    if bert_reference.get('status') == 'available':
        if key == 'gdp':
            col = next(i for i, value in enumerate(rawheaders) if '247000' in plain(value))
            assert [plain(row[col]) for row in rawrows] == bert_reference['formatted_row'][1:]
        else:
            b_rows = [r for r in rawrows if '247000' in plain(r[0]) and 'bert' in plain(r[0]).lower()]
            if key == 'uptcr-local':
                assert len(b_rows) == 3
                for expected in bert_reference['rows']:
                    matched = [r for r in b_rows if plain(r[0]).endswith(expected['split'])]
                    assert len(matched) == 1
                    assert [plain(v) for v in matched[0][1:4]] == expected['formatted_row'][1:]
            else:
                assert len(b_rows) == 1, (key, b_rows)
                indices = indexes or list(range(1, len(headers)))
                assert [plain(b_rows[0][i]) for i in indices] == bert_reference['formatted_row'][1:], key
    rows = []
    selected = []
    if special == 'gdp':
        columns = [2, 3, next(i for i, h in enumerate(rawheaders) if ours(h))]
        labels = ['Ophiuchus-Ab [P]', 'Ophiuchus-Ab, reference CV [R]', r'\OursCkpt{} [L]']
        for col, label in zip(columns, labels):
            rows.append([label] + [tex(row[col]) for row in rawrows])
        selected = [rawheaders] + rawrows
        expected = next(r[3] for r in VERIFIED['rows'] if 'GDPa1' in r[0])
        assert [r[columns[-1]] for r in rawrows] == expected
    elif special == 't2':
        col = next(i for i, h in enumerate(rawheaders) if ours(h))
        for row in rawrows:
            rows.append([tex(row[i]) for i in [0, 1, 2, 3, col]])
            point = next(v for k, v in VERIFIED['t2'][2].items() if '~' + row[0] + '(' in k)
            assert row[col] == f"{point['retention']:.6f} / {point['purity']:.6f}"
        selected = [rawheaders] + rawrows
    else:
        for row in rawrows:
            if not ours(row[0]) and ('Ours' in plain(row[0]) or 'V6 no-ESMC' in plain(row[0])):
                continue
            selected.append(row)
            indices = indexes or list(range(1, len(headers)))
            cells = [row[i] for i in indices]
            if 'Specificity' in heading:
                cells[0] = 'not disclosed' if '[P]' in row[0] else '100'
            if 'benchmark14' in heading and '未重评分' in cells[0]:
                cells[0] = 'not rescored'
            rows.append([name(row, heading)] + [tex(c) for c in cells])
            if ours(row[0]):
                evidence = [r for r in VERIFIED['rows'] if r[0] in heading or heading in r[0]]
                if '作者发布包' in heading:
                    evidence = [r for r in evidence if plain(row[0]).endswith(r[1].rsplit(' / ', 1)[-1])]
                assert len(evidence) == 1, (heading, evidence)
                assert [plain(row[i]) for i in indices] == evidence[0][3], (key, row, evidence)
    headers, rows, selection = compact_dual_table(key, headers, rows)
    assert rows and all(len(row) == len(headers) for row in rows), key
    raw_rendered_rows = [list(row) for row in rows]
    highlight_rows, highlight_decisions = published_highlights(key, rows)
    rows = two_decimal_rows(raw_rendered_rows)
    TABLES.append({'key': key, 'source_heading': heading, 'source_line': line,
                   'source_rows': selected, 'headers': headers,
                   'raw_rendered_rows': raw_rendered_rows, 'rendered_rows': rows,
                   'caption': caption, 'published_highlight_rows': highlight_rows,
                   'published_highlight_decisions': highlight_decisions,
                   'baseline_selection': selection,
                   'report_scope': key not in HISTORICAL_ONLY})
    # Width-bounded paragraph columns wrap labels without scaling text to illegibility.
    n = len(headers)
    first = .32 if n <= 5 else .27 if n <= 7 else .18
    gap = .008 if n >= 9 else .012
    rest = (0.998 - first - gap * (n - 1)) / (n - 1)
    spec = '@{}>{\\raggedright\\arraybackslash}p{' + f'{first:.6f}' + r'\textwidth}'
    spec += (r'>{\centering\arraybackslash}p{' + f'{rest:.6f}' + r'\textwidth}') * (n - 1) + '@{}'
    header = ' & '.join(headers) + r' \\'
    body = []
    for i, row in enumerate(rows):
        is_ours = lambda r: r'\OursCkpt' in r[0] or r[0] in (OUR_BERT, OUR_DIFFUSION)
        if i and is_ours(row) and not is_ours(rows[i - 1]):
            body.append(r'\midrule')
        keep_next = i + 1 < len(rows) and is_ours(rows[i + 1])
        if i in highlight_rows:
            body.append(r'\rowcolor{PublishedBest}')
        body.append(' & '.join(row) + (r' \\*' if keep_next else r' \\'))
    # Reserve room for the caption and several rows; keep long T1 panels intact.
    reserve = f'{min(.86, max(.36, .025 * (len(rows) + 11))):.3f}' + r'\textheight'
    tabcolsep = '0.004' if n >= 9 else '0.006'
    return '\n'.join([
        r'\Needspace{' + reserve + '}',
        r'\begingroup\normalsize\setlength{\tabcolsep}{' + tabcolsep + r'\textwidth}\renewcommand{\arraystretch}{1.16}',
        r'\begin{longtable}{' + spec + '}',
        r'\caption{' + caption + r'}\label{tab:' + key + r'}\\',
        r'\toprule', header, r'\midrule\endfirsthead',
        r'\multicolumn{' + str(n) + r'}{l}{\small Table \thetable{} (continued)}\\',
        r'\toprule', header, r'\midrule\endhead', r'\bottomrule\endfoot',
        *body, r'\end{longtable}\endgroup', ''])


def build():
    TABLES.clear()
    for path, expected in VERIFIED['artifacts_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    for path, expected in BERT['source_files_sha256'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
    sections = []
    def add(*args, **kwargs):
        sections.append(make_table(*args, **kwargs))
    sections.append(r'\subsection{Antibody generation and prediction}')
    add('kong', '#### SAbDab Kong：', 'SAbDab Kong CDR infilling: amino-acid recovery (AAR, percent; higher is better), macro-average over ten folds. Diffusion uses one decoding iteration in bf16. BERT-247000 has no completed generation evaluation; its dashes do not denote zero scores.', ['Model / source', 'H1', 'H2', 'H3'], [1,2,3])
    add('sab23', '#### SAb23H2：', 'SAb23H2 CDR infilling: AAR (percent; higher is better), 60 sequences per CDR. Diffusion uses two iterations in fp32. Decoding settings are fixed per task, without choosing a separate best iteration for each CDR. BERT generation is not evaluated.', ['Model / source','H1','H2','H3','L1','L2','L3'])
    add('pairing', '### §0.6 AB Light-chain pairing', 'Heavy-to-light generation: 500 heavy chains, eight candidates each. Ours uses no light-chain prefix, reference length and 16 iterations. IM, validity and chain-type match use all candidates. Published prefix conditions are retained; length and sampling differences preclude an identical-protocol ranking. Higher IM, validity and type match are preferred; diversity has no universal optimum.', ['Model / source', 'IM', 'Validity', 'Type match', 'Diversity'])
    add('specificity', '#### Specificity：', 'HD-Flu-CoV specificity, five-fold mean. Higher is better; F1 is macro F1. Local heads use the fixed final epoch 100. Official-weight current-evaluation results were audited on 2026-10-26; input layout and pooling differ from the original source, so [L] is not a strict paper reproduction.', ['Model / source','Head epochs','Accuracy','Macro F1','MCC'])
    add('gdp', '#### GDPa1：属性回归，参考流程 CV', 'GDPa1 property prediction: mean Spearman correlation (higher is better), reference cross-validation. The same CV selects regularization and reports scores. Ours uses global residue pooling; Ophiuchus-Ab concatenates chain-wise means. This is a reference workflow, not a controlled backbone comparison. The 2026-10-26 audit reproduced the [R] values without adding a duplicate row.', ['Model / source','AC-SINS','HIC','PR\_CHO','Titer','Tm2'], special='gdp')
    add('m396', '#### m396：突变体计算能量预测', 'm396: mean Spearman correlation across five computational-energy targets (higher is better). Columns are training fractions under the reference row split. These targets are computational surrogates, not measured binding constants. Unavailable published values are retained as dashes; local official-weight runs use an adapted protocol.', ['Model / source',r'0.5\%',r'1\%',r'2\%',r'5\%',r'10\%',r'20\%'])
    sections.append(r'\subsection{TCR binding prediction}')
    for i, track in enumerate(['epitope + CDR3 beta, large dataset','epitope + CDR3 beta, other datasets','epitope + paired CDR3 alpha/beta','epitope + long paired alpha/beta'], 1):
        add(f't1-{i}', f'#### T1-{i} ', 'T1 track '+str(i)+': '+track+'. Each cell is AUROC / AUPRC (precrec); higher is better. Ours uses the AS protocol and all five folds. Published baseline coverage and missing values are preserved; the three evaluation splits are not pooled.', ['Model / source','Seen test','Seen independent','Unseen independent'])
    add('uptcr-paper', '### UpTCR binding', 'UpTCR published author-benchmark splits: mean AUROC / AUPR over five runs. The two Ours rows are unavailable under these exact published splits; their released-package evaluations appear in the separate table. These splits and input modalities must not be conflated.', ['Model / source','Majority','Few-shot',r'Zero-shot 50\%',r'Zero-shot 30\%'])
    add('uptcr-local', '#### Ours：作者发布包划分', 'UpTCR released-package splits: AUROC / average precision (AP), distinct from T1 precrec AUPRC. Test row counts are 25993, 4044 and 8958 for majority, few-shot and zero-shot. Both models use full Fv alpha/beta plus antigen without HLA. Majority/zero-shot membership differs from the published benchmark; few-shot identity is unconfirmed. Do not rank these values against the preceding published-split table.', ['Model / split','Test rows','AUROC','AP'], [1,2,3])
    sections.append(r'\subsection{Retained clustering and representation reference tables}')
    sections.append('The following four reference tables are retained from the prior single-checkpoint snapshot and are not part of the compact dual-model report. Their original row/column layout is unchanged.')
    sections.append('TCR representation evaluation is restricted to the TCR-VALID '
                    'clustering and SCEPTR few-shot paper protocols. Aligned results '
                    'are pending; retired local protocols are not exported.')
    sections.append(r'\subsection{TCR conditional generation}')
    add('t4-sparse13', '#### 论文主视图 sparse13：', 'T4 sparse13: official predictions rescored on 13 targets after excluding RVR. Candidate budgets differ; F1 uses each actual candidate set, not top-100 truncation for the official baselines. Lower edit distance and higher sequence recovery/F1 are preferred. Scores describe sequence similarity, not experimentally confirmed binding.', ['Model / source','Candidates / target','Edit distance','Seq. recovery','F1'], [1,2,3,4])
    add('t4-held20', '#### T4-2 held20：', 'T4 held20: supplementary targets from the official validation source, not a new-epitope test. Coverage and scores are reported separately. Ours uses native full-beta generation with EOS and 32 iterations; historical baseline pipelines differ.', ['Model / source','Coverage','Edit distance','Seq. recovery','F1@100'], [1,2,3,4])
    output = PAPER / 'tables'
    output.mkdir(exist_ok=True)
    rendered = '\n'.join(sections)
    assert not re.search(r'[\u4e00-\u9fff]', rendered)
    (output / 'current_results.tex').write_text('% Generated by scripts/research/sync_paper_results.py; do not hand-edit.\n' + rendered)
    frozen_tables, frozen_source = format_frozen_reference_tables()
    manifest = {'schema': 'ophiuchus.paper_results.two_decimal_display.v3',
                'numeric_display': {'decimal_places': 2, 'rounding': 'ROUND_HALF_UP',
                                    'negative_zero': '0.00', 'raw_field': 'raw_rendered_rows',
                                    'display_field': 'rendered_rows', 'highlight_basis': 'raw_rendered_rows',
                                    'integer_counts_coverage_missing_values_and_labels_unchanged': True,
                                    'source_ledger_and_metric_artifacts_unchanged': True},
                'source': str(SOURCE), 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                'checkpoint': VERIFIED['plan']['model'], 'checkpoint_sha256': VERIFIED['plan']['model_sha256'],
                'checkpoints': {'bert': BERT['selected_checkpoint'],
                                'diffusion': {'model': VERIFIED['plan']['model'], 'model_sha256': VERIFIED['plan']['model_sha256'], 'step': 76500, 'initialized_from_bert_step': 287000}},
                'bert_audit': str(BERT_AUDIT_PATH), 'bert_audit_sha256': hashlib.sha256(BERT_AUDIT_PATH.read_bytes()).hexdigest(),
                'bert_artifacts_sha256': BERT['source_files_sha256'],
                'missing_bert_generation_tables': ['kong','sab23','pairing','t4-sparse13','t4-held20'],
                'source_policy': 'All numerical rows trace to canonical RESULTS.md. BERT-247000 rows are additionally checked cell by cell against the independently verified availability audit and metric artifacts. No cross-checkpoint filling.',
                'bert_ledger_sync_receipt': str(REPORT / 'data/bert_ledger_sync_verification.json'),
                'removed_main_table_keys': ['t4-benchmark14','t4-common6','m396-grouped'],
                'historical_only_table_keys': sorted(HISTORICAL_ONLY),
                'compact_dual_model_table_count': sum(t['key'] not in HISTORICAL_ONLY for t in TABLES),
                'completed_tasks': VERIFIED['completed'], 'artifacts_sha256': VERIFIED['artifacts_sha256'],
                'frozen_reference_source': str(frozen_source),
                'frozen_reference_source_sha256': hashlib.sha256(frozen_source.read_bytes()).hexdigest(),
                'frozen_reference_tables': frozen_tables,
                'table_count': len(TABLES), 'tables': TABLES}
    (output / 'results_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print(f'Generated {len(TABLES)} current tables; all current-model cells match verified artifacts.')


if __name__ == '__main__':
    build()
