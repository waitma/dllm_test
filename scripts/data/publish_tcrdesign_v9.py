"""Publish the accepted clustered dataset as V9, without altering sequence data.

Activate pllm; from /project_c20250601/251105016/project/dllm_test run:
  USE_TF=0 python -m scripts.data.publish_tcrdesign_v9
Copies metadata and hardlinks owned immutable shards; recomputes bindings/hashes.
"""
from copy import deepcopy
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import shutil
from scripts.research.bert_mlm_data import sha,write_json
from scripts.research.bert_mlm_v8_data import release_binding
from scripts.research.run_bert_mlm import data_gate

ROOT=Path(__file__).resolve().parents[2]
OLD=ROOT/'data/prepared/immune_v8_tcrdesign_clustered_20261028'
OLD_WORK=ROOT/'output/tcrdesign_clustered_v8_20261028'
NEW=ROOT/'data/prepared/immune_v9_tcrdesign_clustered_20261028'
WORK=ROOT/'output/tcrdesign_clustered_v9_20261028'

def main():
    latest=ROOT/'data/prepared/LATEST_V9.json'
    if latest.exists():
        current=json.loads(latest.read_text())
        assert current['status']=='passed' and current['release_label']=='V9'
        assert sha(current['index'])==current['index_sha256']
        release_binding(Path(current['dataset']))
        print('Current V9:',current['index']);return
    if (WORK/'release_receipt.json').exists():
        release_binding(NEW)
        print('V9 already published:',WORK/'data/index.json');return
    original=release_binding(OLD)
    old_index=json.loads((OLD_WORK/'data/index.json').read_text())
    old_receipt=json.loads((OLD_WORK/'release_receipt.json').read_text())
    assert old_receipt['status']=='passed' and sha(OLD_WORK/'data/index.json')==old_receipt['index_sha256']
    manifest=json.loads((OLD/'dataset_manifest.json').read_text())
    NEW.mkdir(exist_ok=False);(WORK/'data').mkdir(parents=True,exist_ok=False)
    for block in manifest['splits'].values():
        for spec in block['shards']:
            src=OLD/spec['path'];dest=NEW/spec['path'];dest.parent.mkdir(parents=True,exist_ok=True)
            if src.is_symlink():dest.symlink_to(src.resolve(strict=True))
            else:os.link(src,dest)
    shutil.copy2(OLD/'immune_config.json',NEW/'immune_config.json')
    manifest['dataset_version']=NEW.name
    manifest['release_label']='V9'
    manifest['version_promotion']=dict(previous_manifest=str(OLD/'dataset_manifest.json'),previous_manifest_sha256=original['manifest_sha256'],
        previous_index=str(OLD_WORK/'data/index.json'),previous_index_sha256=sha(OLD_WORK/'data/index.json'),
        change='version label and canonical paths only; all sequence bytes and splits preserved')
    write_json(NEW/'dataset_manifest.json',manifest)
    for name in ('verification.json','reader_acceptance.json','independent_acceptance.json'):
        evidence=json.loads((OLD/name).read_text());assert evidence['dataset_manifest_sha256']==original['manifest_sha256']
        evidence.update(dataset_manifest_sha256=sha(NEW/'dataset_manifest.json'),version_promotion_from=str(OLD/name),
            previous_acceptance_sha256=sha(OLD/name),byte_identical_shards=True)
        write_json(NEW/name,evidence)
    bound=release_binding(NEW);write_json(WORK/'data/binding.json',bound)
    idx=deepcopy(old_index)
    for s in idx['shards']:
        previous=Path(s['path']);s['path']=str(NEW/previous.relative_to(OLD));s['resolved_path']=str(Path(s['path']).resolve())
        offset=Path(s['index'])
        if offset.is_relative_to(OLD_WORK):
            dest=WORK/offset.relative_to(OLD_WORK);dest.parent.mkdir(parents=True,exist_ok=True);os.link(offset,dest);s['index']=str(dest)
        assert sha(s['index'])==s['index_sha256']
    for name,spec in idx['files'].items():
        src=Path(spec['path']);assert sha(src)==spec['sha256']
        dest=WORK/'data'/(name+src.suffix)
        text=src.read_text().replace(str(OLD)+'/',str(NEW)+'/').replace(str(OLD_WORK)+'/',str(WORK)+'/')
        dest.write_text(text);spec.update(path=str(dest),sha256=sha(dest))
    idx.update(dataset_version=NEW.name,release_label='V9',data_dir=str(NEW),manifest=str(NEW/'dataset_manifest.json'),
        manifest_sha256=bound['manifest_sha256'],binding=str(WORK/'data/binding.json'),binding_sha256=sha(WORK/'data/binding.json'),
        version_promotion_from=str(OLD_WORK/'data/index.json'),version_promotion_from_sha256=sha(OLD_WORK/'data/index.json'))
    write_json(WORK/'data/index.json',idx)
    # The schema stays v8_binding.v1 because reader/objective formats are unchanged.
    config=json.loads((NEW/'immune_config.json').read_text())
    family=json.loads((ROOT/'output/bert_v8_vfamily_all_relations_scratch_300k_20261027/train/checkpoint-40000/research_config.json').read_text())['family_spec']
    gate=data_gate(dict(data_index=str(WORK/'data/index.json'),data_index_sha256=sha(WORK/'data/index.json'),model=config,
        objective='binding_mlm_nonbinding_relation_only_vhh_v_family',family_prediction=family))
    for before,after in zip(old_index['shards'],idx['shards']):
        assert all(before[k]==after[k] for k in ('sha256','index_sha256','records','source','split'))
    assert idx['records']=={'train':9276575,'valid':79399}
    receipt=dict(status='passed',dataset_version=NEW.name,release_label='V9',data_gate=gate,records=idx['records'],
        index=str(WORK/'data/index.json'),index_sha256=sha(WORK/'data/index.json'),manifest_sha256=sha(NEW/'dataset_manifest.json'),
        byte_identical_to_clustered_v8=True,previous_index_sha256=sha(OLD_WORK/'data/index.json'),
        previous_audit=str(OLD_WORK/'release_overview.json'),previous_audit_sha256=sha(OLD_WORK/'release_overview.json'),training_started=False)
    write_json(WORK/'release_receipt.json',receipt)
    marker=dict(status='superseded',reason='Same clustered dataset formally promoted to V9 by user request; no data change.',
        timestamp=datetime.now(timezone.utc).isoformat(),replacement=str(NEW),replacement_index=str(WORK/'data/index.json'),
        replacement_index_sha256=sha(WORK/'data/index.json'),replacement_status='ready',training_started=False)
    for path in (OLD/'SUPERSEDED.json',OLD_WORK/'SUPERSEDED.json'):write_json(path,marker)
    for path in (ROOT/'data/prepared/immune_v8_tcrdesign_full_20261028/SUPERSEDED.json',ROOT/'output/tcrdesign_full_v8_20261028/beta/SUPERSEDED.json'):
        old=json.loads(path.read_text());old.update(replacement=str(NEW),replacement_index=str(WORK/'data/index.json'),replacement_index_sha256=sha(WORK/'data/index.json'));write_json(path,old)
    release_binding(NEW)
    try:release_binding(OLD)
    except ValueError as e:assert 'Superseded' in str(e)
    else:raise AssertionError('Old release label still active')
    doc=ROOT/'docs/TCRDESIGN_CLUSTERED_V9_20261028.md'
    doc.write_text(f'''# V9 训练数据（聚类版，2026-10-28）

用户指定：将已验收的聚类版正式标记为 **V9**。只更新版本名称、正式目录、索引和关联哈希，220个分片的字节、样本、划分及offset内容均保持一致。旧的聚类版V8入口已标记SUPERSEDED；之前未聚类的扩展版继续作废。历史V8模型/检查点不改名，也没有启动V9训练。

| 范围 | train | valid |
|---|---:|---:|
| V9全部来源 | 9,276,575 | 79,399 |
| β无条件repertoire | 3,786,017 | 20,232 |
| 本轮接入的α（已包含在总量） | 15,174 | 153 |

保留原junction80聚类，只取消200万训练抽样上限；新增β1,957,768条。不额外纳入未聚类原始池或beta_VJ。

- [正式训练索引]({WORK/'data/index.json'})，SHA256 `{receipt['index_sha256']}`。
- [数据manifest]({NEW/'dataset_manifest.json'})。
- [V9发布回执]({WORK/'release_receipt.json'})。
- [聚类与过滤的历史详细审计]({ROOT/'docs/TCRDESIGN_CLUSTERED_V8_INTEGRATION_20261028.md'})。

V9完整训练器data_gate（含V-family目标）通过：220个分片、9,355,974条train+valid记录。manifest/acceptance/binding/index哈希已联动更新；每个数据分片和offset SHA与原聚类版相同。复用字节一致数据的逐条格式/来源检查、11项回归和CPU前向证据，不重复生成数据。

内部 `immune.bert_mlm.v8_binding.v1` 是兼容读取协议标识，不是数据版本；当前数据版本以manifest的 `dataset_version={NEW.name}`、`release_label=V9` 为准。父版本及来源审计保留其历史真实路径。
''')
    entry=f"{datetime.now(timezone.utc).isoformat()} 当前聚类版正式发布为V9：train9276575/valid79399，β repertoire train3786017。仅版本/路径/哈希更新，220分片及offset字节一致；完整V-family训练器门禁通过。旧聚类V8入口已SUPERSEDED，未聚类版仍作废；既有checkpoint不改名，未启动训练。见[V9正式入口]({doc})。\n\n"
    for name in ('PROJECT_PROCESS.md','BIOSEQ_MODEL_PLAN.md','DATA_FORMAT_AUDIT.md','PROJ_GUIDE.md'):
        p=ROOT/name;p.write_text(entry+p.read_text())
    p=ROOT/'docs/TCRDESIGN_CLUSTERED_V8_INTEGRATION_20261028.md';p.write_text(f'> 本聚类数据已正式升级命名为 **V9**；[当前正式入口]({doc})。以下保留构建阶段历史记录，旧V8索引已停止用于新训练。\n\n'+p.read_text())
    p=ROOT/'docs/TCRDESIGN_FULL_V8_INTEGRATION_20261028.md';p.write_text(f'> 当前正式版本为[V9聚类版]({doc})；本文件描述的未聚类版本仍作废。\n\n'+p.read_text())
    print(json.dumps(receipt,indent=2),flush=True)

if __name__=='__main__':main()
