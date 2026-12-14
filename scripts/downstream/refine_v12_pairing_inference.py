"""Activate pllm/protenix_abtcr; run THIS_FILE prepare|check|pairing-screen|pairing-full.

Second conventional parameter grid motivated by the first grid's CFG boundary.
Reuses the unchanged native pairing runner, all input/seed/score protocols and
full500x8 validation. No new decoding algorithm, training, repair or reranking.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import sys
import traceback

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))
from scripts.downstream import search_v12_standard_inference as p
b=p.b
PARENT=p.RUN
RUN=ROOT/'output/downstream_generation/v12_pairing_inference_refinement_20261119'
CONTROLS=['ck18000_s64_t1_cfg0','ck18000_s64_t0.1_cfg0','ck18000_s64_t0.1_cfg1.5']
CONFIGS={name:p.CONFIGS[name] for name in CONTROLS}
CONFIGS.update({f'ck{ck}_s64_t{temp:g}_cfg{cfg:g}':dict(checkpoint=ck,steps=64,temperature=temp,cfg=cfg)
                for ck in (18000,24000) for temp in (.3,.7,1.) for cfg in (2.,3.)})


@contextmanager
def bind():
    old_run,old_configs=p.RUN,p.CONFIGS
    p.RUN,p.CONFIGS=RUN,CONFIGS
    try:yield
    finally:p.RUN,p.CONFIGS=old_run,old_configs


def verify():
    with bind():return p.verify()


def prepare():
    p.verify();b.verify(p.BASE)
    assert b.read(PARENT/'pairing-screen_COMPLETE.json')['status']=='passed'
    evidence=PARENT/'pairing-full/ck24000_s64_t0.3_cfg1.5'
    proof=b.read(evidence/'VERIFIED.json');assert proof['status']=='passed'
    for path,digest in proof['artifacts'].items():assert b.sha(path)==digest
    snapshots={}
    for ck in (18000,24000):
        source=b.read(PARENT/'snapshots.json')[str(ck)];dest=RUN/'checkpoints'/str(ck);dest.mkdir(parents=True,exist_ok=True)
        for name,digest in source['files'].items():
            path=Path(source['snapshot'])/name;assert b.sha(path)==digest
            if not (dest/name).exists():shutil.copy2(path,dest/name)
            assert b.sha(dest/name)==digest
        snapshots[str(ck)]=dict(source=source['snapshot'],snapshot=str(dest),files=source['files'])
    if (RUN/'snapshots.json').exists():assert b.read(RUN/'snapshots.json')==snapshots
    else:b.write(RUN/'snapshots.json',snapshots)
    sources=b.read(PARENT/'plan.json')['sources'].copy();sources[str(Path(__file__))]=b.sha(Path(__file__))
    plan=dict(configs=CONFIGS,panel=p.PANEL,sources=sources,snapshots_sha256=b.sha(RUN/'snapshots.json'),
              pairing_data_sha256=b.sha(b.PAIR_DATA),parent_screen_sha256=b.sha(PARENT/'pairing_screen_summary.json'),
              motivating_full_result_sha256=b.sha(evidence/'metrics.json'),
              scope='Pairing refinement only; other five original benchmark tasks continue in their existing runs.',
              rationale='The first grid increased through its CFG1.5 upper boundary; first full selected result improves current V12 baseline but is below historical57500. Test CFG2/3 on two checkpoints and temperatures0.3/0.7/1, plus3 exact-replay controls.',
              protocol='Unchanged native entropy weighted continuous on; p0/reference length;20AA+EOS; batch8 seed42+8i; original scorer; all failures retained.',
              selection='Predefined top3 screen ImmunoMatch, descending diversity and name tie-break; full500x8 each. Consider all prior verified full settings in final comparison.',
              limitations='Adaptive exploratory benchmark search, not independent generalization or a claim of global optimality. No change to frozen first-grid plan or running jobs.')
    if (RUN/'plan.json').exists():assert b.read(RUN/'plan.json')==plan
    else:b.write(RUN/'plan.json',plan)
    if not (RUN/'goal_progress.json').exists():b.write(RUN/'goal_progress.json',dict(status='active',pairing='prepared',updated_utc=b.now()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','check','pairing-screen','pairing-full'));args=parser.parse_args()
    import os
    for kind in ('kappa','lambda'):os.environ['IMMUNOMATCH_'+kind.upper()+'_PATH']=str(ROOT/'data/downstream/immunomatch'/('immunomatch-'+kind))
    try:
        if args.action=='prepare':prepare()
        else:
            with bind():
                p.check() if args.action=='check' else p.execute(args.action)
    except BaseException:
        b.write(RUN/'failure.json',dict(action=args.action,traceback=traceback.format_exc(),updated_utc=b.now()));raise
