"""Acquire independent VNAR sources and recover the skate FASTQs from NCBI SRA.

Activate pllm; run from the repository:
  python -u -m scripts.data.download_vnar_sources download
  python -u -m scripts.data.download_vnar_sources convert
The NCBI route avoids the slow ENA FASTQ endpoint. Original SRA MD5/size are
validated; recovered FASTQs get their own hashes, not the ENA gzip MD5.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

import requests

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
WORK = ROOT / 'output/vnar_clean_20261105'
CATALOG = ROOT / 'output/vnar_sources_20261105/source_catalog.json'
NCBI = WORK / 'raw_ncbi'


def sha(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with Path(path).open('rb') as handle:
        for data in iter(lambda: handle.read(1 << 20), b''):
            h.update(data)
    return h.hexdigest()


def write(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def download_file(job):
    path = Path(job['path'])
    if (WORK / 'STOP').exists():
        raise RuntimeError('STOP preserved')
    if not path.exists():
        temporary = path.with_name(path.name + '.part')
        t = time.monotonic()
        with requests.get(job['url'], stream=True, timeout=(10, 90)) as response:
            response.raise_for_status()
            assert response.status_code == 200, (job['url'], response.status_code)
            size, last = 0, t
            with temporary.open('wb') as handle:
                for block in response.iter_content(1 << 20):
                    if (WORK / 'STOP').exists():
                        raise RuntimeError('STOP preserved')
                    handle.write(block)
                    size += len(block)
                    if time.monotonic() - last >= 30:
                        print(json.dumps(dict(file=path.name, downloaded_bytes=size)), flush=True)
                        last = time.monotonic()
        temporary.replace(path)
    if job.get('expected_bytes') is not None:
        assert path.stat().st_size == job['expected_bytes'], str(path)
    if job.get('expected_md5'):
        assert sha(path, 'md5') == job['expected_md5'], str(path)
    result = dict(job, bytes=path.stat().st_size, sha256=sha(path), status='downloaded')
    print(json.dumps(dict(file=path.name, bytes=result['bytes'], status='verified')), flush=True)
    return result


def download():
    NCBI.mkdir(parents=True, exist_ok=True)
    jobs = []
    source = json.loads(CATALOG.read_text())
    for project in source['verified_projects']:
        for sample in project['geo_samples']:
            url = sample['processed_url']
            jobs.append(dict(kind='geo_processed', project=project['accession'],
                sample=sample['accession'], url=url, path=str(WORK / 'raw' / url.rsplit('/', 1)[1])))
    project = next(p for p in source['verified_projects'] if p['accession'] == 'PRJNA953503')
    metadata = []
    for run in project['runs']:
        accession = run['run_accession']
        url = f'https://locate.ncbi.nlm.nih.gov/sdl/2/retrieve?acc={accession}'
        response = requests.get(url, timeout=(8, 30))
        response.raise_for_status()
        info = response.json()
        write(NCBI / f'{accession}.sdl.json', info)
        metadata.append(str(NCBI / f'{accession}.sdl.json'))
        file = next(f for item in info['result'] for f in item['files'] if f['type'] == 'sra')
        location = next(item for item in file['locations'] if item['service'] == 's3')
        # A fresh query avoids a cached response from a previous Range-only probe.
        jobs.append(dict(kind='sra_archive', project=project['accession'], run=accession,
            url=location['link'] + '?vnar_clean=20261105', path=str(NCBI / f'{accession}.sra'),
            expected_md5=file['md5'], expected_bytes=int(file['size']), locator_url=url))
    jobs.append(dict(kind='tool_archive',
        url='https://ftp-trace.ncbi.nlm.nih.gov/sra/sdk/current/sratoolkit.current-ubuntu64.tar.gz?vnar_clean=20261105',
        path=str(WORK / 'tools/sratoolkit.tar.gz')))
    with ThreadPoolExecutor(max_workers=4) as executor:
        files = list(executor.map(download_file, jobs))
    archive = WORK / 'tools/sratoolkit.tar.gz'
    destination = WORK / 'tools/sratoolkit'
    destination.mkdir(exist_ok=True)
    with tarfile.open(archive) as handle:
        for member in handle.getmembers():
            assert not member.name.startswith('/') and '..' not in Path(member.name).parts
        handle.extractall(destination, filter='data')
    tool = next(destination.glob('*/bin/fasterq-dump'))
    version = subprocess.run([str(tool), '--version'], capture_output=True, text=True, check=True)
    write(WORK / 'ncbi_download_manifest.json', dict(timestamp=datetime.now(timezone.utc).isoformat(),
        source_catalog=str(CATALOG), source_catalog_sha256=sha(CATALOG), files=files,
        locator_metadata={p: sha(p) for p in metadata}, fasterq_dump=str(tool),
        fasterq_dump_sha256=sha(tool), fasterq_dump_version=version.stdout + version.stderr))


def compress(path):
    destination = path.with_suffix(path.suffix + '.gz')
    if not destination.exists():
        temporary = destination.with_suffix('.gz.part')
        with path.open('rb') as source, gzip.open(temporary, 'wb', compresslevel=1) as target:
            shutil.copyfileobj(source, target, length=1 << 20)
        temporary.replace(destination)
    return destination


def convert():
    manifest = json.loads((WORK / 'ncbi_download_manifest.json').read_text())
    tool = Path(manifest['fasterq_dump'])
    assert sha(tool) == manifest['fasterq_dump_sha256']
    files = list(manifest['files'])
    commands = []
    for item in manifest['files']:
        if item['kind'] != 'sra_archive':
            continue
        run, archive = item['run'], Path(item['path'])
        assert sha(archive) == item['sha256']
        destination = NCBI / run
        destination.mkdir(exist_ok=True)
        paths = [destination / f'{run}_{read}.fastq' for read in (1, 2)]
        completed = destination / 'conversion.json'
        command = [str(tool), str(archive), '--split-files', '--threads', '4',
                   '--outdir', str(destination), '--temp', str(destination / 'tmp')]
        if not completed.exists():
            assert not any(p.exists() for p in paths), run
            with (destination / 'conversion.log').open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            write(completed, dict(command=command, output_paths=[str(p) for p in paths]))
        commands.append(command)
        with ThreadPoolExecutor(max_workers=2) as executor:
            compressed = list(executor.map(compress, paths))
        for read_number, path in enumerate(compressed, 1):
            files.append(dict(kind='sra_derived_fastq', project='PRJNA953503', run=run,
                mate=read_number, path=str(path), bytes=path.stat().st_size, sha256=sha(path),
                source_sra=str(archive), source_sra_sha256=item['sha256']))
        print(json.dumps(dict(stage='SRA_converted', run=run)), flush=True)
    write(WORK / 'download_manifest.json', dict(timestamp=datetime.now(timezone.utc).isoformat(),
        source_catalog=str(CATALOG), source_catalog_sha256=sha(CATALOG), files=files,
        ncbi_download_manifest=str(WORK / 'ncbi_download_manifest.json'),
        ncbi_download_manifest_sha256=sha(WORK / 'ncbi_download_manifest.json'),
        conversion_commands=commands, total_bytes=sum(p['bytes'] for p in files),
        fastq_note='Recovered from NCBI SRA; own hashes, not ENA gzip MD5. All raw spots must match ENA run read counts in the merge gate.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['download', 'convert'])
    arguments = parser.parse_args()
    globals()[arguments.stage]()
