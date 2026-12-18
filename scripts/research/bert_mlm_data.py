"""Freeze byte indices and development examples for complete-epoch BERT training.

Run: python -B -m scripts.research.bert_mlm_data --data-dir ABS --output ABS
The dataset reuses the validated prepared-row reader; shards are never rewritten.
"""
import argparse
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import heapq
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler
from dllm.pipelines.immune_llada.data.dataset import PreparedImmuneDataset

ROLES = ("antibody_heavy", "antibody_light", "tcr_beta", "tcr_alpha")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def receptor_key(row, roles=ROLES):
    """Observed sequence identity, ignoring synthetic template and condition labels."""
    parts = []
    for i, (role, sequence) in enumerate(zip(row["chain_roles"], row["chains"])):
        if role in roles:
            synthetic = row.get("chain_metadata", {}).get(str(i), {}).get("synthetic_residue_mask", [])
            observed = "".join(aa for j, aa in enumerate(sequence) if not synthetic or not synthetic[j])
            parts.append((role, observed))
    return hashlib.sha256(json.dumps(sorted(parts)).encode()).hexdigest()


def keep_smallest(heap, score, row, limit):
    # A deterministic secondary key prevents dictionary comparisons on exact duplicates.
    item = (-score, json.dumps(row, sort_keys=True))
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def scan_shard(job):
    directory, entry, output, held_keys = job
    receptor_roles = entry.get('receptor_roles', ROLES)
    path = Path(directory) / entry["path"]
    try:
        import orjson
        loads = orjson.loads
    except ImportError:
        loads = json.loads
    before = path.stat()
    digest, offsets, reasons = hashlib.sha256(), array("Q"), Counter()
    probe, validation = defaultdict(list), []
    overlap = set()
    counts, position, seen = Counter(), 0, 0
    with path.open("rb", buffering=4*1024*1024) as stream:
        for line in stream:
            digest.update(line)
            offset, position = position, position + len(line)
            if not line.strip():
                continue
            row = loads(line)
            seen += 1
            if entry.get("forbid_nonbinding") and row.get("labels", {}).get("relation") == "nonbinding":
                raise ValueError("Explicit nonbinding row in cleaned pretraining data: " + str(path))
            eligible = 0
            for i, (role, sequence) in enumerate(zip(row["chain_roles"], row["chains"])):
                if role not in receptor_roles:
                    continue
                capacities = entry.get("receptor_capacities", {})
                if role in capacities and len(sequence) + 1 > capacities[role]:
                    raise ValueError("Receptor exceeds its bound slot capacity: " + str(path))
                synthetic = row.get("chain_metadata", {}).get(str(i), {}).get("synthetic_residue_mask", [])
                if synthetic and (len(synthetic) != len(sequence) or any(x not in (0, 1) for x in synthetic)):
                    raise ValueError("Invalid synthetic provenance: " + str(path))
                n = len(sequence) - sum(synthetic)
                eligible += n
                counts[role] += n
            if not eligible:
                reasons["zero_observed_receptor_residues"] += 1
                continue
            offsets.append(offset)
            key = receptor_key(row, receptor_roles)
            if key in held_keys:
                overlap.add(key)
            label = row.get("labels", {}).get("relation")
            score = int(hashlib.sha256((entry["path"] + ":" + str(offset)).encode()).hexdigest(), 16)
            sample = {"record": row, "source_group": entry["source"], "receptor_key": key,
                      "origin": {"path": str(path), "offset": offset}}
            if entry["split"] == "valid":
                keep_smallest(validation, score, sample, 128)
            if label in ("binding", "nonbinding"):
                keep_smallest(probe[label], score, sample, 512 if entry["split"] == "valid" else 256)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or seen != entry["records"]:
        raise ValueError("Shard changed or record count differs: " + str(path))
    index = Path(output) / (entry["split"] + "_" + path.stem + ".npy")
    np.save(index, np.asarray(offsets, dtype=np.uint64))
    return dict(path=str(path), resolved_path=str(path.resolve()),
                source=entry["source"], split=entry["split"], sha256=digest.hexdigest(),
                index=str(index), index_sha256=sha(index), records=len(offsets), original_records=seen,
                excluded=dict(reasons), observed_residues=dict(counts),
                probe={k: v for k, v in probe.items()}, validation=validation, overlap=sorted(overlap))


class IndexedPreparedDataset(PreparedImmuneDataset):
    """Use frozen compact offsets with the existing per-worker lazy JSONL reader."""

    def __init__(self, index_path, split="train"):
        index = json.loads(Path(index_path).read_text())
        self.dataset_dir = Path(index["data_dir"])
        self.split, self.source = split, None
        self._shards, self._cumulative_counts = [], []
        total = 0
        for shard in index["shards"]:
            if shard["split"] != split:
                continue
            if sha(shard["index"]) != shard["index_sha256"]:
                raise ValueError("Frozen offsets changed")
            offsets = np.load(shard["index"], mmap_mode="r")
            if len(offsets) != shard["records"]:
                raise ValueError("Offset count changed")
            self._shards.append((Path(shard["path"]), offsets, shard["source"]))
            total += len(offsets)
            self._cumulative_counts.append(total)
        self._length, self._handles, self._handle_pid = total, {}, os.getpid()


class CompleteEpochBatchSampler(Sampler):
    """Each global shuffled batch is partitioned over ranks without duplication.

    An incomplete final global batch remains an optimizer step. Starting from a
    saved batch index regenerates the permutation without reading skipped rows.
    """

    def __init__(self, size, global_batch, rank, world_size, seed, epoch, start_batch=0, max_batches=None):
        if global_batch % world_size or not 0 <= rank < world_size:
            raise ValueError("Invalid distributed batch")
        if 0 < size % global_batch < world_size:
            raise ValueError("Tail needs at least one record per rank")
        self.order = torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch))
        self.size, self.global_batch = size, global_batch
        self.rank, self.world_size, self.start_batch = rank, world_size, start_batch
        available = math.ceil(size / global_batch) - start_batch
        if available < 0 or start_batch < 0 or (max_batches is not None and max_batches < 0):
            raise ValueError("Invalid epoch cursor or step limit")
        self.batch_count = available if max_batches is None else min(available, max_batches)

    def __iter__(self):
        for batch in range(self.start_batch, self.start_batch + self.batch_count):
            start = batch * self.global_batch
            yield self.order[start:start+self.global_batch][self.rank::self.world_size].tolist()

    def __len__(self):
        return self.batch_count


# Default V14 balanced domain weights (Ab 35% / full-TCR 30% / Nb 17% / Complex 13% / short-TCR 5%)
V14_DOMAIN_BUCKETS = {
    'ab_full': ('oas', 'asd_antibody', 'v11_ab_patent_paired'),
    'tcr_full': ('ots', 'tcrdiff_repertoire_paired'),
    'nb_vhh': ('vhh_repertoire', 'v11_nb_curated_vhh'),
    'nb_vnar': ('vnar_repertoire',),
    'complex': (
        'inferred_antigen_antibody', 'inferred_tcr_pmhc', 'inferred_tcr_peptide',
        'tcr_papers', 'tenx_panel_expanded', 'trait', 'tcr_native',
        'tcrdesign_alpha_epitope', 'tcrdesign_alpha_pmhc', 'tdc_weber_expanded',
        'avida_htnfa', 'inferred_antigen_nb', 'igdesign_antibody', 'avida_hil6',
        'v11_ab_ag_complex', 'v11_nb_ag_complex', 'v11_tcr_pmhc_fullchain', 'v11_tcr_pmhc_cdr3',
    ),
    'tcr_short': ('tcr_repertoire', 'tcrdesign_beta_repertoire_clustered', 'tcrdesign_alpha_repertoire'),
}
V14_DOMAIN_WEIGHTS = {
    'ab_full': 0.35,
    'tcr_full': 0.30,
    'nb_vhh': 0.15,
    'nb_vnar': 0.02,
    'complex': 0.13,
    'tcr_short': 0.05,
}

# V14.1 anti-overfitting domain weights (V10 baseline: complex 273k -> 0.70x)
V141_DOMAIN_WEIGHTS = {
    'ab_full': 0.30,
    'tcr_full': 0.33,
    'nb_vhh': 0.20,
    'tcr_short': 0.15,
    'complex': 0.018,
    'nb_vnar': 0.002,
}

# V14.1 + V11 unified dataset weights (complex expanded to ~382k -> 0.79x, zero small-domain overfitting)
V141_V11_DOMAIN_WEIGHTS = {
    'ab_full': 0.30,
    'tcr_full': 0.320,
    'nb_vhh': 0.20,
    'tcr_short': 0.15,
    'complex': 0.028,
    'nb_vnar': 0.002,
}


class WeightedDomainBatchSampler(Sampler):
    """Deterministic, step-resumable balanced-domain batch sampler over IndexedPreparedDataset.

    Each global batch draws exact per-domain counts from deterministic per-domain
    index streams (cycling with fresh permutations per pass), then shuffles within
    the global batch and partitions across DDP ranks. Resuming from `start_batch`
    is O(1) per domain without reading skipped records.
    """

    def __init__(
        self,
        dataset: IndexedPreparedDataset,
        global_batch: int,
        rank: int,
        world_size: int,
        seed: int,
        num_batches: int,
        start_batch: int = 0,
        domain_buckets: dict | None = None,
        domain_weights: dict | None = None,
        stratified_ranks: bool = False,
    ):
        if global_batch % world_size or not 0 <= rank < world_size:
            raise ValueError('Invalid distributed batch')
        buckets = domain_buckets or V14_DOMAIN_BUCKETS
        weights = domain_weights or V14_DOMAIN_WEIGHTS
        src_to_bucket = {src: b for b, srcs in buckets.items() for src in srcs}

        # Map each bucket to sorted contiguous index ranges in dataset
        bucket_ranges = defaultdict(list)
        prev = 0
        for (_, offsets, src), end in zip(dataset._shards, dataset._cumulative_counts):
            if end > prev:
                b = src_to_bucket.get(src, 'complex')
                bucket_ranges[b].append((prev, end))
            prev = end

        self.bucket_names = [b for b in weights if bucket_ranges.get(b)]
        if not self.bucket_names:
            raise ValueError('No populated domain buckets found in dataset')
        # Flatten each bucket into an int64 numpy array of dataset indices
        self.bucket_indices = {}
        for b in self.bucket_names:
            self.bucket_indices[b] = np.concatenate([np.arange(lo, hi, dtype=np.int64) for lo, hi in bucket_ranges[b]])

        # Allocate exact integer counts summing to global_batch
        w_sum = sum(weights[b] for b in self.bucket_names)
        raw = {b: global_batch * weights[b] / w_sum for b in self.bucket_names}
        counts = {b: int(math.floor(raw[b])) for b in self.bucket_names}
        rem = global_batch - sum(counts.values())
        for b in sorted(self.bucket_names, key=lambda k: -(raw[k] - counts[k]))[:rem]:
            counts[b] += 1
        self.bucket_counts = counts
        self.global_batch = global_batch
        self.rank = rank
        self.world_size = world_size
        self.seed = seed
        self.num_batches = num_batches
        self.start_batch = start_batch
        self.stratified_ranks = bool(stratified_ranks)
        self._perm_cache = {}

    def _slice_bucket(self, bucket: str, offset: int, count: int) -> list[int]:
        arr = self.bucket_indices[bucket]
        n = len(arr)
        out = []
        pos = offset
        while len(out) < count:
            cycle = pos // n
            idx_in_cycle = pos % n
            key = (bucket, cycle)
            perm = self._perm_cache.get(key)
            if perm is None:
                # Keep only current cycle per bucket in cache
                self._perm_cache = {k: v for k, v in self._perm_cache.items() if k[0] != bucket}
                h = int(hashlib.sha256(f'{self.seed}:{bucket}:{cycle}'.encode()).hexdigest()[:8], 16)
                perm = np.random.default_rng(h).permutation(n)
                self._perm_cache[key] = perm
            take = min(count - len(out), n - idx_in_cycle)
            out.extend(arr[perm[idx_in_cycle:idx_in_cycle + take]].tolist())
            pos += take
        return out

    def __iter__(self):
        for batch_idx in range(self.start_batch, self.num_batches):
            rng = np.random.default_rng(self.seed * 1000003 + batch_idx)
            if self.stratified_ranks:
                # Keep each domain bucket contiguous so strided slicing distributes every
                # domain/length tier evenly across all DDP ranks (diff <= 1 record per bucket),
                # while rotating the remainder slot across steps. The global batch set is 100%
                # identical to non-stratified mode.
                items = []
                for b in self.bucket_names:
                    c = self.bucket_counts[b]
                    if c > 0:
                        part = self._slice_bucket(b, batch_idx * c, c)
                        rng.shuffle(part)
                        items.extend(part)
                slot = (self.rank + batch_idx) % self.world_size
                yield items[slot::self.world_size]
            else:
                items = []
                for b in self.bucket_names:
                    c = self.bucket_counts[b]
                    if c > 0:
                        items.extend(self._slice_bucket(b, batch_idx * c, c))
                rng.shuffle(items)
                yield items[self.rank::self.world_size]

    def __len__(self):
        return max(0, self.num_batches - self.start_batch)


def step_budget(size, global_batch, max_steps):
    """Count real record visits, including short epoch tails and a partial last epoch."""
    if min(size, global_batch, max_steps) <= 0:
        raise ValueError("Dataset size, batch and training steps must be positive")
    steps_per_epoch = math.ceil(size / global_batch)
    epochs, next_batch = divmod(max_steps, steps_per_epoch)
    seen = epochs * size + next_batch * global_batch
    return dict(steps_per_epoch=steps_per_epoch, completed_epochs=epochs, next_batch=next_batch,
                seen_records=seen, equivalent_epochs=seen/size, tail_records=size % global_batch,
                epochs_started=epochs + bool(next_batch))


def prepare(data_dir, output, binding_path, workers):
    from scripts.research.fixed_chain_data_binding import verify_binding
    binding = json.loads(binding_path.read_text())
    verify_binding(binding_path, sha(binding_path), data_dir, 343, "fixed_chain_full_global", full_hash=False)
    audit = json.loads(Path(binding["audit"]["path"]).read_text())
    expected = {x["path"]: x["sha256"] for x in audit["shard_results"]}
    manifest_path = data_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    results, held_keys = [], set()
    for split in ("valid", "train"):
        jobs = [(str(data_dir), {**x, "split": split}, str(output), held_keys)
                for x in manifest["splits"][split]["shards"]]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(scan_shard, job) for job in jobs]
            for future in as_completed(futures):
                item = future.result()
                if expected[item["path"]] != item["sha256"]:
                    raise ValueError("V5 bytes differ from the full native audit")
                results.append(item)
                print(json.dumps(dict(split=split, completed=len(results), records=item["records"])), flush=True)
        if split == "valid":
            held_keys = {json.loads(text)["receptor_key"] for r in results for h in r["probe"].values() for _, text in h}
    exposed = {key for r in results if r["split"] == "train" for key in r["overlap"]}
    candidates, validation = defaultdict(list), defaultdict(list)
    for item in results:
        for label, heap in item.pop("probe").items():
            for score, text in heap:
                sample = json.loads(text)
                if item["split"] == "valid" and sample["receptor_key"] in exposed:
                    continue
                keep_smallest(candidates[item["split"], item["source"], label], -score, sample,
                              128 if item["split"] == "valid" else 256)
        for score, text in item.pop("validation"):
            keep_smallest(validation[item["source"]], -score, json.loads(text), 128)
        item.pop("overlap")
    files = {}
    def save_rows(name, rows):
        path = output / (name + ".jsonl")
        with path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row)+"\n")
        files[name] = dict(path=str(path), sha256=sha(path), records=len(rows))
    save_rows("token_valid", [json.loads(s) for source in sorted(validation) for _, s in sorted(validation[source])])
    valid_sources = sorted({source for split, source, label in candidates if all(
        len(candidates.get((part, source, target), [])) >= 16
        for part in ("train", "valid") for target in ("binding", "nonbinding"))})
    if not valid_sources:
        raise ValueError("No independent labelled development source with both classes")
    for split in ("train", "valid"):
        rows, seen = [], set()
        for source in valid_sources:
            for label in ("binding", "nonbinding"):
                for _, text in sorted(candidates[split, source, label]):
                    sample = json.loads(text)
                    # Preserve different antigen conditions; remove exact duplicate rows.
                    key = (source, sample["receptor_key"], json.dumps(sample["record"], sort_keys=True))
                    if key not in seen:
                        rows.append(sample)
                        seen.add(key)
        save_rows("probe_" + split, rows)
    result = dict(schema="immune.bert_mlm.index.v1", data_dir=str(data_dir),
                  manifest=str(manifest_path), manifest_sha256=sha(manifest_path),
                  binding=str(binding_path), binding_sha256=sha(binding_path),
                  shards=sorted(results, key=lambda x: (x["split"], x["path"])), files=files,
                  records={s: sum(r["records"] for r in results if r["split"] == s) for s in ("train", "valid")},
                  probe_sources=valid_sources, probe_valid_candidates_exposed_to_train=len(exposed),
                  probe_protocol="V5 valid receptor identities absent from all pretraining rows; per-source binary relation diagnostic; no benchmark test",
                  full_shard_hashes_verified=len(results), max_audited_length=audit["max_total"])
    write_json(output / "index.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("shards", "files")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.data_dir.resolve(), args.output.resolve(), args.binding.resolve(), args.workers)
