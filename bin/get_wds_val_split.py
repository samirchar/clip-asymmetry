#!/usr/bin/env python3
"""Hold out whole shards of a webdataset as a validation split.

Randomly picks enough whole shards to hold out `test_frac` of the samples, rounded down to a multiple of
`samples_round_to_mult` so the held-out set divides into full evaluation batches. Prints the split as JSON:
  - train_path: the remaining shards as `::`-joined brace ranges, for --train-data
  - test_path: the held-out shards
  - test_shards: the held-out shard ids
  - train_eval_shards: as many randomly chosen training shards, to score the same way as the held-out ones
  - num_test_samples_actual: exact number of samples in the held-out shards; subtract it from the
    dataset size for --train-num-samples

Paths are made relative to --path-root (the local blob mount), because amlt jobs resolve --train-data
against AMLT_DATA_DIR. The split is deterministic for a given set of shards and --seed.

Example:
    python bin/get_wds_val_split.py \
        --wds-glob-pattern '/mnt/blob/data/cc12m/cc12m_llama3.1-8b_4_True_False_42/train/cc12m-train-*.tar'
"""
import argparse
import json
import webdataset as wds
from glob import glob
import numpy as np
import math
import os
import re
import itertools

def wds_train_test_split(wds_glob_pattern: str, test_frac: float, samples_round_to_mult: int = 1, path_root: str = '/mnt/blob', seed: int = 0, val_output_dir = None):
    """Split the shards matching `wds_glob_pattern` into training and held-out shards (see the module docstring)."""
    shards = sorted(glob(wds_glob_pattern))
    base_path = os.path.relpath(os.path.dirname(shards[0]), path_root)
    prefix, digits, postfix = re.match(r'(.*?)(\d+)(\.tar)$', os.path.basename(shards[0])).groups()
    shard_range = lambda a, b: os.path.join(base_path, f'{prefix}{{{a:0{len(digits)}d}..{b:0{len(digits)}d}}}{postfix}')

    avg_samples_per_shard = sum(1 for _ in wds.WebDataset(shards[:5]))//5
    num_test_samples = math.floor(len(shards)*avg_samples_per_shard*test_frac/samples_round_to_mult)*samples_round_to_mult
    num_test_shards = math.ceil(num_test_samples/avg_samples_per_shard)
    print(f'num_test_samples = {num_test_samples}, num_test_shards = {num_test_shards} and avg_samples_per_shard={avg_samples_per_shard}')

    rng = np.random.default_rng(seed=seed)
    test_shards = sorted(rng.choice(len(shards), size=num_test_shards, replace=False).tolist())

    # training = the gaps between held-out shards
    train_path, start = [], 0
    for t in test_shards + [len(shards)]:
        if t > start:
            train_path.append(shard_range(start, t-1))
        start = t+1
    train_path = '::'.join(train_path)
    test_path = '::'.join(shard_range(t, t) for t in test_shards)

    # train + held-out must be exactly shards 0..N-1: no overlap, no gap
    train_ids = [int(re.search(r'(\d+)\.tar$', f).group(1)) for f in wds.shardlists.expand_urls(train_path)]

    assert sorted(train_ids + test_shards) == list(range(len(shards)))

    test_shard_paths = [shards[t] for t in test_shards]
    if val_output_dir is not None:
        os.makedirs(val_output_dir,exist_ok=True)

        with wds.ShardWriter(os.path.join(val_output_dir, f'{prefix.rstrip("-")}-heldout-%04d.tar'), maxcount=samples_round_to_mult) as w:
            for s in itertools.islice(wds.WebDataset(test_shard_paths, shardshuffle=False), num_test_samples):
                w.write(s)

                
        with open(os.path.join(val_output_dir,"nsamples.txt"),'w') as f:
            f.write(str(num_test_samples))



    return {'train_path': train_path, 'test_path': test_path, 'test_shards': test_shards,
            'train_eval_shards': sorted(rng.choice(train_ids, size=num_test_shards, replace=False).tolist()),
            'num_test_samples_actual': sum(1 for _ in wds.WebDataset(test_shard_paths))}



def parse_args():
    parser = argparse.ArgumentParser(description="Hold out whole shards of a webdataset as a validation split.")
    parser.add_argument("--wds-glob-pattern", type=str, required=True,
                        help="Glob matching the dataset's .tar shards, e.g. '/mnt/blob/data/.../cc12m-train-*.tar'.")
    parser.add_argument("--test-frac", type=float, default=0.0025,
                        help="Fraction of samples to hold out (default: 0.0025).")
    parser.add_argument("--samples-round-to-mult", type=int, default=8192,
                        help="Round the held-out sample count down to a multiple of this, e.g. the eval batch size (default: 8192).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for picking the shards (default: 0).")
    parser.add_argument("--path-root", type=str, default="/mnt/blob",
                        help="Output paths are made relative to this directory (default: /mnt/blob).")
    parser.add_argument(
                        "--val-output-dir",
                        type=str,
                        default = None,
                        help = "If specified, script saves the val shards into the directory"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    split = wds_train_test_split(args.wds_glob_pattern, test_frac=args.test_frac,
                                 samples_round_to_mult=args.samples_round_to_mult,
                                 path_root=args.path_root, seed=args.seed,
                                 val_output_dir=args.val_output_dir)
    print(json.dumps(split, indent=2))

    


if __name__ == "__main__":
    main()