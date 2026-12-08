"""Score Benchmark 1000 with separate hard and ordinary cohort results."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import forest_bird_benchmark as bm


DATA = bm.ROOT / 'benchmark/1000'


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def load():
    lock = bm.read_json(DATA / 'lock.json')
    if (lock['benchmark'] != 'forest-bird-af-1000-v1'
            or lock['firmware_body_sha256'] != bm.FIRMWARE_BODY
            or lock['hard_cohort_sha256'] != digest(bm.BENCHMARK_500 / 'cohort.json')):
        raise ValueError('Benchmark identity mismatch')
    frozen = ('ordinary-manifest.jsonl', 'ordinary-labels.jsonl', 'ordinary-firmware.jsonl')
    if set(lock['sha256']) != set(frozen) or any(digest(DATA/name) != lock['sha256'][name] for name in frozen):
        raise ValueError('Ordinary cohort checksum mismatch')
    manifest, refs, baseline = bm.load_data('benchmark500')
    if manifest['benchmark'] != lock['hard_benchmark']:
        raise ValueError('Hard cohort identity mismatch')
    hard = (dict(images=manifest['images']), refs, baseline)
    ordinary, labels, stock = (bm.jsonl(DATA/name) for name in frozen)
    if len(ordinary) != lock['ordinary_count'] or len(ordinary)!=500 or set(ordinary) != set(labels) or set(ordinary) & set(refs):
        raise ValueError('Invalid ordinary cohort membership')
    if Counter(row['source'] for row in ordinary.values()) != lock['source_counts']:
        raise ValueError('Ordinary source counts mismatch')
    all_images = manifest['images'] + list(ordinary.values())
    if len({row['input_sha256'] for row in all_images}) != 1000:
        raise ValueError('Duplicate input identity in benchmark')
    normal_refs = {}
    for ident, row in ordinary.items():
        label = labels[ident]
        if label['input_sha256'] != row['input_sha256'] or label['presence'] != 'present':
            raise ValueError(f'Label identity mismatch: {ident}')
        # No frozen capture groups for the ordinary cohort; this temporary key
        # is only required by the shared scorer. Its group statistic is omitted.
        normal_refs[ident] = dict(presence=label['presence'], items=label['items'], group=ident)
    normal = (dict(images=list(ordinary.values())), normal_refs, stock)
    return lock, {'hard': hard, 'ordinary': normal}


def measure(refs, predictions, *, group_ready):
    score, _ = bm.measure(refs, predictions, bm.FIRMWARE_THRESHOLDS, include_tolerant=True)
    score.pop('groups')
    if not group_ready:
        score['guidance'].pop('group_macro_geometric_support_rate')
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('manifest', 'verify-inputs', 'export-firmware', 'score'))
    p.add_argument('--subset', choices=('all', 'hard', 'ordinary'), default='all')
    p.add_argument('--inputs', type=Path, help='Root containing exact input-png/ images')
    p.add_argument('--predictions', type=Path, help='Candidate JSONL; requires --inputs and exact subset coverage')
    p.add_argument('--output', type=Path, help='Write a new file')
    args = p.parse_args()
    try:
        lock, subsets = load()
        picked = subsets if args.subset == 'all' else {args.subset: subsets[args.subset]}
        images = [dict(row, cohort=key) for key, cohort in picked.items() for row in cohort[0]['images']]
        manifest = dict(benchmark=lock['benchmark'], split=args.subset, width=bm.W, height=bm.H, images=images)
        refs = {key:value for _, dataset in picked.items() for key,value in dataset[1].items()}
        stock = {key:value for _, dataset in picked.items() for key,value in dataset[2].items()}
        bm.validate_predictions(stock, manifest)
        if args.predictions is not None and (args.action != 'score' or not args.inputs):
            p.error('--predictions requires score and --inputs')
        if args.action == 'manifest':
            report = manifest
        elif args.action == 'verify-inputs':
            if not args.inputs:
                p.error('verify-inputs requires --inputs')
            report = bm.verify_inputs(manifest, args.inputs)
        elif args.action == 'export-firmware':
            report = None
        else:
            verified = bm.verify_inputs(manifest, args.inputs) if args.inputs else None
            results = {}
            prediction_sets = {'firmware': stock}
            if args.predictions:
                candidate = bm.jsonl(args.predictions)
                bm.validate_predictions(candidate, manifest)
                prediction_sets['candidate'] = candidate
            for name, predictions in prediction_sets.items():
                results[name] = dict(cohorts={key: measure(dataset[1], predictions, group_ready=key=='hard')
                                               for key, dataset in picked.items()})
                if args.subset == 'all':
                    results[name]['pooled'] = measure(refs, predictions, group_ready=False)
            report = dict(benchmark=lock['benchmark'], subset=args.subset, images=len(refs),
                          metric_protocol='box-tolerant-v1', verified_inputs=verified,
                          firmware_body_sha256=bm.FIRMWARE_BODY,
                          branch_false_locks=None, **results)
            if args.predictions:
                report['predictions_sha256'] = bm.sha_file(args.predictions)
        output = (''.join(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n' for row in stock.values())
                  if report is None else json.dumps(report, indent=2, allow_nan=False)+'\n')
        if args.output:
            with args.output.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(output)
        else:
            print(output,end='')
    except (ValueError, KeyError, OSError) as error:
        p.exit(1, f'error: {error}\n')


if __name__ == '__main__':
    main()
