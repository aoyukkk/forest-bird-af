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


def tiny_bird_refs(refs, max_extent_px=40.0):
    out = {}
    for key, gt in refs.items():
        if gt['presence'] != 'present':
            continue
        boxes = ([i['box_xyxy'] for i in gt['items'] if i['kind'] == 'bird']
                 or [i['box_xyxy'] for i in gt['items'] if i['kind'] == 'head'])
        if boxes and max(max(b[2] - b[0], b[3] - b[1]) for b in boxes) < max_extent_px:
            out[key] = gt
    return out


def measure(refs, predictions, *, group_ready, thresholds=None, include_composite=True, include_eye_ap=False, include_ap=False):
    thr = bm.FIRMWARE_THRESHOLDS if thresholds is None else thresholds
    score, _ = bm.measure(refs, predictions, thr, include_tolerant=True)
    score.pop('groups')
    if not group_ready:
        score['guidance'].pop('group_macro_geometric_support_rate')
    if include_composite:
        score['composite_af_v3'] = bm.score_composite_v3(refs, predictions, thr)
        tiny = tiny_bird_refs(refs)
        if tiny:
            score['composite_af_v3_tiny_lt40px'] = bm.score_composite_v3(tiny, predictions, thr)
    if include_eye_ap:
        score['eye_ap_v1'] = bm.score_eye_ap_v1(refs, predictions, thr)
    if include_ap:
        score['detection_ap_v1'] = bm.score_detection_ap_v1(refs, predictions, thr)
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('manifest', 'verify-inputs', 'export-firmware', 'score'))
    p.add_argument('--subset', choices=('all', 'hard', 'ordinary'), default='all')
    p.add_argument('--inputs', type=Path, help='Root containing exact input-png/ images')
    p.add_argument('--predictions', type=Path, help='Candidate JSONL; requires --inputs and exact subset coverage')
    p.add_argument('--output', type=Path, help='Write a new file')
    p.add_argument('--metric-protocol', choices=('composite-af-v3', 'eye-ap-v1', 'box-tolerant-v1', 'detection-ap-v1'), default='composite-af-v3',
                   help='composite-af-v3 (default); eye-ap-v1 adds box-agnostic Eye AP/PR alongside composite-af-v3; box-tolerant-v1 replays legacy baseline; detection-ap-v1 adds full 3-class AP/PR')
    p.add_argument('--include-eye-ap', action='store_true',
                   help='Also attach eye_ap_v1 (adaptive-radius bird-eye AP/PR) to any protocol output')
    for kind, threshold in bm.FIRMWARE_THRESHOLDS.items():
        p.add_argument(f'--{kind}-threshold', type=float, default=threshold,
                       help='Candidate operating threshold for guidance and composite-af-v3 (firmware stays locked)')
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
        cand_thresholds = {k: getattr(args, f'{k}_threshold') for k in bm.PARTS}
        if any(not 0 <= v <= 1 for v in cand_thresholds.values()):
            p.error('Thresholds must be finite and in [0,1]')
        if not args.predictions and cand_thresholds != bm.FIRMWARE_THRESHOLDS:
            p.error('Firmware baseline thresholds are locked')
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
            include_composite = args.metric_protocol in ('composite-af-v3', 'eye-ap-v1')
            include_eye_ap = args.metric_protocol == 'eye-ap-v1' or args.include_eye_ap
            include_ap = args.metric_protocol == 'detection-ap-v1'
            results = {}
            prediction_sets = {'firmware': (stock, bm.FIRMWARE_THRESHOLDS)}
            if args.predictions:
                candidate = bm.jsonl(args.predictions)
                bm.validate_predictions(candidate, manifest)
                prediction_sets['candidate'] = (candidate, cand_thresholds)
            for name, (predictions, thr) in prediction_sets.items():
                results[name] = dict(cohorts={
                    key: measure(dataset[1], predictions, group_ready=key == 'hard',
                                 thresholds=thr, include_composite=include_composite,
                                 include_eye_ap=include_eye_ap, include_ap=include_ap)
                    for key, dataset in picked.items()
                })
                if args.subset == 'all':
                    results[name]['pooled'] = measure(refs, predictions, group_ready=False,
                                                      thresholds=thr, include_composite=include_composite,
                                                      include_eye_ap=include_eye_ap, include_ap=include_ap)
            report = dict(benchmark=lock['benchmark'], subset=args.subset, images=len(refs),
                          metric_protocol=args.metric_protocol, verified_inputs=verified,
                          firmware_body_sha256=bm.FIRMWARE_BODY,
                          branch_false_locks=None, **results)
            if include_composite:
                report['composite_protocol'] = bm.COMPOSITE_V3_PROTOCOL
            if include_eye_ap:
                report['eye_ap_protocol'] = bm.EYE_AP_V1_PROTOCOL
            if include_ap:
                report['detection_ap_protocol'] = bm.DETECTION_AP_V1_PROTOCOL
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
