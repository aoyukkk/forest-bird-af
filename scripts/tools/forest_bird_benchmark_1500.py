"""Forest Bird Benchmark 1500: frozen Benchmark 1000 plus 500 negative images."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import composite_af_v4 as v4
import forest_bird_benchmark as bm
import forest_bird_benchmark_1000 as base


DATA = bm.ROOT / 'benchmark/1500'
ID = 'forest-bird-af-1500-v1'
SCENES = dict(branches=170, foliage=130, reeds=80, water=70, rocks=50)
MODELS = [f'z8_{model}{suffix}' for model in ('stock', 'v2', 'v3', 'v4')
          for suffix in ('', '_birdnp_hr_full')]


def load():
    lock = bm.read_json(DATA / 'lock.json')
    if (lock['benchmark'] != ID or lock['base_lock_sha256'] != base.digest(base.DATA / 'lock.json')
            or lock['firmware_body_sha256'] != bm.FIRMWARE_BODY or lock['scene_counts'] != SCENES
            or lock['thresholds'] != bm.FIRMWARE_THRESHOLDS):
        raise ValueError('Benchmark identity mismatch')
    names = ('negative-manifest.jsonl', 'negative-labels.jsonl', 'negative-firmware.jsonl')
    files = set(names) | {f'predictions/{model}.jsonl' for model in MODELS[1:]}
    if set(lock['sha256']) != files:
        raise ValueError('Invalid lock membership')
    for name, expected in lock['sha256'].items():
        if base.digest(DATA / name) != expected:
            raise ValueError(f'Checksum mismatch: {name}')

    _, cohorts = base.load()
    negatives, labels, firmware = (bm.jsonl(DATA / name) for name in names)
    if (set(negatives) != set(labels) or set(negatives) != set(firmware)
            or Counter(r['scene'] for r in negatives.values()) != SCENES):
        raise ValueError('Invalid negative cohort')
    for key, row in negatives.items():
        if (not re.fullmatch(r'wc[0-9]+', key) or row['png'] != f'input-png/{key}.png'
                or labels[key] != dict(image_id=key, input_sha256=row['input_sha256'],
                                       presence='absent', items=[])):
            raise ValueError(f'Invalid negative input or label: {key}')
    cohorts['negative'] = (dict(images=list(negatives.values())), labels, firmware)
    images = [dict(r, cohort=k) for k, (m, _, _) in cohorts.items() for r in m['images']]
    refs = {i: r for _, labels, _ in cohorts.values() for i, r in labels.items()}
    stock = {i: r for _, _, rows in cohorts.values() for i, r in rows.items()}
    if (len(refs) != 1500 or len({r['input_sha256'] for r in images}) != 1500
            or sum(r['presence'] == 'present' for r in refs.values()) != 998):
        raise ValueError('Duplicate input or unexpected cohort counts')
    manifest = dict(benchmark=ID, split='all', width=bm.W, height=bm.H, images=images)
    bm.validate_predictions(stock, manifest)
    return manifest, refs, stock


def verify_inputs(manifest, inputs, negative_inputs=None):
    verified = {}
    for group in ('hard', 'ordinary', 'negative'):
        directory = negative_inputs if group == 'negative' and negative_inputs else inputs
        subset = dict(split=group, images=[r for r in manifest['images'] if r['cohort'] == group])
        verified[group] = bm.verify_inputs(subset, directory)['verified_pngs']
    return verified


def negative_stats(images, rows):
    counts = Counter()
    for image in images:
        kinds = [c['kind'] for c in rows[image['image_id']]['candidates']
                 if c['score'] >= bm.FIRMWARE_THRESHOLDS[c['kind']]]
        counts.update(images=1, fp_frames=int(bool(kinds)), eye_fp_frames=int('eye' in kinds),
                      candidates=len(kinds))
    n = counts['images']
    return dict(counts, fp_rate=counts['fp_frames'] / n, eye_fp_rate=counts['eye_fp_frames'] / n,
                candidates_per_100=100 * counts['candidates'] / n)


def measure(manifest, refs, rows, *, protocol='v3'):
    scorer = {'v3': bm.score_composite_v3, 'v4': v4.score}[protocol]
    key = 'score_' + protocol
    bm.validate_predictions(rows, manifest)
    groups = {group: [r for r in manifest['images'] if r['cohort'] == group]
              for group in ('hard', 'ordinary', 'negative')}
    hard, ordinary = ({r['image_id']: refs[r['image_id']] for r in groups[k]}
                      for k in ('hard', 'ordinary'))
    original = hard | ordinary
    # The two original empty frames stay in the old score, not the new penalty.
    previous = scorer(original, rows)
    pooled = scorer(refs, rows)
    negative = groups['negative']
    stats = negative_stats(negative, rows)
    stats['by_scene'] = {k: negative_stats([r for r in negative if r['scene'] == k], rows)
                         for k in SCENES}
    if pooled['explicit_empty_selected'] != previous['explicit_empty_selected'] + stats['fp_frames']:
        raise ValueError('Inconsistent empty selection count')
    return dict(score_1500=pooled[key], score_1000=previous[key],
                negative_penalty=previous[key] - pooled[key],
                hard=scorer(hard, rows)[key],
                ordinary=scorer(ordinary, rows)[key],
                tiny_lt40px=scorer(base.tiny_bird_refs(original), rows)[key],
                eye_ap_1000=bm.score_eye_ap_v1(original, rows, include_pr_curve=False)['eye_ap'],
                eye_ap_1500=bm.score_eye_ap_v1(refs, rows, include_pr_curve=False)['eye_ap'],
                negative=stats, **{'composite_af_' + protocol: pooled})


def leaderboard(manifest, refs, stock, *, protocol='v3'):
    scores = {}
    for name in MODELS:
        rows = stock if name == 'z8_stock' else bm.jsonl(DATA / 'predictions' / f'{name}.jsonl')
        scores[name] = measure(manifest, refs, rows, protocol=protocol)
    return dict(benchmark=ID, protocol=v4.PROTOCOL if protocol == "v4" else bm.COMPOSITE_V3_PROTOCOL,
                ranking=sorted(scores, key=lambda k: -scores[k]['score_1500']), scores=scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('manifest', 'export-firmware', 'verify-inputs', 'score', 'leaderboard'))
    p.add_argument('--inputs', type=Path, help='Root containing input-png/')
    p.add_argument('--negative-inputs', type=Path, help='Separate root for Negative500 (optional)')
    p.add_argument('--predictions', type=Path, help='All 1500 predictions, one JSONL record per image')
    p.add_argument('--output', type=Path, help='Create a new file; never overwrite')
    p.add_argument('--protocol', choices=('v3', 'v4'), default='v4',
                   help='CLI default v4; use v3 for the archived leaderboard')
    args = p.parse_args()
    if args.predictions and (args.action != 'score' or not args.inputs):
        p.error('--predictions requires score and --inputs')
    if (args.action == 'verify-inputs' or args.negative_inputs) and not args.inputs:
        p.error('--inputs required')
    if args.inputs and args.action not in ('score', 'verify-inputs'):
        p.error('Use --inputs with score or verify-inputs')
    try:
        manifest, refs, stock = load()
        verified = verify_inputs(manifest, args.inputs, args.negative_inputs) if args.inputs else None
        if args.action == 'manifest':
            report = manifest
        elif args.action == 'export-firmware':
            report = None
        elif args.action == 'verify-inputs':
            report = verified
        elif args.action == 'leaderboard':
            report = leaderboard(manifest, refs, stock, protocol=args.protocol)
        else:
            report = dict(benchmark=ID, images=len(refs), verified_inputs=verified,
                          firmware_body_sha256=bm.FIRMWARE_BODY,
                          protocol=v4.PROTOCOL if args.protocol == "v4" else bm.COMPOSITE_V3_PROTOCOL,
                          firmware=measure(manifest, refs, stock, protocol=args.protocol))
            if args.predictions:
                report['candidate'] = measure(manifest, refs, bm.jsonl(args.predictions), protocol=args.protocol)
                report['predictions_sha256'] = bm.sha_file(args.predictions)
        if report is None:
            text = ''.join(json.dumps(r, allow_nan=False, separators=(',', ':')) + '\n'
                           for r in stock.values())
        else:
            text = json.dumps(report, indent=2, allow_nan=False) + '\n'
        if args.output:
            with args.output.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(text)
        else:
            print(text, end='')
    except (ValueError, KeyError, OSError, TypeError) as error:
        p.exit(1, f'error: {error}\n')


if __name__ == '__main__':
    main()
