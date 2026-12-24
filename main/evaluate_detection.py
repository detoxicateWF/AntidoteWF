"""Recompute metrics from saved detector artifacts, without torch or a GPU."""

import argparse
from pathlib import Path

import numpy as np

from detection_metrics import evaluate_and_save_detection, validate_indices


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num-samples', type=int, required=True, help='Actual full training dataset size, not number of website classes')
    parser.add_argument('--poison-indices', required=True, help='Ground-truth manip_idx .npy, in training dataset index space')
    parser.add_argument('--detected-indices', help='Automatic detections .npy; optional when --score-artifact is supplied')
    parser.add_argument('--known-indices', help='Known seed .npy; omit only when this information is unavailable')
    score_group = parser.add_mutually_exclusive_group()
    score_group.add_argument('--scores', help='One higher-is-more-suspicious score per training record, .npy')
    score_group.add_argument('--score-artifact', help='detected_poison_indices_artifacts.npz from the patched detector')
    parser.add_argument('--output-dir', default='detection_results')
    args = parser.parse_args(argv)
    if not args.detected_indices and not args.score_artifact:
        parser.error('provide --detected-indices or --score-artifact')
    scores = None
    detected = None
    if args.score_artifact:
        with np.load(args.score_artifact, allow_pickle=False) as artifact:
            candidate_indices = artifact['candidate_indices']
            if not np.array_equal(candidate_indices, np.arange(args.num_samples)):
                raise ValueError('Artifact candidate indices do not match --num-samples in full dataset order')
            detected = artifact['detected_indices'].copy()
            scores = artifact['scores'].copy() if bool(artifact['scores_available'].item()) else None
    elif args.scores:
        scores = np.load(args.scores, allow_pickle=False)
    if args.detected_indices:
        provided = np.load(args.detected_indices, allow_pickle=False)
        if detected is not None and not np.array_equal(
            validate_indices(provided, args.num_samples, 'provided detections'),
            validate_indices(detected, args.num_samples, 'artifact detections'),
        ):
            raise ValueError('The provided detection list and score artifact describe different detections')
        detected = provided
    poison = np.load(args.poison_indices, allow_pickle=False)
    known = None if args.known_indices is None else np.load(args.known_indices, allow_pickle=False)
    if known is None:
        print('Known-seed indices were not supplied; unknown_only metrics are not reported.')
    return evaluate_and_save_detection(
        args.num_samples, poison, detected, scores, known, args.output_dir,
        metadata={
            'mode': 'offline',
            'poison_indices_file': str(Path(args.poison_indices)),
            'score_artifact_file': args.score_artifact,
            'known_indices_file': args.known_indices,
        },
    )


if __name__ == '__main__':
    main()
