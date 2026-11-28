"""Create a fresh, audited hand42 xy+0 Train/Dev cache for both sources."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.keypoint_source_comparison import build_comparison_cache


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', '--index_path', type=Path, default=Path('data/csl_daily/vocabularies/global_index.json'))
    parser.add_argument('--hrnet_dir', '--hrnet-dir', type=Path, default=Path('processed/csl_daily/mska_hrnet_all/keypoints'))
    parser.add_argument('--output_root', '--output-root', type=Path, required=True)
    parser.add_argument('--project_root', '--project-root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--provenance', type=Path, action='append', default=None)
    parser.add_argument('--progress_interval', type=int, default=256)
    args = parser.parse_args(argv)
    manifest = build_comparison_cache(args.index, args.hrnet_dir, args.output_root,
                                      project_root=args.project_root,
                                      provenance_paths=args.provenance,
                                      progress_interval=args.progress_interval)
    print(f'Completed {manifest["completed_samples"]} Train/Dev pairs: {args.output_root}', flush=True)


if __name__ == '__main__':
    main()
