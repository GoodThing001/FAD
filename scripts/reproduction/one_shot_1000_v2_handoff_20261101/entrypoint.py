"""Registered CPU-only preparation of the v2 measurement interface."""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.reproduction.one_shot_1000_v2_handoff_20261101.storage import prepare, write_csv, write, TASK


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    started, cpu = time.time(), time.process_time()
    result = prepare(ROOT)
    write_csv(ROOT / args.output, [{'status': result['status'], 'candidate_count': 1000,
              'model_calls_added': 0, 'real_labels_received': 0}],
              ['status', 'candidate_count', 'model_calls_added', 'real_labels_received'])
    result.update(wall_seconds=time.time()-started, CPU_seconds=time.process_time()-cpu,
                  CPU_scope='entry process after imports; standard runner startup is separate')
    write(ROOT / 'reports' / TASK / 'preparation_receipt.json', result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
