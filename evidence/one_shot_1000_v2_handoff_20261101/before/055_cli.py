"""Explicit CPU commands for preparation, returns, nonR export and R release."""
import argparse
import json
from pathlib import Path
import sys

from .storage import ReturnError, prepare
from .intake import receive, export_non_r
from .evaluation import freeze_evaluation, reveal_r

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    p = sub.add_parser('receive')
    p.add_argument('--input', type=Path, required=True)
    p = sub.add_parser('export-nonr')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('freeze-evaluation')
    p.add_argument('--record', type=Path, required=True)
    p = sub.add_parser('reveal-r')
    p.add_argument('--freeze-id', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            result = prepare(ROOT)
        elif args.command == 'receive':
            result = receive(ROOT, args.input)
        elif args.command == 'export-nonr':
            result = export_non_r(ROOT, args.output)
        elif args.command == 'freeze-evaluation':
            result = freeze_evaluation(ROOT, args.record)
        else:
            result = reveal_r(ROOT, args.freeze_id, args.output)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except ReturnError as exc:
        # Returned values and R-specific failure text are never printed.
        print(json.dumps({'status': 'REJECTED', 'error_code': exc.code,
                          'row': exc.row}, ensure_ascii=False))
        return 2
    except (OSError, ValueError, KeyError, TypeError):
        print(json.dumps({'status': 'REJECTED', 'error_code': 'INPUT_OR_RECORD_INVALID'}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
