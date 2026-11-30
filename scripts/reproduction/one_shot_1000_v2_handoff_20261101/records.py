"""Batch identity and plain CPU record formats."""
import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

TAG = 'one_shot_1000_predict_gain_v2_20261031'
TASK = 'one_shot_1000_v2_handoff_20261101'
PENDING = 'PENDING_PROTOCOL'
FINAL_CSV = 'data/latest_20261021/pending_candidates_1000_predict_gain_v2_20261031.csv'
FIELDS = ('batch_id', 'candidate_id', 'sequence', 'gbsa', 'measurement_status',
          'protocol_id', 'QC', 'failure_reason', 'job_id', 'conformation_id',
          'calculation_seed', 'result_revision', 'supersedes_revision',
          'revision_reason', 'R_external_holdout')


class ReturnError(ValueError):
    def __init__(self, code, row=None):
        self.code, self.row = code, row
        super().__init__(code)


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def table(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def csv_text(records, fields=FIELDS):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(fields))
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()


def write_csv(path, records, fields=FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'\xef\xbb\xbf' + csv_text(records, fields).encode('utf-8'))


def load_current(path):
    return read(path) if path.exists() else {}
