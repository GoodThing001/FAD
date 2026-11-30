"""Place the newly registered catalogue rows next to their category blocks."""
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / 'data/dataset_catalog.csv'
RETURN_AFTER = 'data/measurement_returns/v2_20261109/nonR/returned_900.csv'
PREPARED_AFTER = 'data/prepared/fad_3283_v2_facs_20261109/manifest.json'

lines = CATALOG.read_text(encoding='utf-8-sig').splitlines()
header, body = lines[0], [line for line in lines[1:] if line.strip()]
old = [line for line in body if 'group5_20261123' not in line and 'fad_5265_d0n_g5' not in line]
new = [line for line in body if 'group5_20261123' in line or 'fad_5265_d0n_g5' in line]
assert len(old) == 117 and len(new) == 10, (len(old), len(new))
returns = [line for line in new if 'measurement_returns/group5_20261123' in line]
prepared = [line for line in new if 'prepared/fad_5265_d0n_g5_20261123' in line]
assert len(returns) == 7 and len(prepared) == 3, (len(returns), len(prepared))
assert all(line.split(',')[1] == 'RETURNED_GROUP5_REGISTERED' for line in returns)
assert all(line.split(',')[1] == 'PREPARED_NONR_DATASET' for line in prepared)

size = {line.split(',')[0]: int(line.rsplit(',', 1)[1]) for line in old + new}
result = []
for line in old:
    result.append(line)
    if line.startswith(RETURN_AFTER + ','):
        result.extend(returns)
    if line.startswith(PREPARED_AFTER + ','):
        result.extend(prepared)
assert len(result) == 127
# every row keeps its original trailing byte count
for line in result:
    count = int(line.rsplit(',', 1)[1])
    assert size[line.split(',')[0]] == count, line.split(',')[0]
CATALOG.write_bytes(('\ufeff' + '\n'.join([header] + result) + '\n').encode('utf-8'))
print('rows', len(result))
