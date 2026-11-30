"""Read-only remote version and small fit check for the frozen fifth-round loss API."""
from __future__ import annotations

import shlex
import json
from pathlib import Path

from sync_remote import connect, run


CODE = r'''
import json
import numpy as np
import xgboost
from xgboost import XGBRegressor

def pseudo_huber(y_true, y_pred):
    delta = 1.0
    r = y_pred - y_true
    scale = np.sqrt(1.0 + (r / delta) ** 2)
    return r / scale, scale ** -3

x = np.arange(48, dtype=float).reshape(12, 4)
y = np.array([0., 2., 1., 3., 2., 4., 3., 5., 4., 6., 5., 7.])
params = dict(n_estimators=3, max_depth=2, n_jobs=1, tree_method='hist', device='cpu')
results = {}
for name, kw, fitkw in (
    ('square', dict(objective='reg:squarederror'), {}),
    ('pseudo_huber_callable', dict(objective=pseudo_huber), {}),
    ('weighted_square', dict(objective='reg:squarederror'), {'sample_weight': np.ones(len(y))}),
):
    model = XGBRegressor(**params, **kw)
    model.fit(x, y, **fitkw)
    results[name] = bool(np.isfinite(model.predict(x)).all())
print(json.dumps({'xgboost_version': xgboost.__version__, 'results': results}))
'''


def main() -> None:
    client = connect()
    try:
        cmd = "/home/hzeng/envs/FAD_env/bin/python -c " + shlex.quote(CODE)
        result = json.loads(run(client, cmd, timeout=40).strip().splitlines()[-1])
        assert all(result["results"].values())
        target = Path(__file__).resolve().parents[1] / "reports/surrogate_round5_20261024/api_probe.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result))
    finally:
        client.close()


if __name__ == "__main__":
    main()
