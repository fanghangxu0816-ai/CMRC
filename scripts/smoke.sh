#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
python -m tests.fixture "$work"
python train.py --config "$work/experiment.json" --config_path "$work/arch.json" \
  --pretrained_path "$work/tiny.pt" --train_data_path "$work" --save_path "$work/run" --epochs 2
python evaluate.py --device cpu --weights "$work/tiny.pt" --checkpoint "$work/run/best_stage1.pth" \
  --source-root "$work" --target-root "$work" --target mvtec --output "$work/eval" --fusion paper
python - "$work/eval" <<'PY'
import json,csv,sys,math
from pathlib import Path
p=Path(sys.argv[1])
m=json.loads((p/'metrics.json').read_text())
for task in ['image','pixel']:
    assert m['validation'][task]['threshold']==m['results'][task]['threshold']
    assert 0<=m['results'][task]['f1']<=1
for name,n in [('source',4),('target',10)]:
    with (p/(name+'.csv')).open() as f:
        records=list(csv.DictReader(f))
    assert len(records)==n
    for r in records:
        score=sum(float(r[k])*w for k,w in zip(['text','dprm','peak'],[.8,.1,.1]))
        assert math.isclose(score,float(r['score']),abs_tol=1e-6)
print('Synthetic pipeline passed.')
PY
