#!/bin/bash
# Prize-eligibility candidate: rebuild every submitted circuit from public Apache-2.0 generators.
#
# Kit: mliston/vqcc-milestone-generators-32-30740 (Matt Liston; inverse-square-root and chemistry generators by
# team ThemBones, LEND29 idea by Almond Labs, DQI compiler grown from Syed Asad Ali's v12 decoder source; full
# credits in the kit's NOTICE / CREDITS.md, copied to the output). No pre-compiled .kmb/.kmx is taken as input:
# the kit's drivers regenerate each member and compare it with EXPECTED_MEMBERS.sha256.
# Chemistry uses the kit's *regenerated* table (release table + Michael Rustad's gauge.py), not the carried file.
#
# Runs inside scripts/kaggle_run.py (cwd /kaggle/working, VQCC_COMP set).
set -euo pipefail
COMP=${VQCC_COMP:?}
KIT=$(dirname "$(find /kaggle/input -path '*generators/rebuild_all.sh' | head -1)")
PY=$(command -v python)
W=/kaggle/working/build
OUT=/kaggle/working
echo "kit=$KIT python=$PY $($PY --version)"
$PY -c "import numpy, scipy, numba; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'numba', numba.__version__)"

bash "$KIT/rebuild_all.sh" --official "$COMP" --python-gen "$PY" --python "$PY" --work "$W" --no-sandbox | tee "$OUT/rebuild_members.txt"
grep -E "^(loaders|carried|regenerated|ALL)" "$W/chem/rebuild.log" | tee -a "$OUT/rebuild_members.txt" || true
for m in invsqrt chem dqi; do tail -n 40 "$W/$m.log" > "$OUT/log_$m.txt" 2>/dev/null || true; done

STAGE=$W/stage
mkdir -p "$STAGE/dfthcsos"
cp "$W/invsqrt/invsqrt.kmb" "$STAGE/invsqrt.kmb"
cp "$W/dqi/build/dqi.kmb" "$STAGE/dqi.kmb"
cp "$W"/chem/regenerated/dfthcsos/* "$STAGE/dfthcsos/"
ls -la "$STAGE" "$STAGE/dfthcsos"

export PYTHONPATH="$COMP/verifiers:$COMP/kickmix"
cd "$COMP/verifiers"
$PY dfthcsos/verify.py "$STAGE/dfthcsos" > "$OUT/verify_dfthcsos.json"
$PY invsqrt/verify_submission_invsqrt.py "$STAGE/invsqrt.kmb" --max-workers 4 > "$OUT/verify_invsqrt.json"
$PY dqi/verify_submission_dqi.py "$STAGE/dqi.kmb" --max-workers 4 > "$OUT/verify_dqi.json"
cd "$OUT"

$PY - "$STAGE" "$KIT" <<'EOF'
import hashlib, json, math, re, shutil, sys, zipfile
from pathlib import Path
stage, kit = Path(sys.argv[1]), Path(sys.argv[2])
REF = dict(invsqrt=2076774.233715282, dqi=24439463583672.93, dfthcsos=3355599588.3155375)
def report(name):
    txt = Path(f'verify_{name}.json').read_text()
    for i, ch in enumerate(txt):
        if ch == '{':
            try:
                r = json.JSONDecoder().raw_decode(txt[i:])[0]
            except ValueError:
                continue
            if isinstance(r, dict) and 'status' in r:
                return r
    raise SystemExit(f'no verifier JSON for {name}')
rows = {k: report(k) for k in REF}
for k, r in rows.items():
    assert r['status'] == 'PASS', (k, r['status'])
    print(k, 'PASS', r['score'], 'Q', r['num_qubits'])
gm = math.prod(REF[k] / rows[k]['score'] for k in REF) ** (1 / 3)
print('LOCAL GEOMEAN', gm)
members = ['invsqrt.kmb', 'dqi.kmb'] + [f'dfthcsos/angle_k_{k}.kmb' for k in range(15)] + ['dfthcsos/submission.npz']
with zipfile.ZipFile('submission.zip', 'w', zipfile.ZIP_DEFLATED, compresslevel=2) as z:
    for m in members:
        z.write(stage / m, m)
hashes = {m: hashlib.sha256((stage / m).read_bytes()).hexdigest() for m in members}
for f in ('LICENSE', 'NOTICE', 'CREDITS.md', 'README.md', 'EXPECTED_MEMBERS.sha256'):
    if (kit / f).exists():
        shutil.copy(kit / f, Path('UPSTREAM_' + f))
Path('rebuild_report.json').write_text(json.dumps(
    {'geomean_local': gm, 'members_sha256': hashes,
     'scores': {k: rows[k]['score'] for k in REF},
     'kit': 'mliston/vqcc-milestone-generators-32-30740'}, indent=1))
print('wrote submission.zip')
EOF
rm -rf "$W"
