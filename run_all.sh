#!/usr/bin/env bash
# Runs all experiments of the paper in the required order and writes the tables and figures.
# usage: bash run_all.sh [STAGE ...]      stages: windows main heldout checks tests design collect report   (default: all, in this order)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}; S3="0 1 2"; S2="0 1"
mkdir -p out cache
run() { echo "== $*"; "$PY" "$@"; }

windows() {                                   # anonymous windows of the 28 training systems
  run build.py $S3
}
main() {                                      # seven folds of whole systems on the 28 training systems
  for s in $S3; do run main.py $s parity; done
  for s in $S2; do run main.py $s baselines; done
  PARITY_ONLY='RandomForest,ExtraTrees,LightGBM,TabM,Co-occurrence CRF,LightGBM + laws,ExtraTrees + laws,Law matching' run main.py 2 baselines      # third seed: the faster methods
  for s in $S3; do run main.py $s ablations; done
}
heldout() {                                   # 26 held-out systems
  run external.py load; run external2.py load
  for s in $S3; do run external.py run $s; run external.py station $s; run external2.py run $s; done
  for s in $S2; do run external.py more $s; run external2.py more $s; done
  for s in $S3; do run exp_r5.py $s; done
  run exp_r4.py 0
}
checks() {                                    # scale of the laws and published labels of the public files
  run audit.py; run extras.py residuals; run extras.py theory; run extras.py trace
  for s in $S3; do run extras.py coverage $s; run exp_r2.py audit $s; done
  run exp_r7.py audit 0
  for s in $S3; do run exp_r8.py $s; run exp_r10.py $s; done
  for s in $S3; do run exp_r13.py audit $s; done
}
tests() {                                     # parts of the method, law library, repair, field conditions, processing time
  for s in $S3; do run further.py library $s; run further.py placebo $s; run exp_r1.py mech $s; run exp_r9.py $s; run exp_r11.py $s; done
  run further.py training 0; run published_units.py run 0
  for s in $S2; do run exp_r2.py low $s; run exp_r3.py $s; done
  run exp_r2.py foreign 0
  PARITY_THREADS=1 OMP_NUM_THREADS=1 run exp_r1.py time 0
}
design() {                                    # design choices on the nine design systems
  for s in $S2; do run dev2.py $s | tee out/dev2_$s.txt; done
  run dev_rounds.py
}
collect() {                                   # agg_v4.py writes out/v4.json, which exp_r12*.py read
  run aggregate.py; run agg_v4.py
  for s in $S3; do run exp_r12.py repair $s; run exp_r12.py field $s; done
  run exp_r12x.py exact 0; run exp_r12h.py exact 0
  run agg_v4b.py; run stats5.py; run agg5.py; run stats6.py; run text4.py; run agg_r4.py
}
report() {
  run make_tables.py; run make_fig_data.py; run figures/make_method_figure.py; run figures/make_figures.py
  run wrong_constant_matches.py; run bms.py
}
for stage in "${@:-windows main heldout checks tests design collect report}"; do for f in $stage; do
  case $f in windows|main|heldout|checks|tests|design|collect|report) "$f";; *) echo "unknown stage: $f" >&2; exit 2;; esac
done; done
