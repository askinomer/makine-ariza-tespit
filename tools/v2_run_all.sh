#!/usr/bin/env bash
# V2 deneylerinin tamamı (yerel CLI veya Colab). Biten koşular (preds.npz var) atlanır; kesilirse yeniden çalıştırın.
#
#   bash tools/v2_run_all.sh            # hepsi
#   STAGE=pilot bash tools/v2_run_all.sh
#   PY=python bash tools/v2_run_all.sh  # Colab
set -u
PY=${PY:-.venv/bin/python}
STAGE=${STAGE:-all}
SEEDS=${SEEDS:-"42 43 44"}
cd "$(dirname "$0")/.."

run() {  # protocol fold model seed [--aug]
  local tag=$3; [ "${5:-}" = "--aug" ] && tag="$3_aug"
  local s=$4; [ "$3" = "iforest" ] && s=42
  if [ -f "results_v2/runs/$1/f$2/$tag/s$s/preds.npz" ]; then echo "atla $1 f$2 $tag s$s"; return; fi
  echo "=== $(date +%H:%M:%S) $1 f$2 $tag s$s"
  $PY -W ignore scripts/v2_train.py --protocol "$1" --fold "$2" --model "$3" --seed "$4" ${5:-} || echo "HATA: $1 f$2 $tag s$4"
}

if [ "$STAGE" = "pilot" ] || [ "$STAGE" = "all" ]; then
  run p1 0 cnn 42
fi
[ "$STAGE" = "pilot" ] && exit 0

if [ "$STAGE" != "loco" ]; then
# 1) Guilin içi (kayıt bazlı 3 kat): CNN temiz ve artırmalı (3 tohum), ResNet18, AE, IF
for f in 0 1 2; do for s in $SEEDS; do run p1 $f cnn $s; done; done
for f in 0 1 2; do for s in $SEEDS; do run p1 $f cnn $s --aug; done; done
for f in 0 1 2; do run p1 $f ae 42; run p1 $f iforest 42; done
for f in 0 1 2; do for s in ${RESNET_SEEDS:-42}; do run p1 $f resnet18 $s; done; done

fi
# 2) Koşul-dışı bırakma (9 kat): CNN varyantı p1 doğrulamasına göre seçilir (test değil).
#    p1 sonuçları bu makinede yoksa CNN_VARIANT=--aug (veya boş) ile verilir.
if [ -z "${CNN_VARIANT+x}" ]; then CNN_VARIANT=$($PY - <<'EOF'
import json, glob, numpy as np
sc = {t: np.mean([json.load(open(p))["best_val_macro_f1"] for p in glob.glob(f"results_v2/runs/p1/f*/{t}/s*/meta.json")] or [-1]) for t in ("cnn", "cnn_aug")}
print("--aug" if sc["cnn_aug"] > sc["cnn"] else "")
EOF
); fi
echo "LOCO için CNN varyantı: ${CNN_VARIANT:-temiz}"
LOCO_SEEDS=${LOCO_SEEDS:-42}
for f in 0 1 2 3 4 5 6 7 8; do
  for s in $LOCO_SEEDS; do run loco $f cnn $s $CNN_VARIANT; done
  run loco $f ae 42; run loco $f iforest 42
done
for f in 0 1 2 3 4 5 6 7 8; do run loco $f resnet18 42; done
# ek tohumlar (zaman kalırsa): LOCO_EXTRA="43 44"
for s in ${LOCO_EXTRA:-}; do for f in 0 1 2 3 4 5 6 7 8; do run loco $f cnn $s $CNN_VARIANT; done; done

# 3) Değerlendirme, kalibrasyon/paket, grafikler (yalnızca LOCO çalıştırılan makinede atlanır)
if [ "$STAGE" != "loco" ]; then
  $PY -W ignore scripts/v2_evaluate.py
  $PY -W ignore scripts/v2_calibrate.py
fi
