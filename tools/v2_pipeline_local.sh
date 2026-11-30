#!/usr/bin/env bash
# Yerel tam çalıştırma zinciri: dönüştürme bitince hazırlık → pilot → bütün deneyler → değerlendirme → paket.
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
echo "$(date '+%F %T') Guilin dönüştürmesi bekleniyor (225 kaynak dosya)"
# dönüştürücü ağ kesintisinde çökerse yeniden başlatılır (biten dosyalar _done işaretleriyle atlanır)
while [ "$(ls data/v2/guilin_wav/_done 2>/dev/null | wc -l | tr -d ' ')" -lt 225 ] || pgrep -f "[g]uilin_convert" > /dev/null; do
  if ! pgrep -f "[g]uilin_convert" > /dev/null; then
    echo "$(date '+%F %T') dönüştürücü yeniden başlatılıyor ($(ls data/v2/guilin_wav/_done | wc -l | tr -d ' ')/225)"
    rm -f data/v2/guilin_wav/_tmp/*.bkc
    nohup $PY -u tools/guilin_convert.py --out data/v2/guilin_wav --workers 6 >> logs/v2_guilin_convert.log 2>&1 &
  fi
  sleep 60
done
for l in normal outer inner cage compound; do
  [ -f data/v2/guilin_wav/manifest_$l.csv ] || { echo "HATA: manifest_$l.csv yok — dönüştürme eksik"; exit 1; }
done
echo "$(date '+%F %T') DCASE fan bekleniyor"
for i in $(seq 1 120); do [ -d data/raw/fan/train ] && break; sleep 30; done
$PY -W ignore scripts/v2_prepare.py guilin || exit 1
$PY -W ignore scripts/v2_prepare.py fan_noise
$PY -W ignore scripts/v2_prepare.py ood
$PY -m pytest -q tests/test_v2.py || exit 1
echo "$(date '+%F %T') pilot"
STAGE=pilot PY=$PY bash tools/v2_run_all.sh
echo "$(date '+%F %T') tüm deneyler"
PY=$PY bash tools/v2_run_all.sh
echo "$(date '+%F %T') BİTTİ"
