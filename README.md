# Sesten makine arıza tespiti — BMT448 dönem projesi

Makinenin **sağlıklı** çalışırken çıkardığı sesi öğrenen ve alışılmadık sesleri işaretleyen sistem.
İki veri seti: DCASE 2020 Task 2 development **fan** alt kümesi ve çok koşullu akustik **rulman** veri seti (Guilin).
İki yöntem aynı bölünmede karşılaştırılır:

| Yöntem | Ne yapar |
|---|---|
| **Isolation Forest** (referans) | Her kaydın log mel matrisinden 128 boyutlu (ortalama + std) vektör → anomali skoru |
| **CNN autoencoder** (derin model) | 64×64 log mel pencerelerini yeniden oluşturur; yüksek yeniden oluşturma hatası = anomali şüphesi |

Araştırma sorusu: *CNN autoencoder referans yöntemi geçiyor mu ve ek gürültü başarısını ne kadar düşürüyor?*

> **Kapsam sınırı.** Sistem ses anomalisini saptar; arızanın nedenini (ör. rulman) veya kalan ömrü tahmin etmez.
> Anomali skoru kalibre edilmiş bir arıza olasılığı değildir.

## Sonuçlar — fan (DCASE 2020, son test 21.11.2026, git 65ccbac)

Son test bir kez çalıştırıldı (`results/test_access_log.csv`). CNN AE değerleri üç tohumun (42, 43, 44) ortalamasıdır;
köşeli parantez = %95 bootstrap güven aralığı. Ayrıntılar: `results/summary.md`, `results/noise_summary.md`, `docs/rapor.md`.

| Kimlik | Isolation Forest AUC | CNN AE AUC | DCASE resmî baseline AUC |
|---|---|---|---|
| id_00 | 0,532 | 0,507 | 0,540 |
| id_02 | 0,681 | 0,696 | 0,722 |
| id_04 | 0,492 | 0,499 | 0,622 |
| id_06 | 0,616 | **0,851** | 0,723 |
| **Ortalama** | **0,580** | **0,638** | 0,652 |

- CNN AE − IF farkı (ortalama AUC): **+0,058 [0,036; 0,081]**; neredeyse tamamı id_06'dan. id_00 ve id_04'te iki yöntem de şans düzeyinde.
- Eşik (normal kalibrasyon p95): testte yanlış alarm ortalama %6,1 (hedef %5), yakalama (recall) CNN AE'de %22,3, IF'de %6,7.
- Beyaz gürültü (+20/+10 dB) AUC'yi düşürmedi; sabit eşikte yanlış alarm ve yakalama azaldı (CNN AE +10 dB: %3,1 ve %16,5),
  eşik gürültülü normal kayıtlarla yeniden kalibre edilince %5,7 ve %21,0'a döndü.
- DCASE baseline makine türü başına tek model ve tüm eğitim verisiyle eğitilir; karşılaştırma yaklaşıktır (bkz. rapor 7.2).

Sunum grafikleri: `results/figures/sunum_auc.png`, `sunum_gurultu.png`, `sunum_hata.png` (`python tools/make_figures.py`).

---

## İkinci veri seti: çok koşullu akustik rulman kayıtları (Guilin)

Rulmanların sağlıklı ve arızalı (dış bilezik, iç bilezik, kafes kırığı, bileşik iç-dış) seslerini 3 hız × 3 yük koşulunda
kaydeden veri seti (Mendeley Data, 2026, CC BY 4.0). 225 adet 10 dakikalık `.bkc` dosyası (~53 GB) → 13.500 adet 10 sn'lik klip.

### Sonuçlar (koşul-dışı bırakma, 9 kat; CNN AE 3 tohum ortalaması; Colab T4, 25.11.2026)

| Arıza | Isolation Forest AUC (en düşük kat) | CNN AE AUC (en düşük kat) |
|---|---|---|
| Dış bilezik | 0,875 (0,235) | **1,000** (1,000) |
| İç bilezik | 0,868 (0,380) | **1,000** (1,000) |
| Kafes kırığı | 0,838 (0,388) | **1,000** (1,000) |
| Bileşik iç-dış | 0,945 (0,553) | **1,000** (1,000) |
| **Tüm arızalar** | **0,881** | **1,000** |

- CNN AE − IF farkı: **+0,119 [0,114; 0,124]** (eşleştirilmiş bootstrap). Model test koşulunu hiç görmedi; 9 katın ve 3 tohumun
  hepsinde AUC 1,000. En düşük arıza skoru, görülmemiş koşulun en yüksek normal skorunun en kötü katta bile 1,07–1,84 katı.
- Aynı gün kaydedilmiş normal ve dış bilezik kayıtlarında (oturum farkı en az) da AUC 1,000.
- **Eşik zayıf nokta:** eğitim koşullarından alınan eşik yeni koşulun sağlıklı kayıtlarının tamamını alarm sayıyor (yanlış alarm %100).
  Yeni koşulun ilk 10 dakikasıyla ayarlanınca yakalama %100, yanlış alarm %24,6 ± 3,4 (kayıt içi kayma nedeniyle; en kötü kat %93).
- +10/+20 dB beyaz gürültü CNN AE'nin sıralamasını bozmadı (AUC ≥ 0,9996).
- Ayrıntılar: `results_guilin/summary.md`, `results_guilin/target_calibration.md`, `docs/rapor.md` Bölüm 8;
  grafikler `results_guilin/figures/guilin_auc.png`, `guilin_kosul.png`, `guilin_gurultu.png`.

> Normal ve arızalı rulmanlar farklı oturumlarda kaydedildi; tek test düzeneği, sessiz ortam. AUC 1,000 sahada kusursuz tespit anlamına gelmez.

**Protokol — koşul-dışı bırakma (9 kat).** Her katta bir hız/yük koşulu tamamen dışarıda bırakılır; model yalnızca diğer
8 koşulun normal kayıtlarıyla eğitilir (dosya 1–3 eğitim, 4 doğrulama, 5 kalibrasyon). Test: dışarıda bırakılan koşulun
normal klipleri (hiç görülmemiş oturum) ve o koşulun 4 arıza türü. Bu düzen, normal ve arızalı kayıtların farklı oturumlarda
alınmış olmasının yarattığı riski sınar: tek koşulla kurulan bir model başka koşulların *sağlıklı* sesini de "arıza" sayıyordu
(bkz. `docs/rapor.md` Bölüm 9.2).

**Çalıştırma (Google Colab, T4 GPU önerilir; CPU'da çok yavaş):**

```bash
git clone -b askinomer/inconnu https://github.com/askinomer/makine-ariza-tespit.git && cd makine-ariza-tespit
python tools/guilin_convert.py --out /content/guilin_wav --workers 6      # indir → .bkc oku → WAV klipleri (~12 dk)
python scripts/guilin_experiment.py --wav /content/guilin_wav --out /content/guilin_results \
    --ckpt /content/guilin_ckpt --seeds 42 43 44                          # deney + demo modelleri
python tools/make_guilin_figures.py --results /content/guilin_results    # grafikler
```

Yardımcı araçlar: `src/bkc.py` (BK Connect `.bkc` okuyucu; biçim ikili incelemeyle çözüldü), `tools/bkc_to_wav.py`,
`tools/guilin_compare.py` (normal/arıza spektrum karşılaştırması), `tools/guilin_session_check.py`, `tools/guilin_loco.py`,
`tools/guilin_bands.py` (oturum, koşul ve frekans bandı kontrolleri), `notebooks/guilin_colab.ipynb`.

**Demo:** `APP_CONFIG=configs/guilin.yaml streamlit run app/app.py` (modeller `checkpoints_guilin/` altında olmalı).

### Sunum arayüzü

```bash
python web/server.py            # tarayıcıda http://localhost:8000 açılır (Ctrl+C ile kapatın)
```

Rulman demo modellerini (`checkpoints_guilin/`) yükleyen, yerelde çalışan tek sayfalık arayüz. Ek paket gerekmez
(Python standart kütüphanesindeki HTTP sunucusu; ön yüz düz HTML/CSS/JS, internet bağlantısı gerekmez).

- **Canlı analiz:** örnek kayıtlar (sağlam + 4 arıza türü) veya kendi WAV dosyanız; iki modelin skoru, eşiği ve kararı;
  kaydı dinleme, log mel spektrogram, autoencoder'ın yeniden ürettiği spektrogram ve fark haritası, pencere ve frekans
  bandı başına hata. İsteğe bağlı +20/+10 dB beyaz gürültü ve tüm örneklerin karşılaştırma tablosu.
- **Veri ve yöntem, Sonuçlar, Değerlendirme:** `results_guilin/` ve `results/` dosyalarından okunan grafikler.
- Kısayollar: `1`–`5` örnek seçer, `Boşluk` oynatır. Doğrudan bağlantı: `?ornek=normal&gurultu=10&gorunum=fark&tumu=1`.
- Seçenekler: `--port 8080`, `--no-browser`. Normal örnek, demo modelinin eşiğinin belirlendiği kalibrasyon dosyasından
  (5. dosya) gelir; arızalı örnekleri model hiç görmedi.

---

## V2 — akustik rulman arıza tespit ve sınıflandırma (dal: `v2-fault-classification`)

Sağlıklı / dört arıza türü (dış bilezik, iç bilezik, kafes kırığı, birleşik) sınıflandırması ve güvenilir karar
verilemediğinde **belirsiz** kararı. Ayrıntılı rapor: [`docs/V2_REPORT.md`](docs/V2_REPORT.md). Şartname: `configs/v2.yaml`
(dondurulmuş protokol). V1 dosyaları ve arayüzü değiştirilmedi.

**Sonuçlar (Guilin içi, kayıt bazlı 3 kat, tohum 42, 15 görülmemiş test kaydı):** makro F1 — özel CNN 0,686,
CNN + artırma 0,804 [0,674; 0,940], ResNet18 0,818. İkili: autoencoder yanlış alarm %1 / yakalama %74. Yalnızca ses
seviyesi ikili ayrımda AUC 0,92 verir (kayıt/oturum etkisi). Dış veride (Ottawa, FSTF) sınıflandırma şans düzeyinde;
birleşik karar bu kayıtların %72–96'sına “belirsiz” der.

**Koşul-dışı bırakma (LOCO, 9 kat, görülmemiş rpm/yük):** makro F1 — CNN + artırma 0,985 (tohum 42: 0,998; tohum 43: 0,972),
ResNet18 0,926 (tek tohum). AE yakalama 0,97 / yanlış alarm 0,34; Isolation Forest 0,69 / 0,27 (hedef koşul uyarlamasıyla
yanlış alarm 0,165 / 0,067). Bu yüksek değerler tüm koşulların aynı kayıt düzeneğinden gelmesine bağlı bir ara değerleme
sonucudur, bağımsız genelleme kanıtı değildir (bkz. rapor Bölüm 5b). Ek tohum 44 ve ResNet18 çoklu tohum tamamlanmadı.

```bash
# ortam
python -m venv .venv && .venv/bin/pip install -r requirements.txt torchvision pypdf
# veri (ham .bkc parça parça indirilir/dönüştürülür/silinir; dış veri ve DCASE fan)
python tools/guilin_convert.py --out data/v2/guilin_wav
python tools/v2_fetch_external.py && python scripts/download_data.py
python scripts/v2_prepare.py all          # manifest, bütünlük raporu, kayıt bazlı bölünmeler (+sızıntı kontrolü), OOD
# eğitim ve değerlendirme (CUDA > MPS > CPU; Colab: notebooks/v2_colab.ipynb)
bash tools/v2_run_all.sh                   # tek koşu: python scripts/v2_train.py --protocol p1 --fold 0 --model cnn --aug
python scripts/v2_evaluate.py              # results_v2/tables, summary.json, figures
python scripts/v2_calibrate.py             # karar politikası, checkpoints_v2/bundle, app/examples/v2
python -m pytest -q
# arayüz (127.0.0.1:8000; doluysa sonraki boş port konsolda yazılır)
python web_v2/server.py
```

Sonuçların kaynağı: `results_v2/runs/<protokol>/f<kat>/<model>/s<tohum>/` (meta, eğitim geçmişi, günlük; tahmin
dosyaları `preds.npz` Git'e girmez), `results_v2/tables/*.csv`, `results_v2/summary.json`, `results_v2/decision.json`,
`results_v2/data/` (bütünlük, kayıt zamanlaması, bölünme özeti, manifest ve bölünmelerin sıkıştırılmış kopyası).
Arayüzün model paketi (`checkpoints_v2/bundle/`, 7,6 MB) depoya eklidir; diğer ağırlıklar (`checkpoints_v2/` altındaki kat
modelleri) ve veri (`data/v2/`) Git'e girmez, yukarıdaki komutlarla yeniden üretilir.

---

## 1. Hızlı başlangıç

```bash
# 1) Ortam (Python 3.11–3.13; iki kişi aynı sürümleri kullansın)
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
# GPU varsa önce torch'u https://pytorch.org/get-started/locally/ komutuyla kurun
pip install -r requirements.txt

# 2) Kod doğru çalışıyor mu? (gerçek veri olmadan, ~2 dakika)
python -m pytest -q
python run_pipeline.py --config configs/synthetic.yaml --synthetic

# 3) Gerçek veri
python scripts/download_data.py                 # dev_data_fan.zip → data/raw/fan/{train,test}
python run_pipeline.py --machine-ids id_00      # önce tek kimlik prototipi
python run_pipeline.py                          # sonra tüm fan kimlikleri
python run_pipeline.py --seeds 42 43 44         # zaman varsa 3 tohum tekrarı

# 4) Demo
streamlit run app/app.py
```

**macOS'ta tek komut (gerçek çalıştırma böyle yapıldı):** proje klasöründe `bash tools/mac_run.sh`. Betik uv ile
Python 3.13'ü ve paketleri proje klasörüne kurar, veriyi indirir (1,4 GB), ardından `tools/run_real.sh` ile tüm hattı
(hazırlık → özellik → IF → aşırı öğrenme testi → 3 tohumla CNN AE → kalibrasyon → son test → gürültü) çalıştırır.
İlerleme `logs/run_real.log` dosyasındadır. Veri zaten varsa yalnızca hat için: `SKIP_DOWNLOAD=1 PY=.venv/bin/python bash tools/run_real.sh`.
Rapor sayıları için ardından: `python tools/collect_results.py`, `python tools/report_stats.py`, `python tools/make_figures.py`.

> ⚠️ Sentetik veri yalnızca kodun çalıştığını gösterir; o sayıları raporda **kullanmayın**.
> Sentetik çıktılar ayrı klasörlere yazılır (`*_synthetic`), gerçek sonuçlarla karışmaz.

Zenodo indirmesi engellenirse: tarayıcıdan https://zenodo.org/records/3678171 sayfasındaki
`dev_data_fan.zip` dosyasını indirip `python scripts/download_data.py --zip <dosya>` çalıştırın.

---

## 2. Hat (betikler sırayla)

Her betik `configs/config.yaml` ve `data/split.csv` dosyalarını kullanır; `--config` ile başka config verilebilir.

| # | Betik | Yol haritası | Ne üretir |
|---|---|---|---|
| 1 | `scripts/download_data.py` | Adım 2 | `data/raw/fan/train`, `data/raw/fan/test` |
| 2 | `scripts/prepare_data.py` | Adım 3–5 | `data/manifest.csv`, **`data/split.csv`**, `results/data_counts.csv`, örnek görseller |
| 3 | `scripts/extract_features.py` | Adım 6 | `data/processed/logmel_<hash>/…npy` önbelleği |
| 4 | `scripts/train_baseline.py` | Adım 7 | `checkpoints/iforest/fan/<id>/model.joblib` |
| 5 | `scripts/train_autoencoder.py --overfit-test` | Adım 9 | 20 kayıtta aşırı öğrenme testi (GEÇTİ/KALDI) |
| 6 | `scripts/train_autoencoder.py` | Adım 8–9 | `checkpoints/cnn_ae/seed42/fan/<id>/best.pt`, `scaler.npz`, kayıp grafiği |
| 7 | `scripts/calibrate.py` | Adım 10 | Her modelin klasöründe `threshold.json` |
| 8 | `scripts/evaluate.py` | Adım 11 | `results/summary.md`, `metrics_per_id.csv`, ROC, dağılım, confusion matrix, hata analizi |
| 9 | `scripts/noise_experiment.py --recalibrate` | Adım 12 | `results/noise_summary.md`, `noise_robustness.png` |
| 10 | `app/app.py` | Adım 13 | Streamlit demosu |

`run_pipeline.py` hepsini sırayla çalıştırır. Ortak seçenekler: `--machine-ids id_00 id_02`, `--seeds 42 43 44`.

---

## 3. Deney protokolü — kodun garanti ettikleri

- **Kayıt düzeyinde bölünme, pencerelemeden önce.** Resmî train normal → %70 eğitim / %15 doğrulama / %15 kalibrasyon
  (her kimlik kendi içinde, tohum 42). Resmî testin tamamı → son test. Pencereler kaydının bölümünü miras alır.
- **Kopya kontrolü.** Aynı ses içeriğine sahip dosyalar aynı gruba konur; resmî testteki bir kaydın train'deki kopyası dışlanır.
  `prepare_data.py` sızıntı kontrolü başarısızsa durur.
- **`split.csv` sabittir.** Yeniden çalıştırmada üzerine yazılmaz (`--force` gerekir). Bu dosyayı Git'e ekleyin.
- **Normalizasyon yalnızca eğitimden.** Mel bandı başına ortalama/std ve IF ölçekleyicisi yalnızca eğitim kayıtlarından öğrenilir;
  doğrulama, kalibrasyon, test ve demo aynı dönüşümü yükler. Genlik normalizasyonu yapılmaz.
- **Eşik yalnızca normal kalibrasyondan.** 95. persentil. Arızalı kayıt ve test kaydı eşik için kullanılmaz.
- **Model seçimi etiketsiz.** Erken durdurma normal doğrulama kaybıyla (kayıt içi ortalama → kayıtlar arası ortalama).
- **Tek ön işleme kodu.** Eğitim, test, gürültü deneyi ve demo `src/features.py` ve `src/detectors.py` üzerinden aynı fonksiyonları çağırır
  (bunu `tests/test_pipeline_e2e.py` doğrular). Her model klasörü kendi ön işleme ayarını `meta.json` içinde taşır.
- **Test erişim kaydı.** `evaluate.py` her çalışmayı `results/test_access_log.csv` dosyasına yazar ve önceki çalıştırmaları hatırlatır.
- **Deney defteri.** Her eğitim/kalibrasyon `results/runs.csv` dosyasına run_id, git commit, tohum, özellik ayarları, süre,
  en iyi epoch, doğrulama kaybı ve eşikle eklenir.

**Ölçütler:** ROC AUC (sürekli skorlardan), pAUC (`max_fpr=0.1`, sklearn standartlaştırılmış), precision, recall, F1,
yanlış alarm oranı = FP/(FP+TN). Kimlik başına + kimliklerin eşit ağırlıklı ortalaması. Kimlik başına ~100 normal test
kaydı olduğu için **%95 bootstrap güven aralıkları** da verilir. Tek sınıflı kimlikte AUC hesaplanmaz.

**Gürültü deneyi:** aynı test kayıtlarına sabit tohumla, dosya başına deterministik beyaz gürültü (+20 dB ve +10 dB SNR;
gürültü RMS = kayıt RMS × 0,1 / ×0,316). Model ve eşik sabit. `--recalibrate` ek satırı: aynı SNR'de gürültülü **normal**
kalibrasyon kayıtlarıyla yeni eşik — düşüşün ne kadarının sıralama gücünden, ne kadarının eşik kaymasından geldiğini ayırır.

---

## 4. Klasörler

```
configs/        config.yaml (gerçek veri), synthetic.yaml (hat testi)
src/            data.py, features.py, models.py, detectors.py, metrics.py, noise.py, utils.py
scripts/        hattın betikleri (yukarıdaki tablo)
app/            app.py — Streamlit demosu; examples/guilin/ — rulman örnek klipleri
web/            server.py + static/ — sunum arayüzü (python web/server.py)
web_v2/         V2 arayüzü (python web_v2/server.py)
src/v2/         V2: özellikler, veri/bölünme, modeller, eğitim, metrikler, karar
results_v2/     V2 sonuçları; docs/V2_REPORT.md rapor
tests/          pytest: bölünme/sızıntı, özellikler, model, ölçütler, gürültü, uçtan uca + demo
tools/          mac_run.sh ve run_real.sh (tek komutla gerçek çalıştırma), collect_results.py (sonuç özeti JSON),
                report_stats.py (tohum ortalamalı AUC ve eşleştirilmiş bootstrap farkı), make_figures.py (sunum grafikleri),
                make_synthetic_dataset.py (DCASE düzeninde küçük sentetik veri)
notebooks/      colab_run.ipynb — GPU'suz ekip için Colab'da çalıştırma
docs/           rapor.md — raporun Markdown kopyası (gerçek sonuçlarla; Bölüm 8 rulman veri seti)
data/           raw/ (Git'e girmez), processed/ (Git'e girmez), manifest.csv, split.csv (Git'te)
checkpoints/    model ağırlıkları, scaler, eşik (Git'e girmez — teslimde ayrı paylaşın)
results/        metrikler, grafikler, deney defteri (fan)
results_guilin/ rulman veri seti sonuçları ve grafikleri
checkpoints_guilin/  rulman demo modelleri (Colab'daki son eğitimden; Git'e girmez)
```

---

## 5. Ek deneyler (ablation) nasıl yapılır

Ayarı değiştirmek için config'in bir kopyasını alın ve **çıktı klasörlerini değiştirin**, böylece ana sonuçlar ezilmez:

```bash
cp configs/config.yaml configs/ablation_b32.yaml
# ablation_b32.yaml içinde: autoencoder.bottleneck: 32
#                           paths.checkpoints: checkpoints/ablation_b32
#                           paths.results: results/ablation_b32
python scripts/train_autoencoder.py --config configs/ablation_b32.yaml
python scripts/calibrate.py --config configs/ablation_b32.yaml --methods cnn_ae
```

Önerilen ablation'lar: darboğaz 32/128/256, pencere uzunluğu (`frames: 32/64/128`), mel sayısı.
**Ayar seçimini normal doğrulama kaybına göre yapın; test AUC'ye bakıp ayar seçmeyin.** Test ancak ayarlar donduktan sonra.
Özellik ayarı değişirse önbellek otomatik olarak yeni bir `logmel_<hash>` klasörüne yazılır.

Keşif amaçlı: `evaluate.py --exploratory-aggregations` AE için pencere ortalaması yerine *max* ve *top3* toplama kurallarını
ayrı bir tabloda gösterir. Bunlar testten sonra bakıldığı için model seçimi sayılmaz; raporda "keşif" diye belirtin.

---

## 6. Ekip için iş bölümü önerisi

| Hafta | Kişi A (veri + değerlendirme) | Kişi B (model + demo) |
|---|---|---|
| 1 | `download_data.py`, `prepare_data.py` çıktıları, 5 örnek dinleme | ortam, `pytest`, sentetik hat |
| 2 | `split.csv`'yi dondur ve Git'e ekle, `extract_features.py` | `src/models.py` incele, `--overfit-test` |
| 3 | `train_baseline.py` | `train_autoencoder.py --machine-ids id_00` |
| 4 | `calibrate.py`, kalibrasyon skor dağılımları | tüm kimlikler, kayıp eğrileri |
| 5 | **ayarları dondur** → `evaluate.py` (bir kez) | demoyu gerçek modellerle dene |
| 6 | `noise_experiment.py --recalibrate` | `results/error_analysis/` dosyalarını dinle |
| 7 | rapor ve kaynakça (`docs/rapor.md`) | demo arayüzü, sunum |
| 8 | sonuçlar ve sınırlılıklar | temiz makinede README'den yeniden kurulum provası |

Süre daralırsa: tek kimlikte uçtan uca sistem (IF + AE + doğru bölünme + kalibrasyon + son test + demo) asgari teslimdir.

---

## 7. Beklenen süreler (yaklaşık)

Gerçek veriyle aynı boyutta (bir kimlik: 900 eğitim + 450 test kaydı) sentetik veriyle **2 çekirdekli CPU**'da ölçüldü:

| Adım | Süre |
|---|---|
| Özellik çıkarma (1350 kayıt) | ~6 s |
| CNN AE eğitimi (~5.700 pencere, epoch başına ~4 s, erken durdurmayla 17 epoch) | ~75 s |
| Tüm hat (bir kimlik, gürültü deneyi dahil) | ~2,5 dk |

Gerçek çalıştırma (MacBook Pro, Apple Silicon, yalnızca CPU, 4 kimlik, 3 tohum): tüm hat **~24 dakika**
(hazırlık 23 s, özellik 4 s, IF 7 s, aşırı öğrenme testi 65 s, CNN AE tohum başına ~7 dk / kimlik başına 85–135 s,
son test 47 s, gürültü deneyi 49 s); veri indirme bağlantıya göre ayrıca. GPU şart değil.

---

## 8. Sorun giderme

| Belirti | Çözüm |
|---|---|
| `DCASE düzeninde WAV bulunamadı` | Zip `data/raw/fan/train` ve `data/raw/fan/test` oluşturacak şekilde açılmalı. |
| `split.csv zaten var` | Beklenen davranış. Bilerek yenilemek için `prepare_data.py --force` (testi değiştirir!). |
| Aşırı öğrenme testi KALDI | Öğrenme oranını, config'deki `frames`/`n_mels` değerlerini ve veri yolunu kontrol edin. |
| CUDA belleği yetmiyor | `autoencoder.batch_size: 16` |
| Demo "model bulunamadı" | Önce eğitim ve `calibrate.py`; demo yalnızca eşiği olan modelleri listeler. |
| Windows'ta `extract_features.py` takılıyor | `--n-jobs 1` |

---

## 9. Raporda iddia etmeyeceklerimiz

- Resmî DCASE yarışma protokolüyle birebir eşdeğer sonuç (bölünme ve ayarlar bize ait).
- Hiç görülmemiş makinelerde aynı başarı (her kimlik kendi normal sesiyle eğitildi).
- Beyaz gürültü deneyinin gerçek fabrika gürültüsüne genellenmesi.
- Anomali skorunun arıza olasılığı olması.

Oturum bilgisi olmadığı için bölünme kayıt düzeyindedir; bağımsız oturumları garanti etmez — raporda belirtin.

## 10. Kaynaklar

1. DCASE 2020 Task 2 development veri seti — https://zenodo.org/records/3678171 (lisans ve atıf şartlarını kontrol edin)
2. DCASE 2020 Task 2 görev açıklaması — https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds
3. Resmî autoencoder baseline — https://github.com/y-kawagu/dcase2020_task2_baseline
4. scikit-learn `roc_auc_score` (`max_fpr`) — https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
5. PyTorch kurulum — https://pytorch.org/get-started/locally/
