# V2 — Derin Öğrenme Tabanlı Akustik Rulman Arıza Tespit ve Sınıflandırma Sistemi

**BMT448 Derin Öğrenmeye Giriş — Dönem Projesi, V2 deney raporu**
Ömer Faruk Aşkın · Göktuğ Ercedoğan · Ders sorumlusu: Fuat Türk

> Bu rapordaki bütün sayılar `results_v2/` altındaki kayıtlı sonuç dosyalarından alınmıştır
> (`summary.json`, `decision.json`, `tables/*.csv`, `data/*.json`). V1 sonuçları (`docs/rapor.md`) V2 başarısı
> olarak kullanılmamıştır. **Durum:** Guilin içi protokol (p1) tamamlandı. Koşul-dışı bırakma (LOCO) ve ek tohumlar,
> Colab GPU kotası dolduğu için henüz çalıştırılmadı (Bölüm 9).

## 1. Amaç ve kapsam

V1'de iki ikili anomali yöntemi (CNN autoencoder, Isolation Forest) karşılaştırılmıştı. V2'nin hedefi şunları yapan bir
sistemdir: (1) sağlıklı / arızalı ayrımı, (2) bilinen dört arıza türünün sınıflandırılması (dış bilezik, iç bilezik,
kafes kırığı, birleşik iç-dış bilezik), (3) güvenilir karar verilemediğinde **belirsiz** kararı. Sistem yalnızca Guilin
test düzeneğinin rulman sesleriyle eğitildi; her türlü makine için teşhis iddiası yoktur. DCASE 2020 fan verisi V2
eğitimine karıştırılmadı; yalnızca endüstriyel gürültü kaynağı ve alan dışı (OOD) ses olarak kullanıldı.

## 2. Veri

**Guilin çok koşullu akustik rulman veri seti** (Mendeley Data, 5 veri seti, CC BY 4.0). V1 dönüştürücüsü
(`src/bkc.py`, `tools/guilin_convert.py`) yeniden kullanıldı: B&K 4966 kanalı (Pa), 32.768 Hz, tam ölçek 1 Pa, kayıt
başına genlik normalizasyonu yok. 225 kaynak dosya → 13.500 klip (10 sn), sınıf başına 2.700, 45 kayıt (sınıf × koşul).
Bütünlük (`results_v2/data/guilin_integrity.json`): eksik kayıt yok, sessiz klip yok, aynı içerikli (sha1) klip yok;
13.500 klipten 1'inde kırpılma var. Rulman kimliği veri setinde verilmediği için `bearing_id` boş bırakıldı
(uydurulmadı); `session_id` yalnızca kayıt günüdür.

**Kayıt sürekliliği.** Veri seti açıklaması her koşul için “50 dakika kesintisiz kayıt” der. Dosya zaman damgalarına göre
45 kaydın 41'inde 10 dakikalık 5 parça ardışıktır; 8 kayıtta parçalar arasında 12 dakikadan 15,6 saate kadar boşluk
vardır veya parça numarası kronolojik değildir (`guilin_recording_timing.csv`). Kayıt günleri sınıflara göre ayrışır:
sağlıklı 1–2 Kasım, dış bilezik 2 Kasım, iç bilezik 30–31 Ekim ve 4 Kasım, kafes 3–4 Kasım, birleşik 6–7 Kasım 2025.

**Grup birimi ve sızıntı.** Aynı kaydın parçaları ve kopyaları farklı bölümlere giremez: grup birimi (sınıf, rpm, yük)
kaydıdır. `src/v2/data.py::check_no_leakage` her protokol/katta kayıt kimliği, kaynak dosya ve içerik özeti (sha1)
kesişimini denetler; `tests/test_v2.py` hem sentetik hem gerçek manifestte bunu doğrular (0 hata).

**Dış test verileri** (eğitim, model seçimi ve eşiklerde hiç kullanılmadı):
* University of Ottawa UORED-VAFCLS (y2px5tg92h, sürüm 2, CC BY 4.0): 20 rulman × sağlıklı/gelişen/arızalı, 10 sn,
  42 kHz. Mikrofon sütunu yayımlayanların kodundan doğrulandı (`[:, 1]` akustik; `[:, 0]` ivmeölçer). Birim volt,
  duyarlılık bilinmiyor. Eşleme: sağlıklı→sağlıklı, iç/dış/kafes→aynı sınıf; bilye ve “gelişen” durumlar yalnızca ikili.
* FSTF rulman ses veri setleri (n9y9c7xrz3, CC BY 4.0): telefon uygulaması, 44,1 kHz (veri seti açıklaması), stetoskoplu
  ve stetoskopsuz. İç, dış, sağlıklı ortak; bilye, gevşeklik, birleşik (bilye içerir) yalnızca ikili. 10 sn'den kısa 3
  dış bilezik kaydı klip üretmedi.
* OOD: geliştirme ve test kaynakları ayrık — konuşma sentezi (Colab'da espeak-ng; geliştirme ve test farklı diller ve
  cümleler), sentetik ton/gürültü/akor/tarama/darbe, DCASE fan id_02 (geliştirme) ve id_06 (test).

## 3. Protokoller

* **p1 — Guilin içi, kayıt bazlı 3 katlı grup CV.** Her katta her sınıfın 9 kaydından 6'sı eğitim, 1'i doğrulama, 1'i
  kalibrasyon, 1'i test (%67/11/11/11). Sınıfların test kayıtları farklı koşullardan seçilir; aynı koşulda diğer
  sınıfların kayıtları eğitimdedir, yani koşul bilgisi sınıfı ele vermez. Sınıf başına 9 kayıt olduğundan 70/15/15'lik
  bölme kayıt düzeyinde mümkün değildir; klip düzeyinde rastgele bölme yapılmadı.
* **LOCO — koşul-dışı bırakma, 9 kat.** Test koşulu tüm sınıflarıyla ayrılır; kalan 8 koşuldan biri doğrulama, biri
  kalibrasyon, 6'sı eğitim. Hedef koşulun ilk 10 dakikalık sağlıklı kaydıyla eşik uyarlaması ayrı bir deneydir ve bu
  kayıt testten çıkarılır.
* **Dış test**: Ottawa ve FSTF; “ham” (dosyadaki birimler) ve “rms” (her kayıt, etiket kullanmadan, eğitim sağlıklı
  medyan seviyesine ölçeklenir) iki ayrı rapor.

Seçimler testi görmeden yapılır: en iyi epoch doğrulama makro F1; pencere→kayıt birleştirmesi doğrulama; sıcaklık
ölçekleme kalibrasyon bölümünde; OOD yöntemi ve eşiği OOD-geliştirme kümesinde; karar politikası doğrulamada. Protokol
pilot koşudan (p1 kat 0, CNN) sonra donduruldu (`configs/v2.yaml`).

## 4. Ön işleme ve modeller

Log mel: 32.768 Hz, FFT 2048, Hann, kayma 1024, 0–16.384 Hz, top_db 80; torch ile yazıldı ve V1'in librosa hesabıyla
1e-5 dB içinde aynıdır (test). Sınıflandırıcı: 128 mel × 128 adım (≈4 sn, %50 örtüşme), 10 sn'lik klip 5 pencere
(son pencere doldurma yapılmadan kaydın son 128 adımı). Autoencoder: V1 düzeni (64 × 64). Ölçekleyici (mel bandı başına
ortalama/sd) yalnızca eğitim bölümünden öğrenilir.

| Model | Rol | Ayrıntı |
|---|---|---|
| Özel CNN | 5 sınıf | Conv(32)–BN–ReLU–MaxPool → Conv(64)–BN–ReLU–MaxPool → Conv(128)–BN–ReLU → GAP → Linear(64)–ReLU–Dropout(0,3) → Linear(5); 101.701 parametre; AdamW 1e-3, wd 1e-4, yığın 64, ≤80 epoch, sabır 10 |
| ResNet18 | 5 sınıf, aktarım | ImageNet (IMAGENET1K_V1), tek kanal 3'e kopyalanır; 5 epoch yalnız başlık (1e-3), sonra tam ince ayar (1e-4) |
| CNN autoencoder | ikili anomali | V1 mimarisi (1.117.361 parametre), yalnız sağlıklı eğitim klipleri, eşik = kalibrasyon sağlıklı p95 |
| Isolation Forest | ikili referans | 200 ağaç, 64 mel bandı ortalama + sd |

**Artırma (yalnızca eğitimde):** beyaz gürültü (p 0,5, SNR 5–30 dB), endüstriyel gürültü (DCASE fan id_00, p 0,3,
0–20 dB), rastgele kazanç (p 0,5, ±6 dB), SpecAugment (p 0,5; ≤10 mel, ≤12 adım), her epoch rastgele pencere
başlangıcı. Perde kaydırma ve zaman germe kullanılmadı.

## 5. Sonuçlar — Guilin içi (p1), tohum 42

Üç katın test kayıtları havuzlanmıştır (15 test kaydı, 4.500 klip; her kayıt bir kez test). Güven aralığı: kayıt
düzeyinde, sınıf katmanlı bootstrap (1.000 tekrar). Bu protokolde sınıf başına yalnızca 3 test kaydı vardır; aralıklar
bu yüzden geniştir.

| Model | Doğruluk | Dengeli doğr. | Makro F1 [%95 GA] | Arıza yakalama | Yanlış alarm | AUC (ikili) |
|---|---|---|---|---|---|---|
| Özel CNN | 0,689 | 0,689 | 0,686 [0,490; 0,865] | 0,861 | 0,667 | 0,821 |
| Özel CNN + artırma | 0,801 | 0,801 | 0,804 [0,674; 0,940] | 0,863 | 0,323 | 0,919 |
| ResNet18 | 0,820 | 0,820 | 0,818 [0,616; 0,988] | 0,914 | 0,221 | 0,919 |

*Tablo 1. Beş sınıflı sınıflandırma (`tables/classifier_pooled_by_seed.csv`). “Yanlış alarm”: sağlıklı kaydın
sağlıklı dışında bir sınıfa atanma oranı.*

Sınıf başına yakalama (CNN / CNN+artırma / ResNet18): sağlıklı 0,33 / 0,68 / 0,78; dış bilezik 1,00 / 1,00 / 1,00;
iç bilezik 0,67 / 0,87 / 0,67; kafes kırığı 0,45 / 0,46 / 0,66; birleşik 1,00 / 1,00 / 1,00. Kafes kırığı en zor
sınıftır ve çoğunlukla sağlıklı ile karışır.

Eşleştirilmiş farklar (aynı klipler, kayıt bootstrap): CNN − ResNet18 = −0,131 [−0,249; −0,044]; CNN+artırma − CNN =
+0,117 [−0,056; 0,335]. Artırmanın katkısı tek tohum ve 15 test kaydıyla istatistiksel olarak kesin değildir. Özel CNN
ile ResNet18 arasında doğrulamaya göre seçilen ana model artırmalı CNN'dir (doğrulama makro F1: CNN 0,592, CNN+artırma
0,774); ResNet18'in testteki üstünlüğü model seçiminde kullanılmadı.

**Aşırı uyum.** Eğitim penceresi kaybı birkaç epoch'ta ~0'a inerken görülmemiş kayıtlardan oluşan doğrulamada makro
F1 0,4–0,8 aralığında kalır (`figures/v2_learning_curves.png`). Sınıf başına 6 eğitim kaydıyla model kayda özgü
özellikleri kolayca ezberler.

**İkili karşılaştırma** (kat ortalaması; AE/IF arıza türü tahmin etmez):

| Model | Karar kuralı | Arıza yakalama | Yanlış alarm | AUC | pAUC |
|---|---|---|---|---|---|
| Özel CNN | argmax ≠ sağlıklı | 0,861 | 0,667 | 0,797 | 0,763 |
| Özel CNN + artırma | argmax ≠ sağlıklı | 0,863 | 0,323 | 0,964 | 0,862 |
| ResNet18 | argmax ≠ sağlıklı | 0,914 | 0,221 | 0,968 | 0,875 |
| CNN autoencoder | skor > kalibrasyon p95 | 0,743 | 0,010 | 0,886 | 0,808 |
| Isolation Forest | skor > kalibrasyon p95 | 0,502 | 0,254 | 0,610 | 0,561 |

*Tablo 2. İkili arıza tespiti (`tables/binary_comparison.csv`). AUC kat başına hesaplanıp ortalanmıştır.*

**Ses seviyesi ve kayıt etkisi.** Yalnızca klibin RMS seviyesiyle eğitilen lojistik regresyon, beş sınıfta makro F1
0,33 (kat ortalaması) verir; fakat **ikili sağlıklı/arızalı ayrımında RMS tek başına AUC 0,92 (katlar: 0,997; 1,000;
0,751)** verir. Arızalı kayıtlar sağlıklı kayıtlardan sistematik olarak yüksek seviyededir ve sınıflar farklı günlerde
kaydedilmiştir. Yüksek ikili başarının bir kısmı arızanın kendisinden değil, kayıt seviyesi/oturum farkından gelebilir;
bu veri setiyle bu iki etki tam ayrılamaz. Kazanç deneyi bunu destekler: artırmasız CNN'de makro F1, ±12 dB kazançta
0,62'den 0,09–0,12'ye düşer; kazanç artırmalı CNN'de 0,54–0,90 arasında kalır (Tablo 3).

| Test koşulu | CNN | CNN + artırma | ResNet18 |
|---|---|---|---|
| temiz | 0,622 | 0,766 | 0,772 |
| beyaz gürültü 20 / 10 / 0 dB | 0,619 / 0,566 / 0,255 | 0,772 / 0,769 / 0,423 | 0,742 / 0,598 / 0,460 |
| endüstriyel (fan) 10 / 0 dB | 0,513 / 0,231 | 0,771 / 0,646 | 0,734 / 0,456 |
| kazanç −12 / −6 / +6 / +12 dB | 0,115 / 0,636 / 0,376 / 0,093 | 0,542 / 0,679 / 0,900 / 0,769 | 0,261 / 0,697 / 0,426 / 0,176 |

*Tablo 3. Gürültü ve kazanç altında makro F1 (kat ortalaması, `tables/classifier_noise.csv`). Test gürültüsü klip
başına deterministiktir ve eğitim gürültüsünden bağımsızdır (fan id_04).*

**Kalibrasyon.** Sıcaklık ölçekleme (kalibrasyon bölümünde) ECE'yi CNN'de 0,272 → 0,202, artırmalı CNN'de 0,132 →
0,105 düşürdü; ResNet18'de 0,133 → 0,185 yükseltti (kalibrasyon kaydı ile test kaydı arasındaki fark tek kayıtla
temsil ediliyor). `figures/v2_reliability.png`.

## 6. Alan dışı ses ve birleşik karar

OOD skorları (kalibrasyon bölümünün %95'ini kabul eden eşik): doğrulama gömmelerine Mahalanobis uzaklığı en iyi
yöntemdir — test AUROC CNN 0,992, artırmalı CNN 0,935, ResNet18 0,980; OOD yanlış kabul sırasıyla %8, %48, %8. En
yüksek olasılık (MSP) ve enerji skorları zayıftır (AUROC 0,08–0,86): softmax güveni tek başına alan dışı kanıtı değildir.

Birleşik karar (`src/v2/decision.py`): (1) giriş kalitesi, (2) OOD (Mahalanobis), (3) kalibre güven ≥ τ, (4) pencere
uyumu ≥ κ, (5) AE kuralı. AE yüksek hata verdi diye arıza türü atanmaz; politika “both” seçildiğinde iki yönlü
uyuşmazlık belirsiz sayılır. τ, κ ve AE kuralı doğrulamada seçildi; sonuçlar testtendir (artırmalı CNN, tohum 42):

| Kat | Seçilen politika | Kapsam | Kabul edilende doğruluk | Tümünde doğruluk (belirsiz = yanlış) | Sağlıklıya “arıza” | OOD yanlış kabul | Ottawa / FSTF belirsiz (rms) |
|---|---|---|---|---|---|---|---|
| 0 | τ 0,5, κ 0,8, AE iki yönlü | 0,901 | 0,857 | 0,772 | 0,00 | 0,182 | 0,72 / 0,84 |
| 1 | τ 0,9, AE yok | 0,655 | 0,952 | 0,624 | 0,00 | 0,057 | 0,80 / 0,86 |
| 2 | τ 0,9, AE yok | 0,263 | 0,977 | 0,257 | 0,03 | 0,000 | 0,93 / 0,84 |

*Tablo 4. Birleşik karar (`tables/decision_policy.csv`). Reddedilen kayıtlar gizlenmez: “tümünde doğruluk” onları
yanlış sayar.*

Reddetme, kabul edilen kararların doğruluğunu %80'den %86–98'e çıkarır, ama bunu kapsamı %26–90'a düşürerek yapar.
Kat 2'de kayıtların dörtte üçü belirsiz kalır.

## 7. Dış veri testi

Bütün modeller dış veride başarısızdır: Ottawa ortak sınıflarda doğruluk %13–26, FSTF %0–15 (şans %25–33). İkili
arızalı/sağlıklı AUC Ottawa'da 0,48–0,81, FSTF'de 0,21–0,64; sağlıklı kayıtlarda yanlış alarm %58–100. Autoencoder
Ottawa'da AUC 0,19–0,25 verir (ters yönde: sağlıklı kayıtlar daha “anormal”). Birleşik karar dış kayıtların %72–96'sını
belirsiz sayar; bu, sistemin farklı düzenek/mikrofonda kesin teşhis vermemesi açısından istenen davranıştır.
(`tables/external_runs.csv`, `tables/anomaly_external_runs.csv`)

## 8. Arayüz (V2)

`python web_v2/server.py` → http://127.0.0.1:8000 (port doluysa bir sonraki boş port konsolda yazılır). Model paketi
`checkpoints_v2/bundle/` (p1 kat 0, artırmalı CNN + AE + IF + kalibrasyon + OOD + politika). Demo örnekleri bu katın
test kayıtlarındandır (modelin görmediği kayıtlar). Paketin 5 örneğinden 4'ü doğru teşhis edilir; kafes kırığı örneği
“sağlıklı” olarak sınıflandırılır (Tablo 1'deki zayıflıkla tutarlı). Paket yoksa arayüz skor göstermez. Teknik sekme:
log mel, Grad-CAM (açıklama amaçlı; arıza yerinin kanıtı değildir), pencere tahminleri, AE yeniden oluşturma ve hata
haritası, model/kalibrasyon bilgisi. Sonuçlar sekmesi kayıtlı sonuç dosyalarından okur; ölçülmemiş deneyler
“henüz ölçülmedi” görünür.

## 9. Tamamlanmayan işler

* **LOCO (9 kat × CNN+artırma, ResNet18, AE, IF) henüz ölçülmedi.** İki Colab hesabında ücretsiz GPU kotası doldu;
  başlayan ilk LOCO koşusu oturumla birlikte kayboldu. Çalıştırma: `STAGE=loco CNN_VARIANT=--aug bash tools/v2_run_all.sh`
  (Colab not defterinde ayrı hücre).
* **Ek tohumlar (43, 44)** ve ResNet18 için çoklu tohum çalıştırılmadı; Tablo 1–4 tek tohumdur, tohumlar arası sd yoktur.
* LOCO hedef koşul uyarlaması (AE/IF/CNN eşiği) LOCO koşularına bağlıdır.

## 10. Değerlendirme ve sınırlılıklar

* Hiç görülmemiş kayıtlarda beş sınıflı sınıflandırma makro F1 0,69–0,82'dir; dış bilezik ve birleşik arıza neredeyse
  kusursuz, kafes kırığı ve sağlıklı en zor sınıflardır. V1'deki ikili AUC 1,000 ile V2'deki %80 doğruluk farklı
  soruların yanıtıdır ve birbirinin yerine kullanılamaz.
* Guilin'de her sınıf × koşul için tek kayıt vardır ve sınıflar farklı günlerde kaydedilmiştir; ses seviyesi tek başına
  ikili ayrımda AUC 0,92 verir. Bağımsız oturum genellemesi iddia edilmez.
* Dış veride (farklı düzenek, mikrofon, birim) sınıflandırma çalışmaz; sistemin buradaki doğru davranışı belirsiz demektir.
* Model rpm/yük girdisi almaz ve koşula özgü kalibrasyon yoktur.

## Ek: Yeniden üretme

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt torchvision pypdf
python tools/guilin_convert.py --out data/v2/guilin_wav          # ~53 GB indirilir, dönüştürülür
python tools/v2_fetch_external.py && python scripts/download_data.py
python scripts/v2_prepare.py all
bash tools/v2_run_all.sh                                          # veya notebooks/v2_colab.ipynb
python scripts/v2_evaluate.py && python scripts/v2_calibrate.py
python -m pytest -q
python web_v2/server.py
```
