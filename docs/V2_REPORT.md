# V2 — Derin Öğrenme Tabanlı Akustik Rulman Arıza Tespit ve Sınıflandırma Sistemi

**BMT448 Derin Öğrenmeye Giriş — Dönem Projesi, V2 deney raporu**
Ömer Faruk Aşkın · Göktuğ Ercedoğan · Ders sorumlusu: Fuat Türk

> Bu rapordaki bütün sayılar `results_v2/` altındaki kayıtlı sonuç dosyalarından alınmıştır
> (`summary.json`, `decision.json`, `tables/*.csv`, `data/*.json`). V1 sonuçları (`docs/rapor.md`) V2 başarısı
> olarak kullanılmamıştır. **Durum:** Guilin içi protokol (p1, tohum 42) ve koşul-dışı bırakma (LOCO, 9 kat; artırmalı
> CNN için tohum 42 ve 43, ResNet18/AE/IF için tohum 42) tamamlandı. Ek tohum 44 ve ResNet18 çoklu tohum
> tamamlanmadı (Bölüm 9).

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

## 5b. Sonuçlar — koşul-dışı bırakma (LOCO)

Her katta bir (rpm, yük) koşulu tüm sınıflarıyla teste ayrılır; 9 katın test kümeleri birleşince 13.500 klibin tamamı
(45 kayıt) tam bir kez test edilir. Modeller test koşulunu hiç görmez. Aşağıdaki sayılar `tables/classifier_pooled_by_seed.csv`,
`tables/classifier_runs.csv`, `tables/anomaly_runs.csv` ve `summary.json` dosyalarındandır.

| Model | Tohum | Doğruluk | Makro F1 [%95 GA] | Arıza yakalama | Yanlış alarm | AUC (ikili) |
|---|---|---|---|---|---|---|
| Özel CNN + artırma | 42 | 0,998 | 0,998 [0,996; 1,000] | 1,000 | 0,000 | 1,000 |
| Özel CNN + artırma | 43 | 0,972 | 0,972 [0,923; 0,999] | 1,000 | 0,003 | 1,000 |
| Özel CNN + artırma | 2 tohum ort. | 0,985 | 0,985 (tohumlar arası sd 0,019) | 1,000 | 0,001 | 1,000 |
| ResNet18 | 42 | 0,926 | 0,926 [0,854; 0,979] | 0,996 | 0,151 | 0,899 |

*Tablo 5. LOCO, beş sınıflı sınıflandırma (havuzlanmış 9 kat). Güven aralığı kayıt düzeyinde bootstrap. ResNet18 ve
artırmasız CNN için tek tohum vardır; artırmasız CNN LOCO'da çalıştırılmadı (CNN varyantı p1 doğrulamasına göre
artırmalı seçildi).*

**Katlar arası değişim.** Artırmalı CNN'de kat başına makro F1: tohum 42'de 0,988–1,000; tohum 43'te 0,703–1,000.
Tohum 43'ün düşüğü tek koşuldan gelir: dış bilezik kliplerinin 300'ü (%11) iç bilezik, kafes kliplerinin 59'u iç bilezik
olarak etiketlenmiştir (dış bilezik yakalama 0,888). ResNet18'in zayıflığı sağlıklı sınıfında toplanır (sağlıklı yakalama
0,849; 354 sağlıklı klip kafes kırığına gider) ve iki koşula bağlıdır: 1200 rpm / 30 yük (doğruluk 0,627, yanlış alarm
0,860) ve 1200 rpm / 0 yük (yanlış alarm 0,497). Bu iki koşul dışında ResNet18 0,81–1,00 doğruluktadır
(`tables/loco_by_condition.csv`). Aynı kümelerde artırmalı CNN'in en düşük koşulu 800 rpm / 30 yüktür (makro F1 0,852).

**İkili referanslar** (sağlıklı/arızalı; kalibrasyon sağlıklı p95 eşiği, kat ortalaması):

| Model | Arıza yakalama | Yanlış alarm | AUC | Uyarlamalı yakalama | Uyarlamalı yanlış alarm |
|---|---|---|---|---|---|
| CNN autoencoder | 0,972 | 0,341 | 0,972 | 0,972 | 0,165 |
| Isolation Forest | 0,687 | 0,269 | 0,790 | 0,663 | 0,067 |

*Tablo 6. LOCO ikili tespit ve hedef koşul uyarlaması (`tables/anomaly_runs.csv`, tohum 42). Uyarlama: test koşulunun
ilk 10 dakikalık sağlıklı kaydı (parça 1) eşik için kullanılır (p95) ve testten çıkarılır.*

AE'de eşik belirleme kırılgandır: AUC yüksek (0,972) olduğu hâlde kalibrasyon eşiği 9 katın 3'ünde tüm sağlıklı klipleri
arıza sayar (yanlış alarm 1,0), kalan 6 katta ise 0–0,07 yanlış alarm verir. Hedef koşul uyarlaması yanlış alarmı 0,341'den
0,165'e indirir, fakat 9. katta hâlâ 0,879, 2. katta 0,354'tür; uyarlama güvenilir bir çözüm
değildir. Isolation Forest'ta uyarlama yanlış alarmı 0,269 → 0,067 düşürür, arıza yakalama 0,687 → 0,663 olur, fakat
IF'nin AUC'si (0,790) düşük kalır. Uyarlamalı sınıflandırıcı sonuçları (CNN+artırma yanlış alarm 0,035–0,057, ResNet18
0,039) `tables/classifier_runs.csv` dosyasındadır.

**Gürültü ve kazanç (LOCO, makro F1, kat ve tohum ortalaması):**

| Test koşulu | CNN + artırma | ResNet18 |
|---|---|---|
| temiz | 0,982 | 0,912 |
| beyaz gürültü 20 / 10 / 0 dB | 0,979 / 0,955 / 0,775 | 0,811 / 0,692 / 0,357 |
| endüstriyel (fan) 10 / 0 dB | 0,954 / 0,903 | 0,841 / 0,585 |
| kazanç −12 / −6 / +6 / +12 dB | 0,888 / 0,980 / 0,944 / 0,796 | 0,318 / 0,716 / 0,556 / 0,136 |

*Tablo 7 (`tables/classifier_noise.csv`). ResNet18 eğitimde artırma görmediği için gürültü ve kazanca duyarsız değildir.*

**Yorum ve uyarılar.**
* LOCO sonucu (makro F1 0,93–1,00), p1'e (0,69–0,82) göre çok yüksektir. Sızıntı denetimi (`check_no_leakage`) LOCO
  bölünmelerinde de 0 hata verir ve test koşulu eğitimde yoktur; bu fark sızıntıdan değil görevin farkından
  kaynaklanır: LOCO'da test koşulundaki her sınıfın bir kaydı vardır ve eğitimde aynı sınıfların diğer 8 koşuldaki
  kayıtları, aynı oturum/mikrofon düzeninde yer alır. Yeni bir rpm/yük birleşimi bu nedenle model için büyük ölçüde
  *ara değerleme*dir. p1'de ise her sınıfın test kaydı farklı koşuldan seçilir ve koşul bilgisi sınıfı ele vermez.
* Aynı nedenle LOCO başarısı bağımsız bir oturum, mikrofon veya makineye genellenme kanıtı değildir. Yalnızca RMS
  seviyesiyle eğitilmiş basit bir model LOCO'da ikili AUC 0,979 verir (beş sınıfta makro F1 0,253); yani bu
  veri setinde seviye/oturum farkı çok güçlü bir ipucudur ve Bölüm 5'teki uyarı LOCO için de geçerlidir.
* Dış veri sonuçları (Bölüm 7) bu yüzden LOCO'dan çok daha düşüktür ve asıl genelleme göstergesi odur.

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

* **Ek tohum 44** çalıştırılmadı/tamamlanmadı: Colab ücretsiz GPU kotası ve oturum süreleri nedeniyle. LOCO'da artırmalı CNN
  için yalnızca tohum 42 ve 43 vardır; p1 ve ResNet18/AE/IF için tek tohum (42). Bu nedenle ResNet18, AE ve IF sonuçlarında
  tohumlar arası sd yoktur.
* ResNet18 için çoklu tohum çalıştırılmadı. Artırmasız CNN LOCO'da çalıştırılmadı (p1 doğrulamasına göre artırmalı seçildi).
* LOCO uyarlama deneyi tamamlandı (Tablo 6) fakat tek tohumdur ve AE/IF için tek kayıttan (10 dk) eşik kestirir.
* Model paketi (arayüz) hâlâ p1 kat 0 artırmalı CNN'dir; LOCO modelleriyle yeniden paketlenmedi.

## 10. Değerlendirme ve sınırlılıklar

* Hiç görülmemiş kayıtlarda (p1) beş sınıflı sınıflandırma makro F1 0,69–0,82'dir; dış bilezik ve birleşik arıza neredeyse
  kusursuz, kafes kırığı ve sağlıklı en zor sınıflardır. Hiç görülmemiş (rpm, yük) koşullarında (LOCO) artırmalı CNN
  0,985 (2 tohum), ResNet18 0,926 makro F1 verir; bu fark görevin kolaylığındandır (Bölüm 5b). V1'deki ikili AUC 1,000 ile V2'deki %80 doğruluk farklı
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
