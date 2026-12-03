# BMT448 Dönem Projesi: İlerleme Raporu (V2)

**Proje:** Derin Öğrenme Tabanlı Akustik Rulman Arıza Tespit ve Sınıflandırma Sistemi
**Ekip:** Ömer Faruk Aşkın, Göktuğ Ercedoğan
**Tarih:** 3 Aralık 2026
**Depo:** github.com/askinomer/makine-ariza-tespit (dal: `v2-fault-classification`)

## 1. Amaç

V1'de yalnızca "normal / arızalı" ayrımı yapılıyordu. V2'de hedefler şunlardır:

- Arıza türünü de bulmak. Beş sınıf var: normal, dış bilezik, iç bilezik, kafes ve bileşik arıza.
- Kararın güvenilir olması. Model emin değilse veya veri eğitim alanının dışındaysa "belirsiz / alan dışı" demeli.
- Sızıntısız değerlendirme: aynı kayıttan gelen parçalar hem eğitimde hem testte bulunmamalı.

## 2. Yapılanlar

| Alan | Durum |
|---|---|
| Veri | Guilin çok koşullu rulman verisi: 225 dosya (~53 GB), 13.500 adet 10 sn'lik klip, sınıf başına 2.700. Dönüştürüldü ve doğrulandı. |
| Bölme | Kayıt bazlı 3 katlı çapraz doğrulama (p1). Eğitim, doğrulama, kalibrasyon ve test kayıtları ayrı tutuldu. Otomatik sızıntı denetimi (kayıt, dosya, sha1) hatasız geçti. |
| Modeller | 5 sınıflı CNN (temiz ve veri artırmalı), ResNet18 (ImageNet'ten aktarım öğrenmesi), ikili Otokodlayıcı (AE) ve Isolation Forest (IF) referans modelleri. |
| Güvenilirlik | Sıcaklık ölçekleme ile kalibrasyon, alan dışı tespiti (Mahalanobis seçildi), güven eşiği ve pencere uyumuna dayalı "belirsiz" kararı. |
| Dayanıklılık | Beyaz gürültü (20/10/0 dB), fan gürültüsü ve ±6/±12 dB kazanç testleri. |
| Dış veri | Ottawa ve FSTF veri setleriyle dış test. |
| Arayüz | V2 web arayüzü gerçek eğitilmiş modellerle çalışıyor. Skorlar uydurma değil. Grad-CAM ve AE hata haritası var. |
| Belgeler | `docs/V2_REPORT.md` (ayrıntılı rapor), README, 43 birim testi (hepsi geçiyor). |

## 3. Sonuçlar (Guilin içi, tohum 42, 15 test kaydı / 4.500 klip)

| Model | Makro-F1 (%95 GA) |
|---|---|
| CNN (temiz) | 0,686 [0,490; 0,865] |
| CNN + veri artırma | 0,804 [0,674; 0,940] |
| ResNet18 | 0,818 [0,616; 0,988] |

İkili tespit (referans modeller):

| Model | Duyarlılık | Yanlış alarm | AUC |
|---|---|---|---|
| AE | 0,743 | 0,010 | 0,886 |
| IF | 0,502 | 0,254 | 0,610 |

Başlıca bulgular:

- Veri artırma CNN'i belirgin biçimde iyileştirdi. ResNet18 en yüksek puanı verdi, ancak güven aralıkları örtüşüyor.
- AE, IF'den çok daha iyi. %1 yanlış alarmla arızaların yaklaşık %74'ünü yakalıyor.
- Alan dışı tespitinde Mahalanobis yöntemi en iyisiydi.

## 4. Dürüst değerlendirme: sınırlar ve uyarılar

- **Seviye karışıklığı:** Yalnızca RMS (ses seviyesi) ile ikili AUC ≈ 0,92 çıkıyor. Modellerin bir kısmı arıza örüntüsü yerine ses seviyesi veya kayıt oturumu farkını öğrenmiş olabilir.
- **Az test kaydı:** Sınıf başına yalnızca 3 test kaydı var. Bu yüzden güven aralıkları geniş.
- **Dış veri başarısız:** Ottawa ve FSTF üzerinde sonuçlar şansa yakın. Birleşik karar sistemi dış kliplerin %72–96'sında "belirsiz" diyor. Bu istenen davranış: model bilmediği alanda tahmin uydurmuyor, ancak genelleme kanıtlanmış sayılmaz.
- **Zayıf sınıf:** Kafes arızası en zayıf sınıf.
- **Tek tohum:** Tüm sonuçlar tek tohumla (42) elde edildi. Tohumlar arası standart sapma henüz yok.

## 5. Tamamlanmayanlar ve gerekçesi

| İş | Durum | Gerekçe |
|---|---|---|
| Koşul-dışı bırakma (LOCO, 9 kat) | Çalıştırılmadı | Ücretsiz Colab GPU kotası iki hesapta da doldu. Yerel bilgisayar aşırı ısındığı için yerelde çalıştırılmadı. |
| LOCO uyarlama deneyi (hedef koşulun ilk sağlıklı 10 dakikasıyla eşik) | Çalıştırılmadı | LOCO sonuçlarına bağlı. |
| Ek tohumlar (43, 44) | Çalıştırılmadı | Aynı GPU kotası sorunu. |
| `main` dalına birleştirme | Bekliyor | Tüm deneyler bitince yapılacak. |

Bu eksikler nedeniyle LOCO ve çok tohumlu sonuçlar rapora konmadı. Hiçbir değer tahmin edilmedi veya uydurulmadı.

## 6. Plan (yarın)

1. Göktuğ'un Colab hesabıyla LOCO deneylerini çalıştırmak (CNN+aug, ResNet18, AE, IF).
2. Mümkünse tohum 43 ve 44'ü eklemek.
3. Değerlendirme ve kalibrasyonu yeniden çalıştırmak, rapor ve README'yi güncellemek.
4. Dalı `main`'e birleştirmek.
