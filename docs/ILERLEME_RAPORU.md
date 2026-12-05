# BMT448 Dönem Projesi: İlerleme Raporu

**Proje:** Derin Öğrenme Tabanlı Akustik Rulman Arıza Tespit ve Sınıflandırma Sistemi
**Ekip:** Ömer Faruk Aşkın, Göktuğ Ercedoğan
**Tarih:** 5 Aralık 2026
**Depo:** github.com/askinomer/makine-ariza-tespit

## 1. Amaç

Sistemin amacı rulman sesinden arızayı tespit etmek ve türünü belirlemektir. Hedefler şunlardır:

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
| Arayüz | Web arayüzü gerçek eğitilmiş modellerle çalışıyor. Skorlar uydurma değil. Grad-CAM ve AE hata haritası var. |
| Belgeler | Ayrıntılı proje raporu, README, 43 birim testi (hepsi geçiyor). |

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
- **Az tohum:** p1 ve ResNet18/AE/IF sonuçları tek tohumludur (42). Artırmalı CNN'in LOCO sonucu iki tohumludur.

## 5. Koşul-dışı bırakma (LOCO) sonuçları

Her katta bir (rpm, yük) koşulu tüm sınıflarıyla teste ayrıldı (9 kat, 13.500 test klibi).

| Model | Makro-F1 | Yanlış alarm |
|---|---|---|
| CNN + veri artırma (tohum 42) | 0,998 | 0,000 |
| CNN + veri artırma (tohum 43) | 0,972 | 0,003 |
| CNN + veri artırma (2 tohum ortalaması) | 0,985 (sd 0,019) | 0,001 |
| ResNet18 (tohum 42) | 0,926 | 0,151 |

İkili referanslar: AE yakalama 0,97 / yanlış alarm 0,34 (hedef koşul uyarlamasıyla 0,165). IF yakalama 0,69 / yanlış alarm 0,27 (uyarlamayla 0,067).

Yorum: Bölünme sızıntı denetiminden hatasız geçti. Bu yüksek değerler, tüm koşulların aynı kayıt düzeneğinden gelmesi nedeniyle büyük ölçüde ara değerlemedir. Yalnızca ses seviyesiyle bile LOCO'da ikili AUC 0,979 çıkıyor. Bu nedenle bağımsız oturum/mikrofon genellemesi olarak sunulmamalıdır. Asıl genelleme göstergesi dış veri sonuçlarıdır ve onlar şans düzeyindedir.

## 6. Tamamlanmayanlar ve gerekçesi

| İş | Durum | Gerekçe |
|---|---|---|
| Ek tohum 44 | Tamamlanmadı | Ücretsiz Colab GPU kotası ve oturum süreleri. Artırmalı CNN için tohum 42 ve 43 var. |
| ResNet18 / AE / IF çoklu tohum | Çalıştırılmadı | Aynı kota sorunu, bu modellerde tohumlar arası sd yok. |
| Arayüz modeli | p1 kat 0 modeli | LOCO modelleriyle yeniden paketlenmedi. |
| `main` dalına birleştirme | Bekliyor | Ekip onayıyla yapılacak. |

Hiçbir değer tahmin edilmedi veya uydurulmadı. Tüm sayılar kayıtlı sonuç dosyalarından alınmıştır.
