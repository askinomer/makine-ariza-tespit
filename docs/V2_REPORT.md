# V2 — Derin Öğrenme Tabanlı Akustik Rulman Arıza Tespit ve Sınıflandırma Sistemi

**BMT448 Derin Öğrenmeye Giriş — Dönem Projesi, V2 deney raporu**
Ömer Faruk Aşkın · Göktuğ Ercedoğan · Ders sorumlusu: Fuat Türk

> Bu rapordaki bütün sayılar `results_v2/` altındaki kayıtlı sonuç dosyalarından alınmıştır
> (`summary.json`, `decision.json`, `tables/*.csv`). Yapılamayan deneyler ayrıca belirtilmiştir.
> V1 sonuçları (`docs/rapor.md`) V2 başarısı olarak kullanılmamıştır.

## 1. Amaç ve kapsam

V1'de iki ikili anomali yöntemi (CNN autoencoder ve Isolation Forest) karşılaştırılmıştı. Guilin rulman verisinde CNN AE,
görülmemiş koşullarda AUC 1,000 vermişti, ama sabit eşikle yanlış alarm %100'dü. V2'nin hedefi şunları yapan bir sistemdir:

1. sağlıklı / arızalı ayrımı yapar;
2. bilinen dört arıza türünü sınıflandırır (dış bilezik, iç bilezik, kafes kırığı, birleşik iç-dış bilezik);
3. güvenilir karar veremediğinde (alan dışı ses, düşük güven, modeller arası uyuşmazlık) **belirsiz** der.

Sistem yalnızca Guilin test düzeneğindeki rulman sesleriyle eğitildi. Her türlü makine için teşhis iddiası yoktur.
DCASE 2020 fan verisi V2 eğitimine karıştırılmadı; yalnızca endüstriyel gürültü kaynağı ve alan dışı (OOD) ses olarak kullanıldı.

<!-- SONUÇ BÖLÜMLERİ: scripts/v2_report_numbers.py çıktısıyla doldurulur -->
