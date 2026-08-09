# EXP-02 — Taşı-sonra-konformalleştir (ÖN-KAYIT)

**Durum: DONDU 2026-07-28, hiçbir implementasyon koşusundan önce (D-061).**
Çıtalar koşudan sonra asla gevşetilemez; yalnız koşudan önce sıkılaştırılabilir.

## Hipotez ve mekanizma dayanağı

C2'nin başarısızlığı (D-037) konformal fikirde değil standardizasyonundaydı:
medyan/IQR bir konum-ölçek düzeltmesidir ve K4'ün ÖLÇTÜĞÜ mekanizma tam olarak
"fotometrik kayma skor uzayında konum-ölçek değişimi değildir; onu yalnız
tam-dağılım kuantil taşıması emer" (iki yabancı taşıyıcıda 3/3, WS-4'te 5 seed'de
stabil). O hâlde: dağılımsız per-image FP-alan garantisi, **B2-taşınmış skorlar**
üzerine kurulursa aydınlatma kayması altında nominali tutar.

## Yöntem (sabit — değiştirilemez)

Yeni kural **C4_transport_conformal**: (1) test görüntüsünün skorları B2'nin
per-image kuantil taşımasıyla validation referans dağılımına eşlenir; (2) eşik,
C2'nin mevcut sıra-istatistiği makinesiyle (per-image FP-alan hedefi q, validation
görüntüleri değişebilir birim) taşınmış skorlar üzerinde seçilir. C2'nin garanti
katmanında hiçbir değişiklik yok; yalnız temsil değişiyor.

## Ölçüm

* Birincil seviye **q = 0.05** (sonlu-örneklem tabanı gereği; 1/(n_val+1) sınırı
  her nesnede beyan edilir), q = 0.01 ikincil (yalnız rapor).
* Karşılaştırıcılar aynı q'da: B0, B2, C2, C4.
* İstatistikler: kapsam oranı + bant [0.90, 1.10]; SegF1_micro mixture proxy'si
  eşli sahne-bootstrap (C4 − C2); seed 42; native; n_boot 1000.
* Veri: test_public 7 nesne (tüm koşullar) + transfer VisA 4 nesne (tek koşul).

## Başarı çıtası (sayım okuması)

**BAŞARILI:** q=0.05'te C4 `regular`'da **≥4/7 nesnede** bant-içi VE fotometrik
koşullarda (over+underexposed) **≥3/7 nesnede** bant-içi. Transfer desteği:
VisA'da **≥2/4** bant-içi (destekleyici, tek başına karar verdirmez).
SegF1 koruması: C4'ün mixture proxy'si hiçbir nesnede C2'nin CI'ının altına
anlamlı düşmez (eşli CI sıfırı −0.02'nin altında dışlamaz).

## Kill kriteri

`regular` VE fotometrik sayımların İKİSİ de ıskalanırsa yöntem ÖLÜR; sonuç D-037'nin
negatif hikâyesine ek paragraf olarak yazılır (çöpe değil). Yalnız biri tutarsa:
kısmi sonuç — makaleye yöntem olarak GİRMEZ, bulgu olarak rapor edilir.

## Uygulama notu

`run_shootout.py`'ye kural olarak eklenir (C2 kodu yeniden kullanılır); konfigler L3
artefaktından; çıktılar `results/exp02/` + `_exp02` etiketi. EXP-01 ile aynı
koşularda ölçülebilir (tek geçiş, iki kural). Bu dosya donmadan implementasyon yok.
