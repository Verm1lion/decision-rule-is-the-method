# EXP-01 — K6 kapatma: B2 için nesne-başına tek skaler (ÖN-KAYIT)

**Durum: DONDU 2026-07-28, hiçbir implementasyon koşusundan önce (D-061).**
Çıtalar koşudan sonra asla gevşetilemez; yalnız koşudan önce sıkılaştırılabilir.

## Hipotez

K6 (D-055(d), WS-4 ile seed-stabil): B2'nin kalan kapsam hatası koşullar-arası
sürüklenme değil, nesne-başına yaklaşık sabit bir çarpandır. **Yalnız kusursuz
validation split'inden** (test verisine hiç bakmadan) kestirilen tek bir skaler,
B2'nin ulaşılan FP-alan oranını test_public'te nominal banda taşır.

## Kestirimci (sabit — değiştirilemez)

Nesne o, hedef seviye q için, leave-one-out:
her validation görüntüsü i için kuantil taşıma kalan n−1 görüntüyle kurulur,
i'nin eşik-üstü piksel oranı ölçülür → `achieved_loo(q)` = bu oranların ortalaması.
Düzeltme çarpanı **c_o = achieved_loo(q) / q**; düzeltilmiş kural **B2c**, eşiğini
q yerine **q' = q / c_o** seviyesinden alır. c_o'nun kestirimi görüntü-düzeyi
bootstrap ile raporlanır (dağılımı dar değilse bu kendisi bir bulgudur).

## Ölçüm

* Seviyeler: **q = 0.05 birincil** (sonlu-örneklem tabanı: tüm nesnelerde ifade
  edilebilir tek seviye, bkz. 06_discussion sonlu-örneklem tablosu; sheet_metal
  n_val=19 sınırı beyanla), q = 0.01 ikincil (yalnız rapor).
* İstatistikler: kapsam oranı (achieved/q) koşul-başına; bant [0.90, 1.10] (D-052'den
  devralınan bant — yeniden seçilmedi); SegF1_micro eşli sahne-bootstrap deltası
  (B2c − B2).
* Nesneler: kapsam-içi 7; koşullar: tümü; seed 42; n_boot 1000; native.

## Başarı çıtası (sayım okuması — kesir değil; K3'ün dersi)

**BAŞARILI:** q=0.05'te B2c `regular` koşulda **≥4/7 nesnede** bant-içi VE fotometrik
koşullarda (over+underexposed havuzu) **≥3/7 nesnede** bant-içi VE hiçbir nesnede
SegF1 eşli deltasının CI'ı −0.02'nin altını dışlamaz.

## Kill kriteri

Validation-only kestirimci, test-ölçümlü ofsetin YÖNÜNÜ ≥4/7 nesnede ıskalıyorsa
hipotez ÖLÜR (ofset deployment'ta görülemez demektir → "tek skalerle giderilebilir"
iddiası makaleden hipotez etiketiyle bile güçlendirilmeden çıkar/kalır, karar
VERIFY'da). Sonuç ne olursa olsun rapor edilir.

## Uygulama notu

`experiments/run_shootout.py`'ye `B2c_scalar` kuralı olarak eklenir; konfigler L3
artefaktından okunur; çıktılar `results/exp01/` + `_exp01` etiketi. Bu dosya
donmadan tek satır kural kodu yazılmamıştır.
