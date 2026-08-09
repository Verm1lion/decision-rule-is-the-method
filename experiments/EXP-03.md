# EXP-03 — Üçüncü dış taşıyıcı: EfficientAD-S replikasyon uzantısı (ÖN-KAYIT)

**Durum: DONDU 2026-08-05, hiçbir implementasyon koşusundan önce (D-065 / Q1-GATE S2-B).**
Çıtalar koşudan sonra asla gevşetilemez; yalnız koşudan önce sıkılaştırılabilir.
Mert kararı: koşular Colab A100'de ("colab yapalım", 2026-08-05).

## Amaç

Hakem-simülasyonu itirazları R1.2/R1.5: mevcut dış replikasyon 2021-22 kuşağı iki
taşıyıcıda (PaDiM, PatchCore-WRN50); leaderboard-tepe ailesinden modern bir taşıyıcı
yok. EXP-03, öğrenci-öğretmen ailesinden **EfficientAD-S**'i üçüncü dış taşıyıcı olarak
ekler ve K1/K3/K4 okumalarını (artı K0 türetimini) bu taşıyıcıda tekrarlar.

## Taşıyıcı spesifikasyonu (sabit — değiştirilemez)

* İmplementasyon: **anomalib** paketindeki EfficientAD (small), sürüm paket kurulumunda
  sabitlenir ve artefakta yazılır; varsayılan eğitim reçetesi (adım sayısı dahil)
  değiştirilmez. Seed 42.
* Eğitim/karar girdisi: modelin kendi standart çözünürlüğü (256×256, reçetesi neyse o);
  anomali haritası her nesnenin **native değerlendirme boyutuna** çift-doğrusal
  büyütülür ve tüm kurallar/metrikler mevcut harness'ta AYNEN koşar (WS-1 deseninin
  aynısı: taşıyıcı değişir, ölçüm kodu değişmez — D-053). Bu, taşıyıcının kendi
  çalışma koşuludur; girdi ölçeği taşıyıcılar arasında eşitlenmek zorunda değildir ve
  makalede beyan edilir.
* Nesneler: kapsam-içi 7 MVTec AD 2 nesnesi; koşullar: tümü; eval boyutları L3
  artefaktlarından okunur; n_boot 1000.

## Ölçüm ve okuma kuralları (sabit)

1. **K1:** ClassF1'in 2p/(1+p) özdeşliği ve ölçülen karışıklık sayımları — nesne
   sayısı raporlanır; çıta yok (tanımlayıcı).
2. **K3:** B0'ın bant-içi ([0.90,1.10]) koşul sayısı, q=0.001 birincil (WS-1 ile aynı);
   okuma WS-1 kriteriyle: bant-içi oran ≤1/7 → "hiç ulaşmaz" bu taşıyıcıda da geçerli;
   >1/7 → K3'ün taşıyıcı-özgüllük okumasına ÜÇÜNCÜ veri noktası olarak işlenir.
   Her iki sonuç da yayınlanır.
3. **K4 (tek geç/kalma çıtası):** WS-1 çıtasının 7-nesne uyarlaması — B1 ve C2'nin
   sürüklenmesi B2'nin ≥2 katı, **≥4/7 nesnede** → replike; aksi hâlde replike değil.
   Sonuç ne olursa olsun rapor edilir (D-053: kriter sonradan yeniden yazılmaz).
4. **K0 türetimi:** karışım-ekseni SegF1 kural yayılımı (scripts/k0_external.py
   mantığı) bu taşıyıcı için türetilir; çıta yok (büyüklükler taşıyıcıya özgü — CLAIMS).
5. **İkincil çıktı (R2.2):** görüntü-düzeyi karar için validation görüntü-max
   skorlarından kalibre edilen eşikle ClassF1 ve iyi-parça kabul oranı — yalnız bu
   taşıyıcıda, tanımlayıcı, makaleye ancak gövdeyi değiştirmeden Ek olarak girer.

## Kill / entegrasyon kuralları

* Eğitim bir nesnede çökerse: bir kez yeniden denenir (seed 42 sabit); yine çökerse o
  nesne "eğitilemedi" olarak raporlanır, kalan nesnelerle devam edilir — sessiz düşürme
  yok.
* Sonuçlar makaleye şöyle girer: tab_ws1/tab_k0ext'e satırlar + K3/K4 metnine birer
  cümle; hiçbir mevcut iddia güçlendirilmez (K4 çıtası geçerse "üç taşıyıcıda 3/3"
  yerine ölçülen neyse o yazılır).

## Uygulama notu

Koşu paketi: `scripts/build_exp3_package.py` → kod zip + notebook; **veri zip'i
mevcut `outputs/exp_package/exp_data.zip`** (20,6 GB, 11 nesne — aynen yeniden
kullanılır, yeni paketleme yok). Dönüş kapısı `scripts/validate_exp3_incoming.py`,
verdict `scripts/exp3_report.py`. Bu dosya donmadan tek satır taşıyıcı kodu yazılmamıştır.
