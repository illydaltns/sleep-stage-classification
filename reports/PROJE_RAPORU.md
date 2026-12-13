# Proje Raporu — Tek Kanallı EEG ile Uyku Evresi Sınıflandırma

**Yapay Sinir Ağları dersi projesi.** Bu rapor projenin tamamını özetler: problem, veri, yöntem, deneyler, nihai model ve bağımsız test. Her aşamanın ayrıntılı raporu `reports/ASAMA_*.md` dosyalarındadır.

## Özet

Sleep-EDF Expanded (Sleep Cassette) verisinde tek EEG kanalından (Fpz–Cz, 100 Hz) her 30 saniyelik bölümü beş uyku evresinden birine (W, N1, N2, N3, REM) atayan küçük bir **nedensel CNN–LSTM** (15.605 parametre) geliştirildi.

Model, aynı gecenin önceki 4 bölümünü bağlam olarak kullanır (toplam 150 sn). Gelecek bölümler hiç kullanılmaz.

Bütün tasarım kararları 3 seed ve aynı 12 doğrulama kişisi üzerinde verildi. Ayrılmış 12 kişilik test kümesi yalnızca bir kez değerlendirildi:

- Macro-F1 **0,7374**
- Accuracy 0,8995
- Cohen κ 0,7993
- Üç seed ortalaması: Macro-F1 0,7344 ± 0,0034

## 1. Problem

Uyku uzmanları polisomnografi kayıtlarını 30 saniyelik bölümlere ayırıp elle evrelendirir. Bir gece yaklaşık 1.000 bölüm demektir. Bu iş zaman alıcıdır ve puanlayıcılar arasında farklılık gösterir. Amacımız, tek ve kolay erişilen bir EEG kanalından bu puanlamayı otomatik yapan bir sinir ağı kurmak ve onu **hiç görmediği kişilerde** dürüstçe ölçmekti.

## 2. Veri

| Özellik | Değer |
| --- | --- |
| Kaynak | PhysioNet Sleep-EDF Expanded v1.0.0, Sleep Cassette |
| Kapsam | 78 kişi, 153 gece, 306 EDF (SHA-256 ile doğrulandı) |
| Kanal | EEG Fpz–Cz, 100 Hz → bölüm başına 3.000 örnek |
| Etiketler | W, N1, N2, N3 (N3+N4 birleşik), REM; hareket ve puanlanmamış bölümler hariç |
| Ayrım | Kişi bazlı: 54 eğitim / 12 doğrulama / 12 test |

Tüm kayıtta bölümlerin %69'u uyanıklık (W). Kayıtlar uykudan saatler önce başlıyor. N1 (%5) ve N3 (%3) az görülüyor.

## 3. Ön işleme

1. EDF okuma, etiketlerin 30 sn bölümlere hizalanması, kalite kapısı (sabit/kırpılmış sinyal ve kayıt dışı bölümler).
2. **Wake30:** Eğitim hedeflerinde uykunun 30 dk öncesi ve sonrası dışındaki W bölümleri çıkarıldı. Bu, 133.309 eğitim hedefi bıraktı. Doğrulama ve testte kırpma yok.
3. **Normalizasyon:** Ortalama ve standart sapma yalnız eğitim kişilerinden hesaplandı ve diğer kümelere aynen uygulandı.
4. **Nedensel bağlam:** Her hedef için aynı gecenin ardışık, sinyali geçerli önceki 4 bölümü kullanıldı. Eksik bağlam maskelendi. Bağlam geceyi aşmaz.

## 4. Model

```
5 × 30 sn EEG → 1D-CNN (her bölüme ortak) → 48 özellik/bölüm → LSTM(32) → Dropout 0,15 → Lineer(5)
```

**CNN, 4.944 parametre.** Üç evrişim bloğundan oluşur. Çekirdek boyutları 31 (adım 4), 9 ve 7; kanal sayıları 12, 16 ve 24. Her blokta BatchNorm, ReLU ve MaxPool vardır. Çıkışta ortalama ve maksimum havuzlama birleştirilir.

**LSTM, 10.496 parametre.** Bölümleri sırayla okur. Son adımın gizli durumu sınıflandırılır.

**Çıkış katmanı, 165 parametre.**

Tüm ağ rastgele başlatıldı ve uçtan uca eğitildi. Bu kurulum "E06" olarak adlandırılır.

## 5. Eğitim

- AdamW, öğrenme oranı 0,001, weight decay 0,0001, batch 32 (epoch başına 4.166 adım).
- Kayıp çapraz entropi. Gradyan normu 1,0 ile kırpıldı.
- Deterministik CPU eğitimi. Her deney 3 seed ile tekrarlandı (20261210, 20261211, 20261212).
- **Erken durdurma:** Her epoch sonunda doğrulama Macro-F1 ölçüldü. En iyi checkpoint (`best.pt`) saklandı. 3 epoch iyileşme olmazsa eğitim durdu.

## 6. Deneyler ve kararlar

Karar ölçütü her zaman ortalama doğrulama Macro-F1 oldu. Test kümesi hiçbir kararda kullanılmadı.

| Aşama | Karşılaştırma | Doğrulama Macro-F1 | Karar |
| --- | --- | ---: | --- |
| 05 | Tek bölüm CNN: tam veri / Wake kırpma / sınıf ağırlığı | 0,696 / 0,705 / 0,684 | Wake kırpma (E02) |
| 06.1 | Bağlamsız / 5 bölüm LSTM bağlamı | 0,702 / 0,750 | Bağlam eklendi |
| 06.3 | Dondurulmuş CNN + LSTM / uçtan uca (E06) | 0,762 / 0,768 | E06 |
| 06.4 | Ek eğitim: sabit LR / ReduceLROnPlateau | 0,768 → 0,772 | Ek eğitim tutuldu; iki kol aynı ağırlığı seçti, zamanlayıcı elendi |
| 06.5 | İkinci kanal Pz–Oz | 0,767 | Elendi |
| 06.6 | Bağlam 5 / 10 bölüm | 0,7726 / 0,7734 | 5 bölüm korundu (fark gürültü düzeyinde, 2,4× yavaş) |
| 06.7-A | Sınıf ağırlıklı kayıp | 0,765 | Elendi |
| 06.7-B | Focal Loss | 0,767 | Elendi |

**Sonuç: aday E06 c5.** 06.6'da 5 bölüm bağlamla seçilen üç checkpoint'in ortalama doğrulama Macro-F1 değeri 0,772628 ± 0,003668'dir. Sonraki hiçbir deney bu adayı geçemedi.

## 7. Nihai model ve bağımsız test (Aşama 07)

Model, checkpoint, seçim kuralı ve metrikler testten **önce** [stage07_final.json](../configs/stage07_final.json) dosyasına kilitlendi. Seçim kuralı: doğrulama Macro-F1'ı en yüksek seed, yani **20261212** (0,7768).

Testten önce üç checkpoint'in doğrulama skorları ve karışıklık matrisleri bu makinede birebir yeniden üretildi.

**Test kümesi:** 12 kişi, 24 gece, 65.377 bölüm.

| | Macro-F1 | Accuracy | Balanced acc. | κ |
| --- | ---: | ---: | ---: | ---: |
| Nihai model (seed 20261212) | **0,7374** | 0,8995 | 0,7467 | 0,7993 |
| Üç seed ortalaması | 0,7344 ± 0,0034 | 0,8968 ± 0,0043 | | 0,7919 ± 0,0119 |

Evre bazında F1:

| W | N1 | N2 | N3 | REM |
| ---: | ---: | ---: | ---: | ---: |
| 0,983 | 0,472 | 0,811 | 0,710 | 0,712 |

Kişi bazında test Macro-F1 değeri 0,54 ile 0,83 arasında.

**Yorum:**

- En zor evre N1. Gerçek N1'lerin üçte biri N2 olarak tahmin edildi.
- Doğrulamadan teste yaklaşık 0,04'lük düşüş, yeni kişilere genellemenin bedeli.
- Doğrulamada en iyi seed testte de en iyiydi.

Ayrıntılar: [Aşama 07 raporu](ASAMA_07_RAPORU.md).

### Literatürle karşılaştırma

Sayılar yazarların kendi protokollerine aittir ([literatür incelemesi](literature/LITERATUR_INCELEMESI.md)).

| Çalışma | Veri / değerlendirme | Kanal | Doğruluk | Macro-F1 | Kappa |
|---|---|---|---|---|---|
| DeepSleepNet (2017) | SC39, 20 kat | Fpz–Cz | %82,0 | 0,769 | 0,76 |
| U-Time (2019) | SC153, 10 kat | Fpz–Cz | — | 0,76 | — |
| IITNet (2020) | SC39, kişi bazlı ÇD | Fpz–Cz | %83,9 | 0,776 | 0,78 |
| RefineSleepNet (2026) | SC153, 10 kat | Fpz–Cz + EOG | %83,5 | 0,781 | — |
| Bu proje | SC153, 12 kişilik tek test | Fpz–Cz | %90,0* | 0,737 | 0,80* |

Bizim Macro-F1 değerimiz yayınlanmış modellerin yaklaşık 0,03–0,04 altında. Buna karşılık modelimizin özellikleri şunlar:

- 15.605 parametreyle çok küçük.
- Yalnız geçmiş 5 bölümü kullanıyor (nedensel).
- Dizüstü CPU'da eğitildi.

\* Doğruluk ve kappa doğrudan karşılaştırılamaz. Biz tüm geçerli kaydı test ettik; çalışmaların çoğu uykunun ±30 dakika çevresini kırpıyor.

## 8. Sunum ve demo (Aşama 08)

`streamlit run app/streamlit_app.py` komutu projeyi anlatan 11 bölümlük sunumu açar. Bölümler: problem, veri, ön işleme, model, eğitim, deneyler, deney ayrıntıları, test, tekrarlanabilirlik, canlı demo ve sonuç.

**Canlı demo.** Kullanıcı bir Sleep-EDF PSG dosyası (isteğe bağlı olarak hipnogramıyla) yükler ya da arşivden bir test gecesi seçer. Model tüm geceyi CPU'da yaklaşık 10 saniyede puanlar. Ekranda otomatik uyku raporu, evre süreleri ve hipnogram görünür. Hipnogram yüklendiyse sonuçlar uzmanınkiyle karşılaştırılır.

**Kendi değerlerinizle deneme.** Kullanıcı gecenin bir anını (saat, dakika ve saniye) seçer. Ardından üç değeri değiştirip tahminin nasıl değiştiğini izler:

- bağlam uzunluğu,
- sinyal genliği,
- eklenen gürültü.

Demo, projenin kendi EDF okuyucusunu kullanır. Bir test gecesinde canlı tahminler kayıtlı test tahminleriyle 2.700 bölümün 2.700'ünde aynı çıktı.

## 9. Tekrarlanabilirlik

Veri ham EDF'lerden yeniden indirilip hazırlandı. Bu yeniden kurulumla üç sonuç doğrulandı:

- **Eğitim istatistikleri:** Yayımlananlarla aynı.
- **06.3 ağırlıkları:** 100 SHA-256 özeti eşleşti.
- **06.4 tekrarı:** Bağımsız olarak koşturuldu. C10'un 1–5. epoch'ları seed 20261211 ve 20261212'de yayımlanan değerlerle aynı çıktı.

Nihai checkpoint'in SHA-256 özeti kilit dosyasında kayıtlıdır.

## 10. Sınırlılıklar ve gelecek çalışma

- N1 performansı düşük (F1 0,47).
- Tek kanal ve tek veri seti kullanıldı (Sleep Cassette, sağlıklı bireyler). Başka cihaz veya hasta gruplarına genelleme ölçülmedi.
- Test kümesi 12 kişi. Kişiler arası değişkenlik büyük. Kişi bazlı çapraz doğrulama, CPU bütçesi nedeniyle yapılmadı. Üç seed tekrarı rastgele başlangıca duyarlılığı ölçer, kişi seçimine duyarlılığı ölçmez.
- **Klinik kullanım için değildir.**
- Gelecek çalışma: daha çok kanal ve veri seti, N1'e yönelik yöntemler, gerçek zamanlı akış.

## Ekler

- [Model kartı](../docs/MODEL_KARTI.md)
- [Proje devir rehberi](../docs/PROJE_DEVIR_REHBERI.md)
- [Kurulum rehberi](../docs/KURULUM_REHBERI.md)
- Aşama raporları: [04](ASAMA_04_RAPORU.md) · [05](ASAMA_05_RAPORU.md) · [05.1](ASAMA_05_1_RAPORU.md) · [06 pilot](ASAMA_06_PILOT_RAPORU.md) · [06.1](ASAMA_06_1_RAPORU.md) · [06.2](ASAMA_06_2_RAPORU.md) · [06.3](ASAMA_06_3_RAPORU.md) · [06.4](ASAMA_06_4_RAPORU.md) · [06.5](ASAMA_06_5_RAPORU.md) · [06.6](ASAMA_06_6_RAPORU.md) · [06.7-A](ASAMA_06_7A_RAPORU.md) · [06.7-B](ASAMA_06_7B_RAPORU.md) · [07](ASAMA_07_RAPORU.md)

Veri atfı: Kemp B. ve ark., Sleep-EDF Database Expanded, PhysioNet (doi:10.13026/C2X676). Goldberger A. ve ark., PhysioBank, PhysioToolkit and PhysioNet, Circulation 2000.
