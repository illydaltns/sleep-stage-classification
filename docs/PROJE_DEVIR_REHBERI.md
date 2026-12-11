# Uyku evresi sınıflandırma · Proje devir rehberi

## Başlangıç noktası

**E06, sonraki iyileştirme deneylerinin temel modeli. E04-B, düşük maliyetli karşılaştırma modeli.** E06 sıfırdan eğitilen CNN–LSTM, E04-B ise aynı boyuttaki LSTM başlığını dondurulmuş E02 CNN üzerine kurar. İkisi de Fpz–Cz tek kanalı ve en fazla beş nedensel 30 saniyelik epoch kullanır.

| Yöntem | Üç seed doğrulama Macro-F1 | Kullanım |
| --- | ---: | --- |
| E06 | 0,7681 ± 0,0080 | İyileştirme deneylerinin temel modeli |
| E04-B | 0,7617 ± 0,0041 | Düşük maliyetli karşılaştırma |

E06'nın en iyi tek koşusu seed 20261212 ile 0,7743 Macro-F1. Puanlar ortak 65.082 doğrulama hedefine aittir. E04-B ortalama N1 F1'da, E06 ise N3 ve REM F1'da önde. Ayrım 54 eğitim, 12 doğrulama ve 12 bağımsız test kişisinden oluşur. Bağımsız test kümesi, model ve protokol sabitlenene kadar saklanır.

## Tamamlanan aşamalar

| Aşama | Çıktı |
| --- | --- |
| 01–02.1 | [Pilot veri kontrolü](../reports/ASAMA_01_RAPORU.md), [yöntem analizi](../reports/ASAMA_02_RAPORU.md) ve [tam Sleep Cassette kapsamı](../reports/ASAMA_02_1_RAPORU.md) |
| 03 | [Sabit kişi ayrımı, sinyal deposu, kalite kapısı ve eğitim normalizasyonu](../reports/ASAMA_03_RAPORU.md) |
| 04–05.1 | [Pilot CNN](../reports/ASAMA_04_RAPORU.md), [tam veri CNN karşılaştırması](../reports/ASAMA_05_RAPORU.md) ve [eşit adımlı üç seed doğrulaması](../reports/ASAMA_05_1_RAPORU.md) |
| 06 | [Dondurulmuş CNN ile 2.000 adımlık nedensel CNN–LSTM pilotu](../reports/ASAMA_06_PILOT_RAPORU.md) |
| 06.1 | [1 ve 5 epoch ablatif karşılaştırması, kısmi fine-tuning, sıfırdan eğitim pilotu](../reports/ASAMA_06_1_RAPORU.md) |
| 06.2 | [Tek seed, beş epoch üst sınırı ve checkpoint seçimi](../reports/ASAMA_06_2_RAPORU.md) |
| 06.3 | [E04-B ve E06'nın üç seed doğrulaması](../reports/ASAMA_06_3_RAPORU.md) |

## Kurulum ve kontrol

Windows x64, Python 3.12 ve Git kullanın. Özel depo için erişim davetini kabul ettikten sonra PowerShell'de çalıştırın.

```powershell
git clone https://github.com/illydaltns/sleep-stage-classification.git
cd sleep-stage-classification
.\scripts\setup.ps1
.\.venv-repro\Scripts\python.exe scripts/verify_stage06_3.py
.\.venv-repro\Scripts\python.exe -m jupyterlab
```

Doğrulama betiği yayımlanan dosyaların SHA-256 özetlerini, altı koşunun en iyi ve son ağırlıklarını, değerlendirme eşleşmesini ve yapay girişte CPU çıkarımını kontrol eder. Ham veri gerektirmez. [06.3 notebook'u](../notebooks/06_3_cnn_lstm_coklu_seed.ipynb) ve kayıtlı grafikler aynı şekilde açılabilir. Veri indirme sırası, sabit ayrımla ön işleme ve test komutları [kurulum rehberinde](KURULUM_REHBERI.md).

## Seçili checkpoint'ler

| Seed | Temel E06 | Karşılaştırma E04-B |
| --- | --- | --- |
| 20261210 | [stage06_2_E06_best.pt](../models/stage06_2_E06_best.pt) | [stage06_2_E04-B_best.pt](../models/stage06_2_E04-B_best.pt) |
| 20261211 | [stage06_3_E06_s20261211_best.pt](../models/stage06_3_E06_s20261211_best.pt) | [stage06_3_E04-B_s20261211_best.pt](../models/stage06_3_E04-B_s20261211_best.pt) |
| 20261212 | [stage06_3_E06_s20261212_best.pt](../models/stage06_3_E06_s20261212_best.pt) | [stage06_3_E04-B_s20261212_best.pt](../models/stage06_3_E04-B_s20261212_best.pt) |

[Seçim kaydı](../configs/cnn_lstm_stage06_3_selection.json) en iyi ve son yolları, konfigürasyonları, değerlendirme dosyalarını ve bütünlük özetlerini saklar. 20261210 için 06.2 ağırlıkları yeniden kullanıldı. [Koşu tablosu](../experiments/cnn_lstm_stage06_3/runs.csv) seed, adım ve maliyet bilgilerini içerir. Yeni deneyler için farklı çıktı dizini ve model adı kullanın. Optimizer ve RNG içeren devam dosyaları ile epoch başına doğrulama tahminleri yerel arşivde saklanır. E04-B ve E06 yayımlanan çıkarım ağırlıklarından yeni optimizer ile başlangıç yapılabilir. Birebir devam için aynı koşuya ait yerel devam dosyası gerekir.

## 06.4–09 yol haritası

Yeni deneylerde ortak seed'leri (20261210–20261212), E02 hedeflerini, 65.082 doğrulama örneğini ve birincil Macro-F1 ölçütünü koruyun. N1 precision, recall ve F1 ile N3/REM performansını, eşleştirilmiş katılımcı farklarını ve hesap maliyetini ayrıca raporlayın.

| Aşama | Kontrollü deney ve çıkış ölçütü |
| --- | --- |
| 06.4 | **10 epoch ve scheduler.** Önce E06 için sabit LR ve 10 epoch sınırını ölçün. Aynı üst sınırda ayrı bir kolda `ReduceLROnPlateau(mode="max", factor=0.5, patience=1)` uygulayın. Aynı checkpoint seçimi ve early stopping ile scheduler etkisini ayırın. |
| 06.5 | **İkinci EEG kanalı.** Tek Fpz–Cz kontrolüne karşı Fpz–Cz + Pz–Oz. Kanal başına eğitim normalizasyonu ve ortak hedef maskesi. Başlatma politikasını kollar arasında eşleştirin. |
| 06.6 | **Uzun zamansal bağlam.** Beş epoch'a karşı 10 nedensel epoch. Gece ve boşluk maskelerini, LSTM boyutunu ve hedefleri koruyun. Adım eşitliği ve duvar süresi karşılaştırmasını ayrı verin. |
| 06.7-A | **Class Weight.** Ağırlıksız çapraz entropiye karşı yalnız eğitim sınıf sayılarından türetilen, ortalaması normalize edilmiş ağırlıklarla çapraz entropi. Focal Loss kapalı. |
| 06.7-B | **Focal Loss.** Aynı ağırlıksız çapraz entropi kontrolüne karşı önce `gamma=2` ve üniform alpha. Class Weight kapalı. `gamma=0` ile çapraz entropi eşdeğerliğini sınayın. |
| 07 | **Nihai model ve bağımsız değerlendirme.** Konfigürasyon, checkpoint, ön işleme ve karar ölçütlerini doğrulamada kilitleyin. Ayrılmış test kümesine ancak onay ve protokol kilidinden sonra tek nihai değerlendirme için geçin. |
| 08 | **Streamlit entegrasyonu.** Seçilen çıkarım hattını kanal sırası, normalizasyon ve eksik bağlam kontrolleriyle bağlayın. Model çıktısını model sürümü ve geçerli bağlamla gösterin. |
| 09 | **Sürüm ve devir.** Model kartını, veri atfını, bağımlılıkları, test raporunu ve doğrulanmış ağırlık özetlerini paketleyin. Temiz klonda CPU çıkarımı ve notebook görüntülemeyi doğrulayın. |

Bu yol haritası plan aşamasındadır. E06'nın daha yüksek ortalama Macro-F1 değeri, bağımsız test veya klinik kullanım sonucu olarak yorumlanmamalıdır. E04-B kaynak CNN'nin ön eğitim maliyeti ayrıca kaydedilmeye devam etmelidir.
