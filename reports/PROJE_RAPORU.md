# Tek Kanallı EEG ile Uyku Evrelerinin Sınıflandırılması

**Nedensel CNN–LSTM, katılımcı bazlı değerlendirme ve frekans bandı açıklamaları**

Hitit Üniversitesi · Mühendislik ve Doğa Bilimleri Fakültesi · Bilgisayar Mühendisliği
Yapay Sinir Ağları · 2026-2027 Güz Dönemi · Proje raporu · Ders sorumlusu: Doç. Dr. Ömer Faruk Akmeşe

| Hazırlayan | Numara |
| --- | --- |
| Zeynep Öksüz | 234210056 |
| İlayda Altuntaş | 234210009 |
| Tuğçe Gezer | 254210005 |

Aynı rapor: [PDF](PROJE_RAPORU.pdf) · [Word](PROJE_RAPORU.docx)

## Türkçe özet

Bu çalışmada Sleep-EDF Expanded verisinin Sleep Cassette alt koleksiyonunda tek kanallı elektroensefalografi (EEG) ile beş uyku evresi sınıflandırıldı. 78 katılımcının 153 gecesi, kişi bazında 54 eğitim, 12 doğrulama ve 12 test kişisine ayrıldı. Önerilen model, 100 Hz Fpz–Cz EEG'nin 30 saniyelik hedef bölümünü ve aynı gecenin en fazla dört geçmiş bölümünü işler. Bir boyutlu evrişimli sinir ağı (CNN) bölüm özelliklerini çıkarır, tek yönlü uzun kısa süreli bellek ağı (LSTM) bunları zaman sırasıyla birleştirir. 15.605 parametreli E06 c5 modelinin ağırlıkları testten önce seçildi. Bağımsız testte Macro-F1 0,7374, doğruluk 0,8995 ve Cohen κ 0,7993 ölçüldü. N1, 0,472 ile en düşük evre F1 değerine sahipti. Ayrı bir dört katlı değerlendirmede CNN–LSTM ortalama 0,768 ± 0,008 Macro-F1, aynı katlardaki lojistik regresyon 0,650 ± 0,019 elde etti. Frekans bandı çıkarımına dayalı Shapley analizi, modelin evreye göre değişen duyarlılıklarını betimledi.

**Anahtar kelimeler** · EEG, uyku evreleme, CNN–LSTM, Sleep-EDF, kişi bazlı değerlendirme, SHAP

## Abstract

We investigated automatic five-stage sleep scoring from single-channel electroencephalography (EEG) using the Sleep Cassette subset of Sleep-EDF Expanded. The 153 nights from 78 participants were split by participant into training, validation, and test sets of 54, 12, and 12 participants. The proposed model processes the current 30-second Fpz–Cz epoch sampled at 100 Hz and up to four preceding epochs from the same night. A shared one-dimensional convolutional neural network encodes each epoch, and a unidirectional long short-term memory network aggregates the sequence. The 15,605-parameter E06 c5 checkpoint was selected before held-out testing. The test set yielded a macro F1 score of 0.7374, accuracy of 0.8995, and Cohen’s kappa of 0.7993. N1 had the lowest stage-specific F1 score (0.472). In a separate four-fold analysis, CNN–LSTM achieved a mean macro F1 of 0.768 ± 0.008, compared with 0.650 ± 0.019 for logistic regression on the same folds. Frequency-band ablation with exact Shapley attribution described stage-specific model sensitivities.

**Keywords** · EEG, sleep staging, CNN–LSTM, Sleep-EDF, participant-level evaluation, SHAP

## 1. Giriş, amaç ve katkılar

Polisomnografi (PSG), uyku sırasındaki fizyolojik sinyallerin eşzamanlı kaydıdır. Uyku evrelemede uzman, kaydın ardışık 30 saniyelik bölümlerine evre etiketi verir. Bu çalışma tek Fpz–Cz EEG kanalından W, N1, N2, N3 ve REM evrelerini tahmin etmeyi ve performansı eğitimde görülmeyen kişilerde ölçmeyi amaçlar. Tek kanal, gerekli girdi sayısını sınırlar. Sıralı bağlam, birbirine benzeyen bölümlerin değerlendirilmesinde önceki EEG örüntülerinden yararlanmayı sağlar.

Çalışma, küçük bir nedensel CNN–LSTM'nin kişi bazlı testini, eğitim varyantlarının kontrollü karşılaştırmasını ve frekans bandı duyarlılıklarının iki değerlendirme kapsamındaki analizini sunar. Şekil 1, ham kayıttan test öncesi model kilidine uzanan akışı gösterir.

![Şekil 1. Kaynak kayıtlar, kişi bazlı ayrım, model kilidi ve ayrılmış testten oluşan kavramsal iş akışı.](figures/rapor/sekil_01.png)

*Şekil 1. Kaynak kayıtlar, kişi bazlı ayrım, model kilidi ve ayrılmış testten oluşan kavramsal iş akışı.*

*Tablo 1. Uyku evrelerinin fizyolojik ve elektroensefalografik özellikleri [1], [2].*

| **Evre (Türkçe / İngilizce)** | **Temel fizyolojik özellik** | **Karakteristik EEG örüntüsü** | **Tek EEG kanalıyla ayırt etmede önemi** |
| --- | --- | --- | --- |
| W · Uyanıklık / Wakefulness | Uyanık durum. Göz hareketi ve kas tonusu davranışa göre değişir. | Gözler kapalıyken özellikle arka bölgelerde alfa. Uyanık ve dikkatli durumda düşük genlikli, karışık frekanslar. | Alfa uyanıklığı destekleyebilir. Gözlerin durumu ve elektrot konumu örüntüyü değiştirir. |
| N1 · NREM evre 1 / NREM stage 1 | Uyanıklıktan hafif uykuya geçiş. Yavaş göz hareketleri görülebilir. | Alfa azalır, düşük genlikli karışık frekanslı ve teta ağırlıklı etkinlik görülür. | Geçiş örüntüsü W ile, belirgin iğcik veya K-kompleksi bulunmayan bölümler N2 ile örtüşebilir. |
| N2 · NREM evre 2 / NREM stage 2 | N1'e göre daha kararlı NREM uykusu. | Uyku iğcikleri ve K-kompleksleri. | Bu olayların varlığı N2'yi ayırt etmeye yardımcı olur. Her N2 bölümünde belirgin olay görülmeyebilir. |
| N3 · Yavaş dalga uykusu / Slow-wave sleep | Derin NREM uykusu. | Yüksek genlikli yavaş dalgalar. | Yavaş dalgaların genliği ve bölüm içindeki süre payı ayırıcı bilgi sağlar. |
| REM · Hızlı göz hareketli uyku / Rapid eye movement sleep | Hızlı göz hareketleri ve belirgin çene kası tonusu azalması. | Düşük genlikli karışık frekanslar, bazen testere dişi dalgalar. | EEG arka planı W ve N1'e benzeyebilir. Göz hareketi ve kas tonusu bu modelin ayrı girişleri arasında yer almaz. |

Tablo 1, uzman evrelemesine dayanak oluşturan genel özellikleri özetler. Son sütun, tek kanallı EEG açısından kuramsal ayırt etme güçlüklerini açıklar. Modelin frekans bantlarına gözlenen duyarlılığı Bölüm 11'de incelenir.

## 2. Literatür incelemesi

Sleep-EDF Expanded, PSG ve uzman hipnogramı çiftleri sunar [3]. DeepSleepNet, bölüm özelliklerini iki ölçekli CNN ile öğrenip iki yönlü tekrarlayan ağla birleştirir [4]. TinySleepNet, ham tek kanallı EEG için daha ekonomik bir uçtan uca mimari önerir [5]. U-Time, zaman ilişkilerini tamamen evrişimli segmentasyonla ele alır [6]. IITNet, bölüm içi ve bölümler arası bağlamı birlikte modeller [7]. Bu tasarımlar zaman bilgisine farklı erişim biçimleri kullanır. Buradaki mimari, gelecekteki bölümlere ihtiyaç duymadan en fazla 150 saniyelik girdiyle çalışır.

*Tablo 2. İlgili modeller ve değerlendirme protokolleri.*

| **Çalışma** | **Veri ve giriş** | **Model ve protokol** | **Macro-F1 ve kapsam** |
| --- | --- | --- | --- |
| DeepSleepNet [4] | Sleep-EDF SC39, 1 EEG | CNN + çift yönlü LSTM, 20 kişi bazlı kat | 0,769. Kırpılmış SC39 ve iki yönlü bağlam. |
| TinySleepNet [5] | Sleep-EDF, 1 EEG | Kompakt CNN + LSTM, yazar uygulamasında kişi bazlı katlar | Yayın özeti benzer başarı ve azalan hesaplama bildirir. Kesin SC skoru bu tabloda kullanılmadı. |
| U-Time [6] | Sleep-EDF SC39 ve SC153, 1 EEG | Tam evrişimli ağ, 20 ve 10 kişi bazlı kat | 0,79 ve 0,76. Uzman hipnogramıyla değerlendirme kırpması. |
| IITNet [7] | Sleep-EDF SC39, 1 EEG | ResNet + LSTM, kişi bazlı çapraz doğrulama | 0,776 (10 bölüm bağlam). SC39 alt kümesi. |
| Bu çalışma | Sleep Cassette, 1 EEG | E06 c5, 54/12/12 sabit kişi ayrımı | 0,7374. Testte tam geçerli kayıt. |

Tablo 2'deki skorlar farklı kişi grupları, uyanıklık kapsamları ve ölçüm protokollerine aittir. Proje içindeki aynı katları paylaşan klasik model karşılaştırması, yöntem farkını değerlendirmek için daha uyumlu koşullar sağlar.

## 3. Veri seti ve keşifsel analiz

Sleep Cassette alt koleksiyonunda 78 kişi, 153 gece ve 306 EDF dosyası bulunur [3]. Kayıtlar PSG ve hipnogram çiftleridir. Orijinal 3 ve 4 etiketleri N3 altında birleştirildi. Hareket ve puanlanmamış bölümler hedef olarak kullanılmadı. 416.424 tam zaman bölümünün 414.961'i beş evre için geçerli hedeftir. Bu hedeflerin yaklaşık %68,8'i W, %5,2'si N1 ve %3,1'i N3'tür. Kişi bazlı ayrım Tablo 3'te gösterilir. Şekil 2 her evre için eğitim kümesinden seçilmiş tek bir gerçek EEG bölümünü gösterir.

*Tablo 3. Kişi bazlı veri ayrımı.*

| **Küme** | **Kişi** | **Gece** | **Tam hedef** | **Kullanılan hedef** |
| --- | --- | --- | --- | --- |
| Eğitim | 54 | 105 | 284.502 | 133.309 (Wake30) |
| Doğrulama | 12 | 24 | 65.082 | 65.082 |
| Test | 12 | 24 | 65.377 | 65.377 |

![Şekil 2. Eğitim katılımcılarından beş evreye ait 30 saniyelik gerçek Fpz–Cz EEG örnekleri. Genlik birimi µV ve dikey ölçek ortaktır.](figures/rapor/sekil_02.png)

*Şekil 2. Eğitim katılımcılarından beş evreye ait 30 saniyelik gerçek Fpz–Cz EEG örnekleri. Genlik birimi µV ve dikey ölçek ortaktır.*

## 4. Ön işleme ve nedensel pencere

EDF kalibrasyonu sayısal örnekleri µV cinsinden fiziksel genliğe dönüştürür. Örnekleme frekansı fₛ = 100 Hz ve bölüm süresi T = 30 s olduğundan N = fₛT = 3.000 örnek alınır. xₜ[n], t bölümünün n/fₛ saniyedeki örneğidir. Hipnogram PSG zaman eksenine hizalanır. Geçersiz etiket veya sinyal boşluğu nedeniyle zaman ekseni sıkıştırılmaz.

Kalite denetimi eksik, sonlu olmayan, sabit veya kopya sinyalleri araştırdı. Geçerli hedef sayısı denetimden sonra 414.961 olarak kaldı. EDF dijital sınırına temas ve yüksek genlik gibi bulgular inceleme bayrağı olarak tutuldu. Bu bayraklar otomatik dışlama için kullanılmadı. Nihai hatta ek bant geçiren filtre uygulanmadı.

Wake30, ilk uyku evresinin 30 dakika öncesi ile son uyku evresinin 30 dakika sonrası dışında kalan W hedeflerini yalnız eğitimde çıkarır. W hedefi 196.080'den 44.887'ye iner. Uyku evrelerinin hedef sayıları aynı kalır (Şekil 3). Standardizasyonda z = (x−μₑ)/σₑ kullanılır. μₑ ve σₑ, ilgili senaryodaki eğitim örneklerinin ortalama ve popülasyon standart sapmasıdır. Doğrulama ve test aynı eğitim istatistiklerini kullanır. Çapraz doğrulamada istatistikler her katın eğitim kişileriyle yeniden hesaplandı.

![Şekil 3. Nihai eğitim kişilerinde Wake30 öncesi ve sonrası sınıf payları. Payda her panelin hedef sayısıdır.](figures/rapor/sekil_03.png)

*Şekil 3. Nihai eğitim kişilerinde Wake30 öncesi ve sonrası sınıf payları. Payda her panelin hedef sayısıdır.*

Hedef t için en uzun pencere (t−4, t−3, t−2, t−1, t) dizisidir. Yalnız aynı gecedeki fiziksel olarak ardışık ve sinyali geçerli geçmiş kullanılır. Eksik sol bağlam maskelenir. Maske, dolgu değerlerinin CNN toplu normalizasyonuna ve LSTM dizisine girmesini önler. Geçmiş bölümün hipnogram etiketi model girdisine verilmez.

## 5. Önerilen mimari

Her geçerli bölüm ortak CNN ile 48 özellikli vektöre dönüştürülür. Tek yönlü LSTM, geçerli vektörleri eskiden hedefe doğru birleştirir (Şekil 4). CNN, LSTM ve çıkış katmanı sırasıyla 4.944, 10.496 ve 165 parametre içerir. Nihai ağ sıfırdan ve uçtan uca eğitildi. Burada nedensel CNN–LSTM, tahmin için hedef EEG bölümü ve geçmiş EEG bölümlerini kullanan, gelecek bölümlerine erişmeyen mimariyi ifade eder.

![Şekil 4. Kavramsal CNN–LSTM mimarisi. İlk satır geçmiş ve hedef bölümlerinin ortak girişini, üçüncü satır zaman yönünü gösterir. CNN içindeki boyutlar kanal × zaman biçimindedir. Üçüncü evrişim bloğundan sonra global ortalama ve maksimum birleştirilir.](figures/rapor/sekil_04.png)

*Şekil 4. Kavramsal CNN–LSTM mimarisi. İlk satır geçmiş ve hedef bölümlerinin ortak girişini, üçüncü satır zaman yönünü gösterir. CNN içindeki boyutlar kanal × zaman biçimindedir. Üçüncü evrişim bloğundan sonra global ortalama ve maksimum birleştirilir.*

*Tablo 4. Bölüm başına CNN katman boyutları.*

| **Katman** | **Çekirdek / adım / dolgu** | **Evrişim çıkışı** | **Blok çıkışı** |
| --- | --- | --- | --- |
| Conv1 + BN + ReLU + MaxPool | 31 / 4 / 15 | 12 × 750 | 12 × 250 |
| Conv2 + BN + ReLU + MaxPool | 9 / 1 / 4 | 16 × 250 | 16 × 125 |
| Conv3 + BN + ReLU | 7 / 1 / 3 | 24 × 125 | 24 × 125 |
| Global ortalama ve maksimum | Zaman ekseni | 24 + 24 | 48 |

Bir boyutlu evrişimde yₒ[j] = bₒ + ΣᵢΣₖwₒᵢₖxᵢ[sj+k−p]. i giriş kanalı, o çıkış kanalı, k çekirdek konumu, s adım ve p sıfır dolgusu genişliğidir. Toplu normalizasyonu (BN) ReLU(a) = max(0,a) izler. İlk iki blokta havuzlama yerel maksimumu seçer. Son blokta her kanalın 125 aktivasyonu için (1/125)Σⱼyₒ[j] ve maxⱼyₒ[j] birleştirilir.

LSTM [8] için uₜ = [eₜ,hₜ₋₁], bölüm vektörü ile önceki gizli durumun birleşimidir. Giriş, unutma ve çıkış kapıları iₜ, fₜ ve oₜ, ayrı ağırlıklarla σ(Wuₜ+b) biçiminde hesaplanır. σ lojistik sigmoid fonksiyonudur. Hücre adayı gₜ = tanh(Wᶜuₜ+bᶜ), hücre durumu cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ ve gizli durum hₜ = oₜ ⊙ tanh(cₜ) olur. ⊙ eleman bazında çarpımdır. Son 32 boyutlu gizli durumu eğitimde %15 dropout ve 5 çıkışlı doğrusal katman izler. Softmax, aₖ logitini pₖ = exp(aₖ)/Σⱼexp(aⱼ) olasılığına dönüştürür.

## 6. Deneysel metodoloji

Nihai modelin eğitim yapılandırması AdamW [9], 32 hedefli mini yığın (bir tam turda 4.166 adım), 0,001 öğrenme oranı, 0,0001 ağırlık azaltması ve deterministik CPU eğitimi kullanır. AdamW'de θ ← (1−ηλ)θ − ηm̂/(√v̂+ε). θ ağırlık, η öğrenme oranı, λ ağırlık azaltması, m̂ ve v̂ düzeltilmiş gradyan momentleri, ε sayısal kararlılık terimidir. Gradyan vektörü güncelleme öncesinde g/max(1,‖g‖₂) biçiminde kırpılır. Çapraz entropi gerçek sınıf y için −log pᵧ'dir. Sınıf ağırlıklı alternatif, kaybı sınıf katsayısıyla ölçekler. Focal Loss [10] kolu −(1−pᵧ)² log pᵧ kullandı (γ = 2, α = 1). Doğrulama kaybı ağırlıksız çapraz entropidir.

Tam tur tabanlı E06 koşularında doğrulama Macro-F1 her tur sonunda ölçüldü. En iyi ağırlık saklandı ve üç tur iyileşme görülmediğinde eğitim durdu. Pilotlar adım bütçesiyle, ek taramalar ayrı protokollerle yürütüldü. Bir eğitim turu (epoch), eğitim veri kümesi üzerinde bir tam geçiştir. Rastgelelik tohumu (seed), ağırlık başlatma ve örnek sırası gibi rastgele bileşenleri belirler.

M karışıklık matrisinde satır uzman etiketini, sütun tahmini gösterir. Doğruluk ΣᵢMᵢᵢ/N'dir. Kesinlik P = TP/(TP+FP), duyarlılık R = TP/(TP+FN) ve F1 = 2PR/(P+R) olarak hesaplanır. TP doğru pozitif, FP yanlış pozitif ve FN yanlış negatiftir. Macro-F1 evre F1 değerlerinin, dengeli doğruluk evre duyarlılıklarının aritmetik ortalamasıdır. Cohen κ = (a−e)/(1−e), a gözlenen doğruluk, e = Σᵢ(rᵢcᵢ)/N² ise satır ve sütun marjinallerinden beklenen uyumdur [11].

## 7. Model geliştirme ve alternatif deneyler

Birincil geliştirme ölçütü doğrulama Macro-F1'dı. Aşama 04 ve 06 pilotları, 05 kolları, 06.1'deki ilk E05/E06 koşuları ve 06.2 genişletmesi tek tohumluydu. 05.1, 06.1 bağlam ablasyonu ve 06.3–06.7 karşılaştırmaları üç tohum kullandı. Tablo 5'te her satır kendi eğitim bütçesi ve başlangıç koşullarıyla yorumlanır.

*Tablo 5. Doğrulama deneyleri ve seçim kararları.*

| **Aşama** | **Karşılaştırma** | **Doğrulama Macro-F1** | **Karar** |
| --- | --- | --- | --- |
| 05 | Tek bölüm CNN: tam veri / Wake kırpma / sınıf ağırlığı | 0,696 / 0,705 / 0,684 | Wake kırpma (E02) |
| 06.1 | Bağlamsız / 5 bölüm LSTM bağlamı | 0,702 / 0,750 | Bağlam eklendi |
| 06.3 | Dondurulmuş CNN + LSTM / uçtan uca (E06) | 0,762 / 0,768 | E06 |
| 06.4 | Ek eğitim: sabit LR / ReduceLROnPlateau | 0,768 → 0,772 | Ek eğitim tutuldu; iki kol aynı ağırlığı seçti, zamanlayıcı elendi |
| 06.5 | İkinci kanal Pz–Oz | 0,767 | Elendi |
| 06.6 | Bağlam 5 / 10 bölüm | 0,7726 / 0,7734 | 5 bölüm korundu (eğitim adımı 10 bölümde 2,42 kat uzun) |
| 06.7-A | Sınıf ağırlıklı kayıp | 0,765 | Elendi |
| 06.7-B | Focal Loss (yalnız yeni turlar) | 0,767 | Elendi |

**Sonuç: aday E06 c5.** 06.6'da 5 bölüm bağlamla seçilen üç ağırlık kaydının ortalama doğrulama Macro-F1 değeri 0,772628 ± 0,003668'dir. 10 bölümün ortalama avantajı 0,0008, eşleştirilmiş farkların örneklem standart sapması 0,0048'dir. Beş bölüm üç tohumun ikisinde ve N1 F1 açısından üçünde de öndeydi. Gözlenen küçük ortalama fark ve daha düşük eğitim maliyeti nedeniyle beş bölüm korundu. Focal Loss yeni turlarda çapraz entropiden ortalama 0,0041 öndeydi, ancak ortak başlangıç ağırlıklarının ortalama 0,0056 altında kaldı. Şekil 5, nihai tohum için bağlam deneyindeki ek eğitim turlarını gösterir.

![Şekil 5. E06 c5, 20261212 tohumunun kayıtlı çapraz entropi ve doğrulama Macro-F1 eğrileri. Tur 0 başlangıç ağırlığıdır.](figures/rapor/sekil_05.png)

*Şekil 5. E06 c5, 20261212 tohumunun kayıtlı çapraz entropi ve doğrulama Macro-F1 eğrileri. Tur 0 başlangıç ağırlığıdır.*

## 8. Hiperparametre duyarlılık taraması

**Kurulum:**

- Referans eğitim yapılandırmasının (öğrenme oranı 1e-3, LSTM 32 birim, dropout 0,15) çevresinde üç hiperparametre **tek tek** değiştirildi.
- Orijinal 54/12 ayrımı kullanıldı; test kişilerine dokunulmadı.
- Her kol **tek rastgelelik tohumu** ve **üç eğitim turuyla** eğitildi.
- Kod: src/training/train_hparam_sweep_rep.py.

Bu, sınırlı bir **duyarlılık deneyidir**. Nihai model buna göre değiştirilmedi.

*Tablo 6. Tek tohum ve üç eğitim turuyla duyarlılık sonuçları (Şekil 6). Param. = parametre sayısı.*

| **Kol** | **Öğrenme oranı** | **LSTM** | **Dropout** | **Param.** | **En iyi doğr. Macro-F1 (tur)** | **Son eğitim kaybı** | **Son doğr. kaybı** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Referans** | 1e-3 | 32 | 0,15 | 15.605 | **0,7637** (3) | 0,416 | 0,243 |
| lr3e-4 | 3e-4 | 32 | 0,15 | 15.605 | 0,7367 (3) | 0,437 | 0,289 |
| lr3e-3 | 3e-3 | 32 | 0,15 | 15.605 | 0,7627 (1) | 0,414 | 0,260 |
| h16 | 1e-3 | 16 | 0,15 | 9.253 | 0,7592 (3) | 0,435 | 0,262 |
| h64 | 1e-3 | 64 | 0,15 | 34.453 | 0,7548 (3) | 0,406 | 0,279 |
| drop0 | 1e-3 | 32 | 0 | 15.605 | 0,7618 (3) | 0,403 | 0,265 |
| drop0.3 | 1e-3 | 32 | 0,30 | 15.605 | 0,7540 (1) | 0,429 | 0,270 |

**Yorum:**

- **Bu taramada en büyük düşüş düşük öğrenme oranında görüldü.** 3e-4 bu bütçede yavaş öğrendi (0,737). 3e-3 en iyi skoruna 1. turda ulaştı, sonra dalgalandı.
- **LSTM boyutu ve dropout:** diğer kollar referansın 0,01 yakınında. Tek tohumlu taramada bu fark, 06.3'te ölçülen rastgelelik tohumları arasındaki değişkenlikle (SS ≈ 0,008) aynı büyüklükte; bu yüzden anlamlı bir üstünlük sayılmaz.
- **Kapasite:** Yaklaşık 2,2 kat parametreli h64 (34.453/15.605), bu bütçede referansın gerisinde kaldı.
- **Ezberleme:** eğitim kaybı her kolda düzenli azaldı. Doğrulama kaybı çoğu kolda 2. turda yükselip 3. turda geri indi; kalıcı bir ayrışma görülmedi. Bu kadar kısa eğitimden ezberleme hakkında güçlü bir sonuç çıkarılamaz. Uzun eğitimlerde ezberlemeye karşı koruma, doğrulamaya dayalı erken durdurmadır (Bölüm 6).
- **İkinci turdaki ortak düşüş:** kolların çoğunda 2. turda doğrulama skoru düştü ve 3. turda toparlandı. Kollar ortak rastgelelik tohumu ve veri sırası kullanır. Ortak düşüşün nedeni bu deneyle ayrıştırılamaz.
- **Doğrulama kaybı neden eğitim kaybından düşük?** Eğitim kümesinde kolay W bölümleri kırpıldı (Wake30), doğrulamada tüm W bölümleri duruyor. Ayrıca dropout yalnız eğitimde açık.
![Şekil 6. Her deney kolunun en iyi doğrulama Macro-F1 değeri. Noktalar tek koşuya aittir.](figures/rapor/sekil_06.png)

*Şekil 6. Her deney kolunun en iyi doğrulama Macro-F1 değeri. Noktalar tek koşuya aittir.*

## 9. Nihai model ve bağımsız test (Aşama 07)

**Seçim testten önce yapıldı.** Model, checkpoint, seçim kuralı ve metrikler testten **önce** stage07_final.json (../configs/stage07_final.json) dosyasına kilitlendi.

- **Kural:** üç E06 c5 ağırlık kaydı içinde doğrulama Macro-F1'ı en yüksek rastgelelik tohumunun seçilmesi. Seçilen tohum **20261212** (0,7768); diğerleri 0,7709 ve 0,7702.
- **Kodda denetim:** değerlendirme betiği teste dokunmadan önce seçilen tohumun kilitte kayıtlı olduğunu doğrular (src/evaluation/evaluate_stage07_test.py, 93–99. satırlar). Ardından üç ağırlık kaydının doğrulama skorlarını birebir yeniden üretir.
- **Tek kullanım:** test_results.json varsa betik yeniden çalışmayı reddeder.
- **Zaman sırası:** kilit dosyası 13:21'de yazıldı. Test tahminleri 13:25–13:26 arasında, tek bir koşuda üretildi (yerel günlük: logs/stage07_test.log; depoda yer almaz).

**İkincil sonuçlar.** Diğer iki ağırlık kaydı, kilitte önceden tanımlanan **ikincil tohum karşılaştırmasında** aynı test hedefleriyle değerlendirildi ("test sonuçları seçimi asla değiştirmez"). Bu nedenle resmi sonuç **0,7374**'tür; 0,7344 ± 0,0034 tohumlar arasındaki değişkenliği gösterir.

**Test kümesi:** 12 kişi, 24 gece, 65.377 bölüm.

*Tablo 7. Birincil bağımsız test ve ikincil tohum karşılaştırması.*

| **Değerlendirme** | **Macro-F1** | **Doğruluk** | **Dengeli doğruluk** | **κ** |
| --- | --- | --- | --- | --- |
| **Nihai model (tohum 20261212)** | **0,7374** | 0,8995 | 0,7467 | 0,7993 |
| İkincil: üç tohumun ortalaması | 0,7344 ± 0,0034 | 0,8968 ± 0,0043 | — | 0,7919 ± 0,0119 |

*Tablo 8. Birincil testte evre bazında performans.*

| **Evre** | **Hedef** | **Kesinlik** | **Duyarlılık** | **F1** |
| --- | --- | --- | --- | --- |
| W | 44.604 | 0,985 | 0,980 | 0,983 |
| N1 | 3.532 | 0,465 | 0,480 | 0,472 |
| N2 | 10.866 | 0,804 | 0,817 | 0,811 |
| N3 | 1.980 | 0,649 | 0,782 | 0,710 |
| REM | 4.395 | 0,755 | 0,674 | 0,712 |

Kişi bazında test Macro-F1 değeri 0,54 ile 0,83 arasında.

**Yorum:**

- En zor evre N1. Gerçek N1'lerin üçte biri N2 olarak tahmin edildi.
- Nihai modelin doğrulama Macro-F1 değeri 0,7768 ve bağımsız test değeri 0,7374'tür. Yuvarlanmış değerler arasındaki fark 0,0394'tür. Şekil 7 sınıf hatalarını, Şekil 8 bir test gecesinin arşivlenmiş hipnogramını gösterir.

Ayrıntılar: Aşama 07 raporu (ASAMA_07_RAPORU.md).

![Şekil 7. Satırda uzman evresi olan yüzde karışıklık matrisi ve evre düzeyinde kesinlik, duyarlılık, F1.](figures/rapor/sekil_07.png)

*Şekil 7. Satırda uzman evresi olan yüzde karışıklık matrisi ve evre düzeyinde kesinlik, duyarlılık, F1.*

![Şekil 8. SC4221 kaydında uzman ve kayıtlı tahmin hipnogramı. Boş zamanlar değerlendirmeye girmeyen bölümlerdir.](figures/rapor/sekil_08.png)

*Şekil 8. SC4221 kaydında uzman ve kayıtlı tahmin hipnogramı. Boş zamanlar değerlendirmeye girmeyen bölümlerdir.*

## 10. Kişi bazlı 4 katlı çapraz doğrulama

**Kurulum:**

- 78 kişinin hepsi 4 kata ayrıldı.
- Her katta 19–20 kişi test, kalan kişilerden 10'u iç doğrulama (erken durdurma), 48–49 kişi eğitim oldu.
- Modeller **sıfırdan** başlatıldı. Normalizasyon her katta yalnız o katın eğitim kişilerinden hesaplandı.
- E06 c5 mimarisi ve temel eğitim ayarları kullanıldı. Eğitim en fazla beş tur sürdü ve erken durdurma sabrı iki turdu.
- Kod: src/training/train_cnn_lstm_cv_rep.py.

*Tablo 9. Dış test katlarına göre CNN–LSTM sonuçları.*

| **Kat** | **Test kişisi** | **Macro-F1** | **Doğruluk** | **κ** |
| --- | --- | --- | --- | --- |
| 0 | 20 | 0,767 | 0,916 | 0,823 |
| 1 | 20 | 0,760 | 0,908 | 0,816 |
| 2 | 19 | 0,766 | 0,907 | 0,813 |
| 3 | 19 | 0,779 | 0,917 | 0,833 |
| **Ortalama** | 78 | **0,768 ± 0,008** | 0,912 | 0,821 |

Evre bazında F1 (ortalama): W 0,979 · N1 0,443 · N2 0,845 · N3 0,803 · REM 0,769. Kişi bazında Macro-F1 0,49 ile 0,86 arasında.

**Yorum ve sınırlar:**

- Dört dış katın Macro-F1 değerleri 0,760–0,779 arasında değişti.
- Bu ayrı bir deneydir. Orijinal 12 test kişisi bazı katlarda eğitime girer. E06 c5 yapılandırması seçilirken kullanılan 12 doğrulama kişisi de bazı test katlarındadır; bu durum geliştirme kararlarından bağımsız bir performans kestirimini sınırlar [12].
- 0,768 ile 0,7374 farklı ayrım ve bütçelerden geldiği için doğrudan karşılaştırılmaz.

### Klasik modelle karşılaştırma

**Kurulum:**

- **Özellikler:** her bölümden elle 20 özellik çıkarıldı: 6 frekans bandının logaritmik ve göreli gücü, iki bant oranı (delta/beta, theta/alfa), Hjorth hareketlilik ve karmaşıklığı, genlik istatistikleri, tepe frekansı.
- **Bağlam:** aynı 5 bölümlük geçmiş, toplam 100 özellik.
- **Model:** çok sınıflı lojistik regresyon.
- **Adil karşılaştırma:** aynı katlar, aynı iç doğrulama ve test kuralları. Optimizasyon ve eğitim bütçeleri modele özgüdür.
- Kod: src/training/train_baseline_cv_rep.py. scikit-learn bu bilgisayarın uygulama denetimi politikası tarafından engellendiği için model PyTorch ile yazıldı.

*Tablo 10. Ortak dış katlarda model karşılaştırması (Şekil 9).*

| **Model** | **Macro-F1** | **Doğruluk** | **κ** | **N1 F1** | **REM F1** |
| --- | --- | --- | --- | --- | --- |
| **CNN–LSTM** | **0,768 ± 0,008** | 0,912 | 0,821 | 0,443 | 0,769 |
| Klasik (bant gücü + LR) | 0,650 ± 0,019 | 0,854 | 0,707 | 0,247 | 0,536 |

**Sonuç:**

- CNN–LSTM, 78 kişinin 76'sında daha iyi. Kişi başına ortalama fark +0,125; eşleştirilmiş Wilcoxon testi p = 2,9 × 10⁻¹⁴. Kişiler ortak kat modellerinden puan aldığı için bu test keşifsel yorumlanmalıdır.
- En büyük fark N1 ve REM'de.
![Şekil 9. Ortak dört dış test katında CNN–LSTM ve lojistik regresyon Macro-F1 değerleri.](figures/rapor/sekil_09.png)

*Şekil 9. Ortak dört dış test katında CNN–LSTM ve lojistik regresyon Macro-F1 değerleri.*

## 11. Açıklanabilirlik (SHAP)

SHAP, model çıktısındaki farkı özellikler arasında Shapley değerleriyle paylaştırır [13]. Bu çalışmada v(S), S bantları tutulduğunda uzman etiketine ait softmax olasılığıdır. Bant j için φⱼ = Σₛ [|S|!(6−|S|−1)!/6!] [v(S ∪ {j})−v(S)]. Toplam, j içermeyen bant alt kümeleri üzerindedir.

- **Oyuncular:** EEG'nin 6 frekans bandı: delta 0,5–4, theta 4–8, alfa 8–12, sigma 12–15, beta 15–30, gama 30–50 Hz.
- **Bandı çıkarmak:** o bandın Fourier katsayılarını 5 bağlam bölümünün hepsinde sıfırlamak.
- **Kesinlik:** 64 alt kümenin hepsi değerlendirildiği için Shapley değerleri kesindir. Her bölümde katkıların toplamı, "tüm bantlar" ile "hiç bant yok" arasındaki olasılık farkına eşittir; bu, kodda kontrol edilir.
- Kod: src/evaluation/band_shap.py.

**İki model grubu açıklandı:**

- **Nihai model** (demoda kullanılan ağırlıklar): 12 doğrulama kişisinden 400 bölüm; test kümesi yeniden açılmadı.
- **Çapraz doğrulama modelleri:** dört katın test kümelerinden toplam 800 bölüm.

*Tablo 11. Nihai modelin doğrulama örneklerinde uzman evresinin olasılığına ortalama SHAP katkısı.*

| **Evre** | **delta** | **theta** | **alfa** | **sigma** | **beta** | **gama** |
| --- | --- | --- | --- | --- | --- | --- |
| W | +0,23 | −0,12 | +0,11 | −0,13 | +0,06 | +0,22 |
| N1 | −0,08 | −0,05 | +0,05 | −0,06 | +0,13 | +0,03 |
| N2 | +0,53 | −0,02 | −0,13 | +0,41 | −0,03 | −0,04 |
| N3 | +0,76 | −0,01 | −0,02 | +0,03 | −0,01 | −0,01 |
| REM | +0,35 | +0,45 | −0,03 | −0,11 | +0,01 | −0,01 |

**Yorum:**

- N3 için en büyük pozitif katkı delta bandında görüldü.
- N2 için delta ve sigma pozitif katkı gösterdi. Sigma, uyku iğcikleriyle ilişkilidir.
- REM için en büyük pozitif katkı theta bandında görüldü.
- W'de alfa, beta ve gama ile birlikte delta da katkı yapıyor. Delta katkısının alın elektrodundaki göz hareketlerinden gelmesi **olası bir açıklamadır**; bu analizle kanıtlanmadı.
- N1 için baskın bir bant yok; bu, modelin N1'deki zayıflığıyla uyumlu.
- Çapraz doğrulama modelleri genel olarak benzer bir desen gösterdi.

REM delta katkısı Tablo 11'de +0,35, Şekil 10'da +0,15'tir. Tablo nihai modelin doğrulama örneklerine, şekil ise dört ayrı kat modelinin dış test örneklerine dayanır. Bantların sıfırlanması özgün EEG dağılımı dışında sinyaller oluşturabilir. Sonuçlar, modelin bu müdahaleye yanıtını betimler ve fizyolojik nedensellik göstermez.

![Şekil 10. Çapraz doğrulama modelleri, dört katta toplam 800 bölüm. Değerler uzman evresinin olasılığına ortalama bant katkısıdır.](figures/rapor/sekil_10.png)

*Şekil 10. Çapraz doğrulama modelleri, dört katta toplam 800 bölüm. Değerler uzman evresinin olasılığına ortalama bant katkısıdır.*

## 12. Tartışma

Eşleştirilmiş bağlam ablasyonu, bölüm özelliklerinin zamansal sırasından yararlanmanın bu protokolde fayda sağladığını gösterdi. Uçtan uca CNN–LSTM, kodlayıcının EEG örüntülerini zaman modeliyle birlikte uyarlamasına olanak verir. Tek kanalı koruma kararı, ikinci kanalın sınanan ayarlarda skoru yükseltmemesine dayanır. Küçük parametre sayısı CPU üzerinde uygulama için elverişlidir. Daha büyük bir modelin başka veri ve bütçelerdeki performansı ayrıca ölçülmelidir.

Test hedeflerinin %68,2'si W'dir. W duyarlılığı 0,980 olduğu için doğruluğa güçlü katkı sağlar. Macro-F1, beş evreye eşit ağırlık verir ve N1 hatalarını daha belirgin yansıtır. Gerçek N1 hedeflerinin 1.182'si N2 olarak tahmin edildi (%33,5). N1'in seyrekliği ve W/N2 geçişlerine yakınlığı olası açıklamalardır. Bu deney iki etkenin katkısını ayırmaz.

Kişi bazlı ayrım, aynı bireyin farklı gecelerinin kümeler arasında paylaşılmasını engeller. Doğrulama–test farkı, iki küçük grubun bileşimi ve doğrulamada en yüksek skorlu tohumun seçilmesiyle ilişkili olabilir. Çapraz doğrulamadaki kat skorları ve bağımsız testteki kişi düzeyi dağılımı farklı toplulaştırma düzeyleridir. SHAP'taki fizyolojik açıdan makul örüntüler, model davranışının incelenmesine yardımcı olur. Klinik doğrulama için dış kohortlar ve bağımsız uzman değerlendirmesi gereklidir.

## 13. Araştırmanın sınırlılıkları

Bağımsız test 12 katılımcıyla ve tek veri koleksiyonuyla sınırlıdır. Farklı cihaz, merkez veya hasta grupları değerlendirilmedi. Tek EEG kanalı, göz hareketi veya çene EMG'si gibi ek PSG sinyallerini içermez. Puanlayıcılar arası değişkenlik ölçülmedi. Ek çapraz doğrulama geliştirme kümesiyle kişi kesişimleri içerir. Hiperparametre taraması tek tohum ve üç turdan oluşur. Streamlit arayüzü araştırma ve öğretim amaçlıdır.

## 14. Sonuç ve gelecek çalışmalar

E06 c5, 15.605 parametreyle ayrılmış test kümesinde 0,7374 Macro-F1, 0,8995 doğruluk ve 0,7993 Cohen κ elde etti. Beş bölümlük nedensel bağlam, doğrulama performansı ile eğitim maliyeti arasında seçilen yapı oldu. N1 hataları ve kişi bazındaki değişkenlik geliştirme için önceliklidir. Dış veri setleri, tam bütçeli iç içe çapraz doğrulama, N1 odaklı yöntemler ve gerçek zamanlı koşullar gelecekte incelenebilir.

## Veri ve kod erişilebilirliği

Kaynak kod, sonuç dosyaları ve Streamlit uygulaması: [https://github.com/illydaltns/sleep-stage-classification](https://github.com/illydaltns/sleep-stage-classification). Ham EEG kayıtları PhysioNet'te kamuya açıktır [3], depoda yer almaz. Model PyTorch [14] ile yazıldı, hipnogramlar MNE-Python [15] ile okundu. Toplu normalizasyon [16] ve dropout [17] özgün çalışmalardaki yöntemlerdir.

## Kaynakça

[1] J. W. Britton ve ark., “The Normal EEG,” Electroencephalography: An Introductory Text and Atlas of Normal and Abnormal Findings in Adults, Children, and Infants, American Epilepsy Society, 2016. [NCBI Bookshelf](https://www.ncbi.nlm.nih.gov/books/NBK390343/).

[2] J. Feriante ve J. F. Araujo, “Physiology, REM Sleep,” StatPearls, StatPearls Publishing, 2023. [NCBI Bookshelf](https://www.ncbi.nlm.nih.gov/books/NBK531454/).

[3] B. Kemp ve ark., “Sleep-EDF Database Expanded,” PhysioNet, sürüm 1.0.0. [doi: 10.13026/C2X676](https://physionet.org/content/sleep-edfx/1.0.0/). Veri atfı: B. Kemp ve ark., IEEE Transactions on Biomedical Engineering, 47(9), 1185–1194, 2000, [doi: 10.1109/10.867928](https://doi.org/10.1109/10.867928). PhysioNet atfı: A. L. Goldberger ve ark., Circulation, 101(23), e215–e220, 2000, [doi: 10.1161/01.CIR.101.23.e215](https://doi.org/10.1161/01.CIR.101.23.e215).

[4] A. Supratak, H. Dong, C. Wu ve Y. Guo, “DeepSleepNet: A Model for Automatic Sleep Stage Scoring Based on Raw Single-Channel EEG,” IEEE Transactions on Neural Systems and Rehabilitation Engineering, 25(11), 1998–2008, 2017. [doi: 10.1109/TNSRE.2017.2721116](https://pubmed.ncbi.nlm.nih.gov/28678710/).

[5] A. Supratak ve Y. Guo, “TinySleepNet: An Efficient Deep Learning Model for Sleep Stage Scoring based on Raw Single-Channel EEG,” IEEE EMBC, 641–644, 2020. [doi: 10.1109/EMBC44109.2020.9176741](https://doi.org/10.1109/EMBC44109.2020.9176741).

[6] M. Perslev, M. H. Jensen, S. Darkner, P. J. Jennum ve C. Igel, “U-Time: A Fully Convolutional Network for Time Series Segmentation Applied to Sleep Staging,” NeurIPS 32, 2019. [Konferans metni](https://proceedings.neurips.cc/paper_files/paper/2019/hash/57bafb2c2dfeefba931bb03a835b1fa9-Abstract.html).

[7] H. Seo, S. Back, S. Lee, D. Park, T. Kim ve K. Lee, “Intra- and inter-epoch temporal context network (IITNet) using sub-epoch features for automatic sleep scoring on raw single-channel EEG,” Biomedical Signal Processing and Control, 61, 102037, 2020. [doi: 10.1016/j.bspc.2020.102037](https://doi.org/10.1016/j.bspc.2020.102037).

[8] S. Hochreiter ve J. Schmidhuber, “Long Short-Term Memory,” Neural Computation, 9(8), 1735–1780, 1997. [doi: 10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).

[9] I. Loshchilov ve F. Hutter, “Decoupled Weight Decay Regularization,” ICLR, 2019. [Konferans metni](https://openreview.net/pdf?id=Bkg6RiCqY7).

[10] T.-Y. Lin, P. Goyal, R. Girshick, K. He ve P. Dollár, “Focal Loss for Dense Object Detection,” ICCV, 2980–2988, 2017. [doi: 10.1109/ICCV.2017.324](https://openaccess.thecvf.com/content_ICCV_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html).

[11] J. Cohen, “A Coefficient of Agreement for Nominal Scales,” Educational and Psychological Measurement, 20(1), 37–46, 1960. [doi: 10.1177/001316446002000104](https://doi.org/10.1177/001316446002000104).

[12] S. Varma ve R. Simon, “Bias in error estimation when using cross-validation for model selection,” BMC Bioinformatics, 7, 91, 2006. [doi: 10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).

[13] S. M. Lundberg ve S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” NeurIPS 30, 4765–4774, 2017. [Konferans metni](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).

[14] A. Paszke ve ark., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” NeurIPS 32, 2019.

[15] A. Gramfort ve ark., “MEG and EEG data analysis with MNE-Python,” Frontiers in Neuroscience, 7, 267, 2013. doi: [10.3389/fnins.2013.00267](https://doi.org/10.3389/fnins.2013.00267).

[16] S. Ioffe ve C. Szegedy, “Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift,” ICML, 448–456, 2015.

[17] N. Srivastava ve ark., “Dropout: A Simple Way to Prevent Neural Networks from Overfitting,” Journal of Machine Learning Research, 15, 1929–1958, 2014.

## Ek A. Streamlit uygulaması ve tekrarlanabilirlik

Streamlit sunumu, arşivden bir gece seçerek veya Sleep-EDF PSG dosyası yükleyerek çalışır. İsteğe bağlı uzman hipnogramı sağlanırsa tahminlerle karşılaştırılır. Sonuç ekranı evre sürelerini ve hipnogramı gösterir. Proje kaydında bir test gecesinin 2.700 bölümünde demo tahminleri arşivlenmiş tahminlerle eşleşti. Bağlam uzunluğu, genlik ve gürültü kontrolleri ile bölüm düzeyinde SHAP sunumu gösterim amaçlıdır. Uygulama giriş noktası app/streamlit_app.py dosyasıdır.

Şekil 11 PSG girişini, Şekil 12 eğitim kümesinden seçilen bir kayıt üzerinde tahmin çıktısını, Şekil 13 ise nihai modelin kayıtlı doğrulama SHAP analizinin uygulamadaki görünümünü gösterir.

![Şekil 11. Streamlit uygulamasında gece kaynağı seçimi, zorunlu PSG dosyası ve isteğe bağlı uzman hipnogramı yükleme alanları.](figures/rapor/sekil_11.png)

*Şekil 11. Streamlit uygulamasında gece kaynağı seçimi, zorunlu PSG dosyası ve isteğe bağlı uzman hipnogramı yükleme alanları.*

![Şekil 12. Eğitim kümesinden SC4001 kaydının yalnız PSG dosyasıyla açılması. Uygulama tahmin edilen evre sürelerini ve model hipnogramını gösterir.](figures/rapor/sekil_12.png)

*Şekil 12. Eğitim kümesinden SC4001 kaydının yalnız PSG dosyasıyla açılması. Uygulama tahmin edilen evre sürelerini ve model hipnogramını gösterir.*

![Şekil 13. Streamlit SHAP ekranında nihai modelin 12 doğrulama kişisinden 400 bölüm için arşivlenmiş ortalama frekans bandı katkıları.](figures/rapor/sekil_13.png)

*Şekil 13. Streamlit SHAP ekranında nihai modelin 12 doğrulama kişisinden 400 bölüm için arşivlenmiş ortalama frekans bandı katkıları.*

### Tekrarlanabilirlik ve proje kayıtları

Kayıtlara göre veri yeniden hazırlanırken 306 EDF özeti ve eğitim istatistikleri eşleşti. Aşama 06.3 denetiminde 100 dosyanın özeti kontrol edildi ve altı koşunun en iyi ve son ağırlıkları çalıştırıldı. Nihai adayın üç doğrulama skoru, testten önce yeniden üretildi.

*Tablo 12. Başlıca kaynak çıktılar.*

| **Kaynak** | **İçerik** |
| --- | --- |
| configs/stage07_final.json | Test öncesi seçim kilidi ve ağırlık özeti |
| experiments/stage07_final_test/ | Resmî metrikler, kişi sonuçları ve tahminler |
| experiments/cnn_lstm_cv_rep/ ve experiments/baseline_cv_rep/ | Dış kat sonuçları ve kişi karşılaştırması |
| experiments/shap_final_model/ ve experiments/shap_cv_rep/ | İki ayrı SHAP kapsamı |
| reports/data_preparation/ | Sınıf sayımları ve kalite denetimleri |

### İkinci eğitim protokolü

Sıfırdan 10 tura kadar eğitimde, üç tohum ve sabır 3 ile iki geliştirme kararı yeniden sınandı. Aşama 06.4'teki ana koşu ise 06.3'ün beşinci tur ağırlıklarından yeni AdamW ile devam etmişti. ReduceLROnPlateau için sabır 1 ve azaltma çarpanı 0,5 kullanıldı.

*Tablo 13. Sıfırdan eğitimle ek protokol karşılaştırması.*

| **Kol** | **En iyi doğrulama Macro-F1 (3 tohum)** |
| --- | --- |
| Sabit öğrenme oranı (C10) | 0,7687 ± 0,0057 |
| ReduceLROnPlateau (P10) | 0,7703 ± 0,0036 |
| Fpz–Cz + Pz–Oz (D2) | 0,7642 ± 0,0040 |

Zamanlayıcı farkı tohumlar arasındaki değişkenliğe göre küçüktü. İkinci kanal, bu protokolde de tek kanallı kolların gerisinde kaldı.
