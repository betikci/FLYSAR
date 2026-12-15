# FlyHash Tabanlı Biyomimetik Gaz Sınıflandırıcı: Çalışma Planı ve Teknik Karşılaştırma

## Proje Amacı
Meyve sineğinin (*Drosophila melanogaster*) koku alma devresini modelleyen **FlyHash** algoritması üzerine kurulu bir **gaz sınıflandırıcı** geliştirmek ve değerlendirmek. Sınıflandırıcı, elektronik burun (e-Nose) sensör ölçümlerinden **6 gazı** ayırt etmeli; **zayıf sinyal (düşük konsantrasyon)** ve **sensör sapması (drift)** altında doğruluğunu korumalı; **İHA sınıfı gömülü donanımda** çalışabilecek kadar küçük ve hızlı olmalıdır.

**Motivasyon:** Arama-kurtarma (SAR) İHA'larında düşük güçlü koku tespiti. Bu proje bir *sınıflandırma çalışmasıdır*; insan/yaralı tespiti iddiası taşımaz. Ana çıktı sınıflandırıcının kendisidir, klasik modellerle kıyaslama ise onun ne kadar iyi olduğunu ölçmek için yapılır.

### Sınıflandırma Görevi
* **Girdi:** 16 MOX gaz sensöründen elde edilen 128 özellikli tek ölçüm vektörü (UCI Gas Sensor Array Drift).
* **Çıktı:** 6 sınıftan biri — amonyak, asetaldehit, aseton, etilen, etanol, toluen.
* **Model hattı:** Normalizasyon → FlyHash kodlama (128 → ~2000 boyut, en yüksek %5 aktif) → hash üzerinde sınıflandırıcı.

### Başarı Hedefleri (deneylerden ÖNCE sabitlenir)

| Hedef | Ölçüm | Amaç |
| :--- | :--- | :--- |
| **Doğruluk** | Aynı dönem içi eğitim/test makro-F1 | En iyi klasik modelin (SVM/RF) ~5 puan yakınında |
| **Zayıf sinyal** | En düşük konsantrasyonlu örneklerde makro-F1 | Kıyas modellerinden daha az düşüş |
| **Drift dayanıklılığı** | İlk batch'lerde eğit → sonraki aylarda test | Eğri raporlanır; kıyas modellerine eşit veya daha iyi |
| **Az örnekle öğrenme** | Sınıf başına 10 örnekle makro-F1 | Kıyas modellerinden daha yüksek |
| **Verimlilik** | Model boyutu (KB) ve örnek başına süre (ms), sabit tek makinede | Benzer F1'de Random Forest'tan küçük ve hızlı |

> Bir hedefin tutmaması da geçerli bir bulgudur ve olduğu gibi raporlanır. Plan, FlyHash'in kazanacağını varsaymaz.

---

## Adım Adım Çalışma Planı (~12-15 Gün)

### Faz 1: Veri Hazırlığı ve Bölme Stratejisi (Gün 1-2)
* **İşlem:** UCI Gas Sensor Array Drift veri seti (13.910 örnek, 10 batch, 36 ay) yüklenir; 6 gaz sınıfı orijinal etiketleriyle kullanılır. Konsantrasyon bilgisi ayrıca saklanır.
* **Kritik Detay:** Rastgele bölme yapılmaz. Üç bölme senaryosu hazırlanır:
  1. **Dönem içi:** Erken batch'ler içinde eğitim/doğrulama/test.
  2. **Drift:** İlk batch(ler)de eğitim, sonraki her batch ayrı test seti.
  3. **Az örnek:** Sınıf başına 5 / 10 / 25 eğitim örneği. (Toluen erken batch'lerde yalnızca 79 örnek içerdiği için eğitim havuzunda ~47 örnek kalır; bu nedenle 50 örnek senaryosu çıkarıldı.)
* **Veri notu (Faz 1 bulgusu):** Batch 3-5'te hiç toluen yoktur ve erken batch'lerde sınıflar dengesizdir (toluen 79, aseton 602). Bu yüzden ana metrik makro-F1'dir ve batch bazlı drift skorları yalnızca o batch'te bulunan sınıflar üzerinden hesaplanır. Veri, konsantrasyon bilgisi içeren UCI sürümünden (id 270) alınmıştır.
* **Normalizasyon:** `Z-Score` (istatistikler yalnızca eğitim setinden). FlyHash için ayrıca ortalama merkezleme kontrol edilir.
* **Çıktı:** Tekrarlanabilir bölme betikleri ve normalize edilmiş veri.

### Faz 2: FlyHash Sınıflandırıcının Kodlanması (Gün 3-5)
* **İşlem:** Sadece `NumPy` ile, scikit-learn uyumlu (`fit` / `predict`) bir `FlyHashClassifier` sınıfı yazılır:
  1. **Boyut Genişletme:** Seyrek ikili rastgele projeksiyon matrisi ile 128 → $m \approx 2000$ Kenyon hücresi.
  2. **Kazanan Hepsini Alır (WTA):** En yüksek aktivasyonlu üst %5 (~100 nöron) `1`, diğerleri `0`.
  3. **Sınıflandırma başlığı** — üç tasarım denenir ve en iyisi seçilir:
     * **Hamming k-NN:** Eğitim hash'lerine en yakın komşu (biyolojiye en yakın).
     * **Sınıf prototipi:** Her gaz için ortalama hash şablonu (en küçük ve en hızlı).
     * **Doğrusal başlık:** Hash üzerinde lojistik regresyon / perceptron (genelde en doğru).
* **Hiperparametreler:** Genişleme boyutu, aktif yüzde, projeksiyon seyrekliği ve $k$ yalnızca **doğrulama setinde** ayarlanır.
* **Karar (Faz 2 sonucu):** Ana model, 2000 Kenyon hücreli FlyHash + **doğrusal başlıktır**. Hamming k-NN biyolojiye daha yakın ikinci tasarım olarak kalır; sınıf prototipi zayıf kaldığı için (~0,80 doğrulama makro-F1) elenmiştir.
* **Çıktı:** `src/flysar/flyhash.py` modülü ve temel doğruluk kontrolleri.

### Faz 3: Kıyas Modellerinin Eğitilmesi (Gün 6-7)
* **İşlem:** Aynı bölmeler ve aynı ayar protokolü ile: ham veride **lojistik regresyon** (boyut genişletmenin katkısını ölçmek için), ham veride k-NN, PCA+k-NN, **klasik LSH (FlyHash ile aynı çıktı bit sayısında: 2000; ayrıca aktif hücre sayısına eşit: 200)**, SVM (RBF), Random Forest, küçük MLP.
* **Ayar protokolü:** Hiperparametreler her tohum için ayrı ayrı, yalnızca o tohumun doğrulama setiyle seçilir. Tohumlar farklı bölmeler ürettiğinden, tohumlar arası ortak ayar test verisini sızdırır (Faz 2 ayarında test satırlarının %33-53'ü örtüşüyordu); bu yüzden Faz 2 ayarları Faz 4'te kullanılmaz.
* **Çıktı:** Tüm modeller için ortak değerlendirme altyapısı (`models.py`, `evaluate.py`) ve tohum bazında seçilen ayarlar (`results/phase3_selected.json`).

### Faz 4: Deneyler (Gün 8-10)
* **İşlem:** Dört test koşulu, her biri **10+ rastgele tohum (seed)** ile çalıştırılır (FlyHash projeksiyonu rastgele olduğu için zorunlu):
  1. Dönem içi doğruluk
  2. Konsantrasyona göre performans (veri setindeki gerçek düşük konsantrasyonlu örnekler kullanılır; sentetik Gauss gürültüsü yalnızca ek analiz olarak)
  3. Drift eğrisi (batch / ay bazında)
  4. Az örnek eğrisi
* **Çıktı:** Ortalama ± standart sapma ile makro-F1 tabloları, karışıklık matrisleri ve dört eğri.
* **Uygulanan tanımlar (sonuçlar görülmeden sabitlendi):** Zayıf sinyal = her gazın erken batch'lerdeki en düşük %25'lik konsantrasyon dilimi; hem eğitimde zayıf örnek varken hem de hiç yokken test edildi. Az örnek ayarı yalnızca o örneklerin içinde 5 katlı çapraz doğrulamayla yapıldı (30 çekiliş).
* **Sonuç (test makro-F1, ortalama):**

| Koşul | FlyHash + doğrusal | Doğrusal (hash yok) | SVM | LSH 2000 + doğrusal | Random Forest |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Aynı dönem | 0,971 | 0,979 | 0,981 | 0,974 | 0,971 |
| Zayıf sinyal (eğitimde var) | 0,917 | 0,970 | 0,972 | 0,932 | 0,932 |
| Zayıf sinyal (eğitimde yok) | 0,496 | 0,789 | 0,548 | 0,538 | 0,364 |
| Drift (batch 3-10 ortalaması) | 0,517 | 0,632 | 0,551 | 0,573 | 0,513 |
| Gaz başına 10 örnek | 0,869 | 0,915 | 0,898 | 0,890 | 0,797 |

* **Hedeflere göre:** Doğruluk hedefi tuttu. Zayıf sinyal, drift ve az örnek hedefleri **tutmadı**. Tüm modeller: `results/phase4_summary.csv`, grafikler: `results/figures/`.

### Faz 4B: FlyHash Optimizasyonu (ek faz)
* **Amaç:** Standart FlyHash'i bu göreve göre geliştirmek ve her değişikliğin katkısını ölçmek.
* **Protokol (aramadan önce sabitlendi):**
  * **Drift:** eğitim batch 1-2, geliştirme (tüm seçimler) batch 3-6, final batch 7-10. Skor = batch başına makro-F1'lerin ortalaması.
  * **Zayıf sinyal:** en zayıf %25 (final) aramada hiç kullanılmaz. Kalan güçlü örneklerin en zayıf %25'i geliştirme seti olur.
  * **Rakipler** (doğrusal, SVM, LSH, RF, MLP, k-NN) aynı ön işleme seçeneklerini ve aynı seçim yöntemini kullanır.
  * Final skorları seçim bittikten sonra bir kez hesaplanır.
* **Denenen değişiklikler:** ön işleme (z-skor, log, ölçüm bazında L2, sensör deseni), bağlantı tipi (toplama, artı/eksi, sensör yapılı), çıktı (ikili, aktivasyon değeri, eşik üstü değer), hücre sayısı, aktif oran, hücre başına girdi.
* **Sınır:** Aktif oran en fazla %30; aksi halde model seyrek kodlama olmaktan çıkıp doğrusal modele dönüşür.
* **Kısıt:** Batch 7-10'un Faz 4 skorları daha önce görüldüğü için final verisi tamamen el değmemiş değildir. Batch 3-6 etiketleri ayar seçiminde kullanılır.

### Faz 5: Verimlilik Ölçümü (Gün 11)
* **İşlem:** Her modelin model boyutu (KB) ve tek örnek çıkarım süresi (ms, 1.000 tekrar ortalaması) **sabit tek bir makinede** ölçülür. Raspberry Pi mevcutsa ölçüm orada tekrarlanır; değilse donanım iddiası yapılmaz.
* **Not:** Hamming k-NN tüm eğitim hash'lerini sakladığı için (~13.910 × 2000 bit ≈ 3,5 MB) bellek açısından prototip ve doğrusal başlıktan büyüktür; bu fark raporlanır.
* **Çıktı:** Hız/bellek – F1 karşılaştırma tablosu ve grafiği.

### Faz 6: Raporlama, Demo ve Paketleme (Gün 12-13)
* **İşlem:** `t-SNE`/`UMAP` ile ham uzay ve FlyHash uzayındaki sınıf ayrışması görselleştirilir. Tüm tablo ve grafikleri yeniden üreten tek bir benchmark betiği hazırlanır. Zaman kalırsa basit bir **Streamlit** demosu eklenir.
* **Çıktı:** GitHub deposu ve `README.md`: amaç, yöntem, sonuçlar, karışıklık matrisleri, dört eğri, verimlilik tablosu ve **kısıtlar** bölümü.

### Yedek Süre (Gün 14-15)
Beklenmeyen sorunlar ve ek analizler için.

---

## Teknik Karşılaştırma Tabloları

### 1. Veri Seti Alternatifleri

| Veri Seti | Yapı ve Boyut | Artıları (+) | Eksileri (-) | Projeye Uygunluk |
| :--- | :--- | :--- | :--- | :--- |
| **UCI Gas Sensor Array Drift** | 16 MOX sensör, 128 özellik, 13.910 örnek, 6 gaz, 10 batch / 36 ay | Hazır özellik vektörleri; gerçek drift ve konsantrasyon bilgisi; literatürde yaygın referans. | Laboratuvar ortamında saf gazlar; insan/biyolojik koku içermez. | **Ana Veri Seti** |
| **UCI Dynamic Gas Mixtures** | 16 sensör, 100 Hz zaman serisi, ~4,17 milyon satır (etilen + CO / metan karışımları) | Sürekli değişen konsantrasyonlar; zaman serisi dinamiklerini test etmeye uygun. | Çok büyük; pencereleme ile özellik çıkarımı gerekir; insan belirteci içermez. | **İsteğe Bağlı Ek** (zaman kalırsa) |
| **UCI Home Activity Monitoring** | 8 gaz sensörü + sıcaklık ve nem, ~919 bin satır | Sıcaklık/nem etkisini incelemeye olanak verir. | Sınıflar (muz, şarap, arka plan) proje görevinden uzak. | **Kapsam Dışı** |
| **Kaggle e-Nose / Kentucky Smell** | — | — | Varlıkları ve özellikleri doğrulanmadı; kullanılmadan önce kontrol edilmeli. | **Doğrulanmadı** |

---

### 2. Sinyal Ön İşleme ve Özellik Çıkarımı Yöntemleri

| Yöntem | Çalışma Mantığı | Artıları (+) | Eksileri (-) | Projeye Uygunluk |
| :--- | :--- | :--- | :--- | :--- |
| **Z-Score Normalizasyon** | Her özelliği eğitim ortalaması ve standart sapmasıyla ölçekler | Tüm sensörlerin FlyHash projeksiyonuna dengeli katılmasını sağlar; maliyeti ihmal edilebilir. | Drift'i tek başına düzeltmez. | **Zorunlu Adım** |
| **Kayan Pencere İstatistikleri** | Zaman serisinden ortalama, standart sapma, türev çıkarır | Sensör tepki dinamiklerini yakalar. | Pencere büyüdükçe gecikme artar. | **Yalnızca Dynamic Gas Mixtures kullanılırsa** |
| **PCA** | En yüksek varyanslı eksenlere sıkıştırır | Görselleştirme ve klasik kıyas tabanı. | Düşük varyanslı ama ayırt edici bilgiyi kaybedebilir. | **Kıyas Modeli (PCA+k-NN)** |

---

### 3. Sınıflandırma Algoritmaları

| Algoritma | Çalışma Prensibi | Beklenen Artılar (+) | Beklenen Eksiler (-) | Projedeki Rolü |
| :--- | :--- | :--- | :--- | :--- |
| **FlyHash Sınıflandırıcı** | Seyrek rastgele projeksiyon (128 → ~2000) + WTA (%5) + Hamming k-NN / prototip / doğrusal başlık | Basit işlemler, GPU gerektirmez; az örnekle öğrenmede avantaj potansiyeli. | Tablo verisinde SVM/RF'den düşük doğruluk verebilir; rastgelelik nedeniyle çoklu tohum gerekir. | **Ana Model** |
| **Klasik LSH** | Yoğun rastgele hiper-düzlemlerle ikili kod | Benzerlik aramasında standart; FlyHash'in doğrudan rakibi. | — | **Birincil Kıyas** (aynı bit sayısında) |
| **k-NN / PCA+k-NN** | En yakın komşu oylaması | Eğitim gerektirmez; ham uzay referansı. | Bellek ve sorgu süresi veriyle doğrusal artar. | **Referans Model** |
| **SVM (RBF)** | Çekirdek tabanlı ayırıcı hiper-düzlem | Orta boy sensör verisinde yüksek doğruluk. | Çekirdek ayarı hassas. | **Güçlü Klasik Kıyas** |
| **Random Forest** | Karar ağaçları topluluğu | Tablo verisinde çok yüksek doğruluk; özellik önemi. | Ağaç sayısı/derinliğe göre bellek artar. | **Doğruluk Üst Sınırı Adayı** |
| **Küçük MLP** | Çok katmanlı sinir ağı | Esnek, doğrusal olmayan sınırlar. | Az veride ezberleme riski. | **Derin Öğrenme Kıyası** |

> Not: 128 özellikli bir vektör için SVM, RF ve MLP de tipik bir bilgisayarda milisaniye altında çalışır. Verimlilik farkı varsayılmaz, ölçülür.

---

### 4. Değerlendirme Metrikleri

| Metrik / Test | Ne Ölçer? | Projede Kullanım Amacı |
| :--- | :--- | :--- |
| **Makro-F1** | 6 sınıfın her birindeki başarının ortalaması | **Ana Başarı Metriği** |
| **Karışıklık Matrisi** | Hangi gazların birbirine karıştırıldığı | Hata analizi |
| **Konsantrasyon Eğrisi** | Konsantrasyon düştükçe makro-F1 değişimi | Zayıf sinyal dayanıklılığı |
| **Drift Eğrisi** | Batch / ay ilerledikçe makro-F1 değişimi | Uzun dönem kararlılık |
| **Az Örnek Eğrisi** | Sınıf başına örnek sayısına göre makro-F1 | FlyHash'in en olası avantaj alanı |
| **Çıkarım Süresi (ms) ve Model Boyutu (KB)** | Gömülü uygunluk | Verimlilik karşılaştırması |
| **Tohumlar Arası Standart Sapma** | Sonuçların kararlılığı | Tüm tablolarda ortalama ± std |

---

## Kısıtlar (README'de açıkça belirtilecek)
* Veriler laboratuvar koşullarında ölçülmüş saf gazlardır; insan veya yaralıya özgü koku içermez.
* Gerçek İHA koşulları (pervane kaynaklı hava akımı, kesikli koku bulutları, sensörlerin saniyeler süren tepki/toparlanma süresi) modellenmemiştir.
* Gerçek bir SAR sistemi için saha verisi, insana özgü VOC belirteçleri ve bilinmeyen arka plan kokularına karşı test gerekir.

---

## CV ve GitHub İçin Önerilen Proje Tanımı

* **Proje Başlığı:** *FlyHash: A Drosophila-Inspired Gas Classifier for Low-Power E-Nose Systems*
* **CV Açıklaması (sonuçlar elde edildikten sonra doldurulacak):** *"Meyve sineği koku alma devresini (FlyHash) NumPy ile sıfırdan kodlayarak 6 sınıflı e-burun gaz sınıflandırıcısı geliştirdim; [X] makro-F1 elde edildi, Random Forest'a göre [Y] kat daha küçük/hızlı; sensör sapması ve düşük konsantrasyon koşullarında [sonuç]."*
