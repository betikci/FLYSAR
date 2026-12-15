# İHA Tabanlı Biyomimetik Koku Tanıma Sistemi: Çalışma Planı ve Teknik Karşılaştırma

## Proje Özeti
Bu proje, arama-kurtarma (SAR) operasyonlarında enkaz altında veya zorlu arazilerde kalan yaralıların tespit edilmesi amacıyla insansız hava araçlarına (İHA) entegre edilebilecek düşük güç tüketimli bir koku tanıma (elektronik burun) yazılım mimarisi sunar. Klasik derin öğrenme modelleri yerine meyve sineğinin (*Drosophila melanogaster*) koku alma devresini modelleyen **FlyHash** algoritması kullanılarak, pervane kaynaklı sensör gürültüsü altında uçucu organik bileşiklerin (VOC / kan ve biyolojik belirteç izleri) milisaniyeler içinde sınıflandırılması hedeflenmektedir.

---

## Adım Adım Çalışma Planı

### Faz 1: Problem Kurgusu ve Veri Seti Seçimi (1-2 Gün)
* **İşlem:** Açık kaynaklı elektronik burun (e-Nose) veri seti temin edilir. Veri setindeki biyolojik bozunma ve insan metabolizması belirteçleri (ör. amonyak, asetaldehit veya insan metabolik VOC profilleri) **Hedef Sınıf (Yaralı/Kan İzi)**, diğer endüstriyel veya çevresel gazlar ise **Arka Plan Gürültüsü** olarak etiketlenir.
* **Kritik Detay:** Zamanla oluşan sensör sapmasını (drift) gerçekçi biçimde test etmek için veriyi rastgele bölmek yerine kronolojik veya grup bazlı (`GroupKFold`) bölme uygulanır.
* **Çıktı:** Temizlenmiş, etiketlenmiş ve eğitim/test olarak ayrılmış ham veri seti.

### Faz 2: Ön İşleme ve Drone Pervane Gürültüsü Simülasyonu (2-3 Gün)
* **İşlem:** Farklı gaz sensörlerinin direnç ölçeklerini eşitlemek için `Z-Score` veya `Min-Max` normalizasyonu uygulanır.
* **Mühendislik Dokunuşu:** Drone pervanelerinin havayı karıştırma ve kokuyu seyreltme etkisini modellemek amacıyla test verisine kontrollü **Gauss gürültüsü (Gaussian Noise)** ve **rastgele konsantrasyon düşüşü** eklenerek farklı Sinyal-Gürültü Oranı (SNR) senaryoları oluşturulur.
* **Çıktı:** Farklı gürültü seviyelerine sahip sentetik uçuş simülasyon veri setleri.

### Faz 3: FlyHash (Sinek Beyni) Motorunun Kodlanması (2-3 Gün)
* **İşlem:** Sadece `NumPy` kullanılarak biyolojik koku devresi sıfırdan kodlanır:
  1. **Boyut Genişletme:** Düşük boyutlu sensör vektörü ($d$), seyrek ve rastgele bir projeksiyon matrisi ile çarpılarak yüksek boyutlu Kenyon hücresi uzayına ($m \approx 2000$) dağıtılır.
  2. **Kazanan Hepsini Alır (Winner-Take-All - WTA):** Engelleyici APL nöronunu simüle etmek için sadece en yüksek aktivasyona sahip üst %5'lik dilim (yaklaşık 100 nöron) `1`, geri kalan tüm nöronlar `0` olarak atanır.
* **Çıktı:** Her sensör paketini seyrek ikili parmak izine (Sparse Binary Hash) dönüştüren Python modülü.

### Faz 4: Klasik Algoritmalarla Kıyaslama / Benchmarking (2-3 Gün)
* **İşlem:** FlyHash çıktıları üzerinde Hamming mesafesi tabanlı en yakın komşu araması ve doğrusal sınıflandırıcı çalıştırılır. Aynı veri ve gürültü koşullarında **Klasik LSH, PCA+kNN, SVM, Random Forest ve 1D-CNN** modelleri eğitilir.
* **Çıktı:** Tüm modellerin doğruluk, F1-Skoru ve yanlış negatif (yaralıyı kaçırma) oranlarını gösteren karşılaştırma matrisi.

### Faz 5: Donanım Kısıtı ve Edge AI Analizi (1-2 Gün)
* **İşlem:** Drone üzerindeki gömülü işlemcilerin (Raspberry Pi / mikrodenetleyici) bellek ve enerji kısıtlarını kanıtlamak için modellerin tek bir sensör paketini işleme süresi (**çıkarım gecikmesi - ms**) ve bellek ayak izi (**KB/MB**) ölçülür.
* **Çıktı:** Artan pervane gürültüsüne karşı modellerin dayanıklılık eğrileri (SNR vs. F1-Score) ve hız/bellek kıyaslama grafikleri.

### Faz 6: Görselleştirme, Demo Arayüzü ve CV Paketleme (2 Gün)
* **İşlem:** `t-SNE` veya `UMAP` ile ham sensör verisi ve FlyHash uzayındaki küme ayrışması görselleştirilir. Gürültü seviyesinin ve hedef kokunun canlı değiştirilebildiği basit bir **Streamlit** arayüzü hazırlanır.
* **Çıktı:** Kurulum adımlarını, grafikleri ve mimari diyagramı içeren profesyonel bir GitHub deposu (`README.md`).

---

## Teknik Karşılaştırma Tabloları

### 1. Veri Seti Alternatifleri

| Veri Seti | Yapı ve Boyut | Artıları (+) | Eksileri (-) | Projeye Uygunluk |
| :--- | :--- | :--- | :--- | :--- |
| **UCI Gas Sensor Array Drift** | 16 MOX sensör, 128 özellik, 13.910 örnek, 6 gaz sınıfı | Hazır özellik vektörleri içerir; 36 aylık sensör sapması (drift) verisi sayesinde zorlu ortam testi sağlar; eksik veri yoktur. | Doğrudan kan örneği içermez; amonyak ve asetaldehit sınıfları biyolojik belirteç olarak atanmalıdır. | **Birincil Öneri** (En dengeli ve akademik standardı yüksek seçenek) |
| **Kaggle e-Nose Human Diseases** | 6 gaz sensörü, 1.000 örnek, 2 sınıf (sağlıklı / metabolik VOC) | Doğrudan insan vücudundan yayılan kimyasal belirteçleri ölçer; CSV formatı çok temizdir ve hızlı eğitilir. | Örnek sayısı (1.000) görece azdır; zaman serisi değil anlık özet ölçüm içerir. | **Güçlü Alternatif** (İnsan biyokimyasına en yakın veri) |
| **UCI Dynamic Gas Mixtures** | 16 sensör, 100 Hz zaman serisi, 4,17 milyon satır | Sürekli değişen gaz konsantrasyonları sayesinde drone uçuşundaki rüzgar/türbülans dalgalanmasını birebir yansıtır. | Dosya boyutu çok büyüktür; ham zaman serisinden pencereleme (windowing) ile özellik çıkarmak gerekir. | **İleri Seviye** (Zaman serisi ve gürültü simülasyonu için ideal) |
| **UCI Home Activity Monitoring** | 8 gaz sensörü + sıcaklık ve nem sensörü, 919 bin satır | Açık havada uçan bir dronun maruz kalacağı sıcaklık ve nem değişimlerinin sensöre etkisini test etmeyi sağlar. | Koku sınıfları (muz, şarap, arka plan) arama-kurtarma senaryosuna kavramsal olarak daha uzaktır. | **Yardımcı Veri** (Çevresel gürültü analizi için kullanılabilir) |
| **Kentucky Smell Datasets** | Çok kanallı e-Nose CSV kayıtları, 15 koku sınıfı | GitHub deposunda hazır ön işleme ve t-SNE görselleştirme betikleri bulunur; hızlı prototip çıkarılır. | Literatürde UCI veri setleri kadar yaygın referans gösterilmez. | **Hızlı Başlangıç** (Kod altyapısını kurmak için pratik) |

---

### 2. Sinyal Ön İşleme ve Özellik Çıkarımı Yöntemleri

| Yöntem | Çalışma Mantığı | Artıları (+) | Eksileri (-) | Projeye Uygunluk |
| :--- | :--- | :--- | :--- | :--- |
| **Z-Score / Min-Max Normalizasyon** | Sensör direnç değerlerini ortak bir sayısal aralığa ölçekler | Tüm sensörlerin FlyHash projeksiyonuna eşit ağırlıkla katılmasını sağlar; hesaplama maliyeti sıfıra yakındır. | Tek başına sensörlerin zaman içindeki bazal kaymasını (baseline drift) tam düzeltemez. | **Zorunlu Adım** (FlyHash öncesi mutlaka uygulanmalı) |
| **Kayan Pencere İstatistikleri (Windowing)** | Zaman serisinden ortalama, standart sapma ve türev (EMA) çıkarır | Sensörün gaza tepki verme hızını (yükselme eğimini) yakalar; anlık sensör sıçramalarını yumuşatır. | Pencere boyutu büyüdükçe drone üzerindeki tespit gecikmesi (latency) artar. | **Zaman Serisi İçin Şart** (3. ve 4. veri setleri seçilirse gerekli) |
| **PCA (Temel Bileşenler Analizi)** | Veriyi en yüksek varyansa sahip ortogonal eksenlere sıkıştırır | Gürültüyü filtreler ve 2D/3D görselleştirme için mükemmeldir; klasik kıyaslama tabanı oluşturur. | Düşük varyanslı ama ayırt edici eser miktardaki koku sinyallerini (kan VOC izi) bilgi kaybıyla silebilir. | **Kıyaslama (Baseline) İçin** |
| **LDA (Doğrusal Diskriminant Analizi)** | Sınıflar arası ayrımı maksimize eden boyut indirgeme yapar | Etiketli veride sınıfları çok keskin ayırır; düşük boyutlu uzayda yüksek doğruluk verir. | Eğitim verisine aşırı uyum (overfitting) riski taşır; yeni veya bilinmeyen arka plan kokularında zorlanır. | **Kıyaslama (Baseline) İçin** |

---

### 3. Örüntü Tanıma ve Sınıflandırma Algoritmaları

| Algoritma | Mimari / Çalışma Prensibi | Artıları (+) | Eksileri (-) | Projeye Uygunluk |
| :--- | :--- | :--- | :--- | :--- |
| **FlyHash (Drosophila Devresi)** | Boyut genişletme ($d \rightarrow 2000$) + Seyrek rastgele projeksiyon + WTA (%5 aktif nöron) | Sadece toplama ve bit karşılaştırması yapar; GPU gerektirmez; drone işlemcisinde milisaniye altı çalışır; az veriyle öğrenir ve gürültüye dirençlidir. | Hazır `scikit-learn` sınıfı yoktur, NumPy ile sıfırdan kodlanmalıdır; hiperparametrelerin (genişleme oranı, WTA yüzdesi) ayarlanması gerekir. | **Ana Model** (Projenin özgünlük ve CV değeri merkezi) |
| **Klasik LSH (Locality-Sensitive Hashing)** | Yoğun rastgele hiper-düzlemlerle veriyi ikili kodlara sıkıştırır | Büyük ölçekli benzerlik aramasında endüstri standardıdır; teorik altyapısı sağlamdır. | Boyut genişletme yerine sıkıştırma yaptığı için düşük konsantrasyonlu kokularda FlyHash'e kıyasla daha fazla bilgi kaybeder. | **Birincil Rakip** (FlyHash üstünlüğünü kanıtlamak için en kritik kıyas) |
| **k-NN (K-En Yakın Komşu)** | Test örneğini eğitim setindeki en yakın $k$ komşusuna göre etiketler | Eğitim aşaması yoktur; uygulama mantığı basittir; FlyHash uzayında Hamming mesafesiyle doğrudan birleşir. | Ham veri büyüdükçe bellek tüketimi ve sorgu süresi doğrusal olarak artar; yüksek boyutta yavaşlar. | **Referans Model** (Hem ham veride hem FlyHash sonrası kullanılır) |
| **SVM (Destek Vektör Makineleri - RBF)** | Veriyi çekirdek fonksiyonuyla yüksek boyuta taşıyıp ayırıcı hiper-düzlem çizer | Orta büyüklükteki sensör veri setlerinde yüksek sınıflandırma doğruluğu sunar; sınır durumlarını iyi ayırır. | Veri boyutu arttıkça eğitim süresi uzar; yüksek gürültülü uçuş verilerinde çekirdek (kernel) ayarı hassastır. | **Güçlü Klasik Rakip** |
| **Random Forest / XGBoost** | Çok sayıda karar ağacının oylamasıyla tahmin üretir | Tablo formatındaki sensör verilerinde çok yüksek doğruluk verir; sensör önem sırasını (feature importance) gösterir. | Çok sayıda derin ağaç oluşturulduğunda gömülü drone donanımlarında bellek ve gecikme maliyeti FlyHash'ten yüksektir. | **Endüstriyel Standart Rakip** |
| **1D-CNN / MLP (Derin Öğrenme)** | Çok katmanlı yapay sinir ağlarıyla ham sinyallerden otomatik özellik öğrenir | Büyük zaman serisi verilerinde karmaşık örüntüleri yüksek başarıyla yakalar. | Eğitim ve çıkarım için yüksek işlem gücü/batarya tüketir; az veride çabuk ezberler; açıklanabilirliği düşüktür. | **Derin Öğrenme Kıyaslaması** (Enerji/hız dezavantajını göstermek için) |

---

### 4. Değerlendirme Metrikleri ve Drone Uçuş Test Kriterleri

| Metrik / Test | Ne Ölçer? | Artıları (+) | Eksileri (-) | Projede Kullanım Amacı |
| :--- | :--- | :--- | :--- | :--- |
| **Recall ve F1-Score** | Gerçek hedef kokuların (yaralı izi) ne kadarının yakalandığını ölçer | Dengesiz veri setlerinde yanıltıcı yüksek doğruluk illüzyonunu engeller; arama-kurtarmada yaralıyı kaçırmama (False Negative) maliyetini yansıtır. | Tek başına yanlış alarmları (False Positive) göstermeyebilir; Precision ile birlikte dengelenmelidir. | **Ana Başarı Metriği** |
| **PR-AUC (Precision-Recall Eğrisi Altı)** | Farklı karar eşiklerinde modelin genel ayırt ediciliğini özetler | Nadir hedef sınıfların tespitinde ROC-AUC'den çok daha gerçekçi ve hassas sonuç verir. | İkili kod (binary hash) çıktılarında olasılık skoru üretmek için komşuluk oylaması gerekir. | **Model Karşılaştırma Grafiği** |
| **Çıkarım Gecikmesi (Latency - ms)** | Tek bir sensör örneğinin işlenip karar üretilme süresini ölçer | Drone havada hareket ederken sistemin gerçek zamanlı (real-time) çalışabildiğini kanıtlar. | Çalıştırılan bilgisayarın anlık CPU yükünden etkilenebilir; 1.000 tekrar ortalaması alınmalıdır. | **Donanım Uygunluk Kanıtı** |
| **SNR Dayanıklılık Eğrisi** | Artan pervane gürültüsü altında F1-Skorunun ne kadar düştüğünü gösterir | Projenin sadece laboratuvar verisinde değil, gürültülü gerçek uçuş koşullarında da çalıştığını ispatlar. | Sentetik gürültü parametrelerinin (varyans aralığı) gerçekçi seçilmesini gerektirir. | **Projenin En Vurucu Grafiği** |

---

## CV ve GitHub İçin Önerilen Proje Tanımı

* **Proje Başlığı:** *Biomimetic Odor Recognition for Search-and-Rescue UAVs via Drosophila Olfactory Circuit (FlyHash)*
* **CV Açıklaması:** *"Arama-kurtarma İHA'ları için düşük güç tüketimli ve gerçek zamanlı koku tespiti amacıyla meyve sineği koku alma devresini (FlyHash) modelleyen biyomimetik örüntü tanıma algoritması geliştirildi. Pervane kaynaklı sensör gürültüsü ve konsantrasyon dalgalanmaları altında uçucu organik bileşikler (VOC), klasik LSH ve makine öğrenmesi modellerine kıyasla daha düşük çıkarım gecikmesi ve bellek ayak iziyle sınıflandırıldı."*