# Asynchronous Multi-Sensor Data Fusion & Extended Kalman Filter (EKF) Engine for UAV Target Tracking

Bu proje; İHA (UAV) ortamında hava hedeflerini yüksek doğrulukla takip etmek, durumsal farkındalık sağlamak ve sensör gecikmelerinden/zaman kaymalarından bağımsız çalışabilmek amacıyla **saf NumPy ve SciPy** kullanılarak sıfırdan geliştirilmiş bir **Asenkron Genişletilmiş Kalman Filtresi (EKF)** motoru ve **Canlı Taktik Komuta ve Radar GUI Konsolu**dur.

Hiçbir hazır filtreleme kütüphanesi (*FilterPy, PyKalman vb.*) kullanılmamış; tüm durum geçişleri, sürekli-zaman süreç gürültüsü kovaryans integralleri, doğrusal olmayan ölçüm fonksiyonları, analitik Jacobi matrisleri, Joseph-form kovaryans stabilizasyonu ve **Sıra Dışı Ölçüm (Out-Of-Sequence Measurement - OOSM) Rollback / Buffer-Replay mimarisi** matematiksel temelleriyle sıfırdan türetilmiştir.

---

## 1. Mimari ve Dizin Yapısı

```
uav-sensor-fusion/
├── AGENTS.md                  # Sistem mimarisi, matematiksel modeller ve AI ajan kuralları
├── SKILLS.md                  # Adım adım operasyonel geliştirme, test ve sensör ekleme yetenekleri
├── README.md                  # Proje ana dökümantasyonu ve performans kıyaslama tablosu
├── requirements.txt           # Bağımlılıklar (NumPy, SciPy, Matplotlib, PyQt6, PyQtGraph, PyOpenGL)
├── start.bat                  # Tek tıkla doğrudan Canlı Taktik Konsolu başlatan Windows betiği
├── start.ps1                  # Güvenli kodlamalı (BOM/ASCII uyumlu) PowerShell başlatıcı
├── .agents/skills/            # Antigravity ve modern ajanlar için otomatik yetenek paketi
│   └── uav-sensor-fusion/
│       └── SKILL.md
├── datasets/                 # 37 gerçek İHA uçuş veri seti (4 literatür koleksiyonu + manifest)
│   ├── README.md
│   ├── manifest.json         # 37 gerçek uçuşun sensör şeması ve kalibrasyon metadatası
│   ├── mmaud/                # MMAUD (5 drone: m300, avata, mavic2, mavic3, pham4 - mmWave Radar + Leica GT)
│   ├── qdrone/               # Q-Drone UWB (13 uçuş: field, bridge, building, tunnel, indoor - PulsON P440 + Baro)
│   ├── ntu_viral/            # NTU VIRAL (18 sekans: eee, nya, rtp, sbs, spms, tnp - Leica + IMU)
│   └── euroc/                # EuRoC MAV (V1_02_medium - Vicon + IMU)
├── scripts/
│   ├── download_datasets.py  # 4 koleksiyondan 37 gerçek uçuşu indirip kalibre eden CLI aracı
│   └── udp_dataset_sender.py # Gerçek zamanlı UDP (JSON) sensör paketi gönderici CLI aracı
├── src/
│   ├── __init__.py            # Paket dışa aktarımları
│   ├── dynamics.py           # 3B Kinematik & 6-DOF RK4 Manevra Modeli ve Yer Gerçeği Üreteci
│   ├── sensors.py            # Radar (10 Hz, CFAR opsiyonlu) ve Kamera/EO (30 Hz) Sensör Modelleri
│   ├── simulator.py          # heapq Tabanlı Asenkron Öncelik Olay Kuyruğu (t_receive sıralı)
│   ├── ekf.py                # Asenkron EKF Motoru (Mod C Rollback, Mod D Retrodiction, Mod E Predictor & Joseph Formu)
│   ├── metrics.py            # Literatür Başarı Metrikleri (RMSE, MAE, OSPA, NEES, NIS, IDF1, Track Continuity, Exec Time)
│   ├── dataset_loader.py     # NTU VIRAL / EuRoC MAV / Özel CSV yükleyici ve ENU->NED kalibrasyonu
│   ├── live_engine.py        # Çevrimiçi (Online) paket bazlı EKF motoru, UDP alıcı & OpenSky ADS-B akışı
│   ├── experiments.py        # Gerçek veri seti 5-mod benchmark, Monte Carlo (CSV/LaTeX) & Gecikme Stres Testi
│   ├── main.py               # 5 Modlu OOSM & Literatür Metrikleri Benchmark'ı (Mod A, B, C, D, E)
│   ├── sim3d/                # Three.js tabanlı 3B Taktik Simülasyon HTTP Köprüsü ve Arayüzü
│   └── gui/                  # Faz 2.5: Canlı Taktik Komuta ve Çok Sensörlü Füzyon Konsolu
│       ├── __init__.py
│       ├── app.py            # Ana QMainWindow Taktik Kokpit ve Çoklu Sekme Komuta Merkezi
│       ├── worker.py         # 60 FPS Çevrimiçi Akış / Simülasyon İşçisi ve Anlık Mod Değiştirici
│       ├── views/            # Ana Taktik Sekme Görünümleri
│       │   ├── live_radar_view.py   # Sekme 1: Canlı Radar, 3B Uzay Görünümü, Veri Akışı ve Telemetri
│       │   ├── benchmark_view.py    # Sekme 2: Mod A-E Karşılaştırma, Monte Carlo & Gecikme Stres Grafikleri
│       │   ├── test_runner_view.py  # Sekme 3: Dahili Birim/GUI Test Koşturucu ve Canlı Log Konsolu
│       │   └── config_view.py       # Sekme 4: Sensör Gecikmeleri ve Filtre Ayarları Konfigüratörü
│       └── widgets/          # Özel Taktik Arayüz Bileşenleri
│           ├── radar_display.py       # 2B PPI Scope Radar (Range Rings, Dinamik FOV, 2σ Elipsi)
│           ├── gl_display.py        # 3B OpenGL Koordinat Eksenleri, İrtifa İzdüşümü ve LOS Vektörü
│           ├── sensor_stream_panel.py # Canlı Sensör Paketi Akışı ve GT/Ham/EKF Karşılaştırması
│           ├── telemetry_panel.py     # HUD Dijital Sayaçlar (Hız, İrtifa, Hata) ve Flaş OOSM Rozeti
│           └── control_bar.py         # Oynat/Durdur, Veri Kaynağı Seçici, CSV Yükle, Hız & Mod Seçici
├── tests/
│   ├── __init__.py
│   ├── test_ekf.py           # Analitik Jacobian (Sonlu Farklar), OOSM Rollback ve Filtre Testleri
│   ├── test_datasets.py      # Gerçek Veri Seti ENU->NED Dönüşümü ve CSV Şema Testleri
│   ├── test_live_engine.py   # Çevrimiçi (Online) Akış, UDP Loopback ve WGS-84->NED Testleri
│   ├── test_experiments.py   # Gerçek Veri Benchmark, Monte Carlo ve Gecikme Stres Testleri
│   └── test_gui.py           # GUI Başlatma, Canlı Veri Akışı, Benchmark ve Offscreen Arayüz Testleri
└── results/
    ├── ekf_oosm_comparison.png        # 4 Panelli A-E Kıyaslama ve OOSM Dağılım Grafiği
    ├── ekf_fusion_results.png         # Yüksek Çözünürlüklü 300 DPI Füzyon Yörünge Grafiği
    ├── real_dataset_benchmark.png     # Gerçek İHA Veri Seti 5-Mod Çevrimiçi Benchmark Grafiği
    ├── collection_mmaud_benchmark.csv # MMAUD (N=5) Gerçek mmWave Radar Koleksiyon CSV Çıktısı
    ├── collection_mmaud_table.tex     # MMAUD LaTeX Booktabs Sonuç Tablosu
    ├── collection_qdrone_benchmark.csv# Q-Drone (N=13) Gerçek UWB+Baro Koleksiyon CSV Çıktısı
    ├── collection_qdrone_table.tex    # Q-Drone LaTeX Booktabs Sonuç Tablosu
    ├── monte_carlo_summary.csv        # N=20 Monte Carlo Ortalama ± Std Özeti
    ├── monte_carlo_table.tex          # Yayın Kalitesinde LaTeX Booktabs Tablosu
    ├── latency_stress_sweep.png       # 20-250 ms Gecikme Stres Testi (RMSE, OSPA, NEES, CPU) Grafiği
    └── latency_stress_sweep.csv       # 20-250 ms Gecikme Stres Testi Sayısal Sonuçları
```

---

## 2. Matematiksel Temeller ve Algoritmik Mimarisi

### A. Koordinat Sistemi ve Durum Vektörü
Tüm dinamikler ve filtre tahminleri **3B North-East-Down (NED)** referans koordinat çerçevesinde gerçekleştirilir:

$$\mathbf{x} = \begin{bmatrix} x & \dot{x} & y & \dot{y} & z & \dot{z} \end{bmatrix}^T \in \mathbb{R}^{6 \times 1}$$

- $x, \dot{x}$: Kuzey (North) ekseninde konum ($m$) ve hız ($m/s$)
- $y, \dot{y}$: Doğu (East) ekseninde konum ($m$) ve hız ($m/s$)
- $z, \dot{z}$: Aşağı (Down) ekseninde konum ($m$) ve düşey hız ($m/s$, NED kuralı: aşağıya doğru pozitif)
- *Görselleştirme İrtifası (Altitude):* $-z$ değeridir.

### B. Sürekli Beyaz Gürültülü İvme Modeli (CWNA Dynamics)
Durum geçiş matrisi $\mathbf{F}(\Delta t)$ ve ayrık süreç gürültüsü kovaryansı $\mathbf{Q}(\Delta t)$, $q_c$ sürekli ivme spektral yoğunluğunun integraliyle 3 eksen için blok-diyagonal olarak kurulur:

$$\mathbf{F}_{1D}(\Delta t) = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}, \quad \mathbf{Q}_{1D}(\Delta t) = q_c \begin{bmatrix} \frac{\Delta t^3}{3} & \frac{\Delta t^2}{2} \\ \frac{\Delta t^2}{2} & \Delta t \end{bmatrix}$$

$$\mathbf{F}(\Delta t) = \text{blkdiag}(\mathbf{F}_{1D}, \mathbf{F}_{1D}, \mathbf{F}_{1D}), \quad \mathbf{Q}(\Delta t) = \text{blkdiag}(\mathbf{Q}_{1D}, \mathbf{Q}_{1D}, \mathbf{Q}_{1D})$$

### C. Doğrusal Olmayan Ölçüm Modelleri ve Analitik Jacobiler

Sensörler İHA'ya göre bağıl hedef konumunu ($\Delta x = x - x_{uav}$, $\Delta y = y - y_{uav}$, $\Delta z = z - z_{uav}$) gözlemler:

#### 1. Radar Sensörü (10 Hz, Menzil / Range)

Mesafe ölçüm fonksiyonu ($r$ Öklid menzili):

$$h_{radar}(\mathbf{x}) = r = \sqrt{\Delta x^2 + \Delta y^2 + \Delta z^2}$$

Analitik Jacobi matrisi ($\mathbf{H}_{radar} \in \mathbb{R}^{1 \times 6}$):

$$\mathbf{H}_{radar} = \begin{bmatrix} \frac{\Delta x}{r} & 0 & \frac{\Delta y}{r} & 0 & \frac{\Delta z}{r} & 0 \end{bmatrix}$$

#### 2. Kamera / EO Sensörü (30 Hz, Azimut & Elevasyon)

Yatay menzil $\rho = \sqrt{\Delta x^2 + \Delta y^2}$ olmak üzere açısal ölçüm fonksiyonu:

$$h_{cam}(\mathbf{x}) = \begin{bmatrix} \psi \\ \lambda \end{bmatrix} = \begin{bmatrix} \text{atan2}(\Delta y, \Delta x) \\ \text{atan2}(-\Delta z, \rho) \end{bmatrix}$$

Analitik Jacobi matrisi ($\mathbf{H}_{cam} \in \mathbb{R}^{2 \times 6}$):

$$\mathbf{H}_{cam} = \begin{bmatrix} -\frac{\Delta y}{\rho^2} & 0 & \frac{\Delta x}{\rho^2} & 0 & 0 & 0 \\ \frac{\Delta x \Delta z}{r^2 \rho} & 0 & \frac{\Delta y \Delta z}{r^2 \rho} & 0 & -\frac{\rho}{r^2} & 0 \end{bmatrix}$$

*Açı Sarmalama (Angle Unwrapping):* Azimut kalıntısı $\tilde{y}_\psi = z_\psi - \hat{\psi}$ açısı $-\pi$ ile $+\pi$ aralığına sarılır:

$$\tilde{y}_\psi = (\tilde{y}_\psi + \pi) \pmod{2\pi} - \pi$$

### D. Joseph-Formu Kovaryans Güncellemesi

Filtrenin sayısal yuvarlama hatalarından dolayı kovaryans matrisinin simetrisini veya pozitif yarı-tanımlılığını kaybetmesini önlemek için standart güncelleme yerine **Joseph Formu** uygulanır:

$$\mathbf{P}_k = (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k) \mathbf{P}_{k|k-1} (\mathbf{I} - \mathbf{K}_k \mathbf{H}_k)^T + \mathbf{K}_k \mathbf{R}_k \mathbf{K}_k^T$$

Ayrıca her adımdan sonra simetri zorlanır: $\mathbf{P} = \frac{1}{2}(\mathbf{P} + \mathbf{P}^T)$.

### E. Asenkron Öncelik Kuyruğu ve Çoklu OOSM Telafi Algoritmaları
- **Asenkron Kuyruk (`simulator.py`):** Sensörler bağımsız frekanslara (10 Hz vs 30 Hz), iletim gecikmelerine ($\tau$) ve donanım jitter'ına sahiptir. Olaylar işlemciye varış anına ($t_{receive} = t_{capture} + \tau + \epsilon$) göre `heapq` ile sıralanır.
- **Sıra Dışı Ölçüm (OOSM):** Kamera işlem süresi radardan uzun olduğunda $t_{capture} < t_{filter}$ durumu oluşur.
- **Mod C — Rollback / Buffer-Replay (Makale 2: Retrodiction/Rollback):** Filtre geçmişe ait bir `FilterSnapshot` dairesel tamponu tutar. Sıra dışı ölçüm algılandığında en yakın geçmiş duruma geri sarılır (`rollback`), gecikmiş ölçüm araya eklenir ve güncel zamana kadar tüm ara adımlar yeniden koşturulur (`replay`).
- **Mod D — 1-Adımlı Retrodiction / Modifiye Kalman (Makale 3: Delay-Compensated Modified EKF):** Tamponu yeniden oynatmadan ($O(1)$ karmaşıklık), durum geri geçiş matrisi $\mathbf{F}(-\delta)$ ile geçmiş durumu $\hat{\mathbf{x}}_{d|k} = \mathbf{F}(-\delta)\hat{\mathbf{x}}_{k|k}$ kestirir ve gözlem gecikmesini doğrudan gözlem matrisine ($\mathbf{H}_{eff} = \mathbf{H}_d \mathbf{F}(-\delta)$) katarak güncel durumu tek adımda günceller.
- **Mod E — Kalman Predictor / Ölçümü İleri Taşıma (Makale 4: Forward Measurement Extrapolation):** Gecikmeli sensör ölçümü $\mathbf{z}(t_d)$'yi kinematik hız kestirimiyle güncel filtre zamanına ileri taşır ($\mathbf{z}_{extrap}(t_k) = \mathbf{z}(t_d) + \mathbf{H}_k \Delta \hat{\mathbf{x}}(\delta)$) ve ekstrapolasyon belirsizliğini $\mathbf{R}_{extrap}$ kovaryansına ekleyerek standart EKF güncellemesi uygular.

---

## 3. Canlı Taktik Komuta ve Radar Konsolu (GUI - 4 Ana Sekme)

Modern askeri durumsal farkındalık konsolu görünümünde, **PyQt6** ve **PyQtGraph** kullanılarak 60 FPS pürüzsüz donanım hızlandırmalı arayüz sunar:

### 🎯 Sekme 1: Canlı Taktik Radar & 3B Uzay Görünümü (`live_radar_view.py`)
- **2B PPI Scope Radar (Sol Geniş Panel):**
  - Merkezde İHA platform ikonu.
  - $500\text{ m}, 1000\text{ m}, 1500\text{ m}$ menzil halkaları ve azimut ızgarası.
  - Hedefe kilitlenen dinamik kamera görüş açısı (FOV konisi).
  - Katmanlar: 🔴 Ham gürültülü ölçümler, 🔵 Yer Gerçeği (Ground Truth), 🟢 EKF Füzyon kestirimi, 🟡 $2\sigma$ Belirsizlik Kovaryans Elipsi.
- **3B OpenGL Uzay Görünümü (Sağ Üst Panel):**
  - **3B Koordinat Eksenleri:** 🔴 +Y Kuzey (1800m), 🔵 +X Doğu (1800m), 🟢 +Z İrtifa (900m) eksen çizgileri ve mesafe çentikleri.
  - **Hedef İrtifa İzdüşüm Çizgisi (Altitude Drop Line):** Hedefin 3B noktasından zemin ızgarasına ($Z=0$) inen dikey kılavuz çizgisi ve zemin izdüşüm ayak izi.
  - İHA ile hedef arasındaki dinamik 3B yaklaşma vektörü (LOS Vector).
  - Kompakt, 26px yüksekliğinde tek satırlı şık HUD lejantı.
- **HUD Dijital Telemetri Paneli (Sağ Alt Panel):**
  - Ferah 9 dijital sayaç: Toplam Hız $\|\hat{\mathbf{V}}\|$, Eksenel Hızlar ($V_x, V_y, V_z$), Hedef İrtifası, Bağıl Menzil, Anlık 3B Konum/Hız Hatası ve Son Sensör Bilgisi.
  - **OOSM Flaş Rozeti:** Sıra dışı ölçüm işlendiğinde 150 ms yanan parlak amber rozet.
- **Oynatma ve Mod Kontrol Çubuğu (En Alt):**
  - Oynat, Duraklat, Sıfırla butonları; `0.5x`, `1.0x`, `2.0x`, `Azami` hız çarpanları.
  - Kesintisiz mod değiştirici: `Mod A (İdeal)`, `Mod B (Naive)`, `Mod C (Rollback/OOSM Destekli)`.
  - Zaman kaydırıcı (Timeline Scrubbing) ile 0.0s - 20.0s arasında anında zıplama.

### 📊 Sekme 2: Aşama 2 Analitik Kıyaslama Benchmark'ı (`benchmark_view.py`)
- Tek tıkla arka plan iş parçacığında (`QThread`) Mod A, Mod B ve Mod C simülasyonunu koşturma.
- Kapsamlı RMSE metrik kıyaslama tablosu (Kuzey, Doğu, İrtifa, Toplam Hız ve OOSM sayıları).
- Anlık etkileşimli hata ve OOSM gecikme dağılım grafikleri.

### 🧪 Sekme 3: Sistem Tanılama ve Test Koşturucu (`test_runner_view.py`)
- GUI içinden tek tıkla birim ve analitik Jacobian testlerini koşturma.
- Yeşil/Kırmızı durum rozetleri, çalışma süreleri ve renkli terminal log akışı.

### ⚙️ Sekme 4: Sensör Gecikmeleri ve Filtre Konfigüratörü (`config_view.py`)
- Radar ve Kamera frekansları, ortalama gecikme süreleri ($\tau$), jitter ve saat kaymalarını anlık özelleştirme.
- EKF süreç gürültüsü yoğunluğu ($q_c$) kalibrasyonu ve tek tıkla simülasyonu yeniden başlatma.

---

## 4. Çoklu OOSM Yöntemleri ve Literatür Başarı Metrikleri Benchmark Sonuçları

Aşağıdaki metrikler 20 saniyelik hedef uçuş senaryosunda $10\text{ Hz}$ Radar ve $30\text{ Hz}$ Kamera verileriyle 5 farklı mimari (`Mod A - Mod E`) için elde edilmiştir:

| Metrik / Parametre | Mod A (İdeal) | Mod B (Naive) | Mod C (Rollback) | Mod D (Mod-EKF) | Mod E (Predictor) |
|---|---|---|---|---|---|
| **Kalıcı Durum 3B Konum RMSE** | **1.954 m** | **3.464 m** | **2.681 m** | **2.681 m** | **2.712 m** |
| - Eksen X (Kuzey) RMSE | 1.304 m | 1.870 m | 1.474 m | 1.474 m | 1.487 m |
| - Eksen Y (Doğu) RMSE | 0.971 m | 2.381 m | 1.498 m | 1.498 m | 1.541 m |
| - Eksen Z (İrtifa) RMSE | 1.085 m | 1.684 m | 1.664 m | 1.665 m | 1.664 m |
| **Toplam 3B Konum RMSE** | 3.119 m | 4.241 m | 3.572 m | 3.571 m | 3.599 m |
| **Kalıcı Durum 3B Konum MAE** | 1.827 m | 3.322 m | 2.443 m | 2.443 m | 2.479 m |
| **Kalıcı Durum OSPA Skoru** | **1.827 m** | **3.476 m** | **2.443 m** | **2.443 m** | **2.479 m** |
| **Kalıcı Durum 3B Hız RMSE** | 0.918 m/s | 1.111 m/s | 1.108 m/s | 1.107 m/s | 1.110 m/s |
| **Filtre Tutarlılığı NEES (İdeal ~6.0)** | 1.99 | 10.41 (Tutarsız) | **4.75** | **4.74** | **4.97** |
| **Yenilik Tutarlılığı NIS** | 1.74 | 1.75 | 1.64 | 1.74 | 1.75 |
| **İz Sürekliliği (Track Cont. %)** | %100.0 | %90.3 | **%94.9** | **%94.9** | **%94.7** |
| **Kimlik Koruma IDF1 Skoru** | 1.000 | 0.903 | **0.949** | **0.949** | **0.947** |
| **İşlenen OOSM Olay Sayısı** | 0 (0ms) | 0 (Telafisiz) | **127 Olay** | **127 Olay** | **127 Olay** |
| **Döngü Süresi (us/pkt)** | 47.6 us | 50.3 us | 53.1 us | **47.8 us** | **48.2 us** |
| **Mod B (Naive)'ye Göre İyileşme** | - | Referans | **%22.6** | **%22.6** | **%21.7** |

### 4.1. Gerçek İHA Veri Setleri (NTU VIRAL & EuRoC MAV), Monte Carlo (N=20) ve Gecikme Stres Testi Sonuçları

Tüm gerçek veri testleri `OnlineMultiModeFusionEngine` üzerinden paket bazlı çevrimiçi (*strictly online, `t_receive` sırasıyla*) koşturulmuştur:

- **Tekil Çevrimiçi Benchmark:**
  - **NTU VIRAL `spms_01` (DJI M600 Pro, Geniş Alan):** Mod B = `0.184 m` -> Mod C = `0.134 m` (**+%27.4 iyileşme**), Mod D = `0.133 m`, Mod E = `0.134 m`
  - **EuRoC MAV `V1_02_medium` (AscTec Firefly, Vicon):** Mod B = `0.125 m` -> Mod C = `0.117 m` (**+%6.7 iyileşme**), Mod D = `0.117 m`, Mod E = `0.117 m`

#### NTU VIRAL `spms_01` — Monte Carlo (N=20, Kararlı Hal / Steady-State, Mean ± Std)

| Mod | Pos RMSE (m) | Vel RMSE (m/s) | OSPA (m) | NEES | IDF1 | CPU (`us/pkt`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mod A (İdeal)** | `0.143 ± 0.004` | `0.466 ± 0.013` | `0.130 ± 0.004` | `3.88 ± 0.21` | `1.000 ± 0.001` | `168.5 ± 19.5` |
| **Mod B (Naive)** | `0.184 ± 0.008` | `0.471 ± 0.017` | `0.404 ± 0.139` | `8.50 ± 0.60` | `0.962 ± 0.011` | `165.7 ± 21.8` |
| **Mod C (Rollback)** | `0.139 ± 0.008` | `0.457 ± 0.017` | `0.127 ± 0.007` | `3.70 ± 0.32` | `1.000 ± 0.001` | `227.4 ± 22.5` |
| **Mod D (Retrodiction)** | `0.139 ± 0.008` | `0.456 ± 0.017` | `0.127 ± 0.007` | `3.65 ± 0.31` | `1.000 ± 0.001` | `162.3 ± 18.0` |
| **Mod E (Predictor)** | `0.139 ± 0.008` | `0.458 ± 0.016` | `0.126 ± 0.007` | `3.78 ± 0.32` | `0.999 ± 0.001` | `159.0 ± 17.2` |

#### Gecikme Stres Testi (`NTU VIRAL spms_01`, `20 ms -> 250 ms` — `results/latency_stress_sweep.csv`)

| Gecikme | Mod B RMSE / OSPA / IDF1 | Mod C (Rollback) RMSE / OSPA / CPU | Mod D (Retrodiction) RMSE / OSPA / CPU | Mod E (Predictor) RMSE / OSPA / CPU |
| :---: | :---: | :---: | :---: | :---: |
| **20 ms** | `0.1529 m` / `0.1786 m` / `0.9941` | `0.1389 m` / `0.1256 m` / `227.57 us` | `0.1389 m` / `0.1256 m` / `209.94 us` | `0.1389 m` / `0.1256 m` / `206.61 us` |
| **100 ms** | `0.3150 m` / `6.4816 m` / `0.3330` | `0.1473 m` / `0.1333 m` / `391.38 us` | `0.1471 m` / `0.1332 m` / `206.56 us` | `0.1502 m` / `0.1731 m` / `197.65 us` |
| **250 ms** | `0.7178 m` / `10.4840 m` / `0.0196` | **`0.1848 m`** / `0.1673 m` / `445.00 us` | `0.1946 m` / `0.1764 m` / `171.89 us` | `0.2475 m` / `0.6750 m` / **`155.03 us`** |

*(OOSM'siz Mod B, 250 ms gecikmede `NEES = 182.892` ve `IDF1 = 0.0196` ile izi kaybederken; Mod C ve Mod D `IDF1 = 1.0000` ile hedefi kilitlemeye devam etmektedir.)*

### 4.2. Çoklu Koleksiyon Gerçek Donanım Sonuçları (MMAUD & Q-Drone)

Doğrudan donanım sensör paketleri içeren iki uluslararası İHA veri seti koleksiyonu (`REAL_SENSOR_PACKETS`) tam koleksiyon bazında test edilmiş ve çıktılar [collection_mmaud_benchmark.csv](results/collection_mmaud_benchmark.csv) ile [collection_qdrone_benchmark.csv](results/collection_qdrone_benchmark.csv) dosyalarına kaydedilmiştir:

- **MMAUD Koleksiyonu ($N=5$ uçuş — Yuan vd., ICRA 2024, DOI: `10.1109/ICRA57147.2024.10610126`, Gerçek mmWave Radar + Leica GT, tam uçuş):**
  - `mmaud_m300` (`532` paket, `265` OOSM): Mod B `1.301 m` → Mod C `1.284 m` (`+1.29%`), OSPA `3.126 → 2.855 m`, IDF1 `0.825 → 0.853`
  - `mmaud_avata` (`700` paket, `348` OOSM): Mod B `0.545 m` → Mod C `0.532 m` (`+2.34%`) / Mod D `0.530 m`, OSPA `4.657 → 2.955 m`, IDF1 `0.689 → 0.772`
  - `mmaud_mavic2` (`974` paket, `480` OOSM): Mod B `1.680 m` → Mod C `1.664 m` (`+0.93%`), OSPA `3.879 → 3.535 m`, IDF1 `0.775 → 0.800`
  - `mmaud_mavic3` (`588` paket, `291` OOSM): Mod B `1.673 m` → Mod C `1.678 m` / Mod E `1.673 m`, OSPA `4.132 → 3.863 m`, IDF1 `0.682 → 0.714`
  - `mmaud_pham4` (`548` paket, `273` OOSM): Mod B `1.291 m` → Mod C `1.272 m` (`+1.47%`), OSPA `3.198 → 2.890 m`, IDF1 `0.779 → 0.839`
  - **Koleksiyon Ortalaması $\pm$ Std ($N=5$):** Mod A `$1.270 \pm 0.411$ m` | Mod B `$1.298 \pm 0.413$ m` | Mod C `$1.286 \pm 0.416$ m` (`+0.9%`) | Mod D `$1.301 \pm 0.431$ m`

- **Q-Drone UWB Koleksiyonu ($N=13$ uçuş — Arjmandi vd., IEEE ITSC 2020, DOI: `10.1109/ITSC45102.2020.9294689`, PulsON P440 UWB + Barometre + Leica/Trimble GT, ilk `60.0 s`):**
  - Açık Alan (`qdrone_field_01..03`): `field_01` Mod B `0.594 m` → Mod C `0.558 m` (`+6.0%`); `field_02` Mod B `0.384 m` → Mod C `0.344 m` (`+10.3%`, OSPA `5.098 → 4.101 m`, IDF1 `0.615 → 0.698`)
  - Köprü (`qdrone_bridge_01..02`): `bridge_02` Mod B `0.548 m` → Mod C `0.536 m` (`+2.2%`)
  - Kapalı Alan (`qdrone_indoor_01..03`): `indoor_01` Mod B `1.009 m` → Mod C `0.674 m` (`+33.2%`); `indoor_03` `0.204 m` (`IDF1 = 1.000`)
  - Zorlu Çok Yollu / NLOS (`qdrone_tunnel_01..03`: `1.227–2.448 m`; `qdrone_building_01..02`: yoğun beton duvar NLOS `14.554–15.519 m`, Mod D `14.376–15.083 m`)
  - **Koleksiyon Ortalaması $\pm$ Std ($N=13$):** Mod A `$3.240 \pm 5.080$ m` | Mod B `$3.263 \pm 5.024$ m` | Mod C `$3.240 \pm 5.083$ m` (`+0.7%`) | Mod D `$3.233 \pm 4.956$ m`

---

## 5. Kurulum ve Çalıştırma Talimatları

### Bağımlılıkların Kurulumu:
```bash
pip install -r requirements.txt
```

### Tek Tıkla Doğrudan Başlatıcı:
- **Windows Gezgini'nden Çift Tıklayarak:**
  ```cmd
  start.bat
  ```
  *(Hiçbir seçim ekranı beklemeden bağımlılıkları denetler ve doğrudan PyQt6 Taktik Konsolunu açar).*
- **PowerShell ile Doğrudan Başlatma:**
  ```powershell
  .\start.ps1
  ```
  *(İsteğe bağlı terminal parametreleri: `.\start.ps1 -Mode gui`, `.\start.ps1 -Mode bench`, `.\start.ps1 -Mode test`)*

### Doğrudan Python ile Çalıştırma:
- **Canlı Taktik Komuta ve Radar Konsolunu Başlatma (Gerçek Veri, Canlı UDP, OpenSky & 6-DOF Sim):**
  ```bash
  py -m src.gui.app
  ```
- **4 Literatür Koleksiyonundan 37 Gerçek İHA Uçuşunu İndirme ve Kalibre Etme:**
  ```bash
  py scripts/download_datasets.py
  ```
- **Gerçek İHA Veri Seti Benchmark, Monte Carlo (N=20) ve Gecikme Stres Testini Üretme:**
  ```bash
  py src/experiments.py --dataset qdrone_field_01 --mode all --mc-runs 20 --duration 60
  py src/experiments.py --collection mmaud --duration 0
  py src/experiments.py --collection qdrone --duration 60
  ```
- **Gerçek Zamanlı UDP Sensör Paketi Gönderici (GUI "CANLI UDP :5005" Modu İçin):**
  ```bash
  py scripts/udp_dataset_sender.py --dataset datasets/qdrone/qdrone_field_01.csv --port 5005 --speed 1.0 --duration 60.0
  ```
- **Sentetik 5-Modlu Kıyaslama Benchmark'ını ve Grafikleri Üretme:**
  ```bash
  py src/main.py
  ```
- **Tüm Birim ve GUI Testlerini Koşturma:**
  ```bash
  py -m unittest discover tests -v
  ```

---

## 6. AI Ajanları ve İşbirlikçi Geliştirme Standartları

Bu proje, insan mühendislerin yanı sıra yapay zeka ajanlarıyla (Antigravity, Cursor, Windsurf, Claude Code, GitHub Copilot) kusursuz işbirliği yapabilecek şekilde yapılandırılmıştır:

- **[AGENTS.md](file:///c:/Users/Arda/Desktop/uav-sensor-fusion/AGENTS.md):** Sistemin matematiksel değişmezleri (NED çerçevesi, float64 hassasiyeti, Joseph formu, dış kütüphane yasağı) ve ajan kuralları.
- **[SKILLS.md](file:///c:/Users/Arda/Desktop/uav-sensor-fusion/SKILLS.md):** Test çalıştırma, benchmark koşturma, yeni sensör ekleme ve filtre kalibrasyonu operasyonel runbook'ları.
- **[.agents/skills/uav-sensor-fusion/SKILL.md](file:///c:/Users/Arda/Desktop/uav-sensor-fusion/.agents/skills/uav-sensor-fusion/SKILL.md):** Antigravity ajan motoru için yerel keşif ve otomatik yetenek tanımlaması.
