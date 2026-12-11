# Akademik Gerçek İHA ve Çok Sensörlü Uçuş Veri Setleri (`datasets/`)

Bu klasörde, asenkron çok sensörlü EKF ve OOSM (Sıra Dışı Ölçüm) telafi yöntemlerini **gerçek donanım sensör ölçümleri ve milimetrik yer gerçeği (Ground Truth)** üzerinde çevrimiçi (*strictly online*) test etmek için indirilip kalibre edilen **4 koleksiyon / toplam 37 gerçek İHA uçuşu** ([manifest.json](file:///c:/Users/BURHAN/Desktop/uav-sensor-fusion-main/uav-sensor-fusion-main/datasets/manifest.json)) yer almaktadır.

---

## 1. İndirilen Resmi Koleksiyonlar ve Akademik Atıflar

### A. MMAUD — Multi-Modal Anti-UAV Dataset (`datasets/mmaud/`, 5 Drone Uçuşu)
- **Dosyalar:** `mmaud_m300.csv`, `mmaud_avata.csv`, `mmaud_mavic2.csv`, `mmaud_mavic3.csv`, `mmaud_pham4.csv`
- **Gerçek Sensör Verisi:** Gerçek **mmWave Radar nokta bulutu** (statik arkaplan bastırmalı küme merkezi → gerçek `RADAR` menzil + `RADAR_AZEL` açı ölçümleri) ve **Leica Nova MS60** yer gerçeği.
- **Kapsam / Hizalama:** `39.3 s – 66.6 s` arası uçuşlar, V1 rijit hizalama medyan hatası `0.31 m – 0.95 m`.
- **Konferans / DOI:** S. Yuan et al., *"MMAUD: A Comprehensive Multi-Modal Anti-UAV Dataset for Modern Miniature Drone Threats"*, **ICRA 2024**. DOI: `10.1109/ICRA57147.2024.10610126`

### B. Q-Drone UWB Benchmark Dataset (`datasets/qdrone/`, 13 Uçuş, 5 Ortam)
- **Dosyalar:** `qdrone_field_01..03.csv`, `qdrone_indoor_01..03.csv`, `qdrone_bridge_01..02.csv`, `qdrone_building_01..02.csv`, `qdrone_tunnel_01..03.csv`
- **Gerçek Sensör Verisi:** Gerçek **PulsON P440 Ultra-Wideband (UWB)** radyo menzil ölçümleri (4 sabit 3B ankor), gerçek **Barometre (`BARO`)** yükseklik ölçümleri ve **Leica MS60 / Trimble VX** yer gerçeği.
- **Kalibrasyon:** Çoklu-başlangıçlı `soft_l1` en küçük kareler ile ankor konum kalibrasyon medyan hatası açık/kapalı/köprü ortamlarda `0.03 m – 0.15 m`, bina/tünel NLOS ortamlarda `0.15 m – 0.94 m`.
- **Konferans / DOI:** Z. Arjmandi et al., *"Benchmark Dataset of Ultra-Wideband Radio Based UAV Positioning"*, **IEEE ITSC 2020**. DOI: `10.1109/ITSC45102.2020.9294689`

### C. NTU VIRAL Dataset (`datasets/ntu_viral/`, Tüm 18 Uçuş Sekansı)
- **Dosyalar:** `ntu_viral_eee_01..03.csv`, `nya_01..03.csv`, `rtp_01..03.csv`, `sbs_01..03.csv`, `spms_01..03.csv`, `tnp_01..03.csv` (`150.8 s – 577.3 s` tam uçuşlar).
- **Platform & GT:** DJI Matrice 600 Hexacopter, Leica Nova MS60 lazer izleyici yer gerçeği.
- **Dergi / DOI:** T.-M. Nguyen et al., **IJRR**, 2022. DOI: `10.1177/02783649211052312`

### D. EuRoC MAV Dataset (`datasets/euroc/`)
- **Dosya:** `euroc_v1_02_medium.csv` (`83.5 s`, 16.702 örnek)
- **Platform & GT:** AscTec Firefly MAV, 200 Hz Vicon hareket yakalama 3B konum + hız yer gerçeği.
- **Dergi / DOI:** M. Burri et al., **IJRR**, 2016. DOI: `10.1177/0278364915620033`

---

## 2. Veri Şemaları ve Koordinat Çerçevesi (3B NED)

Tüm kaynaklar **3B NED (North-East-Down)** çerçevesinde 1:1 gerçek metrik ölçekle yüklenir:
- **Standart Gerçek Sensör Paketi CSV (`mmaud/`, `qdrone/`):**
  `t_capture,sensor_type,sensor_id,z0,z1,sigma0,sigma1,anchor_x,anchor_y,anchor_z,gt_x,gt_y,gt_z,gt_vx,gt_vy,gt_vz`
- **Özel Dış CSV Desteği (`[ CSV YÜKLE ]`):**
  - **Yörünge CSV:** `t,x,y,z` *(opsiyonel: `vx,vy,vz,uav_x,uav_y,uav_z`)*
  - **Sensör Paketi CSV:** `t_capture,t_receive,sensor_type,z0,z1` *(opsiyonel: `anchor_x,anchor_y,anchor_z,uav_x,uav_y,uav_z,gt_x,gt_y,gt_z`)*

Veri setlerini baştan indirmek veya yeniden paketlemek için:
```powershell
py scripts/download_datasets.py
```
