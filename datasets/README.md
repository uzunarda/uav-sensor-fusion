# Akademik Gerçek İHA Uçuş Veri Setleri (`datasets/`)

Bu klasörde, OOSM (Sıra Dışı Ölçüm) ve çok sensörlü EKF füzyon algoritmalarını **gerçek dünyada uçmuş İHA'ların milimetrik yer gerçeği (Ground Truth)** verileri üzerinde canlı/anlık test etmek amacıyla indirilen, literatürde yaygın kabul görmüş resmi açık kaynak veri setleri yer almaktadır.

---

## 1. İndirilen Resmi Veri Setleri ve Akademik Atıflar

### A. NTU VIRAL (Visual-Inertial-Ranging-Lidar Dataset)
- **Dosyalar:**
  - `ntu_viral_eee_01.csv` (Açık alan dış mekan sekansı `eee_01`)
  - `ntu_viral_sbs_01.csv` (Açık alan dış mekan sekansı `sbs_01`)
  - `ntu_viral_spms_01.csv` (Geniş alan dış mekan sekansı `spms_01`)
- **Platform:** DJI Matrice 600 Hexacopter
- **Yer Gerçeği (GT):** Leica Nova MS60 TotalStation lazer izleyici (milimetre seviyesinde 3B konum doğruluğu)
- **Dergi / DOI:** T.-M. Nguyen, S. Yuan, M. Cao, Y. Lyu, T. H. Nguyen, L. Xie, *"NTU VIRAL: A Visual-Inertial-Ranging-Lidar Dataset, From an Aerial Vehicle Viewpoint"*, **The International Journal of Robotics Research (IJRR)**, 2022. DOI: `10.1177/02783649211052312`

### B. EuRoC MAV Dataset (`V1_02_medium`)
- **Dosya:** `euroc_v1_02_medium.csv`
- **Platform:** AscTec Firefly Mikro Hava Aracı (MAV)
- **Yer Gerçeği (GT):** 200 Hz Vicon hareket yakalama sistemi (3B konum + 3B hız vektörü)
- **Dergi / DOI:** M. Burri, J. Nikolic, P. Gohl, T. Schneider, J. Rehder, S. Omari, M. W. Achtelik, R. Siegwart, *"The EuRoC micro aerial vehicle datasets"*, **The International Journal of Robotics Research (IJRR)**, 2016. DOI: `10.1177/0278364915620033`

---

## 2. Koordinat Çerçevesi Dönüşümü ve Sensör İstasyonu Ölçeği

Resmi akademik veri setleri genellikle **ENU (East-North-Up)** yerel koordinat çerçevesinde ve orijin merkezli `(0, 0, 0)` kaydedilmiştir. Projemizin **3B NED (North-East-Down)** çerçevesiyle uyumluluk ve gerçek mesafe/hız ölçeğinin 1:1 korunması için:

$$x_{\text{NED}} = y_{\text{ENU}} - y_0 + N_{\text{offset}}, \quad y_{\text{NED}} = x_{\text{ENU}} - x_0 + E_{\text{offset}}, \quad z_{\text{NED}} = -(z_{\text{ENU}} - z_0) + D_{\text{offset}}$$

- **Gerçek Ölçek Korunumu:** Tüm yer değiştirmeler ve hızlar **1:1 gerçek metre** cinsinden korunur; yalnızca yer istasyonu/İHA sensör platformu `[0, 0, -2] m` noktasında iken hedefin başlangıç noktası `[+65, -45, -25] m` noktasına ötelenir (yaklaşık `82 m` yakın-orta Anti-UAV menzili; açısal Jacobian tekilliklerini önler).

---

## 3. Özel Dış CSV Formatı

Kendi özel uçuş kaydınızı veya MATLAB'dan dışa aktardığınız `.csv` dosyasını arayüzden `[ CSV YÜKLE ]` ile açabilirsiniz. Desteklenen sütun başlıkları:
- **Yörünge CSV:** `t,x,y,z` *(opsiyonel: `vx,vy,vz,uav_x,uav_y,uav_z`)*
- **Sensör Paketi CSV:** `t_capture,t_receive,sensor_type,z0,z1` *(opsiyonel: `gt_x,gt_y,gt_z,gt_vx,gt_vy,gt_vz,uav_x,uav_y,uav_z`)*
