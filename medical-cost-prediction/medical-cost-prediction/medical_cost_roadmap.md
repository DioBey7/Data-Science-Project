# Medical Cost Personal (`insurance.csv`) — Dengeli 2 Kişilik Proje Yol Haritası

Bu plan, **MS&E 226 (Lecture 1–4)**, **Stats 509 (Hypothesis Testing)**, **15.12.2026 ders notları (Chi-Square, F-Test, CI)**, **Z/t örnek PDF'leri** ve **`road_map.txt`** içeriğinin tamamını kapsayacak şekilde hazırlanmıştır.

İki kişinin **anlatım zorluğunu, teori yükünü ve kod miktarını eşit (7/10 vs 7/10)** tutmak için her iki tarafa da:
**1 kolay giriş bloğu + 1 hipotez testi bloğu + 1 ağır teori bloğu + 1 model ailesi** verilmiştir.

| Eksen | Kişi A (`01_part_a.ipynb`) | Kişi B (`02_part_b.ipynb`) |
| :--- | :--- | :--- |
| **Odak** | Ortalama/Varyans Testleri + OLS Cebiri + Klasik/Uzaklık Modelleri | Oran/Kategorik Testler + CV/Regülarizasyon + Ağaç/Boosting Modelleri |
| **Kolay Blok** | Veri tanıtımı, temizlik, IQR/boxplot, Baseline (Idea 1 & 2) | Görselleştirme, çarpıklık, korelasyon, feature engineering, 5 metrik |
| **İstatistik Bloğu** | Ortalama CI, Z-test, küçük $n$ t-test, 2-örneklem t-test, F-test | Oran CI, 1-oran Z-test, 2-oran Z-test, $\chi^2$ bağımsızlık & uyum iyiliği |
| **Ağır Teori Bloğu** | Normal denklem, collinearity, Hat matrisi ($H_{ii}$), $R^2$ ölçek değişmezliği, $\log(\text{charges})$, $C_p$/AIC/BIC + LOOCV kısayolu | Train-Validate-Test, 5-fold CV & $K$ seçimi, data leakage, 3 scaler kıyaslaması, Ridge ($L_2$) vs Lasso ($L_1$) ($\lambda$ eğrileri) |
| **Model Ailesi** | Linear, Gamma *(Poisson elendi)*, Bayesian Ridge, KNN, SVR | Ridge, Lasso, Decision Tree, Random Forest, Gradient/HistGradient Boosting |

---

## 0. GitHub Repo Yapısı ve Ortak Kurulum (İlk 15 Dakika)

Jupyter notebook'larda Git çakışması yaşamamak için **ikiniz aynı `.ipynb` dosyasına asla dokunmazsınız.**

```text
medical-cost-prediction/
├── data/
│   └── insurance.csv
├── src/
│   └── utils.py                  # Ortak temizlik, 80/20 split, KFold(5), 5 metrik, feature eng.
├── notebooks/
│   ├── 01_part_a.ipynb           # Kişi A: Ortalama/Varyans Testleri + OLS Cebiri + Modeller
│   ├── 02_part_b.ipynb           # Kişi B: Oran/Chi-Square Testleri + CV/Regülarizasyon + Modeller
│   └── 03_final_comparison.ipynb # Ortak: CSV birleştirme, residual plot, final sentez
├── results/
│   ├── part_a_tests.csv
│   ├── part_a_scores.csv
│   ├── part_b_tests.csv
│   └── part_b_scores.csv
├── medical_cost_roadmap.md
├── requirements.txt
├── .gitignore
└── README.md
```

### Ortak Kurulum Adımları (`src/utils.py` içine kilitlenecekler)
- [ ] `insurance.csv` dosyasını `data/` klasörüne ekle ve **1 tam duplicate satırı** temizleyerek temiz veri boyutunu **1337 satır** olarak sabitle.
- [ ] **80/20 Train-Test Split** ayrımını tek seferde yap (`random_state=42`):
  - **Train:** `1069` satır (tüm modelleme, `Pipeline` fit işlemleri, ölçeklendirme ve `k=5` CV **yalnızca burada** yapılacak).
  - **Test:** `268` satır (modeller için en sonda sadece 1 kez dokunulacak; hipotez testleri için "veriyi görmeden kur → ayrı veride test et" disipliniyle kullanılacak).
- [ ] Ortak `KFold(n_splits=5, shuffle=True, random_state=42)` nesnesini tanımla.
- [ ] Ortak **5 metrik fonksiyonunu** yaz: `SSE`, `MSE`, `RMSE`, `R²`, `MAPE`.
- [ ] Ortak **feature engineering** fonksiyonunu (`smoker_x_bmi`, `obese`, `age²`, `bmi²`) tanımla.
- [ ] **Gizlilik ve Git disiplini:** Repoyu private açıp birbirinizi collaborator ekleyin. Her oturum başında `git pull`, bitişinde `git commit && git push`.

---

## 1. Kişi A — Görev Listesi (`notebooks/01_part_a.ipynb`)

*Slogan: "Veriyi tanı, ortalama/varyans hipotezlerini test et, OLS'in matematiğini aç ve klasik/uzaklık temelli modelleri yarıştır."*

### A1. Veri Çerçevesi, EDA ve Baseline *(Kolay — Lecture 1 & 2)*
- [ ] **$X$ / $Y$ Matris Notasyonu:** Hedef `charges` ($Y$), özellikler ($X$), sürekli vs. kategorik sütun ayrımı.
- [ ] **Örneklem – Popülasyon ("Ada ve Okyanus"):** Veri setinin belirli bir ABD sigorta örneklemi olduğunu ve tüm popülasyona genelleme sınırını kısaca belirt.
- [ ] **Veri Kalitesi ve Tanımlayıcı İstatistikler:** Eksik değer kontrolü, aralık doğrulaması (`age`, `bmi`, `children`, `charges > 0`), `mean`, `median`, `mode`, `std`, `quantiles` tablosu.
- [ ] **IQR ve Box Plot:** `bmi` ve `charges` uç değerlerini incele. *(Not: Yüksek `charges` değerlerini silme; büyük kısmı sigara içen gerçek yüksek riskli profillerdir.)*
- [ ] **Baseline Tahminleri (Lecture 2 Idea 1 & 2):**
  - Idea 1: Sadece örneklem ortalaması ($\bar{Y}_{\text{train}}$) ile tahmin → `SSE`, `MSE`, `RMSE`.
  - Idea 2: `smoker` kırılımlı grup ortalamaları ve `bmi`/`age` binning ortalamaları → `RMSE` düşüşünü tablo olarak göster.

### A2. Ortalama ve Varyans Çıkarımı *(Orta — Stats 509, Z/t PDF, `15.12.2026.docx`)*
- [ ] **Güven Aralıkları (CI):** Genel `charges` ortalaması ve `smoker` kırılımı (`yes`/`no`) için **%90, %95 ve %99 CI** hesapla ve hata çubuklu (error bar) grafik çiz.
- [ ] **6 Adımlı Standart Test Şablonu** *(her testte uygula)*:
  1. $H_0$, $H_1$ ve kuyruk yönü (sol / sağ / çift kuyruk)
  2. Örneklem büyüklüğü ve varsayım kontrolü
  3. Anlamlılık düzeyi ($\alpha = 0.05$ veya $0.01$)
  4. Karar kuralı (kritik değer & $p$-değeri)
  5. Test istatistiği, tablo/kritik değer ve `scipy` ile $p$-değeri doğrulaması
  6. Bağlamsal sonuç (*"$H_0$ ispatlandı"* yerine **"$H_0$ reddedilemedi"** dili + Tip I / Tip II hata notu)
- [ ] **Çalıştırılacak Testler** *(Stats 509 kuralı gereği hipotezleri önceden yazıp temiz `test` setinde — 268 satır — test et veya keşifsel/doğrulayıcı ayrımını açıkça belirt)*:
  - **Tek Örneklem Z-Testi** (büyük örneklem, $n \ge 30$, $\sigma \approx s$): Ortalama `charges` benchmark testi (ör. $H_0: \mu = 13000$).
  - **Tek Örneklem t-Testi** (küçük örneklem gösterimi): Train içinden küçük alt örneklem (ör. $n = 20$), $df = n - 1$, Z vs t kritik değer farkı.
  - **İki Örneklem t-Testi:** `smoker=yes` vs `no` ve `male` vs `female` ortalama `charges` farkı (F-testi sonucuna göre Welch veya pooled varyans seçimi).
  - **F-Testi (Varyans Karşılaştırması):** `smoker=yes` vs `no` varyans oranı — hem çarpık **ham `charges`** hem daha simetrik **`log(charges)`** üzerinde yap; normallik varsayımına duyarlılığını raporla.

### A3. OLS Lineer Cebir, Model Skorları ve Log Dönüşümü *(Zor — Lecture 2 & 4)*
- [ ] **One-Hot Referans Kategori ve Normal Denklem:** `OneHotEncoder(drop='first')` ile kesişim teriminin (baseline kategori) ve katsayıların anlamını yorumla; $\hat{\beta} = (X^\top X)^{-1}X^\top Y$ formülünü doğrula.
- [ ] **Collinearity Kontrolü:** Kukla değişken tuzağı (`drop='first'` neden gerekli?) ve tasarım matrisi rank / VIF kontrolü.
- [ ] **Hat Matrisi ($H = X(X^\top X)^{-1}X^\top$):** $H_{ii}$ kaldıraç (leverage) değerlerini hesaplayıp en etkili/uç gözlemleri listele.
- [ ] **Ölçek Değimezliği Kanıtı:** Sayısal özellikleri Z-score standartlaştırdığında katsayıların değiştiğini ama **OLS $R^2$ skorunun birebir aynı kaldığını** göster.
- [ ] **$\log(\text{charges})$ Dönüşümlü OLS:** Katsayıların $e^{\hat{\beta}_j}$ yüzdesel yorumunu yaz. *(Önemli: CV/test `RMSE` ve `MAE` hesaplarken tahminleri `np.exp` ile orijinal dolar ölçeğine çevir!)*
- [ ] **Model Skorları ve LOOCV Kısayolu (Lecture 4):** OLS adaylarını **$C_p$, AIC, BIC** ile karşılaştır; Hat matrisiyle kapalı form **`Err_LOOCV`** değerini hesaplayıp 5-fold CV ile kıyasla.

### A4. Kişi A Modelleri (`Pipeline` + 5-fold CV → tek sefer final test)
- [ ] `LinearRegression` (ham, etkileşimli/polinom ve `log(charges)` varyantları)
- [ ] `GammaRegressor` (`log` link — `charges > 0` ve sağa çarpıklık gerekçesiyle dahil)
- [ ] *Elenen Model Notu:* **`Poisson Regression`** sayım verileri (0, 1, 2...) içindir; sürekli parasal `charges` hedefine uymadığı için elendiğini tek cümleyle yaz.
- [ ] `BayesianRidge`
- [ ] `KNeighborsRegressor` (`Pipeline` içinde ölçekli)
- [ ] `SVR` (`Pipeline` içinde ölçekli)

**Kişi A Çıktıları:** `results/part_a_tests.csv` ve `results/part_a_scores.csv`.

---

## 2. Kişi B — Görev Listesi (`notebooks/02_part_b.ipynb`)

*Slogan: "İlişkileri görselleştir, oran/kategori hipotezlerini test et, genelleme/regülarizasyon teorisini kur ve ağaç tabanlı modelleri yarıştır."*

### B1. Görselleştirme, Özellik Mühendisliği ve Çerçeve *(Kolay — Lecture 1, 2 & `road_map.txt`)*
- [ ] **Dağılım ve İlişki Grafikleri:** `charges` çarpıklığı (`raw` vs `log`), korelasyon/kovaryans matrisi ısı haritası (heatmap), kategorik değişken dağılımları ve **`smoker × bmi` eğim farkı** scatter grafiği.
- [ ] **Feature Engineering ve In-Sample $R^2$ Tuzağı:** Ortak özellikleri (`smoker_x_bmi`, `obese`, `age²`, `bmi²`) ekleyip eğitim $R^2$'sinin nasıl hep yükseldiğini, ancak gerçek seçimin out-of-sample CV ile yapılması gerektiğini göster.
- [ ] **Tahmin vs. Çıkarım vs. Nedensellik (Lecture 1):** Gözlemsel veride neden *"sigara içmek maliyeti artırıyor"* değil *"sigara içenlerde ortalama maliyet daha yüksek öngörülüyor"* dili kullanıldığını açıkla.
- [ ] **5 Metrik Rehberi:** `SSE`, `MSE`, `RMSE`, `R²`, `MAPE` tanımlarını yaz; `SSE`'nin veri sayısına bağımlı olduğunu ve `MAPE`'nin düşük maliyetli kayıtlarda yüzdesel hatayı şişirdiğini not düş.

### B2. Oran ve Kategorik Çıkarım *(Orta — Stats 509 & `15.12.2026.docx`)*
- [ ] **Oran Güven Aralıkları (CI):** Sigara içme oranı ve yüksek maliyet oranı (`charges > 15000`) için **%90, %95 ve %99 CI** hesapla ve görselleştir.
- [ ] **6 Adımlı Standart Test Şablonu** *(Kişi A ile aynı format: $H_0$/$H_1$, varsayım, $\alpha$, karar kuralı, test istatistiği/kritik değer/$p$-değeri, "$H_0$ reddedilemedi" dili + Tip I/II hata)*.
- [ ] **Çalıştırılacak Testler** *(temiz `test` setinde — 268 satır — koştur; en küçük beklenen frekans $\ge 5$ kontrolünü raporla)*:
  - **Tek Örneklem Oran Z-Testi:** Sigara içme oranı veya yüksek maliyetli poliçe (`charges > 15000`) oranı için eşik testi.
  - **İki Örneklem Oran Z-Testi:** Erkek vs kadın sigara içme oranı (veya sigara içen vs içmeyenlerde `charges > 15000` oranı).
  - **Ki-Kare ($\chi^2$) Bağımsızlık Testi:** `smoker × sex`, `smoker × region`, `sex × region` çapraz tabloları (gözlenen vs beklenen frekanslar, `df`, `stats.chi2.ppf` kritik değer ve $p$-değeri).
  - **Ki-Kare ($\chi^2$) Uyum İyiliği Testi:** `region` dağılımı uniform (%25'er) mu?

### B3. Genelleme, CV, Scaler Deneyi ve Regülarizasyon *(Zor — Lecture 3 & 4)*
- [ ] **Train-Validate-Test ve Kavram Ayrımı:** Neden ayrıca dokunulmamış bir test setine ihtiyaç duyulduğunu ve **öğrenme algoritması ($\mathcal{L}$) vs. eğitilmiş model ($\hat{f}$)** farkını özetle.
- [ ] **5-Fold CV ve $K$ Seçimi:** `K=3`, `K=5`, `K=10` denemeleri üzerinden $K$ büyüyüp küçüldüğünde sapma/varyans ve hesaplama süresinin nasıl değiştiğini yorumla.
- [ ] **Veri Sızıntısı (Data Leakage) Yasağı:** Tüm scaler ve dönüşümlerin `Pipeline` / `ColumnTransformer` içinde yalnızca ilgili eğitim fold'una fit edildiğini belgele.
- [ ] **3 Scaler Karşılaştırması** *(yalnızca ölçeklemeye duyarlı modellerde — `Ridge`, `Lasso` — çalıştır)*:
  - `StandardScaler` (Z-score)
  - `RobustScaler`
  - `MinMaxScaler`
  - *(Not: Ağaç tabanlı modeller ölçeklendirmeden etkilenmez.)*
- [ ] **Ridge ($L_2$) vs. Lasso ($L_1$) Analizi** *(öncesinde standartlaştırma zorunlu)*:
  - **CV Hatası vs. $\lambda$** eğrisi (optimum $\lambda$ seçimi).
  - **Katsayılar vs. $\log(\lambda)$** daralma yolu (regularization path) grafiği — Lasso'nun hangi özellikleri sıfıra çektiğini göster.

### B4. Kişi B Modelleri (`Pipeline` + 5-fold CV → tek sefer final test)
- [ ] `Ridge` (CV ile ayarlı $\lambda$)
- [ ] `Lasso` (CV ile ayarlı $\lambda$)
- [ ] `DecisionTreeRegressor`
- [ ] `RandomForestRegressor`
- [ ] `HistGradientBoostingRegressor` *(veya `GradientBoostingRegressor`)*
- [ ] *(Opsiyonel — yalnızca ana tablo bitip vakit kalırsa)* `AdaBoostRegressor`, `LightGBM`, `CatBoost`, erken durdurmalı küçük `MLPRegressor` (küçük tabular veride aşırı karmaşıklık kanıtı olarak).

**Kişi B Çıktıları:** `results/part_b_tests.csv` ve `results/part_b_scores.csv`.

---

## 3. Ortak Bitiş ve Final Sentez (`notebooks/03_final_comparison.ipynb`)

- [ ] **Birleşik Liderlik Tablosu:** `part_a_scores.csv` ve `part_b_scores.csv` dosyalarını birleştirip CV ve dokunulmamış **test `RMSE` / `R²` / `MAE` / `MAPE` / `SSE`** sıralamasını çıkar.
- [ ] **Birleşik İstatistik Tablosu:** `part_a_tests.csv` ve `part_b_tests.csv` sonuçlarını tek özet tabloda topla.
- [ ] **En İyi Model Hata Analizi:** Gerçek vs. tahmin scatter grafiği, artık (residual) dağılımı ve train vs. test skoru (overfitting/underfitting kontrolü).
- [ ] **3 Final Yorum:**
  1. *Tahmin:* Baseline'dan (Idea 1 & 2) en iyi modele RMSE yüzde kaç düştü?
  2. *Çıkarım:* Hipotez testleri ile regresyon katsayıları birbirini destekliyor mu?
  3. *Nedensellik Sınırı:* Gözlemsel veri kısıtı ve çalışmanın sınırlılıkları.
- [ ] **Temiz Çalıştırma:** Her 3 notebook için **Restart & Run All** kontrolünü yap.

---

## 4. Sunumda Puan Kurtaracak 5 Kırmızı Çizgi

1. **Veri sızıntısı sıfır:** Scaler, IQR eşiği veya model seçimi asla `%20` test setini görmeyecek.
2. **Dil disiplini:** Hiçbir yerde *"$H_0$ kabul edildi / ispatlandı"* yazmayın → **"$H_0$ reddedilemedi"**. Nedensellik yerine *"ilişkilidir / daha yüksek öngörülüyor"*.
3. **Log ölçeği hatası yapmayın:** `log(charges)` ile eğitilen modelin hata metriklerini `np.exp` ile orijinal dolar ölçeğine çevirmeden diğer modellerle kıyaslamayın.
4. **F-testi normallik uyarısı:** Ham `charges` sağa çarpık olduğu için F-testini hem ham hem `log(charges)` üzerinde raporlayıp normallik varsayımını not düşün.
5. **Soru işareti olan modeller:** `Poisson` elendi (sürekli hedef), `Gamma` dahil (pozitif sağa çarpık hedef), `MLPRegressor` yalnızca opsiyonel.