# GaitRec ile Yürüme Bozukluğu Sınıflandırması — YSA F26 Dönem Ödevi

Yer tepki kuvveti (GRF) sinyallerinden 5 sınıflı yürüme bozukluğu sınıflandırması
(Sağlıklı, Kalça, Diz, Ayak bileği, Kalkaneus). 5 klasik makine öğrenmesi modeli ve
1 yapay sinir ağı (MLP), **kişi bazlı ve veri sızıntısı olmayan** bir protokolle
karşılaştırılır. Ek olarak, modellerin patolojiyi mi yoksa ölçüm koşulları ve demografi
gibi kısayolları mı öğrendiği altı deneyle (A–F) denetlenir.

## Veri seti
GaitRec — Horsak vd., *Scientific Data* 7, 143 (2020).
İndirme: https://doi.org/10.6084/m9.figshare.c.4788012

CSV dosyaları `data/raw/` klasörüne konur. Gereken dosyalar:
- `GRF_metadata.csv`
- `GRF_{F_V,F_AP,F_ML,COP_AP,COP_ML}_PRO_{left,right}.csv` (10 dosya)

## Kurulum
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt  # sabit sürümler: aynı tohum -> aynı bölme -> aynı sonuçlar
```

## Çalıştırma
**Notebook ile:**
- `notebooks/GaitRec_Local.ipynb` — yerel çalıştırma (veri `data/raw` içinde). Kayıtlı çıktılar, raporlanan sonuçları içerir.
- `notebooks/GaitRec_Colab.ipynb` — Google Colab sürümü (kodu kendisi yazar, veriyi figshare'den veya Drive'dan alır).

Her ikisi de sırasıyla sızıntı testlerini, ana deneyleri, kısayol denetimini ve şekilleri çalıştırır.

**Komut satırından:**
```bash
pytest -q                          # sızıntı testleri
python scripts/run_all.py          # ana deneyler: 6 model, ANN denemeleri, sızıntı deneyi
python scripts/run_shortcut.py     # kısayol denetimi (A–F)
python -m src.paper_figures --lang en   # şekiller (--lang tr: Türkçe etiketler)

# Kodu sentetik veriyle test etmek için (sonuçların bilimsel anlamı yoktur):
python scripts/make_synthetic_data.py --out data/synthetic
python scripts/run_all.py --data data/synthetic --quick
```

## Proje yapısı
```
src/config.py           Tüm ayarlar (filtreler, seed, dpi ...)
src/data_loading.py     CSV okuma + 10 dosyayı birleştirme
src/cohort.py           Kohort seçimi + karıştırıcı faktör kontrolü
src/features.py         Kişi seviyesi öznitelikler (+ deneme seviyesi, sızıntı deneyi için)
src/split.py            Kişi bazlı train/test bölmesi + sızıntı kontrolü
src/models.py           6 model + aynı ön işleme Pipeline'ı
src/evaluate.py         GridSearchCV, metrikler, bootstrap GA, permutation importance, sızıntı deneyi
src/ann_experiments.py  32 MLP konfigürasyonu
src/shortcut.py         Kısayol / karıştırıcı denetimi (deneyler A–F)
src/plots.py, src/plots_shortcut.py, src/paper_figures.py   Şekiller (600 dpi)
scripts/run_all.py      Ana deneyleri sırayla çalıştırır
scripts/run_shortcut.py Kısayol denetimini çalıştırır
tests/test_leakage.py   Sızıntı testleri
outputs/                Tablolar (CSV) ve şekiller (PNG 600 dpi + PDF)
```

## Sızıntı önlemleri (özet)
1. Kişi başına tek seans (ilk ölçüm), hız ve ayakkabı sabit; filtreden sonraki dağılım tabloyla gösterilir.
2. Kişi başına tek satır (denemelerin ortalaması); `assert groups.is_unique` ile kontrol.
3. `StratifiedGroupKFold` ile kişi bazlı bölme + `assert` ile kontrol.
4. Imputer + scaler Pipeline içinde; GridSearchCV her katmanda yalnızca train ile fit eder.
5. En iyi model CV skoruna göre seçilir; test seti bir kez kullanılır.

## Kısayol ve karıştırıcı denetimi (A–F)
| Deney | Ne ölçer | Çıktı |
|---|---|---|
| A | Filtreleri geri ekleyince (C0→C3) başarı nasıl değişir; karışık kohortla eğitilen model **temiz** test kişilerinde ne yapar | table8, table8b, fig11, fig11b |
| B | GRF olmadan, yalnız demografiyle sınıflandırma (5 ve 4 sınıf) | table9, fig12 |
| C | GRF'den cinsiyet, ayakkabı ve yaş tahmin edilebiliyor mu | table10 |
| D | Kadın / genç hastalar daha sık "sağlıklı" mı sınıflanıyor | table11, table11b, fig13 |
| E | Yaş-cinsiyet-kütle eşleştirmeli sağlıklı – hasta ayrımı | table12, table12b, fig14 |
| F | Deneme / seans / kişi bazlı bölme (3 kademeli sızıntı) | table13, fig15 |

İlk çalıştırmada tüm seanslar okunup `data/processed/session_table.pkl` önbelleğe yazılır.
Denetim deneylerinde hiperparametreler, ana deneyde train-içi CV ile seçilen değerlere sabitlenmiştir (table3).

## Yapay zekâ kullanım beyanı
Bu projede deney tasarımı, kod taslağı ve gözden geçirme aşamalarında bir yapay zekâ asistanından
(Claude, Anthropic) yararlanılmıştır. Kodun tamamı öğrenci tarafından okunmuş, sabit kütüphane
sürümleriyle çalıştırılmış ve kontrol edilmiştir; sonuçlar gerçek veri üzerinde öğrenci tarafından üretilmiştir.
