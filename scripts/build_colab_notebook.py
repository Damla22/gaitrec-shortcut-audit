"""Colab notebook'unu (GaitRec_Colab.ipynb) proje dosyalarından üretir. nbformat gerektirmez."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = "numpy==2.5.3 pandas==3.0.5 scikit-learn==1.9.1 scipy==1.18.1 matplotlib==3.11.2"

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md("""
# GaitRec — Yürüme bozukluğu sınıflandırması ve kısayol (shortcut) denetimi
**Google Colab sürümü**

Bu notebook baştan sona tek başına çalışır:
1. Ortamı hazırlar (kütüphane sürümleri sabitlenir → sonuçlar makaledeki sayılarla birebir aynı çıkar)
2. Proje kodlarını `/content/gaitrec-ysa` altına yazar (`%%writefile` hücreleri — kodu buradan okuyabilirsin)
3. GaitRec verisini indirir (figshare) veya Google Drive'dan alır
4. Sızıntı testlerini çalıştırır (`pytest`)
5. Ana deneyleri çalıştırır: 6 model, ANN denemeleri, sızıntı deneyi (`run_all.py`)
6. Kısayol denetimini çalıştırır: deneyler A–F (`run_shortcut.py`)
7. Makale şekillerini İngilizce ve Türkçe üretir, çıktıları zip'ler

Çalıştırma: `Çalışma zamanı → Tümünü çalıştır`. İlk hücre, kütüphane sürümleri farklıysa
kurulumdan sonra oturumu bir kez yeniden başlatır; ardından notebook baştan tekrar çalıştırılır.

> **Sızıntı önlemi özeti:** kişi bazlı bölme (`StratifiedGroupKFold`), imputer + scaler `Pipeline` içinde
> (yalnızca train ile `fit`), hiperparametre seçimi train içi kişi bazlı CV ile, test seti tek seferlik.
""")

md("## 1) Ortam — kütüphane sürümlerini sabitle")
code(f"""
# Sabit sürümler: aynı tohum -> aynı bölme -> aynı sonuçlar.
import importlib, os, sys
want = {{p.split('==')[0]: p.split('==')[1] for p in "{PINS}".split()}}
def ver(mod):
    try:
        return importlib.import_module(mod).__version__
    except Exception:
        return None
mods = {{'numpy': 'numpy', 'pandas': 'pandas', 'scikit-learn': 'sklearn', 'scipy': 'scipy', 'matplotlib': 'matplotlib'}}
mismatch = [p for p, m in mods.items() if ver(m) != want[p]]
print('Python', sys.version.split()[0], '| uyumsuz:', mismatch or 'yok')
if mismatch:
    !pip -q install {PINS} pytest
    print('Kurulum bitti -> oturum yeniden başlatılıyor.')
    os.kill(os.getpid(), 9)
""")

md("## 2) Proje dosyaları\nAşağıdaki hücreler proje kodunu diske yazar; kod depodaki `src/`, `scripts/` ve `tests/` ile aynıdır.")
code("""
import os
os.makedirs('/content/gaitrec-ysa/src', exist_ok=True)
os.makedirs('/content/gaitrec-ysa/scripts', exist_ok=True)
os.makedirs('/content/gaitrec-ysa/tests', exist_ok=True)
os.makedirs('/content/gaitrec-ysa/data/raw', exist_ok=True)
%cd /content/gaitrec-ysa
""")
files = ["src/__init__.py", "src/config.py", "src/data_loading.py", "src/cohort.py", "src/features.py",
         "src/split.py", "src/models.py", "src/evaluate.py", "src/ann_experiments.py", "src/plots.py",
         "src/shortcut.py", "src/plots_shortcut.py", "src/paper_figures.py",
         "scripts/run_all.py", "scripts/run_shortcut.py", "tests/test_leakage.py"]
for f in files:
    txt = (ROOT / f).read_text(encoding="utf-8")
    if not txt.strip():
        txt = "\n"
    code(f"%%writefile {f}\n{txt}")

md("""
## 3) Veri
**Seçenek A (varsayılan):** GaitRec doğrudan figshare'den indirilir (≈1,5 GB).
**Seçenek B:** Dosyalar Google Drive'daysa `USE_DRIVE = True` ve `DRIVE_DIR` ayarlanır.

Gerekenler: `GRF_metadata.csv` + `GRF_{F_V,F_AP,F_ML,COP_AP,COP_ML}_PRO_{left,right}.csv` (11 dosya).
""")
code("""
USE_DRIVE = False
DRIVE_DIR = '/content/drive/MyDrive/gaitrec-ysa/data/raw'   # Seçenek B için

import os, shutil, zipfile, requests
from pathlib import Path
RAW = Path('/content/gaitrec-ysa/data/raw')
NEEDED = ['GRF_metadata.csv'] + [f'GRF_{c}_PRO_{s}.csv' for c in ['F_V', 'F_AP', 'F_ML', 'COP_AP', 'COP_ML']
                                 for s in ['left', 'right']]

def missing():
    return [n for n in NEEDED if not (RAW / n).exists()]

if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    for n in NEEDED:
        shutil.copy(Path(DRIVE_DIR) / n, RAW / n)
else:
    API = 'https://api.figshare.com/v2'
    arts = requests.get(f'{API}/collections/4788012/articles', params={'page_size': 100}).json()
    for a in arts:
        for f in requests.get(f"{API}/articles/{a['id']}/files").json():
            name = f['name']
            stem = name[:-4] if name.endswith('.zip') else name
            if (stem in NEEDED or name.endswith('.zip')) and missing():
                if name.endswith('.zip') or stem in missing():
                    print('indiriliyor:', name, f"{f['size']/1e6:.0f} MB")
                    with requests.get(f['download_url'], stream=True) as r:
                        r.raise_for_status()
                        with open(RAW / name, 'wb') as out:
                            shutil.copyfileobj(r.raw, out)
                    if name.endswith('.zip'):
                        with zipfile.ZipFile(RAW / name) as z:
                            for m in z.namelist():
                                if Path(m).name in NEEDED:
                                    with z.open(m) as src, open(RAW / Path(m).name, 'wb') as dst:
                                        shutil.copyfileobj(src, dst)
                        (RAW / name).unlink()
print('Eksik dosya:', missing() or 'yok ✔')
assert not missing(), 'Eksik veri dosyası var.'
""")

md("## 4) Sızıntı testleri")
code("!python -m pytest -q tests")

md("""
## 5) Ana deneyler — 6 model, ANN denemeleri, sızıntı deneyi
Kişi bazlı %80/%20 bölme; hiperparametreler train içi 5 katlı kişi bazlı CV ile seçilir; test seti bir kez kullanılır.
""")
code("!python scripts/run_all.py 2>&1 | grep -v -i warning")

md("""
## 6) Kısayol (shortcut) denetimi — deneyler A–F
| Deney | Soru |
|---|---|
| A | Filtreleri geri ekleyince başarı nasıl değişir; karışık kohortla eğitilen model *temiz* kişilerde ne yapar? |
| B | GRF olmadan, yalnız demografiyle (yaş, cinsiyet, kütle) sınıflandırma ne kadar başarılı? |
| C | GRF sinyalinden cinsiyet, ayakkabı ve yaş tahmin edilebiliyor mu? |
| D | Kadın / genç hastalar daha sık "sağlıklı" diye mi sınıflanıyor? |
| E | Yaş-cinsiyet-kütle eşleştirmesinden sonra sağlıklı/hasta ayrımı korunuyor mu? |
| F | Deneme / seans / kişi bazlı bölme: sızıntı başarıyı ne kadar şişiriyor? |
""")
code("!python scripts/run_shortcut.py 2>&1 | grep -v -i warning | grep -v ' sn$'")

md("## 7) Makale şekilleri (İngilizce + Türkçe, 600 dpi)")
code("""
!python -m src.paper_figures --lang en
!python -m src.paper_figures --lang tr
from IPython.display import Image, display
import glob
for f in sorted(glob.glob('outputs/figures/paper_en_*.png')):
    print(f); display(Image(f, width=700))
""")

md("## 8) Özet tablolar")
code("""
import pandas as pd
pd.set_option('display.width', 200, 'display.max_columns', 30)
T = 'outputs/tables/'
for name in ['table1_cohort_flow', 'table3_model_comparison', 'table7_leakage_experiment',
             'table13_leakage_three_level', 'table8_cohort_ablation', 'table8b_ablation_tests',
             'table9_demographic_baseline', 'table10_confound_decodability', 'table11_error_by_demographics',
             'table12_matched_analysis', 'table12b_matching_balance']:
    print('\\n###', name); display(pd.read_csv(T + name + '.csv').round(3))
""")

md("## 9) Çıktıları indir (veya Drive'a kopyala)")
code("""
!cd /content/gaitrec-ysa && zip -qr /content/gaitrec_outputs.zip outputs
from google.colab import files
files.download('/content/gaitrec_outputs.zip')
# Drive'a kopyalamak için:
# from google.colab import drive; drive.mount('/content/drive')
# !cp /content/gaitrec_outputs.zip /content/drive/MyDrive/
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
    c["source"] = c["source"].splitlines(keepends=True)
out = ROOT / "notebooks" / "GaitRec_Colab.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("yazıldı:", out, len(cells), "hücre")
