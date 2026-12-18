"""Yerel çalıştırma notebook'unu (notebooks/GaitRec_Local.ipynb) üretir.
Notebook proje klasöründeki kodu ve data/raw içindeki veriyi kullanır; indirme yapmaz."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = "numpy==2.5.3 pandas==3.0.5 scikit-learn==1.9.1 scipy==1.18.1 matplotlib==3.11.2"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})


md("""
# GaitRec — Yerel çalıştırma
Bu notebook ana deneyleri, kısayol denetimini (A–F) ve makale şekillerini çalıştırır.
Kurulum: `pip install -r requirements.txt` (sabit sürümler); veri `data/raw` klasöründe olmalıdır.
""")

md("## 1) Ortam ve veri kontrolü")
code(f"""
import os, sys, importlib, subprocess
from pathlib import Path
os.environ['PYTHONUTF8'] = '1'
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['PYTHONWARNINGS'] = 'ignore::FutureWarning'

def run(*args):
    \"\"\"Betiği aynı Python ortamında çalıştırır, çıktıyı UTF-8 olarak canlı gösterir.\"\"\"
    p = subprocess.Popen([sys.executable, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         encoding='utf-8', errors='replace')
    for line in p.stdout:
        print(line, end='')
    if p.wait() != 0:
        raise RuntimeError(f'{{args}} hata ile bitti')

ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
os.chdir(ROOT)

want = {{p.split('==')[0]: p.split('==')[1] for p in "{PINS}".split()}}
mods = {{'numpy': 'numpy', 'pandas': 'pandas', 'scikit-learn': 'sklearn', 'scipy': 'scipy', 'matplotlib': 'matplotlib'}}
for p, m in mods.items():
    v = importlib.import_module(m).__version__
    print(f"{{p:<13}} {{v:<8}} {{'✔' if v == want[p] else '✘ beklenen ' + want[p]}}")
if any(importlib.import_module(m).__version__ != want[p] for p, m in mods.items()):
    print('\\nUYARI: Sürümler farklı -> sonuçlar makaledeki sayılardan farklı çıkabilir (bölme değişir).')

NEEDED = ['GRF_metadata.csv'] + [f'GRF_{{c}}_PRO_{{s}}.csv' for c in ['F_V', 'F_AP', 'F_ML', 'COP_AP', 'COP_ML'] for s in ['left', 'right']]
missing = [n for n in NEEDED if not (ROOT / 'data' / 'raw' / n).exists()]
print('\\nEksik veri dosyası:', missing or 'yok ✔')
""")

md("## 2) Sızıntı testleri")
code("run('-m', 'pytest', '-q', 'tests')")

md("""
## 3) Ana deneyler — 6 model, ANN denemeleri, sızıntı deneyi
Kişi bazlı %80/%20 bölme; hiperparametreler train içi 5 katlı kişi bazlı CV ile seçilir; test seti bir kez kullanılır.
""")
code("run('scripts/run_all.py')")

md("""
## 4) Kısayol (shortcut) denetimi — deneyler A–F
İlk çalıştırmada tüm seanslar okunup `data/processed/session_table.pkl` önbelleğe yazılır.
""")
code("run('scripts/run_shortcut.py')")

md("## 5) Makale şekilleri (İngilizce + Türkçe, 600 dpi)")
code("""
run('-m', 'src.paper_figures', '--lang', 'en')
run('-m', 'src.paper_figures', '--lang', 'tr')
from IPython.display import Image, display
import glob
for f in sorted(glob.glob('outputs/figures/paper_en_*.png')):
    print(f); display(Image(f, width=700))
""")

md("## 6) Makaledeki sayılarla karşılaştırma")
code("""
import pandas as pd
pd.set_option('display.width', 200, 'display.max_columns', 30)
t3 = pd.read_csv('outputs/tables/table3_model_comparison.csv')
display(t3[['model', 'cv_f1_macro_mean', 'test_f1_macro', 'ci_low', 'ci_high']].round(3))
lr = t3.set_index('model').loc['LogReg']
print('Makaledeki değerler: LogReg CV macro-F1 = 0.586, test macro-F1 = 0.618')
print(f"Bu çalıştırma:         LogReg CV macro-F1 = {lr.cv_f1_macro_mean:.3f}, test macro-F1 = {lr.test_f1_macro:.3f}")
display(pd.read_csv('outputs/tables/table13_leakage_three_level.csv').iloc[:, :3].round(3))
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"l{i:02d}"
    c["source"] = c["source"].splitlines(keepends=True)
out = ROOT / "notebooks" / "GaitRec_Local.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("yazıldı:", out)
