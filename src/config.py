"""Projenin tüm sabit ayarları.

Diğer modüller ayarları yalnızca bu dosyadan okur; böylece bir deneyin hangi
ayarlarla çalıştırıldığı tek bir yerde tanımlıdır.
"""
from pathlib import Path

# --- Klasörler -------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"          # GaitRec CSV dosyaları buraya
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

# --- Tekrarlanabilirlik ----------------------------------------------------
RANDOM_STATE = 42

# --- Veri ------------------------------------------------------------------
COMPONENTS = ["F_V", "F_AP", "F_ML", "COP_AP", "COP_ML"]
SIDES = ["left", "right"]
N_POINTS = 101                              # PRO dosyalarında zaman noktası
CLASS_ORDER = ["HC", "H", "K", "A", "C"]    # tablolarda / şekillerde sıra
CLASS_NAMES_TR = {
    "HC": "Sağlıklı", "H": "Kalça", "K": "Diz", "A": "Ayak bileği", "C": "Kalkaneus",
}

# --- Kohort filtreleri (karıştırıcı faktör kontrolü) -----------------------
SESSION_TYPE_INITIAL = 1        # sadece ilk ölçüm seansı
SPEED_SELF_SELECTED = 2         # yalnızca kendi seçilen hız
ALLOWED_SHOD = [0, 1]           # çıplak ayak/çorap veya normal ayakkabı
EXCLUDE_ORTHOPEDIC_INSOLE = True
MIN_TRIALS_PER_SIDE = 3         # bir kişinin ortalaması en az 3 denemeden

# --- Öznitelikler ----------------------------------------------------------
CURVE_STEP = 5                  # 101 noktadan her 5.'yi al -> 21 nokta

# --- Değerlendirme ---------------------------------------------------------
TEST_SIZE = 0.20
N_CV_SPLITS = 5
PRIMARY_SCORING = "f1_macro"
N_BOOTSTRAP = 1000
FIG_DPI = 600
