import pandas as pd

# load data
df = pd.read_csv("data/raw/crop_yield.csv")

# =========================
# 1. HANDLE MISSING VALUE
# =========================
df = df.dropna()

# =========================
# 2. DROP KOLOM BERISIKO (DATA LEAKAGE)
# =========================
# Production sering berkorelasi langsung dengan Yield
if "Production" in df.columns:
    df = df.drop("Production", axis=1)

# =========================
# 3. ENCODING KATEGORIKAL
# =========================
df = pd.get_dummies(df)

# =========================
# 4. SIMPAN DATA BERSIH
# =========================
df.to_csv("data/processed/data_clean.csv", index=False)

print("Preprocessing selesai")