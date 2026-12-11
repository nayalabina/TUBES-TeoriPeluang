import os
from math import radians, sin, cos, asin, sqrt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

FILE_DATA = "gempa_usgs.csv"
URL = ("https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv"
       "&starttime=2020-01-01&endtime=2025-12-31&minmagnitude=5"
       "&minlatitude=-11&maxlatitude=6&minlongitude=95&maxlongitude=141"
       "&orderby=time-asc")

# Batas peristiwa untuk poin (d): P(X>a), P(X<=b), P(c<X<d)
a, b, c, d = 7, 2, 3, 10

# Aturan gempa susulan 
BATAS_HARI = 7   
BATAS_KM = 100    


# =========================================================
# 1. AMBIL DATA (unduh sekali, lalu pakai file yang tersimpan)
# =========================================================
if os.path.exists(FILE_DATA):
    df = pd.read_csv(FILE_DATA)
else:
    df = pd.read_csv(URL)
    df.to_csv(FILE_DATA, index=False)

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)
print("Jumlah gempa:", len(df))


# =========================================================
# 2. FUNGSI ANALISIS (dipakai untuk data awal dan tanpa susulan)
# =========================================================
def analisis(data, label, file_png):
    print(f"\n===== {label} =====")

    # Peubah acak X = selisih waktu antar gempa berurutan (hari)
    x = data["time"].diff().dropna().dt.total_seconds() / 86400
    n, x_bar = len(x), x.mean()
    lam = 1 / x_bar
    print(f"n = {n}, x_bar = {x_bar:.4f} hari, lambda = {lam:.4f}/hari")

    # Poin (d): peluang teori vs proporsi data
    print("P(X>a)     =", stats.expon.sf(a, scale=x_bar))
    print("P(X<=b)    =", stats.expon.cdf(b, scale=x_bar))
    print("P(c<X<d)   =", stats.expon.cdf(d, scale=x_bar) - stats.expon.cdf(c, scale=x_bar))
    print("Data       =", (x > a).mean(), (x <= b).mean(), ((x > c) & (x < d)).mean())

    # Poin (e): mean dan variansi
    print(f"Teori : E(X)={1/lam:.4f}, Var(X)={1/lam**2:.4f}")
    print(f"Sampel: mean={x.mean():.4f}, var={x.var(ddof=1):.4f}")

    # Uji kecocokan dan cek laju per tahun
    print(stats.kstest(x, "expon", args=(0, x_bar)))
    print(data.groupby(data["time"].dt.year).size())

    # Grafik histogram + kurva f(x)
    plt.figure()
    plt.hist(x, bins=30, density=True, alpha=0.6, label="Data")
    xs = np.linspace(0, x.max(), 300)
    plt.plot(xs, lam * np.exp(-lam * xs), "r", label=f"Eksponensial (λ={lam:.3f})")
    plt.title(f"{label} (n = {n})")
    plt.xlabel("Selisih waktu antar gempa (hari)")
    plt.ylabel("Kepadatan")
    plt.legend()
    plt.savefig(file_png, dpi=200)
    plt.show()
    return x


# =========================================================
# 3. ANALISIS DATA AWAL
# =========================================================
x_awal = analisis(df, "Data awal", "histogram.png")


# =========================================================
# 4. BUANG GEMPA SUSULAN
# =========================================================
def jarak_km(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(radians, [la1, lo1, la2, lo2])
    h = sin((la2 - la1) / 2) ** 2 + cos(la1) * cos(la2) * sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * asin(sqrt(h))


buang = set()
for i in range(len(df)):
    for j in range(i - 1, -1, -1):
        dt = (df.time[i] - df.time[j]).total_seconds() / 86400
        if dt > BATAS_HARI:
            break
        if j in buang:
            continue
        if df.mag[j] >= df.mag[i] and jarak_km(df.latitude[i], df.longitude[i],
                                              df.latitude[j], df.longitude[j]) <= BATAS_KM:
            buang.add(i)
            break

df2 = df.drop(index=buang)
print("\nGempa awal:", len(df), "| setelah buang susulan:", len(df2))
df2.to_csv("gempa_tanpa_susulan.csv", index=False)


# =========================================================
# 5. ANALISIS DATA TANPA SUSULAN
# =========================================================
x_tanpa = analisis(df2, "Tanpa gempa susulan", "histogram_tanpa_susulan.png")