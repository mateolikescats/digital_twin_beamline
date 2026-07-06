"""Genera las figuras del informe en figures/. Uso: python figures.py"""
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import ELECTRODES, BeamlineEmulator, load_data

FIG = pathlib.Path(__file__).resolve().parent.parent / "figures"
FIG.mkdir(exist_ok=True)
Vcols = [f"V{n}" for n in ELECTRODES]

train, verify = load_data()
em = BeamlineEmulator.load()

# 1. Cobertura: proyección V10-V6 coloreada por hits, con métodos distinguidos
fig, ax = plt.subplots(figsize=(7, 5.5))
sc = ax.scatter(train["V10"], train["V6"], c=train["hits"], s=14,
                cmap="viridis", alpha=0.8)
ax.set_xlabel("V10 — bender (V)"); ax.set_ylabel("V6 — Einzel 2 (V)")
ax.set_title("Cobertura del muestreo (proyección V10–V6, color = hits)")
plt.colorbar(sc, label="hits")
fig.tight_layout(); fig.savefig(FIG / "fig1_cobertura.png", dpi=150)

# 2. Predicho vs real (verificación externa, jamás entrenada)
Xv, yv = verify[Vcols].values, verify["hits"].values
pred, sigma = em.predict(Xv)
fig, ax = plt.subplots(figsize=(5.5, 5.5))
ax.errorbar(yv, pred, yerr=sigma, fmt="o", ms=4, alpha=0.6, elinewidth=1)
lim = max(yv.max(), pred.max()) * 1.1
ax.plot([0, lim], [0, lim], "k--", lw=1)
ax.set_xlabel("hits reales (SIMION)"); ax.set_ylabel("hits predichos ± σ")
ax.set_title(f"Verificación externa (n={len(yv)}, "
             f"MAE={np.abs(pred - yv).mean():.2f})")
fig.tight_layout(); fig.savefig(FIG / "fig2_pred_vs_real.png", dpi=150)

# 3. Importancia por electrodo (ARD)
ls = em.model.covar_module.base_kernel.lengthscale.detach().numpy().ravel()
imp = (1 / ls) / (1 / ls).max()
orden = np.argsort(-imp)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.barh([f"V{ELECTRODES[i]}" for i in orden][::-1], imp[orden][::-1],
        color="#378ADD")
ax.set_xlabel("importancia relativa (1 / length-scale ARD)")
ax.set_title("Qué electrodos importan según el gemelo")
fig.tight_layout(); fig.savefig(FIG / "fig3_ard.png", dpi=150)

# 4. Historia del lazo de control (verificado en SIMION, campo congelado)
fig, ax = plt.subplots(figsize=(6, 4))
etapas = ["iter 1\n(dataset global)", "iter 2\n(+80 local)",
          "iter 3\n(+80 zoom)", "mejor punto\nmuestreado"]
vals = [21, 21, 41, 51]
ax.bar(etapas, vals, color=["#B4B2A9", "#B4B2A9", "#1D9E75", "#FAC775"])
for i, v in enumerate(vals):
    ax.text(i, v + 0.8, str(v), ha="center", fontweight="bold")
ax.set_ylabel("hits reales en SIMION")
ax.set_title("Tarea de dirección: recomendación del gemelo por iteración")
fig.tight_layout(); fig.savefig(FIG / "fig4_control.png", dpi=150)

# 5. Honestidad: sigma vs distancia al dato más cercano
from scipy.spatial import cKDTree
Xt = train[Vcols].values
d, _ = cKDTree(Xt / 1000).query(Xv / 1000)
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(d, sigma, s=12, alpha=0.7, color="#D85A30")
ax.set_xlabel("distancia al punto de entrenamiento más cercano (norm.)")
ax.set_ylabel("σ predicha")
ax.set_title("Honestidad: la incertidumbre crece lejos de los datos")
fig.tight_layout(); fig.savefig(FIG / "fig5_honestidad.png", dpi=150)

print("Figuras guardadas en", FIG)
for f in sorted(FIG.glob("*.png")):
    print(" -", f.name)
