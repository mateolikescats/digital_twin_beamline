"""
Densificación del pico  —  la "reserva de 100" del PLAN.md
==========================================================

POR QUÉ: tras las fases Sobol + activa, el gemelo quedó preciso globalmente
(MAE externo ~3.4 hits) pero sub-predice el óptimo (predijo ~10 donde el real
es 45): el pico de transmisión es agudo y solo ~11 corridas lo tocan. El
término C de la rúbrica (30%, dirección) se decide exactamente ahí.

QUÉ HACE: toma los 15 mejores puntos conocidos (de dataset.csv y del CSV viejo
de Optuna), y corre perturbaciones gaussianas (sigma = 40 V, recortadas al
rango físico) alrededor de ellos. 100 corridas, method='peak', split='train'.

REANUDABLE: cada llamada corre como máximo MAX_PER_CALL corridas y sale
(pensado para invocarse varias veces por SSH sin sesiones eternas). La
secuencia de puntos es determinista (semilla fija + base excluye las filas
'peak', que son las únicas que crecen entre llamadas): reanudar no repite ni
cambia puntos.

USO (desde la carpeta del proyecto SIMION, junto a collect_data.py):
    python collect_peak.py          # corre hasta 25; repetir hasta "completo"
"""

import numpy as np
import pandas as pd

from collect_data import (ELECTRODES, OPTUNA_CSV, V_MAX, V_MIN,
                          append_row, check_setup, fly_one, load_dataset)

N_TARGET = 100        # total de corridas de esta fase
MAX_PER_CALL = 25     # por invocación (sesiones SSH cortas)
N_BASE = 15           # cuántos "mejores puntos" usar como centros
SIGMA_V = 40.0        # tamaño de la perturbación (V)
SEED = 4242


def base_points() -> np.ndarray:
    """Los N_BASE mejores puntos, EXCLUYENDO las filas 'peak' para que la
    base no cambie entre llamadas (determinismo al reanudar)."""
    frames = []
    df = load_dataset()
    if not df.empty:
        t = df[(df["split"] == "train") & (df["state"] == "COMPLETE")
               & (df["method"] != "peak")]
        frames.append(t[[f"V{n}" for n in ELECTRODES] + ["hits"]])
    if OPTUNA_CSV.exists():
        op = pd.read_csv(OPTUNA_CSV)
        op = op[op["state"] == "COMPLETE"]
        f = pd.DataFrame({f"V{n}": op[f"params_V{n}"] for n in ELECTRODES})
        f["hits"] = op["value"].values
        frames.append(f)
    full = pd.concat(frames, ignore_index=True)
    top = full.sort_values("hits", ascending=False).head(N_BASE)
    print(f"Centros: {N_BASE} mejores puntos (hits {top['hits'].min():.0f}"
          f"–{top['hits'].max():.0f})")
    return top[[f"V{n}" for n in ELECTRODES]].values


def main():
    check_setup()
    df = load_dataset()
    done = 0 if df.empty else int((df["method"] == "peak").sum())
    todo = min(MAX_PER_CALL, N_TARGET - done)
    if todo <= 0:
        print(f"Fase peak: completa ({done}/{N_TARGET}).")
        return

    X = base_points()
    # secuencia completa determinista; cada llamada ejecuta su tramo
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(X), size=N_TARGET)
    noise = rng.normal(0.0, SIGMA_V, size=(N_TARGET, len(ELECTRODES)))
    pts = np.clip(X[idx] + noise, V_MIN, V_MAX)

    print(f"Fase peak: corriendo {todo} puntos ({done}/{N_TARGET} hechos).")
    for i in range(done, done + todo):
        hits, state = fly_one(pts[i])
        append_row(pts[i], hits, "peak", "train", state)
        print(f"  [peak] {i + 1}/{N_TARGET}  hits={hits}  ({state})")
    print(f"Parcial listo: {done + todo}/{N_TARGET}. "
          f"{'COMPLETO' if done + todo >= N_TARGET else 'Volver a invocar.'}")


if __name__ == "__main__":
    main()
