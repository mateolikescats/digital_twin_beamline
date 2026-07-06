"""
Tanda local alrededor de los puntos calientes  —  afinar el término C
=====================================================================

CONTEXTO: el refine de SIMION no es reproducible (3 refines = 3 campos; la
región fina varía ±10 hits). Se decidió CONGELAR el campo actual (refine del
2 jul) y no recalibrar el dataset global: los ceros son robustos y el ruido
de solver se trata como ruido de etiqueta. Pero la zona del óptimo — donde se
califica la tarea de dirección — necesita puntos frescos medidos en ESTE campo.

QUÉ HACE: 80 corridas con perturbaciones gaussianas (sigma = 30 V) alrededor de
los dos puntos calientes verificados en el campo actual:
  * el mejor punto histórico (34 hits reales en el campo congelado),
  * el candidato robusto del gemelo (21 hits reales).
method='local_v3', split='train', se anexa a dataset.csv.

REANUDABLE por lotes (MAX_PER_CALL por invocación), igual que collect_peak.py.

USO: python collect_local.py   (repetir hasta que diga COMPLETO)
"""

import numpy as np

from collect_data import (ELECTRODES, V_MAX, V_MIN, append_row, check_setup,
                          fly_one, load_dataset)

N_TARGET = 80
MAX_PER_CALL = 40
SIGMA_V = 30.0
SEED = 777001

CENTROS = np.array([
    # mejor punto histórico (34 hits reales en campo congelado)
    [-624.892422, -894.803772, -645.061725, 327.927181, 387.328287,
     -285.819666, 354.349958, -727.924898],
    # candidato robusto del gemelo (21 hits reales)
    [-506.0, -1000.0, -428.14, 134.185, 214.256, -702.892, -168.755, -1000.0],
])


def main():
    check_setup()
    df = load_dataset()
    done = 0 if df.empty else int((df["method"] == "local_v3").sum())
    todo = min(MAX_PER_CALL, N_TARGET - done)
    if todo <= 0:
        print(f"Tanda local: COMPLETA ({done}/{N_TARGET}).")
        return

    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(CENTROS), size=N_TARGET)
    noise = rng.normal(0.0, SIGMA_V, size=(N_TARGET, len(ELECTRODES)))
    pts = np.clip(CENTROS[idx] + noise, V_MIN, V_MAX)

    print(f"Tanda local: corriendo {todo} ({done}/{N_TARGET} hechos).")
    for i in range(done, done + todo):
        hits, state = fly_one(pts[i])
        append_row(pts[i], hits, "local_v3", "train", state)
        print(f"  [local] {i + 1}/{N_TARGET}  hits={hits}  ({state})")
    print(f"{'COMPLETO' if done + todo >= N_TARGET else 'Volver a invocar.'}")


if __name__ == "__main__":
    main()
