"""
Tanda local iteración 2 — zoom sobre los mejores puntos frescos del campo
congelado (36/31/30 hits), sigma = 20 V. method='local_v3b'.
El de 36 vive en la meseta que encontró el gemelo (V6~V18~-1000): esta tanda
mapea esa meseta con detalle para que la recomendación final caiga en su cima.
USO: python collect_local2.py   (repetir hasta COMPLETO)
"""

import numpy as np

from collect_data import (ELECTRODES, V_MAX, V_MIN, append_row, check_setup,
                          fly_one, load_dataset)

N_TARGET = 80
MAX_PER_CALL = 40
SIGMA_V = 20.0
SEED = 777002
METHOD = "local_v3b"

CENTROS = np.array([
    [-512.271, -1000.000, -447.502, 88.472, 247.507, -723.734, -200.539, -994.109],
    [-639.264, -959.724, -643.957, 324.274, 359.962, -248.140, 307.275, -747.655],
    [-604.283, -886.912, -649.377, 324.368, 336.344, -283.672, 349.021, -690.245],
])


def main():
    check_setup()
    df = load_dataset()
    done = 0 if df.empty else int((df["method"] == METHOD).sum())
    todo = min(MAX_PER_CALL, N_TARGET - done)
    if todo <= 0:
        print(f"COMPLETO ({done}/{N_TARGET}).")
        return
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(CENTROS), size=N_TARGET)
    noise = rng.normal(0.0, SIGMA_V, size=(N_TARGET, len(ELECTRODES)))
    pts = np.clip(CENTROS[idx] + noise, V_MIN, V_MAX)
    print(f"Iteración 2: corriendo {todo} ({done}/{N_TARGET}).")
    for i in range(done, done + todo):
        hits, state = fly_one(pts[i])
        append_row(pts[i], hits, METHOD, "train", state)
        print(f"  [{METHOD}] {i + 1}/{N_TARGET}  hits={hits}")
    print("COMPLETO" if done + todo >= N_TARGET else "Volver a invocar.")


if __name__ == "__main__":
    main()
