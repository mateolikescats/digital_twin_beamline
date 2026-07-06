"""
Tanda local iteración 3 — zoom sobre los mejores puntos frescos del campo
congelado (36/31/30 hits), sigma = 20 V. method='local_v3c'.
El de 36 vive en la meseta que encontró el gemelo (V6~V18~-1000): esta tanda
mapea esa meseta con detalle para que la recomendación final caiga en su cima.
USO: python collect_local2.py   (repetir hasta COMPLETO)
"""

import numpy as np

from collect_data import (ELECTRODES, V_MAX, V_MIN, append_row, check_setup,
                          fly_one, load_dataset)

N_TARGET = 80
MAX_PER_CALL = 40
SIGMA_V = 12.0
SEED = 777003
METHOD = "local_v3c"

CENTROS = np.array([
    [-523.783, -1000.000, -460.218, 52.940, 233.059, -695.486, -168.538, -1000.000],
    [-613.114, -970.164, -678.575, 321.341, 363.641, -267.106, 333.388, -739.493],
    [-498.681, -998.545, -492.159, 82.220, 248.768, -685.224, -223.206, -981.021],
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
    print(f"Iteración 3: corriendo {todo} ({done}/{N_TARGET}).")
    for i in range(done, done + todo):
        hits, state = fly_one(pts[i])
        append_row(pts[i], hits, METHOD, "train", state)
        print(f"  [{METHOD}] {i + 1}/{N_TARGET}  hits={hits}")
    print("COMPLETO" if done + todo >= N_TARGET else "Volver a invocar.")


if __name__ == "__main__":
    main()
