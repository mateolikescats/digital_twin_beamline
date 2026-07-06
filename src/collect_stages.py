"""
Tanda POR ETAPAS: 150 corridas con --recording=planes.rec en SIMION.
Por cada punto guarda la cadena completa: supervivencia y forma del haz en
X=150 (tras Einzel 1), en Z=150 (tras bender+placas), y hits en el detector.
Salida: dataset_stages.csv — insumo del gemelo multi-salida por etapas.
Reanudable. USO: python collect_stages.py  (repetir hasta COMPLETO)
"""
import csv
import subprocess

import numpy as np
import pandas as pd

from collect_data import (DETECTOR_REGION, ELECTRODES, SIM_FOLDER, V_MAX,
                          V_MIN, apply_voltages, check_setup, get_positions,
                          load_dataset, run_simion, IOB_FILE)

N_TARGET = 150
MAX_PER_CALL = 40
SIGMA_V = 35.0
SEED = 777010
OUT = SIM_FOLDER / "dataset_stages.csv"
STG = SIM_FOLDER / "stg_tmp.txt"
REC = SIM_FOLDER / "planes.rec"
COLS = ([f"V{n}" for n in ELECTRODES] +
        ["n1", "y1", "z1", "sy1", "sz1", "n2", "x2", "y2", "sx2", "elv2",
         "hits", "state"])

FLY = (f'simion --nogui fly --recording="{REC}" --recording-output="{STG}" '
       f'--retain-trajectories=0 --restore-potential=0 "{IOB_FILE}"')


def centros():
    """Los 10 mejores puntos con señal conocidos (base determinista)."""
    df = load_dataset()
    df = df[(df["split"] == "train") & (df["state"] == "COMPLETE")]
    top = df.nlargest(10, "hits")
    return top[[f"V{n}" for n in ELECTRODES]].values


def parse_stages():
    rows = []
    for line in open(STG, errors="ignore"):
        p = line.strip().split(",")
        if len(p) >= 12:
            try:
                rows.append([float(x) for x in p])
            except ValueError:
                pass
    a = np.array(rows) if rows else np.zeros((0, 12))
    c1 = a[a[:, 1] == 1024] if len(a) else a
    c2 = a[a[:, 1] == 4096] if len(a) else a
    f = lambda v: round(float(v), 3)
    r1 = ([len(c1), f(c1[:, 6].mean()), f(c1[:, 7].mean()),
           f(c1[:, 6].std()), f(c1[:, 7].std())] if len(c1)
          else [0, "", "", "", ""])
    r2 = ([len(c2), f(c2[:, 5].mean()), f(c2[:, 6].mean()),
           f(c2[:, 5].std()), f(c2[:, 10].mean())] if len(c2)
          else [0, "", "", "", ""])
    return r1 + r2


def hits_de(salida):
    pos = get_positions(salida)
    if pos.shape[0] == 0:
        return 0
    (x0, x1), (y0, y1), (z0, z1) = (DETECTOR_REGION[k] for k in ("x", "y", "z"))
    return int(((pos[:, 0] > x0) & (pos[:, 0] < x1) & (pos[:, 1] > y0) &
                (pos[:, 1] < y1) & (pos[:, 2] > z0) & (pos[:, 2] < z1)).sum())


def main():
    check_setup()
    done = len(pd.read_csv(OUT)) if OUT.exists() else 0
    todo = min(MAX_PER_CALL, N_TARGET - done)
    if todo <= 0:
        print(f"COMPLETO ({done}/{N_TARGET}).")
        return
    C = centros()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(C), size=N_TARGET)
    pts = np.clip(C[idx] + rng.normal(0, SIGMA_V, (N_TARGET, len(ELECTRODES))),
                  V_MIN, V_MAX)
    print(f"Etapas: corriendo {todo} ({done}/{N_TARGET}).")
    new = not OUT.exists()
    with open(OUT, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(COLS)
        for i in range(done, done + todo):
            try:
                if STG.exists():
                    STG.unlink()
                apply_voltages({n: float(v) for n, v in zip(ELECTRODES, pts[i])})
                salida = run_simion(FLY)
                fila = parse_stages() + [hits_de(salida), "COMPLETE"]
            except subprocess.CalledProcessError:
                fila = [0, "", "", "", "", 0, "", "", "", "", 0, "FAILED"]
            w.writerow([*np.round(pts[i], 6), *fila])
            fh.flush()
            print(f"  [{i + 1}/{N_TARGET}] n1={fila[0]} n2={fila[5]} hits={fila[10]}")
    print("COMPLETO" if done + todo >= N_TARGET else "Volver a invocar.")


if __name__ == "__main__":
    main()
