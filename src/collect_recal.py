"""
Recalibración de la región con señal  —  correr SOLO si verify_field.py lo indica
=================================================================================

QUÉ HACE: re-vuela contra el campo actual todos los puntos del dataset que
tuvieron señal (hits > 0) con el campo original, más los 50 puntos de
verificación cercanos al óptimo. Los ceros NO se re-miden: demostramos que la
región muerta es robusta entre refines (0→0, 6→5), así que esas ~600 corridas
se ahorran.

POR QUÉ: el dataset se midió con el campo original (v1) y el .PA0 actual es de
otro refine (v2). En la región sensible los conteos difieren (45→25, 38→47).
Un modelo entrenado con etiquetas de dos campos distintos aprende ruido. Esta
recalibración deja TODAS las etiquetas de la región con señal medidas contra
el mismo campo (el actual).

SALIDA: dataset_recal.csv (mismo formato de dataset.csv). Cada fila conserva
el método y split originales con el prefijo 'recal_'. Al terminar, pasarle el
archivo a quien entrena el modelo (o avisar a Claude para que lo recoja por
SSH y reentrene).

REANUDABLE: escribe cada corrida al instante; si se interrumpe, al relanzar
continúa donde iba. La lista de puntos es determinista.

USO (desde la carpeta del proyecto SIMION):
    python collect_recal.py          (~500 corridas ≈ 1 hora; se puede parar
                                      con Ctrl+C y relanzar sin perder nada)
"""

import csv
import pathlib

import numpy as np
import pandas as pd

from collect_data import (ELECTRODES, OPTUNA_CSV, SIM_FOLDER, check_setup,
                          fly_one)

OUT_CSV = SIM_FOLDER / "dataset_recal.csv"
DATASET_CSV = SIM_FOLDER / "dataset.csv"
VCOLS = [f"V{n}" for n in ELECTRODES]
COLUMNS = VCOLS + ["hits_v1", "hits", "method", "split", "state"]


def build_point_list() -> pd.DataFrame:
    """Lista determinista de puntos a re-medir (mismo orden en cada llamada)."""
    frames = []
    if OPTUNA_CSV.exists():
        op = pd.read_csv(OPTUNA_CSV)
        op = op[(op["state"] == "COMPLETE") & (op["value"] > 0)]
        f = pd.DataFrame({f"V{n}": op[f"params_V{n}"] for n in ELECTRODES})
        f["hits_v1"] = op["value"].values
        f["method"] = "recal_optuna"
        f["split"] = "train"
        frames.append(f)
    if DATASET_CSV.exists():
        ds = pd.read_csv(DATASET_CSV)
        ds = ds[ds["state"] == "COMPLETE"]
        # con señal en entrenamiento, y TODA la verificación cercana al óptimo
        keep = ((ds["split"] == "train") & (ds["hits"] > 0)) | \
               (ds["method"] == "verify_near_best")
        ds = ds[keep]
        f = ds[VCOLS].copy()
        f["hits_v1"] = ds["hits"].values
        f["method"] = "recal_" + ds["method"]
        f["split"] = ds["split"].values
        frames.append(f)
    if not frames:
        raise RuntimeError("No se encontró beamline_results.csv ni dataset.csv")
    full = pd.concat(frames, ignore_index=True)
    full = full.drop_duplicates(subset=VCOLS).reset_index(drop=True)
    return full


def main():
    check_setup()
    puntos = build_point_list()

    done = 0
    if OUT_CSV.exists():
        done = len(pd.read_csv(OUT_CSV))
    if done >= len(puntos):
        print(f"Recalibración completa ({done}/{len(puntos)}).")
        return

    print(f"Recalibración: {len(puntos)} puntos totales, {done} ya hechos, "
          f"quedan {len(puntos) - done} (~{(len(puntos) - done) * 7 // 60} min).")

    new_file = not OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(COLUMNS)
        for i in range(done, len(puntos)):
            row = puntos.iloc[i]
            volts = row[VCOLS].values.astype(float)
            hits, state = fly_one(volts)
            writer.writerow([*np.round(volts, 6), row["hits_v1"], hits,
                             row["method"], row["split"], state])
            fh.flush()
            print(f"  [{i + 1}/{len(puntos)}] v1={row['hits_v1']:.0f} -> "
                  f"ahora={hits:.0f}  ({row['method']})")

    df = pd.read_csv(OUT_CSV)
    print("\n=== RESUMEN ===")
    print(f"Re-medidos: {len(df)} | correlación v1 vs ahora: "
          f"{df['hits_v1'].corr(df['hits']):.3f}")
    print(f"Guardado en {OUT_CSV.name}. Avisar para reentrenar el gemelo.")


if __name__ == "__main__":
    main()
