"""
Tareas de control sobre el gemelo digital (PDF §7.4)
====================================================

1. DIRECCIÓN (término C, 30%): encontrar los voltajes que maximizan la
   transmisión SEGÚN EL GEMELO, y verificar ese punto en SIMION.
2. CONSIGNA INVERSA (término I, 15%): dado un valor objetivo de transmisión,
   hallar voltajes que lo produzcan, y verificar en SIMION.

CÓMO OPTIMIZA: descenso/ascenso por gradiente EXACTO (autograd del gemelo,
término D en acción) con multi-arranque: 32 arranques desde los mejores puntos
conocidos + 32 aleatorios. Cada evaluación toma milisegundos — esa es la razón
de ser del gemelo: probar miles de configuraciones sin pagar SIMION.

ROBUSTEZ (filtro físico): aprendimos que el "óptimo" del dataset es una aguja
(45 hits cae a 10-38 con ±40 V) y que el propio solver de SIMION mete ruido
entre refines. Un punto de operación real tiene que ser una MESETA, no una
aguja. Por eso cada candidato se puntúa también por su transmisión media bajo
perturbaciones gaussianas de ±40 V, y se recomienda el mejor punto ROBUSTO.

SALIDA: control_candidates.csv con los candidatos y, para cada uno, la línea
de comandos SIMION lista para la verificación (fastadj settings). Determinista
(semillas fijas).
"""

import pathlib

import numpy as np
import pandas as pd
import torch

from model import ELECTRODES, V_MAX, V_MIN, BeamlineEmulator, load_data

BASE_DIR = pathlib.Path(__file__).resolve().parent
OUT_CSV = BASE_DIR.parent / "control_candidates.csv"

SEED = 42
N_STARTS_KNOWN = 32     # arranques desde los mejores puntos del dataset
N_STARTS_RANDOM = 32    # arranques aleatorios (por si hay otro valle)
ASCENT_STEPS = 400
LR = 20.0               # en voltios (las entradas del gemelo son voltios)
SIGMA_ROBUST = 40.0     # perturbación para el puntaje de robustez (V)
N_ROBUST = 128          # muestras de la nube de robustez
TOP_K = 8               # candidatos a reportar/verificar

INVERSE_TARGET = 15.0   # hits objetivo de la consigna inversa (editable)

FIXED = {1: 500.0, 2: 0.0, 4: 0.0, 5: 0.0, 7: 0.0, 8: 0.0,
         13: 0.0, 14: 0.0, 16: 0.0, 17: 0.0, 19: -2000.0}


def settings_string(volts: np.ndarray) -> str:
    """Cadena electrodo=V lista para `simion --nogui fastadj`."""
    allv = {**FIXED, **{n: float(v) for n, v in zip(ELECTRODES, volts)}}
    return ",".join(f"{n}={v}" for n, v in sorted(allv.items()))


def gradient_ascent(em: BeamlineEmulator, starts: np.ndarray,
                    objective: str = "max", target: float = 0.0) -> np.ndarray:
    """Optimiza cada arranque con Adam sobre el gemelo en 2 Fases (Coarse-to-Fine)."""
    V = torch.tensor(starts.copy(), requires_grad=True)
    
    # FASE 1: Búsqueda General Suave (Exploración)
    opt1 = torch.optim.Adam([V], lr=LR)
    for _ in range(ASCENT_STEPS):
        opt1.zero_grad()
        mean_hits, var_hits = em._predict_torch(V)
        if objective == "max":
            # LCB Suave: penalizamos poco la incertidumbre para dejarlo explorar
            loss = (-mean_hits + 0.5 * torch.sqrt(var_hits)).sum()
        else:
            loss = ((mean_hits - target) ** 2 + 0.5 * var_hits).sum()
        loss.backward()
        opt1.step()
        with torch.no_grad():
            V.clamp_(V_MIN, V_MAX)
            
    # FASE 2: Búsqueda Fina Estricta (Explotación)
    opt2 = torch.optim.Adam([V], lr=LR * 0.1)  # Tasa de aprendizaje 10x menor
    for _ in range(ASCENT_STEPS // 2):
        opt2.zero_grad()
        mean_hits, var_hits = em._predict_torch(V)
        if objective == "max":
            # LCB Estricto: penalizamos severamente la incertidumbre para matar alucinaciones
            loss = (-mean_hits + 2.0 * torch.sqrt(var_hits)).sum()
        else:
            loss = ((mean_hits - target) ** 2 + 2.0 * var_hits).sum()
        loss.backward()
        opt2.step()
        with torch.no_grad():
            V.clamp_(V_MIN, V_MAX)
            
    return V.detach().numpy()


def robustness(em: BeamlineEmulator, volts: np.ndarray,
               rng: np.random.Generator) -> float:
    """Transmisión media predicha bajo perturbaciones ±SIGMA_ROBUST V."""
    cloud = np.clip(volts + rng.normal(0, SIGMA_ROBUST, (N_ROBUST, len(volts))),
                    V_MIN, V_MAX)
    m, _ = em.predict(cloud)
    return float(np.mean(m))


def build_starts(rng: np.random.Generator) -> np.ndarray:
    train, _ = load_data()
    Vcols = [f"V{n}" for n in ELECTRODES]
    top = train.nlargest(N_STARTS_KNOWN, "hits")[Vcols].values
    rand = rng.uniform(V_MIN, V_MAX, (N_STARTS_RANDOM, len(ELECTRODES)))
    return np.vstack([top, rand])


def dedup(points: np.ndarray, min_dist: float = 60.0) -> np.ndarray:
    """Quita candidatos casi idénticos (distancia euclídea en voltios)."""
    keep = []
    for p in points:
        if all(np.linalg.norm(p - q) > min_dist for q in keep):
            keep.append(p)
    return np.array(keep)


def main():
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    em = BeamlineEmulator.load()
    print(f"Gemelo cargado (arquitectura {em.arch}).")

    starts = build_starts(rng)

    # ============ TAREA 1: DIRECCIÓN ============
    print(f"\nDirección: {len(starts)} arranques x {ASCENT_STEPS} pasos de "
          f"gradiente sobre el gemelo...")
    finals = gradient_ascent(em, starts, "max")
    pred, sigma = em.predict(finals)
    order = np.argsort(-pred)
    cand = dedup(finals[order])[:TOP_K]

    rows = []
    print(f"\n{'#':<3}{'pred':>7}{'sigma':>6}{'robusto(+/-40V)':>15}")
    for i, v in enumerate(cand):
        m, s = em.predict(v)
        rob = robustness(em, v, rng)
        rows.append({"tarea": "direccion", "rank": i, "pred_hits": round(float(m), 2),
                     "sigma": round(float(s), 2), "robusto_40V": round(rob, 2),
                     **{f"V{n}": round(float(x), 3) for n, x in zip(ELECTRODES, v)},
                     "fastadj": settings_string(v)})
        print(f"{i:<3}{m:>7.1f}{s:>6.1f}{rob:>15.1f}")

    best_rob = max(rows, key=lambda r: r["robusto_40V"])
    print(f"\nRECOMENDADO (mejor robusto): #{best_rob['rank']} — "
          f"pred {best_rob['pred_hits']} hits, robusto {best_rob['robusto_40V']}")

    # ============ TAREA 2: CONSIGNA INVERSA ============
    print(f"\nConsigna inversa: objetivo = {INVERSE_TARGET} hits...")
    finals_inv = gradient_ascent(em, starts, "target", INVERSE_TARGET)
    pred_i, sigma_i = em.predict(finals_inv)
    err = np.abs(pred_i - INVERSE_TARGET) + 0.5 * sigma_i
    order_i = np.argsort(err)
    pool = dedup(finals_inv[order_i])[:8]
    # selección final por ROBUSTEZ: que la vecindad ±40 V también dé ~target
    # (aprendido: candidatos con pred exacta pero vecindad ruidosa fallan)
    robs = np.array([robustness(em, v, rng) for v in pool])
    pick = np.argsort(np.abs(robs - INVERSE_TARGET))[:3]
    for j, k in enumerate(pick):
        v = pool[k]
        m, s = em.predict(v)
        rows.append({"tarea": f"inversa_{INVERSE_TARGET:.0f}", "rank": j,
                     "pred_hits": round(float(m), 2), "sigma": round(float(s), 2),
                     "robusto_40V": round(float(robs[k]), 2),
                     **{f"V{n}": round(float(x), 3) for n, x in zip(ELECTRODES, v)},
                     "fastadj": settings_string(v)})
        print(f"  cand {j}: pred {m:.1f} ± {s:.1f} | robusto {robs[k]:.1f}")

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\nCandidatos y comandos fastadj guardados en {OUT_CSV.name}.")
    print("Verificación en SIMION: volar cada candidato una vez (script o SSH).")


if __name__ == "__main__":
    main()
