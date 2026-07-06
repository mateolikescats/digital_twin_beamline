"""
Recolector de datos para el gemelo digital  —  muestreo inteligente del espacio 8D
==================================================================================

POR QUÉ ESTE SCRIPT EXISTE (y por qué no basta con correr más veces optimizer.py)
---------------------------------------------------------------------------------
El optimizador (Optuna) EXPLOTA: se concentra donde va encontrando buenos puntajes.
Medimos su dataset de 500 corridas y está apiñado (distancia media al vecino más
cercano 0.29 vs 0.84 que daría un muestreo uniforme). Un gemelo entrenado solo con
eso predice bien donde Optuna caminó y miente con confianza en el resto del espacio,
que es exactamente lo que penaliza el término E (honestidad) de la rúbrica, y deja
coja la exactitud global (término A) y la consigna inversa (término I).

Este script hace lo contrario del optimizador: busca INFORMACIÓN, no puntaje.
Corre tres fases, cada una con una justificación:

  FASE 1 — SOBOL (cobertura global).
      Una secuencia de Sobol reparte puntos de forma casi-uniforme y sin huecos en
      el hipercubo [-1000, 1000]^8 (mucho mejor que aleatorio puro en 8D). Esto le
      da al modelo el "mapa base": dónde hay señal y dónde el haz se pierde.
      No se puede saltar: sin cobertura global, el aprendizaje activo de la Fase 2
      no sabe dónde mirar y la incertidumbre del GP no significa nada.

  FASE 2 — APRENDIZAJE ACTIVO enfocado en la región con señal (hits > 0).
      El reto lo dice: la región informativa es donde de verdad llegan iones.
      En cada ronda ajustamos un GP rápido con TODO lo acumulado (incluido el CSV
      de Optuna si está) y elegimos los próximos puntos maximizando:

          puntuación(V) = sigma(V) * P(hits > 0 | V)

      donde sigma es la incertidumbre del GP y P(hits>0) = Phi(mu/sigma) es la
      probabilidad de que ahí haya señal. La lógica:
        * sigma alta  -> el modelo NO sabe qué pasa ahí -> medir enseña mucho.
        * P(señal) alta -> está en (o al borde de) la región informativa.
      El producto evita los dos desperdicios clásicos: medir donde ya sabemos
      (sigma baja) y medir en el desierto donde todo da cero (P baja). El borde
      señal/no-señal queda naturalmente favorecido, y ese borde es la frontera
      física que más le cuesta aprender a cualquier modelo.
      Además imponemos una distancia mínima entre puntos del mismo lote, porque
      sin eso el lote entero se iría al mismo pico de la puntuación.

  FASE 3 — CONJUNTO DE VERIFICACIÓN (no cuenta contra el presupuesto, PDF §7.3).
      Mitad puntos uniformes frescos (miden exactitud global y honestidad), mitad
      perturbaciones alrededor de los mejores puntos conocidos (miden exactitud
      en la región informativa, término A, y cerca del óptimo, término C).
      Semilla DISTINTA de las fases de entrenamiento y columna split='verify':
      estos puntos NUNCA entran al entrenamiento (regla §7.6).

REPRODUCIBILIDAD Y REANUDACIÓN
------------------------------
Semillas fijas en todo. El resultado de cada vuelo se escribe a dataset.csv
inmediatamente (a prueba de cortes de SSH): si el script se interrumpe, al
relanzarlo cuenta lo ya hecho y continúa donde iba, sin repetir corridas.

CUÁNTO CUESTA (medido: ~6 s por corrida en el PC de pruebas)
------------------------------------------------------------
  Fase 1: 200 corridas  ~ 20 min
  Fase 2: 4 rondas x 50 ~ 20 min (+ ~1-2 min de ajuste de GP por ronda)
  Fase 3: 100 corridas  ~ 10 min (verificación, fuera de presupuesto)
  TOTAL:  500 corridas  ~ 1 hora   (presupuesto de entrenamiento gastado: 400)

CÓMO CORRERLO EN EL OTRO PC (SSH)
---------------------------------
1. Copiar este archivo a la carpeta del proyecto SIMION (la que tiene
   SimpleSetUp.iob y electrode_.PA0 ya refinado), igual que optimizer.py.
2. pip install numpy scipy pandas scikit-learn
3. python collect_data.py          (o  nohup python collect_data.py &  para
   que siga corriendo si se cae la sesión SSH; el progreso queda en dataset.csv)
"""

import csv
import pathlib
import re
import subprocess

import numpy as np
import pandas as pd
from scipy.stats import norm, qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

# =============================================================================
#  CONFIG
# =============================================================================

# Igual que optimizer.py: este script vive JUNTO a los archivos de simulación.
SIM_FOLDER = pathlib.Path(__file__).resolve().parent
IOB_FILE = SIM_FOLDER / "SimpleSetUp.iob"
PA0_FILE = SIM_FOLDER / "electrode_.PA0"
SIMION_INSTALL_DIR = SIM_FOLDER.parent / "SIMION"

DATASET_CSV = SIM_FOLDER / "dataset.csv"        # salida de este script
OPTUNA_CSV = SIM_FOLDER / "beamline_results.csv"  # datos previos (opcionales)
INCLUDE_OPTUNA_IN_GP = True   # usar las corridas de Optuna para guiar la Fase 2
                              # (no se copian al dataset; solo informan al GP)

ELECTRODES = [3, 6, 9, 10, 11, 12, 15, 18]      # los 8 libres, en este orden
V_MIN, V_MAX = -1000.0, 1000.0                  # límite físico de la fuente

FIXED = {
    1: 500.0, 19: -2000.0, 2: 0.0,
    4: 0.0, 5: 0.0, 7: 0.0, 8: 0.0,
    13: 0.0, 14: 0.0, 16: 0.0, 17: 0.0,
}

DETECTOR_REGION = {"x": (70, 82), "y": (70, 83), "z": (403, 407)}

# --- presupuesto de cada fase (editar aquí si el instructor fija otro límite) --
N_SOBOL = 200            # Fase 1: cobertura global
N_ACTIVE_ROUNDS = 4      # Fase 2: rondas de aprendizaje activo
N_PER_ROUND = 50         #         corridas por ronda
N_VERIFY_UNIFORM = 50    # Fase 3: verificación uniforme
N_VERIFY_NEAR_BEST = 50  #         verificación cerca de los mejores puntos

SEED_TRAIN = 42          # semilla de las fases de entrenamiento
SEED_VERIFY = 777        # semilla APARTE para verificación (nunca se mezclan)

# Aprendizaje activo: los candidatos se evalúan sobre este pool y se exige
# separación mínima dentro del lote (en unidades normalizadas [0,1]^8).
N_CANDIDATES = 20_000
MIN_BATCH_DIST = 0.15

CSV_COLUMNS = [f"V{n}" for n in ELECTRODES] + ["hits", "method", "split", "state"]

# =============================================================================
#  SIMION (mismos comandos que optimizer.py, ya validados)
# =============================================================================

FLY_COMMAND = (
    f'simion --nogui fly --recording-output=out.txt --retain-trajectories=0 '
    f'--restore-potential=0 --programs=0 "{IOB_FILE}"'
)


def run_simion(command: str) -> str:
    result = subprocess.run(
        command, cwd=str(SIMION_INSTALL_DIR), shell=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True,
    )
    return result.stdout


def apply_voltages(chosen: dict) -> None:
    all_volts = {**FIXED, **chosen}
    settings = ",".join(f"{n}={v}" for n, v in sorted(all_volts.items()))
    run_simion(f'simion --nogui fastadj "{PA0_FILE}" {settings}')


def get_positions(simion_output: str) -> np.ndarray:
    pattern = r"xyz\(\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*),\s*(-?\d+\.?\d*)\)mm"
    matches = re.findall(pattern, simion_output)
    return np.array(matches, dtype=float) if matches else np.empty((0, 3))


def count_hits(positions: np.ndarray) -> int:
    if positions.shape[0] == 0:
        return 0
    (x0, x1), (y0, y1), (z0, z1) = (DETECTOR_REGION[k] for k in ("x", "y", "z"))
    inside = (
        (positions[:, 0] > x0) & (positions[:, 0] < x1)
        & (positions[:, 1] > y0) & (positions[:, 1] < y1)
        & (positions[:, 2] > z0) & (positions[:, 2] < z1)
    )
    return int(inside.sum())


def fly_one(volts: np.ndarray) -> tuple[float, str]:
    """Corre UNA simulación. Devuelve (hits, estado)."""
    chosen = {n: float(v) for n, v in zip(ELECTRODES, volts)}
    try:
        apply_voltages(chosen)
        output = run_simion(FLY_COMMAND)
    except subprocess.CalledProcessError:
        return float("nan"), "FAILED"
    return float(count_hits(get_positions(output))), "COMPLETE"


# =============================================================================
#  DATASET (escritura inmediata -> reanudable tras un corte de SSH)
# =============================================================================

def append_row(volts: np.ndarray, hits: float, method: str, split: str, state: str):
    new_file = not DATASET_CSV.exists()
    with open(DATASET_CSV, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(CSV_COLUMNS)
        writer.writerow([*np.round(volts, 6), hits, method, split, state])


def load_dataset() -> pd.DataFrame:
    if DATASET_CSV.exists():
        return pd.read_csv(DATASET_CSV)
    return pd.DataFrame(columns=CSV_COLUMNS)


def count_done(df: pd.DataFrame, method_prefix: str) -> int:
    if df.empty:
        return 0
    return int(df["method"].str.startswith(method_prefix).sum())


def training_XY(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Datos para el GP de la Fase 2: lo recolectado aquí (solo split=train)
    más, si se quiere, las corridas viejas de Optuna. Verificación JAMÁS entra."""
    frames = []
    ours = df[(df["split"] == "train") & (df["state"] == "COMPLETE")]
    if not ours.empty:
        frames.append((ours[[f"V{n}" for n in ELECTRODES]].values,
                       ours["hits"].values))
    if INCLUDE_OPTUNA_IN_GP and OPTUNA_CSV.exists():
        op = pd.read_csv(OPTUNA_CSV)
        op = op[op["state"] == "COMPLETE"]
        cols = [f"params_V{n}" for n in ELECTRODES]
        frames.append((op[cols].values, op["value"].values))
    if not frames:
        raise RuntimeError("No hay datos para ajustar el GP. Corre la Fase 1 primero.")
    X = np.vstack([f[0] for f in frames])
    y = np.concatenate([f[1] for f in frames])
    return X, y


# =============================================================================
#  MUESTREO
# =============================================================================

def to_volts(u: np.ndarray) -> np.ndarray:
    """[0,1]^8  ->  [V_MIN, V_MAX]^8"""
    return V_MIN + u * (V_MAX - V_MIN)


def to_unit(V: np.ndarray) -> np.ndarray:
    return (V - V_MIN) / (V_MAX - V_MIN)


def run_batch(points_volts: np.ndarray, method: str, split: str, df_len_before: int):
    total = len(points_volts)
    for i, volts in enumerate(points_volts, 1):
        hits, state = fly_one(volts)
        append_row(volts, hits, method, split, state)
        print(f"  [{method}] {i}/{total}  hits={hits}  ({state})")


def phase1_sobol(df: pd.DataFrame):
    done = count_done(df, "sobol")
    if done >= N_SOBOL:
        print(f"Fase 1 (Sobol): completa ({done}/{N_SOBOL}).")
        return
    # La secuencia es determinista (semilla fija): al reanudar, saltamos las
    # primeras `done` muestras, que ya fueron corridas.
    sampler = qmc.Sobol(d=len(ELECTRODES), scramble=True, seed=SEED_TRAIN)
    all_points = to_volts(sampler.random(N_SOBOL))
    pending = all_points[done:]
    print(f"Fase 1 (Sobol): corriendo {len(pending)} puntos (ya hechos: {done}).")
    run_batch(pending, "sobol", "train", len(df))


def fit_quick_gp(X: np.ndarray, y: np.ndarray) -> GaussianProcessRegressor:
    """GP rápido SOLO para decidir dónde medir (el gemelo final es aparte).
    Matern nu=1.5 (la transmisión no es suave-suave: tiene bordes físicos) +
    WhiteKernel (el conteo de 500 iones es Monte Carlo, tiene ruido binomial)."""
    Xs = to_unit(X)
    ys = y / 500.0
    kernel = (Matern(length_scale=[0.3] * X.shape[1],
                     length_scale_bounds=(0.03, 3.0), nu=1.5)
              + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 0.1)))
    gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=2,
                                  normalize_y=True, random_state=SEED_TRAIN)
    gp.fit(Xs, ys)
    return gp


def pick_active_batch(gp, rng: np.random.Generator, n_pick: int) -> np.ndarray:
    """puntuación = sigma * P(hits>0). Selección voraz con separación mínima
    para que el lote no caiga entero en el mismo pico."""
    cand = rng.uniform(0.0, 1.0, size=(N_CANDIDATES, len(ELECTRODES)))
    mu, sigma = gp.predict(cand, return_std=True)
    p_signal = norm.cdf(mu / np.maximum(sigma, 1e-9))
    score = sigma * p_signal

    picked = []
    for _ in range(n_pick):
        best = int(np.argmax(score))
        picked.append(cand[best])
        # anula candidatos demasiado cerca del ya elegido
        d = np.linalg.norm(cand - cand[best], axis=1)
        score[d < MIN_BATCH_DIST] = -np.inf
    return to_volts(np.array(picked))


def phase2_active(df: pd.DataFrame):
    for r in range(1, N_ACTIVE_ROUNDS + 1):
        df = load_dataset()
        method = f"active_r{r}"
        done = count_done(df, method)
        if done >= N_PER_ROUND:
            print(f"Fase 2 ronda {r}: completa.")
            continue
        print(f"Fase 2 ronda {r}: ajustando GP con lo acumulado...")
        X, y = training_XY(df)
        gp = fit_quick_gp(X, y)
        # rng con semilla dependiente de la ronda: reproducible ronda a ronda
        rng = np.random.default_rng(SEED_TRAIN + 1000 * r)
        batch = pick_active_batch(gp, rng, N_PER_ROUND - done)
        print(f"Fase 2 ronda {r}: corriendo {len(batch)} puntos "
              f"(sigma alta y probabilidad de señal alta).")
        run_batch(batch, method, "train", len(df))


def phase3_verify(df: pd.DataFrame):
    rng = np.random.default_rng(SEED_VERIFY)

    done_u = count_done(df, "verify_uniform")
    if done_u < N_VERIFY_UNIFORM:
        pts = to_volts(rng.uniform(0, 1, size=(N_VERIFY_UNIFORM, len(ELECTRODES))))
        pending = pts[done_u:]
        print(f"Fase 3a (verificación uniforme): {len(pending)} puntos.")
        run_batch(pending, "verify_uniform", "verify", len(df))
    else:
        # consumir el mismo número de muestras del rng para mantener el
        # determinismo de la fase 3b al reanudar
        rng.uniform(0, 1, size=(N_VERIFY_UNIFORM, len(ELECTRODES)))
        print("Fase 3a: completa.")

    df = load_dataset()
    done_b = count_done(df, "verify_near_best")
    if done_b < N_VERIFY_NEAR_BEST:
        # perturbaciones gaussianas (±80 V) alrededor de los 10 mejores puntos
        # de entrenamiento: mide la exactitud DONDE HAY SEÑAL (término A) y
        # cerca del óptimo (término C), que es donde el gemelo se juega la nota.
        X, y = training_XY(df)
        top = X[np.argsort(y)[-10:]]
        base = top[rng.integers(0, len(top), size=N_VERIFY_NEAR_BEST)]
        pts = np.clip(base + rng.normal(0, 80.0, size=base.shape), V_MIN, V_MAX)
        pending = pts[done_b:]
        print(f"Fase 3b (verificación cerca del óptimo): {len(pending)} puntos.")
        run_batch(pending, "verify_near_best", "verify", len(df))
    else:
        print("Fase 3b: completa.")


# =============================================================================
#  MAIN
# =============================================================================

def check_setup():
    missing = [p for p in (SIMION_INSTALL_DIR, IOB_FILE, PA0_FILE) if not p.exists()]
    if missing:
        for p in missing:
            print(f"FALTA: {p}")
        print("Copia este script a la carpeta del proyecto SIMION (la de "
              "SimpleSetUp.iob) y verifica que electrode_.PA0 ya esté refinado.")
        raise SystemExit(1)


def main():
    print("Recolector de datos del gemelo digital (Sobol + aprendizaje activo)")
    check_setup()
    df = load_dataset()
    spent = int((df["split"] == "train").sum()) if not df.empty else 0
    print(f"Presupuesto de entrenamiento ya gastado por este script: {spent} "
          f"de {N_SOBOL + N_ACTIVE_ROUNDS * N_PER_ROUND}")

    phase1_sobol(df)
    phase2_active(load_dataset())
    phase3_verify(load_dataset())

    df = load_dataset()
    train = df[df["split"] == "train"]
    print("\n=== RESUMEN ===")
    print(f"Corridas de entrenamiento: {len(train)} "
          f"(con señal: {(train['hits'] > 0).sum()})")
    print(f"Corridas de verificación:  {(df['split'] == 'verify').sum()}")
    print(f"Mejor punto encontrado de paso: {train['hits'].max()} hits")
    print(f"Todo guardado en {DATASET_CSV.name}")


if __name__ == "__main__":
    main()
