import pandas as pd
import pathlib
import subprocess
import re
import numpy as np

BASE_DIR = pathlib.Path(__file__).resolve().parent
CSV_PATH = BASE_DIR.parent / "control_candidates.csv"

SIMION_INSTALL_DIR = BASE_DIR.parent.parent.parent / "SIMION"
SIM_FOLDER = BASE_DIR.parent.parent / "Hackathon_student"
IOB_FILE = SIM_FOLDER / "SimpleSetUp.iob"
PA0_FILE = SIM_FOLDER / "electrode_.PA0"

FLY_COMMAND = (
    f'simion --nogui fly --recording-output=out.txt --retain-trajectories=0 '
    f'--restore-potential=0 --programs=0 "{IOB_FILE}"'
)

DETECTOR_REGION = {"x": (70, 82), "y": (70, 83), "z": (403, 407)}

def run_simion(command: str) -> str:
    result = subprocess.run(
        command, cwd=str(SIMION_INSTALL_DIR), shell=True, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True,
    )
    return result.stdout

def apply_voltages(fastadj_str: str) -> None:
    run_simion(f'simion --nogui fastadj "{PA0_FILE}" {fastadj_str}')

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

def verify_candidate(fastadj_str: str) -> int:
    try:
        apply_voltages(fastadj_str)
        output = run_simion(FLY_COMMAND)
        return count_hits(get_positions(output))
    except subprocess.CalledProcessError as e:
        print(f"Error ejecutando SIMION: {e}")
        return -1

import sys

def main():
    csv_filename = sys.argv[1] if len(sys.argv) > 1 else "control_candidates.csv"
    csv_path = BASE_DIR.parent / csv_filename
    
    if not csv_path.exists():
        print(f"No se encontró el archivo: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    print(f"Verificando {len(df)} candidatos encontrados en {csv_path.name}...\n")
    
    print(f"{'Tarea':<15} | {'Predicción':>10} | {'Hits Reales':>11} | {'Error Absoluto':>15}")
    print("-" * 60)
    
    errors = []
    for _, row in df.iterrows():
        tarea = str(row['tarea'])
        pred_hits = row['pred_hits']
        fastadj = row['fastadj']
        
        real_hits = verify_candidate(fastadj)
        
        error = abs(pred_hits - real_hits) if real_hits != -1 else float('nan')
        if real_hits != -1:
            errors.append(error)
        
        print(f"{tarea:<15} | {pred_hits:>10.2f} | {real_hits:>11} | {error:>15.2f}")
    
    if errors:
        mae = sum(errors) / len(errors)
        print("-" * 60)
        print(f"MAE Global (Error Medio Absoluto): {mae:.2f} hits")

if __name__ == "__main__":
    main()
