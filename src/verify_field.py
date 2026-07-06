"""
Verificación del campo tras un refine  —  prueba de determinismo
================================================================

QUÉ HACE: vuela 5 puntos de voltajes conocidos y compara los hits contra lo que
dieron (a) el campo ORIGINAL del día 1 (con el que se midió todo el dataset) y
(b) el campo del refine GUI de anoche (1 jul, 11:53 pm). Imprime el veredicto.

POR QUÉ: el .PA0 se corrompió y hubo que re-refinar. Descubrimos que el refine
no dio exactamente el mismo campo: en la región sensible los conteos cambiaron
(45→25, 38→47, 20→9), aunque los ceros se mantienen. Esta prueba decide si el
refine de la GUI es al menos REPRODUCIBLE consigo mismo:

  * Si los hits salen ≈ columna "campo v2"  ->  el refine GUI es determinista.
      SIGUIENTE PASO: correr collect_recal.py para re-medir la región con señal
      contra este campo y dejar el dataset consistente.
  * Si salen ≈ columna "campo v1" (original) ->  ¡recuperamos el campo del
      dataset! No hay que recalibrar nada.
  * Si salen distintos a ambos  ->  el solver mete ruido irreducible entre
      refines. NO correr collect_recal.py: la estrategia pasa a ser óptimos
      robustos (mesetas) y documentar el hallazgo en el informe.

USO (desde la carpeta del proyecto SIMION, junto a collect_data.py):
    python verify_field.py          (~1 minuto: 5 corridas)
"""

import numpy as np

from collect_data import ELECTRODES, check_setup, fly_one

# (nombre, {electrodo: V}, hits_campo_v1_original, hits_campo_v2_anoche)
PUNTOS = [
    ("mejor Optuna", {3: -624.892422, 6: -894.803772, 9: -645.061725,
                      10: 327.927181, 11: 387.328287, 12: -285.819666,
                      15: 354.349958, 18: -727.924898}, 45, 25),
    ("mejor peak",   {3: -653.656191, 6: -982.645710, 9: -378.635589,
                      10: 85.148408, 11: 315.328668, 12: -661.581516,
                      15: -365.158602, 18: -907.751814}, 38, 47),
    ("señal media",  {3: -627.124083, 6: -595.776602, 9: -34.769258,
                      10: 234.085369, 11: 108.390804, 12: -424.427243,
                      15: -526.182126, 18: -816.223393}, 20, 9),
    ("señal baja",   {3: -767.704025, 6: -768.690310, 9: 459.339293,
                      10: 71.841767, 11: 148.079051, 12: -687.691500,
                      15: 870.952021, 18: 133.451866}, 6, 5),
    ("cero",         {3: -137.941051, 6: 628.735945, 9: 612.825533,
                      10: -893.086631, 11: -404.121537, 12: 679.755995,
                      15: 395.551698, 18: 207.924884}, 0, 0),
]

TOLERANCIA = 3  # hits de diferencia aceptable (ruido de vuelo medido: ±1-3)


def main():
    check_setup()
    print(f"{'punto':<14} {'v1(orig)':>9} {'v2(anoche)':>11} {'AHORA':>6}")
    ahora = []
    for nombre, volts, v1, v2 in PUNTOS:
        v = np.array([volts[n] for n in ELECTRODES])
        hits, state = fly_one(v)
        ahora.append(hits)
        print(f"{nombre:<14} {v1:>9} {v2:>11} {hits:>6.0f}  ({state})")

    a = np.array(ahora)
    v1 = np.array([p[2] for p in PUNTOS])
    v2 = np.array([p[3] for p in PUNTOS])
    d1 = np.abs(a - v1).max()
    d2 = np.abs(a - v2).max()
    print()
    if d2 <= TOLERANCIA:
        print("VEREDICTO: coincide con el campo v2 -> refine GUI REPRODUCIBLE.")
        print("SIGUIENTE PASO: python collect_recal.py   (~1 hora, deja el")
        print("dataset consistente con este campo; es reanudable).")
    elif d1 <= TOLERANCIA:
        print("VEREDICTO: ¡coincide con el campo ORIGINAL! Dataset válido tal")
        print("cual. NO correr collect_recal.py. Avisar al equipo.")
    else:
        print("VEREDICTO: no coincide con ninguno -> el refine NO es")
        print("reproducible. NO correr collect_recal.py. Estrategia: óptimos")
        print("robustos + documentar en el informe. Avisar al equipo.")


if __name__ == "__main__":
    main()
