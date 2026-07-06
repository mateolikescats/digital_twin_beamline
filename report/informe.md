# Gemelo Digital del Beamline de Iones — Informe

Equipo: [NOMBRES]. Taller MIT-UNAL, julio 2026.
Estructura según §7.7 del enunciado. `[TODO]` = completar por el equipo.

## 1. Cantidad modelada y por qué

Modelamos la **transmisión** (hits/500). Justificación física: los iones de 15 eV son
clásicos y no interactúan (sin carga espacial); el transporte es determinista y lo único
aleatorio son las condiciones iniciales del cono de 15°. Cada ion llega al detector de
forma independiente con probabilidad p(V) ⟹ **hits ~ Binomial(500, p(V))**, con p(V)
suave en los 8 voltajes. Elegimos la cantidad cuya estructura estadística conocemos
exactamente, y construimos el modelo alrededor de esa estructura (§3).

## 2. Recolección de datos

Presupuesto usado: **660 corridas de entrenamiento** + 100 de verificación (aparte, §7.3)
[TODO: confirmar contra presupuesto oficial]. Estrategia por fases (fig. 1):

| Fase | n | Con señal | Propósito |
|---|---|---|---|
| Optuna (búsqueda bayesiana) | 500 | 306 | semilla + densidad cerca del óptimo |
| Sobol (cobertura global) | 200 | 1 | mapa base del hipercubo ±1000⁸ |
| Activa σ·P(señal), 4 rondas | 200 | 57 | frontera señal/no-señal |
| Pico (σ=40 V) | 100 | 98 | región del óptimo |
| Local iter. 1 y 2 (σ=30/20 V) | 160 | 158 | cima de la meseta (campo congelado) |

Hallazgo: la región con señal es diminuta (Sobol: 0.5% de aciertos) — el muestreo
adaptativo fue indispensable. Adquisición del aprendizaje activo:
puntuación = σ(V) · Φ(μ/σ), que concentra medidas donde el modelo duda Y hay señal.

## 3. El modelo

**GP variacional con verosimilitud binomial** (GPyTorch): un GP latente f(V) modela el
logit de p; hits ~ Binomial(500, sigmoide(f)). Kernel Matérn 5/2 con ARD (un length-scale
por electrodo). 128 puntos inductores. Entradas escaladas a [−1,1], predicción por
cuadratura Gauss-Hermite (determinista, §7.6). Semillas fijas (42).

- Admisibilidad (G): predicciones en [0, 500] **por construcción** (sigmoide), no por recorte.
- El ruido binomial 500·p(1−p) se modela exacto — una corrida con p≈0.5 pesa distinto
  que una con p≈0.
- Comparado contra DKL (red 8→3 + GP) con los mismos datos: el GP directo validó mejor
  (MAE informativo 5.8 vs 5.9); DKL queda documentado como la ruta de escalado a más
  dimensiones. [TODO: tabla CV completa]
- Importancia ARD (fig. 3): domina el bender (V10, V11), consistente con la física
  (dobla el haz 90°).

## 4. Resultados

- **Verificación externa** (100 puntos jamás entrenados): **MAE = 3.6 hits** (fig. 2).
- Calibración: ~60% de errores dentro de ±1σ (ideal 68%) — levemente sobreconfiado;
  el ruido de solver (§7) explica parte del déficit.
- Honestidad (fig. 5): σ crece con la distancia a los datos; en la esquina +1000⁸ el
  gemelo predice ~8 ± 14 (no sabe, y lo dice). En la verificación en SIMION, TODOS los
  candidatos especulativos (σ>10) dieron 0 real — la incertidumbre detectó espejismos.
- Gradiente (D): autograd vs diferencia finita interna: error relativo 1.5×10⁻⁵.
  [TODO: comparar contra diferencia finita de SIMION en el punto recomendado]

## 5. Control

**Dirección** (fig. 4): ascenso por gradiente (autograd) con 64 arranques + filtro de
robustez (media predicha bajo perturbaciones ±40 V). Lazo iterativo: recomendar →
verificar en SIMION → muestrear 80 puntos locales → reentrenar. En 3 iteraciones la
recomendación verificada subió de **21 → 41 → 40 hits reales** (mejor punto muestreado:
**57**). La recomendación robusta se estabiliza en ~40: la brecha contra el 57 es la
diferencia meseta-vs-aguja — los picos >50 viven en la zona donde el propio solver
fluctúa ±10 (§7), y elegimos deliberadamente el punto que sobrevive a esa fluctuación.
[Decisión de entrega: recomendar el punto robusto (40) o el pico muestreado (57) —
discutir con el asesor; el gemelo argumenta por el robusto.]
[TODO: fracción del óptimo de referencia del instructor]

**Consigna inversa** (objetivo 15 hits): minimización de (pred−15)² + ½·varianza, con
selección final por robustez de vecindad. Verificado: 10 y 19 hits reales (|error| ≈ 4-5,
comparable al piso de ruido físico: σ_binomial ≈ 3.6 en ese nivel + ruido de solver).

## 6. Metodología: por qué este camino

1. La física dicta la verosimilitud (binomial), no al revés — G y E salen gratis.
2. Muestreo adaptativo > presupuesto grande: 660 corridas bien puestas.
3. Robustez como criterio de control: un óptimo real es una meseta, no una aguja
   (ver §7) — el filtro de robustez fue lo que llevó de 21 a 41.
4. Descartamos: PINN de dinámica (costo alto, la rúbrica no lo paga), CNN 3D (datos
   insuficientes), perfil axial como entrada (es lineal en V — rango 8, información
   nula con geometría fija). [Detalles en PLAN.md del repo.]

## 7. Reflexión: hasta dónde confiamos

**Hallazgo central: el propio SIMION tiene ruido de solución.** Tres refines de la misma
geometría (convergencia por defecto 0.005 V) dieron tres campos: el mismo punto de
voltajes rindió 45, 25 y 34 hits. En la región de "aguja" el ground truth fluctúa ±10
hits entre refines; la región muerta y la señal débil son estables. Consecuencias:

- Congelamos el campo (un solo refine para todo el proyecto de aquí en adelante).
- No perseguimos agujas: la tarea de dirección apunta a mesetas que sobreviven al ruido
  del solver — y al refine del evaluador, que será otro campo más.
- Confiamos en el gemelo: dentro de la envolvente muestreada, con σ calibrada (±1σ ≈
  60%). No confiamos: extrapolación lejana (el gemelo mismo lo señala con σ grande) y
  predicción fina (<±5 hits) en la región aguda, donde ni SIMION se reproduce a sí mismo.

[TODO equipo: nombres, presupuesto oficial, término D contra SIMION, fracción C oficial,
exportar a PDF.]
