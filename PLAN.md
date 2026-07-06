# Plan del Gemelo Digital del Beamline (equipo de 3)

## Decisión de alcance (los pies sobre la tierra)

De la lluvia de ideas, esto es lo que **hacemos** y lo que **descartamos**, juzgado contra la
rúbrica del PDF (`puntaje = G·(0.30C + 0.20A + 0.15I + 0.15E + 0.10D + 0.10F)`) y contra el
hecho de que no somos programadores profesionales y tenemos 2 semanas.

### Lo que hacemos (el camino principal)

1. **Cantidad a modelar: transmisión** (`hits/500`). Es lo que el montaje ya graba por
   defecto, el optimizador ya la cuenta, y la tarea de dirección se define naturalmente
   (maximizarla). Justificación fácil en el informe.
2. **Modelo: Proceso Gaussiano exacto en GPyTorch** (kernel Matérn + ruido), entradas y
   salidas escaladas.
   - ¿Por qué GPyTorch y no sklearn? Porque el término **D (diferenciabilidad, 10%)** exige
     gradientes del gemelo: en PyTorch salen gratis con autograd. En sklearn, no.
   - El GP da **incertidumbre exacta** → término E (honestidad, 15%) casi resuelto por
     construcción.
   - **DKL (red + GP) queda como mejora opcional** solo si el GP simple se queda corto.
     Mismo framework (GPyTorch), así que el upgrade no rompe nada.
3. **Recolección de datos: híbrida, por tandas** (consejo explícito del PDF: no gastar todo
   el presupuesto de una).
   - Tanda 1: muestreo Sobol/LHS que llene el espacio 8D (cobertura → término A).
   - Tandas 2+: aprendizaje activo — muestrear donde el GP tiene incertidumbre alta cerca
     de la región con señal (→ términos A y F).
   - Reusar la búsqueda Optuna existente para densificar cerca del óptimo (→ término C).
4. **Física barata, no PINN**: features de la propuesta 1.2 (si dan tiempo) y sobre todo
   **restricciones de admisibilidad**: predicción recortada a [0, 500], determinista, semillas
   fijas → término G asegurado.
5. **Control sobre el gemelo**: dirección (maximizar transmisión con gradiente sobre el GP +
   multi-start) y consigna inversa (hallar voltajes que den un valor objetivo, minimizando
   `(gemelo(V) − objetivo)²` + incertidumbre baja).

### Lo que descartamos (y por qué, para el informe)

| Idea | Veredicto | Razón |
|---|---|---|
| 1.1 Perfiles de potencial axial | Opcional (narrativa) | Por superposición fast-adjust, el perfil V(s) es una función **lineal fija** de los 8 voltajes: no añade información nueva con geometría fija (es rango-8; un PCA lo devolvería a ~8 componentes ≡ voltajes). Su valor real es el argumento de generalización a cambios de geometría — que la rúbrica no evalúa — y la narrativa del informe. Hacer solo si sobra tiempo. |
| 1.3 CNN 3D sobre vóxeles | Descartada | El propio documento la marca inviable con ~500 simulaciones. |
| 1.2 Features físicas (V'' en lentes, E⊥ en bender) | **Adoptada como variante a comparar** | También lineales en V (mismo argumento), así que "90% menos datos" es exagerado: la no-linealidad vive en la dinámica de los iones, no en el campo. Ganancia real pero modesta: métrica físicamente motivada para el kernel del GP + interpretabilidad + defensa fuerte en el informe. Bajo riesgo: B compara GP(voltajes crudos) vs GP(features) con los mismos datos y se queda con el que valide mejor. |
| 2.1/2.2 PINN (Liouville, paraxial) | Descartada como entregable | Acoplar ODEs en la loss es lo más difícil de toda la lista y la rúbrica no lo premia directamente. Se menciona en el informe como camino futuro. |
| 4.1 Ray tracing diferenciable | Descartada | Proyecto de investigación en sí mismo; discontinuidades por colisiones rompen gradientes. |
| 4.2 Multifidelidad | Descartada | Requiere construir el modelo de baja fidelidad (el paraxial 1D) que ya descartamos. |
| 4.3 Aprendizaje activo | **Adoptada** | Barata con un GP ya entrenado y premiada directamente por F. |
| 3. DKL | Opcional (stretch) | Solo si el GP simple valida mal. Mismo stack, cero re-trabajo. |

**Regla de oro del PDF**: flujo completo de punta a punta con modelo sencillo ANTES de
refinar. Un gemelo mediocre pero completo temprano > modelo elegante a medias.

## Idea propia: el haz como campo de probabilidad (formalizada)

Intuición original del equipo: ver el haz no como trayectorias individuales sino como una
nube/mapa de calor de probabilidad que los electrodos deforman, y leer la transmisión como
esa densidad evaluada en el detector.

**Formalización física.** Los iones son clásicos y no interactúan (15 eV, sin carga
espacial): el transporte por el campo es determinista (teorema de Liouville). Lo único
aleatorio son las condiciones iniciales (cono de 15° del `.fly2`). Por tanto cada ion tiene,
de forma independiente, una probabilidad `p(V)` de llegar al detector, y el conteo es
exactamente **hits ~ Binomial(500, p(V))** con `p(V)` suave y determinista en los 8 voltajes.
El "mapa de calor en el detector" ES `p(V)`.

*Nota:* la dispersión del haz **no** es difracción — λ de de Broglie del Si⁺ a 15 eV ≈ 1.4 pm,
ángulo de difracción ~10⁻⁹ rad vs 0.26 rad del cono inicial. La analogía óptica válida es la
geométrica (paraxial), no la ondulatoria.

**Consecuencia para el modelo (nuestra propuesta diferenciadora):**
1. **GP con verosimilitud binomial** (GPyTorch): modelo de ruido correcto para un conteo.
   Garantiza predicciones en [0, 500] por construcción (término G), incertidumbre honesta
   que crece donde debe (término E), y la varianza binomial p(1−p)/500 explica por qué las
   corridas cerca del 50% de transmisión son intrínsecamente más ruidosas.
2. **Upgrade opcional**: emular la distribución 2D de llegada al detector
   (p, centroide y-z, anchos σy-σz — 5 salidas; SIMION ya imprime xyz por ion, costo extra
   cero por corrida). Decidir en semana 2 solo si el binomial simple valida bien.
3. **Descartado como gemelo**: la malla 3D de probabilidad en toda la máquina (requiere
   retener trayectorias, dimensión de salida enorme, la rúbrica no la paga). Se rescata como
   figura del informe: densidad/trayectorias en el punto óptimo, una sola corrida.

**Criterios usados para juzgar cualquier idea** (aplicar a toda propuesta nueva):
(1) ¿agrega información o re-empaqueta algo lineal en V?, (2) ¿costo en días, no semanas?,
(3) ¿qué término de la rúbrica lo paga?, (4) ¿verificable con corridas contadas?

## Idea propia 2: evaluación por etapas ("threading the beam")

Intuición del equipo: medir el haz en checkpoints intermedios (antes/después del bender,
etc.) y asegurar el paso etapa por etapa, como sintonizaría un humano — luego un ajuste
global. Así se comisionan aceleradores reales; la idea es sólida y aporta tres cosas:

1. **Más información por corrida, gratis (término F).** Configurando la grabación del
   `.iob` para registrar el cruce de 2–3 planos intermedios, la misma corrida de ~6 s
   entrega conteo + centroide + ancho del haz EN CADA ETAPA en vez de un solo número.
2. **Rompe la dimensionalidad usando el diseño 3D.** La geometría asigna cada electrodo a
   una etapa: `T(V) = p₁(V3,V6) · p₂(V9–V12 | haz entrante) · p₃(V15,V18 | haz entrante)`.
   El problema 8D se vuelve una cadena de subproblemas de 2–4D condicionados en los
   momentos del haz entrante. Escala a beamlines grandes mejor que comprimir todo (DKL):
   más electrodos = más etapas pequeñas, no una entrada gigante. Además responde el
   "porqué" de la importancia ARD: cada perilla queda anclada a su etapa física.
3. **Estrategia de control por etapas**: optimización golosa etapa a etapa para llegar
   rápido a la región con señal + remate global para los acoples. Válido y defendible.

**Plan sin romper nada:** no interrumpir la recolección en curso; ajustar la grabación del
`.iob` (planos de cruce) en una máquina aparte, medir el sobrecosto por corrida, y correr
una tanda adicional de ~100–150 puntos con datos por etapa. El binomial 8D queda como
respaldo garantizado.

### Pasos exactos para grabar en planos intermedios (verificado en el manual §8.6)

**Paso GUI — una sola vez, en el PC de Windows con SIMION (~15 min):**
1. Abrir `simion.exe` → **Load Workbench** → `SimpleSetUp.iob`.
2. Ir a la pestaña **Particles** → botón **Data Recording...** (pantalla del §8.6 del manual).
3. En "What data is recorded" marcar: **Ion n, TOF, X, Y, Z position, Vx, Vy, Vz** (velocidad
   opcional pero barata; sirve para ángulos de llegada).
4. En "When" (eventos de grabación) marcar:
   - **Ion's Start** (estado inicial de cada ion),
   - **Ion's Splat** (dónde muere cada ion — esto ya reemplaza el conteo por regex),
   - **X = Plane Crossing**: casilla X con valor **150** (mm) → checkpoint 1,
   - **Z = Plane Crossing**: casilla Z con valor **150** (mm) → checkpoint 2.

   **Orden real de los elementos** (medido de los bounding boxes de los STL, transformación
   STL→sim = +(310, 164, 190) mm): fuente/jaula x[369-420] → **Einzel 1** x[192-293] →
   **placa V15** x[101-121] → **bender** x[30-97]·z[43-111] (esquina del haz en (63,77)) →
   **placa V18** z[115-135] → **Einzel 2** z[175-276] (¡está en el brazo vertical!) →
   detector z[403-408]. Por tanto:
   - X=150 cae en el hueco libre x∈(121, 192), entre Einzel 1 y la placa V15 ✓
   - Z=150 cae en el hueco libre z∈(135, 175), entre la placa V18 y Einzel 2 ✓
   Las etapas quedan: [fuente→Einzel1] | X=150 | [V15→bender→V18] | Z=150 |
   [Einzel2→detector].
5. Formato: **Delimited**, delimitador coma, **sin** header (parseo fácil).
6. Botón **Save** de la misma pantalla → guardar como `planes.rec` en la carpeta del
   proyecto (junto al `.iob`).

**Después, todo por CLI (sin GUI, scriptable por SSH):**
```
simion --nogui fly --recording=planes.rec --recording-output=stages.txt \
       --retain-trajectories=0 --restore-potential=0 "SimpleSetUp.iob"
```
El flag `--recording=archivo.rec` está documentado en el Apéndice M (p. 434 del PDF).
OJO: nuestras corridas normales usan `--programs=0` y NO tocan la grabación por defecto
del `.iob`, así que `collect_data.py`/`collect_peak.py` siguen funcionando igual.
Con un `stages.txt` de ejemplo se adapta el parser y se mide el sobrecosto por corrida.

**Ruta B (sin GUI, si nadie puede clickear):** programa Lua de usuario (`electrode_.lua`,
archivo de TEXTO junto al `.PA0` — SIMION lo auto-carga por nombre) con un segmento
`other_actions` que detecta el cruce de los planos e imprime posición/velocidad; la salida
va al recording output. Se activa solo en corridas con `--programs=1`, así que tampoco
afecta la recolección normal. Más frágil que la ruta A; usar solo como respaldo.

## Idea propia 3 (stretch): modelo gris con física 1D de los archivos PA

Único mecanismo que usa de verdad la información 3D del diseño: extraer UNA VEZ de los
.PA las bases del potencial axial `φᵢ(s)` a lo largo del eje curvado; para cualquier V,
`V(s) = Σ Vᵢ φᵢ(s)` es instantáneo; integrar la ecuación paraxial (idea 2.2) da una
predicción física de baja fidelidad en ms. El GP aprende el **residuo** físico↔SIMION
(multifidelidad, idea 4.2). Punto fino: aunque el campo es lineal en V, la dinámica no
(el enfoque de una Einzel es no-lineal en V_lente/V_haz), así que la física 1D sí aporta
no-linealidad real que los voltajes crudos no expresan. Costo: parser del formato binario
.PA (~50 líneas, documentado) + seguir el eje doblado. Semana 2, una persona, solo si el
flujo principal ya está asegurado.

## Presupuesto de simulaciones

- Costo medido: **~6 s por corrida** (según timestamps de `beamline_results.csv`).
  100 corridas ≈ 10 min. 500 corridas ≈ 50 min. El costo real es bajo; el límite es el
  presupuesto que fije el instructor.
- **Ya existen 500 corridas Optuna** en `beamline_results.csv`. ⚠️ Preguntar al instructor si
  cuentan contra el presupuesto. Ese dataset está sesgado hacia el óptimo (bueno para C,
  malo para A/E) — hay que complementar con muestreo que llene el espacio.
- Plan asumiendo presupuesto de 500 corridas de entrenamiento:
  - **200** Sobol/LHS en el hipercubo [−1000, 1000]⁸ (cobertura global).
  - **4 tandas × 50** de aprendizaje activo guiado por incertidumbre del GP.
  - **100** de reserva (densificar cerca del óptimo o donde el modelo falle).
- **Conjunto de verificación aparte** (~100 corridas, no cuentan contra presupuesto según el
  PDF §7.3): mitad aleatorias en la región con señal, mitad fuera (para medir E). Nunca
  entran al entrenamiento (regla §7.6).
- Llevar un **contador de corridas de entrenamiento** en el código desde el día 1 (regla §7.6).

## División del trabajo (3 personas, sin solaparse)

Cada quien es dueño de una etapa del pipeline. La interfaz entre etapas es un archivo:
quien está aguas abajo puede trabajar con datos/modelos falsos mientras el de aguas arriba
termina. Nadie edita los archivos del otro.

### Persona A — Datos y SIMION (`src/simion_runner.py`, `src/sampling.py`, `data/`)
- Envolver los comandos `fastadj` + `fly` (ya resueltos en `optimizer.py`) en una función
  `run_batch(lista_de_voltajes) -> DataFrame` con semilla y contador de presupuesto.
- Generar la tanda Sobol/LHS y el conjunto de verificación.
- **Contrato de salida**: CSVs en `data/` con columnas `V3,V6,V9,V10,V11,V12,V15,V18,hits`
  (+ columna `split`: train/verify).
- Extra: figura de cobertura del espacio (requisito 2 del informe).

### Persona B — Modelo (`src/model.py`)
- GP exacto en GPyTorch: escalado de entradas/salidas, entrenamiento, validación cruzada.
- **Contrato de salida**: clase con `predict(V) -> (media, sigma)` (recortada a [0,500],
  determinista) y `grad(V) -> ∇V` vía autograd.
- Verificar el gradiente contra diferencia finita de SIMION cerca del óptimo (término D).
- Puede empezar HOY con el `beamline_results.csv` existente; cambia el CSV cuando A entregue.
- Stretch: DKL si la validación del GP simple es mala.

### Persona C — Control, evaluación e informe (`src/control.py`, `report/`)
- Tarea de dirección: optimizar sobre el gemelo (gradiente + multi-start, o Optuna sobre el
  gemelo — es instantáneo), verificar el punto en SIMION.
- Tarea de consigna inversa: mismo mecanismo con objetivo `(pred − target)²`.
- Auto-puntaje: calcular C, A, I, E, D, F, G con el conjunto de verificación (§7.5 dice
  hacerlo antes de entregar).
- Figuras (predicho vs real, incertidumbre, cobertura) y esqueleto del informe desde la
  semana 1.
- Puede empezar HOY usando el GP sklearn de `train_emulator.py` como modelo provisional.

### El bucle de aprendizaje activo (único punto de contacto A↔B)
B entrega función `donde_muestrear(n) -> voltajes candidatos`; A la corre y devuelve el CSV
aumentado. Una reunión corta por tanda, nada más.

## Estructura del repo

```
digital_twin_beamline/
├── PLAN.md               (este archivo)
├── data/                 (CSVs de entrenamiento y verificación — Persona A)
├── src/
│   ├── simion_runner.py  (A)
│   ├── sampling.py       (A)
│   ├── model.py          (B)
│   └── control.py        (C)
├── figures/              (C)
└── report/               (C)
```

Los archivos pesados de SIMION (.PA0, .PA1–19) NO van al repo (cientos de MB); quedan en la
carpeta local `Hackathon_student` de cada quien. Solo se versionan código, CSVs y figuras.

## Hitos

- **Día 1–2**: A: `run_batch` + tanda Sobol lanzada. B: GP GPyTorch sobre el CSV existente.
  C: dirección + consigna con el GP sklearn provisional. → *flujo completo de punta a punta*.
- **Día 3–7**: tandas de aprendizaje activo (A+B), auto-puntaje v1 (C).
- **Semana 2**: refinar (¿DKL?, ¿features físicas?), congelar modelo, verificación final,
  informe.

## Qué hace el pipeline HOY (claridad para el equipo)

1. **Datos**: SIMION solo corre para medir puntos (7 s/corrida, PC Windows). Dónde medir
   lo decide el GP (muestreo activo σ·P(señal), luego tandas locales alrededor de los
   mejores puntos verificados).
2. **Gemelo** (`model.py`, corre en el Mac, sin SIMION): GP binomial. Entrenar ~2 min.
   Evaluar: milisegundos.
3. **Control** (`control.py`): optimización **CONJUNTA de los 8 voltajes** por ascenso de
   gradiente sobre el gemelo (25k evaluaciones/min) + filtro de robustez (±40 V).
   NO es optimización por etapas: los electrodos se acoplan (Einzel↔bender↔placas) y el
   ajuste goloso etapa-por-etapa se atasca en esos acoples.
4. **La idea "threading the beam" (etapas)**: instrumentada con `planes.rec`
   (checkpoints X=150 y Z=150 probados: 500→193→25 en el punto viejo), pendiente de
   explotar como (a) diagnóstico por tramos del punto final recomendado (1 corrida) y
   (b) sección comparativa del informe (humano-por-etapas vs gemelo-conjunto). NO como
   optimizador principal.

## Bitácora de avance

**1 jul 2026 (noche) — estado: flujo de datos y modelo base COMPLETOS**

Hecho:
- [x] `optimizer.py` funcional (previo): 500 corridas Optuna en `beamline_results.csv`,
      máx 45 hits. Dataset sesgado al óptimo (medido: dist. media al vecino 0.29 vs 0.84
      uniforme).
- [x] `src/collect_data.py` escrito, corrido COMPLETO en el PC Windows vía SSH
      (`juan_jose@192.168.3.7`, carpeta `C:\Users\juan_jose\Documents\Hackatones\SIMION\
      Hackathon_student`): 200 Sobol + 4×50 activo + 100 verificación. 0 fallos.
      Hallazgo: Sobol solo 1/200 con señal (región de señal diminuta en 8D); el muestreo
      activo σ·P(señal) logró 57/200 → la adquisición funciona.
- [x] `src/collect_peak.py` (densificación del pico, 100 corridas alrededor de los 15
      mejores puntos, σ=40 V): 98/100 con señal, máx 38 hits.
- [x] `src/model.py`: GP binomial vs DKL binomial (GPyTorch), selección automática.
      Gana GP. **Métricas actuales**: MAE 3.46 hits en verificación externa (100 pts nunca
      entrenados); calibración ~60-68%; gradiente autograd verificado (err rel 1.5e-5);
      admisibilidad [0,500] garantizada. Modelo guardado en `emulator.pt`.
- [x] Hallazgo físico (para el informe): el óptimo es una AGUJA — 45 hits cae a 10-38 con
      perturbaciones ±40 V; parte del 45 es ruido binomial (σ≈6 a ese nivel). El gemelo
      predice ~12 ahí porque promedia la vecindad.

Presupuesto gastado: 500 corridas de entrenamiento nuestras (+500 Optuna previas, estado
frente al presupuesto del instructor SIN CONFIRMAR) + 100 verificación (no cuentan).

⚠️ **Regla de equipo (aprendida a las malas, 1 jul ~11:45 pm):** NUNCA abrir la GUI de
SIMION en el PC de Windows mientras un script de recolección corre ahí. Cada corrida
reescribe `electrode_.PA0` con `fastadj`; una colisión GUI↔script (o un fastadj
interrumpido) corrompe el archivo y obliga a re-refinar (~40 min). Orden seguro:
matar/terminar scripts → usar GUI → relanzar scripts. Los datos (`dataset.csv`,
`beamline_results.csv`) no se pierden con un refine; solo se regeneran los campos.

**2 jul 2026 (madrugada) — planos de grabación funcionando + hallazgo crítico de
reproducibilidad**

- [x] `planes.rec` configurado en GUI y validado por CLI: checkpoint 1 (X=150) y
      checkpoint 2 (Z=150) graban bien. Formato por línea:
      `ion,evento,TOF,masa,carga,x,y,z,vt,azm,elv,ke` — evento 1024 = cruce X=150,
      evento 4096 = cruce Z=150. Comando:
      `simion --nogui fly --recording=planes.rec --recording-output=salida.txt ...`
- [x] Primer dato por etapas en el mejor punto: 500/500 iones cruzan checkpoint 1,
      solo 193/500 sobreviven el tramo bender→checkpoint 2, y ~25 llegan al detector.
      El bender es el cuello de botella (61% de pérdida), luego Einzel2→detector (87%
      de los sobrevivientes). Diagnóstico por etapas operativo.
- [x] El vuelo es casi determinista (3 vuelos idénticos: 25, 25, 28 hits) — el cono
      del `.fly2` usa semilla fija o casi.

⚠️ **HALLAZGO CRÍTICO**: tras el re-refine forzado (corrupción del .PA0), el campo NO
reprodujo los conteos del dataset en la región con señal: 45→25, 38→47, 20→9 (los ceros
y la señal débil sí: 6→5, 0→0). Los splats reportan `err(6–7) V` — la tolerancia de
convergencia por defecto del refine deja errores de solución de varios voltios, y en la
región tipo "aguja" eso baraja los conteos. Implicaciones:
1. El dataset de entrenamiento refleja el campo VIEJO; verificaciones nuevas, el NUEVO.
2. La estructura global del modelo sigue válida (dónde hay señal/dónde no); el detalle
   fino del pico quedó desactualizado.
3. Para el informe (término E): la "verdad" del simulador tiene ruido de solución; el
   gemelo debe absorberlo en su incertidumbre. Argumento fuerte a favor del GP binomial
   y de no perseguir la aguja.
En prueba: re-refine por CLI con settings por defecto para ver si reproduce el campo
original. Según resultado: (a) recolectar de nuevo solo la región con señal (~400
corridas, ~40 min; los ~600 ceros siguen válidos), o (b) apretar la convergencia del
refine y recalibrar. Decisión pendiente con el equipo por el costo de presupuesto.

**4 jul 2026 — refine NO reproducible (decisión tomada) + primer ciclo de control completo**

- [x] `verify_field.py` con 3er refine: la aguja se movió OTRA VEZ (45→25→34, 38→47→43,
      20→9→16; débil/ceros estables). **El refine de SIMION a convergencia por defecto
      (0.005 V) no es reproducible.** Ruido de solver ≈ ±10 hits en la región fina.
- [x] **DECISIONES**: (1) recalibración global CANCELADA (perseguiría ruido; ahorra ~500
      corridas); (2) **CAMPO CONGELADO** — regla de equipo: NO volver a refinar salvo
      corrupción del .PA0; (3) el ruido de solver se documenta en el informe (término E)
      y se trata como ruido de etiqueta.
- [x] `src/control.py` operativo: dirección + consigna inversa por ascenso de gradiente
      (autograd) multi-arranque + puntaje de robustez (media predicha bajo ±40 V).
- [x] Verificación en SIMION (campo congelado): candidato robusto → real 21; TODOS los
      candidatos especulativos (σ alta) → real 0: la incertidumbre del gemelo detecta
      espejismos, el filtro robusto los descarta. Consigna 15: reales 24/8/15.
- [x] `src/collect_local.py`: 80 corridas alrededor de los 2 puntos calientes (σ=30 V)
      en el campo congelado: 79/80 con señal, máx 36. Reentrenado: MAE externo 3.68;
      dirección v2: pred 24.4 → real 21 (calibración local mejoró).
- Conexión: el PC ahora se alcanza por **Tailscale: 100.107.200.99** (LAN 192.168.3.7 se
  cae si se desconecta el cable). MAC para WoL: d4:5d:64:5d:9e:62 (WoL aún no habilitado
  en Windows/BIOS — pendiente).

Presupuesto: +80 (local_v3) = **580 corridas de entrenamiento nuestras** (+500 Optuna).

**4 jul 2026 (tarde) — lazo local iteración 2: dirección real 41 hits**

- [x] `collect_local2.py`: 80 corridas más (σ=20 V) centradas en los mejores puntos
      frescos; la meseta del gemelo (V6≈V18≈−1000) resultó rica: **máx 51 hits** (récord
      del campo congelado). Total gastado: 660 corridas nuestras.
- [x] Reentrenado (MAE externo 3.62) + control v3: recomendación pred 25.7 → **real 41**
      (iteración anterior: 21). El argmax del gemelo transfiere aunque subprediga la
      magnitud — la meseta es real.
- [x] Consigna inversa con selección por robustez: reales 10 y 19 (objetivo 15) — error
      ~4-5 hits ≈ piso de ruido combinado (solver + binomial). Antes: 32/8.
- Candidato final actual (dirección): en `control_candidates.csv` fila 0
  (V6=V18≈−1000, robusto 23.7 predicho, 41 verificado).

Pendiente (en orden):
- [ ] Lazo local iteración 3 opcional (zoom σ=10-15 V sobre la cima 51) — rendimiento
      decreciente esperado, decidir según presupuesto del instructor.
- [ ] **Iterar el lazo local si hay presupuesto** (tanda de ~80 alrededor de los mejores
      puntos frescos → reentrenar → control.py → verificar): el mejor punto verificado va
      en 36 hits y el gemelo recomienda 21 — cerrar esa brecha es puro término C (30%).
- [ ] Consigna inversa: seleccionar candidato también por robustez local (los 3 actuales
      predicen ~15 pero dan 32/8/15 reales — caen en zonas ruidosas).
- [ ] Filtro de trayectorias con `planes.rec` sobre el candidato final (ya probado:
      graba bien; falta integrarlo a la selección).
- [ ] Datos por etapas (~100-150 corridas con `--recording=planes.rec`) + **modelo en
      cascada (Deep GP)** — diseño acordado: eslabón1 V3→momentos en X=150 (centroide,
      ancho, divergencia — el .rec ya graba posición Y velocidad); eslabón2
      momentos+V15,V9-12,V18→momentos en Z=150; eslabón3 momentos+V6→hits. Pasar
      MOMENTOS entre eslabones (no solo conteos) evita la pérdida de información entre
      fases. Cadena diferenciable de punta a punta: permite ajuste por etapas (estilo
      humano) + remate conjunto por gradiente. Stretch/diferenciador del informe; el
      gemelo 8D sigue siendo el entregable principal.
- [ ] Iteración 4 sugerida: barrido 1D de V6 (~20 corridas) — el diagnóstico por etapas
      mostró que el 87% de las pérdidas del punto recomendado están en Einzel2→detector.
- [ ] Figuras + informe + auto-puntaje (C, A, I, E, D, F, G).
- [ ] Confirmar presupuesto con el instructor. Habilitar WoL en el PC Windows.

**4 jul 2026 (noche) — gemelo por etapas construido y verificado**

- [x] `dataset_stages.csv`: 150 corridas con planes.rec (cadena completa por corrida).
- [x] `model_stages.py`: cadena de GPs (V→haz X=150→bender Z=150→detector), momentos
      entre eslabones, diferenciable. Optimizador humano (secuencial: 30 pred) + remate
      conjunto (47.8 pred) — el conjunto gana: los acoples entre etapas son reales.
- [x] **Verificación en SIMION**: transporte CLAVADO (n2: pred 325 vs real 323; centroide
      x2: pred 81.2 vs real 81.3 mm); hits 47.8 pred vs 32 real (etapa 3 = región del
      ruido de solver, consistente con lo conocido).
- [x] Decisión: el punto entregable sigue siendo el del gemelo 8D (40-44 verificados);
      el gemelo por etapas va al informe como modelo de INTERPRETACIÓN (transporte exacto,
      admisibilidad estructural, acoples medidos). Presupuesto: ~1055 corridas.

## Preguntas para el instructor

1. ¿Cuál es el presupuesto de evaluaciones? ¿Las 500 corridas ya hechas cuentan?
2. ¿La transmisión como cantidad es aceptable/suficientemente ambiciosa?
3. ¿El término D compara el gradiente en qué punto exactamente ("cerca de un buen punto de
   operación") — el óptimo nuestro o uno de referencia?
