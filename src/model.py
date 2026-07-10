"""
Gemelo digital del beamline  —  Proceso Gaussiano con verosimilitud BINOMIAL
============================================================================

POR QUÉ ESTA ARQUITECTURA (la defensa corta, para el informe)
-------------------------------------------------------------
Los iones son clásicos y no interactúan entre sí (15 eV, sin carga espacial):
el transporte por el campo es determinista, y lo único aleatorio son las
condiciones iniciales (el cono de 15° del .fly2). Entonces cada uno de los 500
iones llega al detector de forma INDEPENDIENTE con la misma probabilidad p(V):

        hits  ~  Binomial(500, p(V)),     p(V) suave y determinista.

Este modelo respeta esa estructura en vez de ignorarla:

  * Un GP latente  f(V)  modela el logit de la probabilidad:  p = sigmoide(f).
    -> la predicción vive SIEMPRE en [0, 500]: admisibilidad física por
       construcción (término G de la rúbrica), sin recortes artificiales.
  * La verosimilitud binomial sabe que una corrida con p≈0.5 es más ruidosa
    (varianza 500·p·(1-p)) que una con p≈0: pondera cada dato como corresponde,
    cosa que un GP con ruido gaussiano constante no puede hacer.
  * El GP da incertidumbre que CRECE lejos de los datos (término E, honestidad).
  * Todo es PyTorch -> gradiente exacto d(hits)/d(V) por autograd (término D).

Dimensionalidad: 8 entradas es terreno cómodo para un GP (la "maldición" pega
de ~20D en adelante); con kernel Matérn ARD el modelo además aprende qué
electrodos importan más (un length-scale por electrodo, interpretable).

DETERMINISMO: la predicción usa cuadratura de Gauss-Hermite (no Monte Carlo),
así que predecir dos veces da exactamente lo mismo (regla §7.6). Semillas fijas.

DATOS: lee dataset.csv (de collect_data.py) y/o beamline_results.csv (Optuna),
los que existan en data/. La verificación (split='verify') se aparta sola y
NUNCA entra al entrenamiento.

USO:
    python model.py            # entrena, valida, guarda emulator.pt
    from model import BeamlineEmulator
    em = BeamlineEmulator.load("emulator.pt")
    hits, sigma = em.predict(V)     # V: array (8,) o (n, 8) de voltios
    g = em.grad(V)                  # d(hits)/d(V), array (8,)
"""

import pathlib

import numpy as np
import pandas as pd
import torch
import gpytorch
from gpytorch.likelihoods.likelihood import _OneDimensionalLikelihood

# =============================================================================
#  CONFIG
# =============================================================================

BASE_DIR = pathlib.Path(__file__).resolve().parent
DATA_DIR = BASE_DIR.parent / "data"
MODEL_PATH = BASE_DIR.parent / "emulator.pt"

ELECTRODES = [3, 6, 9, 10, 11, 12, 15, 18]
V_MIN, V_MAX = -1000.0, 1000.0
N_IONS = 500                 # iones por corrida (el "n" de la binomial)

SEED = 42
TRAIN_ITERS = 800
LEARNING_RATE = 0.03
VAL_FRACTION = 0.2           # 20% apartado para validar (además del split verify)

# --- escalabilidad a alta dimensión -----------------------------------------
# El reto forma para problemas con MUCHAS más perillas que 8. Por eso este
# archivo trae DOS arquitecturas con la misma interfaz y las compara:
#   "gp"  : GP binomial directo sobre los 8 voltajes, con ARD (un length-scale
#           por dimensión: el kernel aprende solo qué perillas importan y
#           "apaga" las irrelevantes — la herramienta clásica hasta ~20D).
#   "dkl" : Deep Kernel Learning — una red pequeña comprime las entradas a un
#           espacio latente de LATENT_DIM dimensiones y el GP opera ahí.
#           La receta que escala: con 100 electrodos cambia solo la primera
#           capa de la red; el GP (y su incertidumbre) queda intacto.
#           Es lo que se usa en laboratorios de aceleradores reales.
# main() entrena ambas y guarda la que valide mejor en la región informativa.
LATENT_DIM = 3               # dimensión del espacio latente del DKL

torch.manual_seed(SEED)
torch.set_default_dtype(torch.float64)   # GPs agradecen doble precisión


# =============================================================================
#  DATOS  (acepta los dos formatos del proyecto)
# =============================================================================

def _read_any(path: pathlib.Path) -> pd.DataFrame | None:
    """Devuelve DataFrame con columnas V3..V18, hits — o None si no existe."""
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "params_V3" in df.columns:            # formato Optuna (beamline_results.csv)
        df = df[df["state"] == "COMPLETE"]
        out = pd.DataFrame({f"V{n}": df[f"params_V{n}"] for n in ELECTRODES})
        out["hits"] = df["value"].values
        out["split"] = "train"
        return out
    if "V3" in df.columns:                   # formato collect_data.py (dataset.csv)
        df = df[df["state"] == "COMPLETE"]
        cols = [f"V{n}" for n in ELECTRODES] + ["hits", "split"]
        return df[cols].copy()
    raise ValueError(f"Formato de columnas no reconocido en {path}")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, verify). Une todo lo que haya en data/; verify jamás entrena."""
    frames = []
    for name in ("dataset.csv", "beamline_results.csv"):
        for folder in (DATA_DIR, BASE_DIR.parent):
            df = _read_any(folder / name)
            if df is not None:
                print(f"Leído {folder / name}: {len(df)} corridas")
                frames.append(df)
                break
    if not frames:
        raise FileNotFoundError(
            f"No hay datos. Copia dataset.csv y/o beamline_results.csv a {DATA_DIR}/")
    full = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=[f"V{n}" for n in ELECTRODES])
    train = full[full["split"] == "train"].reset_index(drop=True)
    verify = full[full["split"] == "verify"].reset_index(drop=True)
    return train, verify


# =============================================================================
#  MODELO
# =============================================================================

class BinomialLikelihood(_OneDimensionalLikelihood):
    """hits ~ Binomial(N_IONS, sigmoide(f)). GPyTorch no la trae; son 6 líneas.
    La clase base resuelve las integrales sobre f con cuadratura Gauss-Hermite."""

    def __init__(self, trials: int):
        super().__init__()
        self.trials = trials

    def forward(self, function_samples, **kwargs):
        return torch.distributions.Binomial(
            total_count=self.trials, logits=function_samples)


class _FeatureExtractor(torch.nn.Module):
    """Red del DKL: comprime las entradas al espacio latente donde vive el GP.
    Para escalar a un beamline con más electrodos solo cambia dim_in.
    (Mejora) Incluye una capa ARD inicial para escalar los voltajes."""

    def __init__(self, dim_in: int = len(ELECTRODES), dim_latent: int = LATENT_DIM):
        super().__init__()
        # ARD weights (una escala por voltaje)
        self.ard_weights = torch.nn.Parameter(torch.ones(dim_in))
        
        self.net = torch.nn.Sequential(
            torch.nn.Linear(dim_in, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, dim_latent),
        )

    def forward(self, x):
        # Escalar los inputs emulando el Automatic Relevance Determination
        x_scaled = x * self.ard_weights
        return self.net(x_scaled)


class _LatentGP(gpytorch.models.ApproximateGP):
    """GP variacional sobre el logit. Variacional porque la binomial no es
    gaussiana y el posterior exacto no tiene forma cerrada; los puntos
    inductores (128) mantienen el costo bajo aunque crezca el dataset.
    Si recibe un extractor (DKL), el kernel opera sobre el espacio latente y suma un kernel lineal."""

    def __init__(self, inducing_points: torch.Tensor,
                 feature_extractor: torch.nn.Module | None = None):
        dist = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0))
        strategy = gpytorch.variational.VariationalStrategy(
            self, inducing_points, dist, learn_inducing_locations=True)
        super().__init__(strategy)
        self.feature_extractor = feature_extractor
        
        self.mean_module = gpytorch.means.ConstantMean()
        
        if feature_extractor is not None:
            # Kernel Aditivo: Matern en espacio Latente + Matern en espacio Crudo (ARD)
            self.covar_dkl = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=LATENT_DIM))
            self.covar_raw = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=len(ELECTRODES)))
        else:
            self.covar_module = gpytorch.kernels.ScaleKernel(
                gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=len(ELECTRODES)))

    def forward(self, x):
        mean = self.mean_module(x)
        if self.feature_extractor is not None:
            # Pasa por DKL y suma la covarianza del espacio latente y del crudo
            z = self.feature_extractor(x)
            covar = self.covar_dkl(z) + self.covar_raw(x)
        else:
            covar = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, covar)


class BeamlineEmulator:
    """Interfaz para el resto del equipo (contrato del PLAN.md):
         predict(V) -> (hits_medios, sigma_hits)   determinista, en [0, 500]
         grad(V)    -> d(hits)/d(V)                exacto, por autograd
    """

    # nodos/pesos de Gauss-Hermite para integrar sigmoide(f) sobre el posterior
    # de f de forma DETERMINISTA (sin Monte Carlo)
    _GH_NODES = 40

    def __init__(self, arch: str = "gp"):
        assert arch in ("gp", "dkl")
        self.arch = arch
        self.model: _LatentGP | None = None
        self.likelihood = BinomialLikelihood(N_IONS)
        nodes, weights = np.polynomial.hermite_e.hermegauss(self._GH_NODES)
        self._nodes = torch.tensor(nodes)          # para N(0,1): probabilistas
        self._weights = torch.tensor(weights / np.sqrt(2 * np.pi))

    # --- escalado: voltios [-1000,1000] -> [-1,1] (consejo explícito del PDF) --
    @staticmethod
    def _scale(V: torch.Tensor) -> torch.Tensor:
        return (V - (V_MIN + V_MAX) / 2) / ((V_MAX - V_MIN) / 2)

    def fit(self, V_train: np.ndarray, hits_train: np.ndarray,
            iters: int = TRAIN_ITERS, verbose: bool = True):
        X = self._scale(torch.tensor(V_train))
        y = torch.tensor(hits_train)

        # puntos inductores: submuestra de los datos (cubre donde hay datos)
        n_ind = min(128, len(X))
        idx = torch.randperm(len(X))[:n_ind]
        extractor = _FeatureExtractor() if self.arch == "dkl" else None
        self.model = _LatentGP(X[idx].clone(), extractor)

        self.model.train(); self.likelihood.train()
        opt = torch.optim.Adam(
            list(self.model.parameters()) + list(self.likelihood.parameters()),
            lr=LEARNING_RATE)
        mll = gpytorch.mlls.VariationalELBO(self.likelihood, self.model, num_data=len(y))

        for i in range(iters):
            opt.zero_grad()
            loss = -mll(self.model(X), y)
            loss.backward()
            opt.step()
            if verbose and (i + 1) % 100 == 0:
                print(f"  iter {i + 1}/{iters}  ELBO={-loss.item():.3f}")
        self.model.eval(); self.likelihood.eval()

    # --- núcleo diferenciable: V -> (media_hits, var_hits) ----------------------
    def _predict_torch(self, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # GPyTorch memoiza tensores en la estrategia variacional; sin limpiar,
        # un segundo backward() sobre el mismo caché revienta (optimización
        # iterativa sobre el gemelo). Limpiar no cambia el resultado.
        from gpytorch.utils.memoize import clear_cache_hook
        clear_cache_hook(self.model.variational_strategy)
        latent = self.model(self._scale(V))
        mu, sigma = latent.mean, latent.stddev
        # E[p] y E[p²] integrando la sigmoide sobre f ~ N(mu, sigma²) por cuadratura
        f = mu.unsqueeze(-1) + sigma.unsqueeze(-1) * self._nodes   # (n, GH)
        p = torch.sigmoid(f)
        Ep = (p * self._weights).sum(-1)
        Ep2 = (p ** 2 * self._weights).sum(-1)
        var_p = (Ep2 - Ep ** 2).clamp(min=0.0)
        mean_hits = N_IONS * Ep
        # varianza total = incertidumbre del modelo + ruido binomial de conteo
        var_hits = N_IONS ** 2 * var_p + N_IONS * Ep * (1 - Ep)
        return mean_hits, var_hits

    def predict(self, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """V: (8,) o (n, 8) en voltios. Devuelve (hits_medios, sigma_hits)."""
        V = np.atleast_2d(np.asarray(V, dtype=float))
        with torch.no_grad():
            m, v = self._predict_torch(torch.tensor(V))
        return m.numpy().squeeze(), np.sqrt(v.numpy()).squeeze()

    def grad(self, V: np.ndarray) -> np.ndarray:
        """Gradiente exacto d(hits_medios)/d(V) en voltios^-1 (término D)."""
        Vt = torch.tensor(np.atleast_2d(np.asarray(V, dtype=float)),
                          requires_grad=True)
        mean_hits, _ = self._predict_torch(Vt)
        mean_hits.sum().backward()
        return Vt.grad.numpy().squeeze()

    # --- persistencia ------------------------------------------------------------
    def save(self, path=MODEL_PATH):
        torch.save({"arch": self.arch,
                    "model": self.model.state_dict(),
                    "likelihood": self.likelihood.state_dict(),
                    "inducing": self.model.variational_strategy.inducing_points},
                   path)
        print(f"Modelo guardado en {path} (arquitectura: {self.arch})")

    @classmethod
    def load(cls, path=MODEL_PATH) -> "BeamlineEmulator":
        ckpt = torch.load(path, weights_only=False)
        em = cls(ckpt.get("arch", "gp"))
        extractor = _FeatureExtractor() if em.arch == "dkl" else None
        em.model = _LatentGP(ckpt["inducing"], extractor)
        em.model.load_state_dict(ckpt["model"])
        em.likelihood.load_state_dict(ckpt["likelihood"])
        em.model.eval(); em.likelihood.eval()
        return em


# =============================================================================
#  ENTRENAMIENTO + VALIDACIÓN
# =============================================================================

def validate(em: BeamlineEmulator, X_val, y_val) -> float:
    """Métricas de validación. Devuelve el MAE en la región informativa,
    que es el criterio de selección (el término A de la rúbrica se mide ahí)."""
    pred, sigma = em.predict(X_val)
    err = pred - y_val
    mask = y_val > 0
    mae_inf = float(np.abs(err[mask]).mean())
    print(f"  MAE global:              {np.abs(err).mean():.2f} hits")
    print(f"  MAE región informativa:  {mae_inf:.2f} hits ({mask.sum()} puntos)")
    print(f"  RMSE global:             {np.sqrt((err ** 2).mean()):.2f} hits")
    # calibración de la incertidumbre: ~68% de los errores deberían caer en ±1sigma
    print(f"  Calibración |err|<1sigma:    {(np.abs(err) < sigma).mean() * 100:.0f}%"
          f" (ideal ~68%)")
    return mae_inf


def main():
    print("Gemelo digital: GP binomial vs DKL binomial (GPyTorch)")
    train, verify = load_data()
    Vcols = [f"V{n}" for n in ELECTRODES]
    X, y = train[Vcols].values, train["hits"].values
    print(f"Entrenamiento: {len(X)} corridas | con señal: {(y > 0).sum()} "
          f"| máx hits: {y.max():.0f}")

    # separar validación interna (reproducible)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(X))
    n_val = int(len(X) * VAL_FRACTION)
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # --- entrenar y validar las dos arquitecturas -------------------------------
    results = {}
    for arch in ("gp", "dkl"):
        torch.manual_seed(SEED)
        print(f"\n--- Arquitectura '{arch}': entrenando con {len(tr_idx)} puntos ---")
        cand = BeamlineEmulator(arch)
        cand.fit(X[tr_idx], y[tr_idx], verbose=False)
        print(f"=== Validación '{arch}' (20% apartado) ===")
        results[arch] = (cand, validate(cand, X[val_idx], y[val_idx]))

    best_arch = min(results, key=lambda a: results[a][1])
    em = results[best_arch][0]
    print(f"\n>>> Gana '{best_arch}' "
          f"(MAE informativo {results[best_arch][1]:.2f} vs "
          f"{results[max(results, key=lambda a: results[a][1])][1]:.2f})")

    # --- importancia por electrodo (ARD): la historia de alta dimensión ---------
    if best_arch == "gp":
        ls = em.model.covar_module.base_kernel.lengthscale.detach().numpy().ravel()
        importance = 1.0 / ls
        importance /= importance.max()
        print("\n=== Importancia por electrodo (ARD, 1/length-scale) ===")
        for n, imp in sorted(zip(ELECTRODES, importance), key=lambda t: -t[1]):
            print(f"  V{n:<3} {'#' * int(20 * imp)} {imp:.2f}")

    # --- honestidad / extrapolación (término E) ---------------------------------
    corner = np.full(8, 1000.0)
    m_c, s_c = em.predict(corner)
    best = X[np.argmax(y)]
    m_b, s_b = em.predict(best)
    print("\n=== Honestidad ===")
    print(f"En el mejor punto conocido: {m_b:.1f} +/- {s_b:.1f} (real: {y.max().item():.0f})")
    print(f"En esquina extrema (+1000^8): {m_c:.1f} +/- {s_c:.1f} (sigma debe ser claramente mayor)")

    # --- gradiente (término D): autograd vs diferencia finita del propio modelo -
    g = em.grad(best)
    fd = np.zeros(8)
    h = 1.0  # 1 V
    for i in range(8):
        vp, vm = best.copy(), best.copy()
        vp[i] += h; vm[i] -= h
        fd[i] = (em.predict(vp)[0] - em.predict(vm)[0]) / (2 * h)
    rel = np.abs(g - fd).max() / (np.abs(fd).max() + 1e-12)
    print("\n=== Gradiente (autograd vs dif. finita interna) ===")
    print(f"d(hits)/dV en mejor punto: {np.round(g, 4)}")
    print(f"error relativo max: {rel:.2e}  (debe ser ~0; la comparacion contra "
          f"SIMION la hace control.py)")

    # --- admisibilidad (término G) ----------------------------------------------
    probe = rng.uniform(V_MIN, V_MAX, size=(2000, 8))
    pm, _ = em.predict(probe)
    print(f"\n=== Admisibilidad: 2000 puntos aleatorios ===")
    print(f"min pred: {pm.min():.2f} | max pred: {pm.max():.2f} "
          f"(garantizado en [0, {N_IONS}] por la sigmoide)")

    # reentrenar con TODO y guardar
    print(f"\nReentrenando '{best_arch}' con el 100% de los datos...")
    torch.manual_seed(SEED)
    em_final = BeamlineEmulator(best_arch)
    em_final.fit(X, y, verbose=False)
    em_final.save()

    if len(verify) > 0:
        pv, _ = em_final.predict(verify[Vcols].values)
        ev = pv - verify["hits"].values
        print(f"\nVerificación externa ({len(verify)} pts, nunca entrenados): "
              f"MAE = {np.abs(ev).mean():.2f} hits")


if __name__ == "__main__":
    main()
