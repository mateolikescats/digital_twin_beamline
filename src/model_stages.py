"""
Gemelo POR ETAPAS (cadena de GPs) + optimizador estilo humano
=============================================================

Modelo en cascada entrenado con dataset_stages.csv (150 corridas con
--recording=planes.rec en SIMION):

  Etapa 1:  V3  ->  forma del haz en X=150 (y1, z1, sy1, sz1)
            (la supervivencia ahí es 500/500 siempre: Einzel 1 no pierde iones,
             solo cambia la FORMA del haz — por eso se modelan los momentos)
  Etapa 2:  [momentos1] + V15, V9-12, V18  ->  n2 y forma en Z=150
            (x2, y2, sx2, elv2)
  Etapa 3:  [n2, momentos2] + V6  ->  hits en el detector

Cada eslabón es un GP exacto (Matérn 5/2 + ARD, GPyTorch) — se mantiene el
carácter gaussiano y toda la cadena es diferenciable de punta a punta.
Pasar MOMENTOS (no solo conteos) entre eslabones evita perder la información
de trayectoria entre fases.

OPTIMIZADOR en dos fases (la idea del "ajuste humano"):
  Fase A (secuencial, como sintonizaría una persona):
     1. V3: haz lo más enfocado posible en el checkpoint 1 (min sy1+sz1).
     2. V15, V9-12, V18: máxima supervivencia del bender (max n2 predicho).
     3. V6: máximos hits dados los momentos que llegan.
  Fase B (remate conjunto): ascenso por gradiente de los 8 voltajes A TRAVÉS
     de toda la cadena (autograd), arrancando de la solución humana + los
     mejores puntos conocidos. Captura los acoples que la fase A no ve.

La admisibilidad física viene por construcción: el optimizador solo "ve" hits
a través de la cadena checkpoint→checkpoint, así que una arquitectura absurda
(iones esquivando el bender) no tiene camino en el modelo para producir hits.

Salida: candidato final + cadena predicha, y stages_candidate.txt con la línea
fastadj para verificarlo en SIMION. Semillas fijas.
"""

import pathlib

import numpy as np
import pandas as pd
import torch
import gpytorch

BASE = pathlib.Path(__file__).resolve().parent
DATA = BASE.parent / "data" / "dataset_stages.csv"
OUT = BASE.parent / "stages_candidate.txt"

ELECTRODES = [3, 6, 9, 10, 11, 12, 15, 18]
V_MIN, V_MAX = -1000.0, 1000.0
SEED = 42
FIXED = {1: 500.0, 2: 0.0, 4: 0.0, 5: 0.0, 7: 0.0, 8: 0.0,
         13: 0.0, 14: 0.0, 16: 0.0, 17: 0.0, 19: -2000.0}

torch.manual_seed(SEED)
torch.set_default_dtype(torch.float64)

M1 = ["y1", "z1", "sy1", "sz1"]            # momentos en X=150
M2 = ["n2", "x2", "y2", "sx2", "elv2"]     # supervivencia + forma en Z=150
V_ST2 = ["V15", "V9", "V10", "V11", "V12", "V18"]


class Norm:
    """z-score reversible por columnas."""

    def __init__(self, arr):
        self.m = arr.mean(0)
        self.s = arr.std(0) + 1e-9

    def z(self, a):
        return (a - self.m) / self.s

    def un(self, a):
        return a * self.s + self.m


class BatchGP(gpytorch.models.ExactGP):
    """Un GP exacto por salida, en lote (batch). Matérn 5/2 + ARD."""

    def __init__(self, X, Y, lik):
        super().__init__(X, Y, lik)
        bs = torch.Size([Y.shape[0]])
        self.mean_module = gpytorch.means.ConstantMean(batch_shape=bs)
        self.covar_module = gpytorch.kernels.ScaleKernel(
            gpytorch.kernels.MaternKernel(nu=2.5, ard_num_dims=X.shape[-1],
                                          batch_shape=bs), batch_shape=bs)

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))


def fit_gp(Xz: torch.Tensor, Yz: torch.Tensor, iters=400):
    """Xz: (N,d) normalizado; Yz: (n_out,N) normalizado."""
    n_out = Yz.shape[0]
    Xb = Xz.unsqueeze(0).expand(n_out, -1, -1)
    lik = gpytorch.likelihoods.GaussianLikelihood(
        batch_shape=torch.Size([n_out]))
    gp = BatchGP(Xb, Yz, lik)
    gp.train(); lik.train()
    opt = torch.optim.Adam(gp.parameters(), lr=0.08)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(lik, gp)
    for _ in range(iters):
        opt.zero_grad()
        loss = -mll(gp(Xb), Yz).sum()
        loss.backward()
        opt.step()
    gp.eval(); lik.eval()
    return gp


def gp_pred(gp, Xz: torch.Tensor):
    """(media, std) predichas (n_out, M), diferenciables. Limpia el caché para
    poder hacer backward repetido durante la optimización."""
    gp.prediction_strategy = None
    n_out = gp.train_inputs[0].shape[0]
    with gpytorch.settings.fast_pred_var(False):
        post = gp(Xz.unsqueeze(0).expand(n_out, -1, -1))
        return post.mean, post.variance.clamp(min=1e-12).sqrt()


def gp_mean(gp, Xz: torch.Tensor) -> torch.Tensor:
    return gp_pred(gp, Xz)[0]


class StagedTwin:
    def __init__(self, df: pd.DataFrame):
        ok = df[df["state"] == "COMPLETE"].copy()
        ok2 = ok[ok["n2"] > 0].copy()      # etapas 2/3 solo con haz vivo
        print(f"Entrenamiento: {len(ok)} corridas (con haz en Z=150: {len(ok2)})")

        # --- etapa 1: V3 -> momentos1 (todas las corridas) ---
        self.nx1 = Norm(ok[["V3"]].values)
        self.ny1 = Norm(ok[M1].values)
        self.gp1 = fit_gp(torch.tensor(self.nx1.z(ok[["V3"]].values)),
                          torch.tensor(self.ny1.z(ok[M1].values).T))

        # --- etapa 2: momentos1 + voltajes de bender/placas -> n2 + momentos2
        X2 = ok2[M1 + V_ST2].values
        self.nx2 = Norm(X2)
        self.ny2 = Norm(ok2[M2].values)
        self.gp2 = fit_gp(torch.tensor(self.nx2.z(X2)),
                          torch.tensor(self.ny2.z(ok2[M2].values).T))

        # --- etapa 3: n2 + momentos2 + V6 -> hits ---
        X3 = ok2[M2 + ["V6"]].values
        self.nx3 = Norm(X3)
        self.ny3 = Norm(ok2[["hits"]].values)
        self.gp3 = fit_gp(torch.tensor(self.nx3.z(X3)),
                          torch.tensor(self.ny3.z(ok2[["hits"]].values).T))

    # --- cadena diferenciable: V (n,8) en voltios -> predicciones ------------
    def chain(self, V: torch.Tensor):
        t = lambda n: (torch.tensor(n.m), torch.tensor(n.s))
        m1m, m1s = t(self.ny1); x2m, x2s = t(self.nx2)
        m2m, m2s = t(self.ny2); x3m, x3s = t(self.nx3)
        hm, hs = t(self.ny3); x1m, x1s = t(self.nx1)

        v3 = V[:, 0:1]; v6 = V[:, 1:2]
        vst2 = V[:, [6, 2, 3, 4, 5, 7]]     # V15,V9,V10,V11,V12,V18

        mom1 = gp_mean(self.gp1, (v3 - x1m) / x1s).T * m1s + m1m
        in2 = torch.cat([mom1, vst2], 1)
        mu2, sd2 = gp_pred(self.gp2, (in2 - x2m) / x2s)
        mom2 = mu2.T * m2s + m2m
        sig_n2 = sd2.T[:, 0] * m2s[0]           # incertidumbre de n2 (iones)
        n2 = mom2[:, 0:1].clamp(0.0, 500.0)
        in3 = torch.cat([n2, mom2[:, 1:]], 1)
        in3 = torch.cat([in3, v6], 1)
        mu3, sd3 = gp_pred(self.gp3, (in3 - x3m) / x3s)
        hits = mu3.T * hs + hm
        sig_hits = sd3.T[:, 0] * hs[0]
        # física dura: no puede llegar más de lo que sobrevive el bender
        hits = torch.minimum(hits.clamp(0.0, 500.0), n2)
        # incertidumbre total de la cadena (para penalizar espejismos)
        sigma = sig_n2 + sig_hits
        return mom1, n2, mom2, hits.squeeze(-1), sigma


def settings_string(volts):
    order = [3, 6, 9, 10, 11, 12, 15, 18]
    allv = {**FIXED, **{n: float(v) for n, v in zip(order, volts)}}
    return ",".join(f"{n}={v}" for n, v in sorted(allv.items()))


def main():
    df = pd.read_csv(DATA)
    twin = StagedTwin(df)
    rng = np.random.default_rng(SEED)

    # CAJA DE CONFIANZA: buscar solo dentro de la envolvente muestreada.
    # Lección aprendida (verificado en SIMION): sin esto, el gradiente se sale
    # del territorio con datos y el GP extrapola espejismos (predijo n2=321
    # donde el real fue 0). El gemelo por etapas solo es válido donde midió.
    ok2 = df[(df.state == "COMPLETE") & (df.n2 > 0)]
    Vcols = [f"V{n}" for n in ELECTRODES]
    lo = torch.tensor(ok2[Vcols].min().values)
    hi = torch.tensor(ok2[Vcols].max().values)
    print("Caja de confianza (V):",
          {c: f"[{a:.0f},{b:.0f}]" for c, a, b in
           zip(Vcols, lo.numpy(), hi.numpy())})

    # ================= FASE A: ajuste humano secuencial ======================
    print("\nFASE A — ajuste secuencial (como un humano):")
    # 1. V3: haz enfocado en checkpoint 1 (dentro de la caja)
    v3g = torch.linspace(float(lo[0]), float(hi[0]), 401).unsqueeze(1)
    z = (v3g - torch.tensor(twin.nx1.m)) / torch.tensor(twin.nx1.s)
    with torch.no_grad():
        m1 = gp_mean(twin.gp1, z).T * torch.tensor(twin.ny1.s) + \
             torch.tensor(twin.ny1.m)
    foco = m1[:, 2] + m1[:, 3]              # sy1 + sz1
    v3_h = float(v3g[foco.argmin()])
    print(f"  1. V3 = {v3_h:.0f} V  (haz más angosto en X=150: "
          f"{float(foco.min()):.2f} mm)")

    # 2. bender+placas: max n2, con V3 fijo (gradiente multi-arranque 6D)
    def opt_seq(idx_libres, V0, objetivo, pasos=300):
        V = torch.tensor(V0.copy())
        libre = V[:, idx_libres].clone().requires_grad_(True)
        opt = torch.optim.Adam([libre], lr=15.0)
        for _ in range(pasos):
            opt.zero_grad()
            Vf = V.clone(); Vf[:, idx_libres] = libre
            loss = objetivo(Vf)
            loss.backward()
            opt.step()
            with torch.no_grad():
                libre.copy_(torch.max(torch.min(libre, hi[idx_libres]),
                                      lo[idx_libres]))
        Vf = V.clone()
        with torch.no_grad():
            Vf[:, idx_libres] = libre
        return Vf

    seeds = ok2.nlargest(16, "n2")[Vcols].values
    V0 = seeds.copy(); V0[:, 0] = v3_h
    Vb = opt_seq([2, 3, 4, 5, 6, 7], V0,
                 lambda Vf: -twin.chain(Vf)[1].sum())
    with torch.no_grad():
        n2b = twin.chain(Vb)[1].squeeze(-1)
    best_b = int(n2b.argmax())
    print(f"  2. bender+placas: n2 predicho = {float(n2b[best_b]):.0f}/500")

    # 3. V6: max hits con todo lo demás fijo
    V0 = Vb[best_b:best_b + 1].numpy().repeat(21, 0)
    V0[:, 1] = np.linspace(V_MIN, 0, 21)
    Vh = opt_seq([1], V0, lambda Vf: -twin.chain(Vf)[3].sum(), pasos=150)
    with torch.no_grad():
        hh = twin.chain(Vh)[3]
    best_h = int(hh.argmax())
    v_humano = Vh[best_h].numpy()
    print(f"  3. V6 = {v_humano[1]:.0f} V -> hits predichos (cadena): "
          f"{float(hh[best_h]):.1f}")

    # ================= FASE B: remate conjunto 8D ============================
    print("\nFASE B — remate conjunto (gradiente por toda la cadena):")
    tops = ok2.nlargest(15, "hits")[Vcols].values
    starts = np.vstack([v_humano[None], tops,
                        rng.uniform(lo.numpy(), hi.numpy(), (16, 8))])
    V = torch.tensor(starts, requires_grad=True)
    opt = torch.optim.Adam([V], lr=12.0)
    for _ in range(400):
        opt.zero_grad()
        # objetivo penalizado: hits esperados MENOS incertidumbre de la cadena
        # (un espejismo tiene sigma grande -> deja de ser atractivo)
        _, _, _, h, sig = twin.chain(V)
        loss = -(h - 1.0 * sig).sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            V.copy_(torch.max(torch.min(V, hi), lo))
    with torch.no_grad():
        mom1, n2, mom2, hits, sig = twin.chain(V)
    k = int((hits - sig).argmax())
    vf = V[k].detach().numpy()
    print(f"  mejor conjunto: hits predichos {float(hits[k]):.1f} | "
          f"cadena: 500 -> n2={float(n2[k]):.0f} -> hits")
    print(f"  centroide predicho en Z=150: x2={float(mom2[k,1]):.1f} mm, "
          f"ancho sx2={float(mom2[k,3]):.2f} mm, elv2={float(mom2[k,4]):.2f}")
    print("  voltajes:", {f"V{n}": round(float(v), 1)
                          for n, v in zip(ELECTRODES, vf)})

    OUT.write_text(settings_string(vf) + "\n")
    print(f"\nfastadj guardado en {OUT.name} — verificar en SIMION con planes.rec.")


if __name__ == "__main__":
    main()
