# -*- coding: utf-8 -*-
"""
Pronóstico semanal de dengue por departamento (Perú) - pipeline de datos, baselines y modelos.
Secciones: 1) panel  2) variables  3) partición  4) baselines  5) modelos (Ridge, XGBoost, LightGBM, RF)
           6) optimización con Optuna + TimeSeriesSplit  7) LSTM (PyTorch)
"""
import datetime as dt
import numpy as np, pandas as pd

SEMILLA = 42
EXCLUIR = ["AREQUIPA", "APURIMAC", "MOQUEGUA"]          # sin transmisión sostenida
HORIZONTES = [1, 2, 3, 4]
REZAGOS = list(range(1, 9))

# ---------------------------------------------------------------- 1) panel
def _inicio_semana_epi(anio):
    """Domingo de inicio de la SE 1 (calendario epidemiológico MMWR)."""
    ene1 = dt.date(anio, 1, 1)
    dia = (ene1.weekday() + 1) % 7                      # domingo = 0
    inicio = ene1 - dt.timedelta(days=dia)
    return inicio + dt.timedelta(days=7) if dia > 3 else inicio

def construir_panel(csv_path, anio_ini=2010, anio_fin=2025):
    df = pd.read_csv(csv_path, usecols=["departamento", "ano", "semana", "ubigeo"], dtype={"ubigeo": str})
    df["cod_dep"] = df.ubigeo.str.zfill(6).str[:2]       # clave por ubigeo, no por nombre
    df = df[df.ano.between(anio_ini, anio_fin)]
    nombres = df.groupby("cod_dep").departamento.agg(lambda s: s.mode()[0])
    cuenta = (df.groupby(["cod_dep", "ano", "semana"]).size().rename("casos").reset_index()
                .rename(columns={"ano": "anio"}))
    filas = []
    for a in range(anio_ini, anio_fin + 1):
        n = (_inicio_semana_epi(a + 1) - _inicio_semana_epi(a)).days // 7
        filas += [(a, s, _inicio_semana_epi(a) + dt.timedelta(days=7 * (s - 1))) for s in range(1, n + 1)]
    cal = pd.DataFrame(filas, columns=["anio", "semana", "fecha"])
    deps = sorted(cuenta.cod_dep.unique())
    base = pd.MultiIndex.from_product([deps, range(len(cal))]).to_frame(index=False)
    base.columns = ["cod_dep", "i"]
    base = base.join(cal, on="i").drop(columns="i")
    p = base.merge(cuenta, on=["cod_dep", "anio", "semana"], how="left").fillna({"casos": 0})
    p["casos"] = p.casos.astype(int)                     # ausencia de registro = 0 casos
    p["departamento"] = p.cod_dep.map(nombres)
    return p.sort_values(["cod_dep", "fecha"]).reset_index(drop=True)

# ------------------------------------------------------------ 2) variables
def aumento_relevante(p, anios_previos=5, minimo=5):
    """Casos > Q3 de la misma SE en los 5 años previos (canal endémico) y >= 5 casos."""
    pv = p.pivot_table(index=["cod_dep", "semana"], columns="anio", values="casos")
    q3 = pd.DataFrame(index=pv.index, columns=pv.columns, dtype=float)
    for a in pv.columns:
        prev = [c for c in range(a - anios_previos, a) if c in pv.columns]
        if len(prev) == anios_previos:
            q3[a] = pv[prev].quantile(0.75, axis=1)
    q3 = q3.stack().rename("umbral").reset_index()
    p = p.merge(q3, on=["cod_dep", "semana", "anio"], how="left")
    p["aumento"] = np.where(p.umbral.notna(), ((p.casos > p.umbral) & (p.casos >= minimo)).astype(float), np.nan)
    return p

def construir_variables(p):
    p = p[~p.departamento.isin(EXCLUIR)].sort_values(["cod_dep", "fecha"]).copy()
    g = p.groupby("cod_dep")
    p["log_casos"] = np.log1p(p.casos)
    for k in REZAGOS:
        p[f"lag_{k}"] = g.log_casos.shift(k)
    for w in (4, 8):                       # medias móviles: solo información pasada (incluye t)
        p[f"media_{w}"] = g.log_casos.transform(lambda s: s.rolling(w).mean())
    p["sem_sin"] = np.sin(2 * np.pi * p.semana / 52)
    p["sem_cos"] = np.cos(2 * np.pi * p.semana / 52)
    for h in HORIZONTES:
        p[f"y_h{h}"] = g.log_casos.shift(-h)              # objetivo: log1p(casos en t+h)
        p[f"d_h{h}"] = p[f"y_h{h}"] - p.log_casos         # variación respecto del nivel actual
        p[f"casos_h{h}"] = g.casos.shift(-h)
    p = aumento_relevante(p)
    g = p.groupby("cod_dep")
    for h in HORIZONTES:                   # umbral y etiqueta de la semana objetivo t+h
        p[f"umbral_h{h}"] = g.umbral.shift(-h)
        p[f"aumento_h{h}"] = g.aumento.shift(-h)
    p["departamento"] = p.departamento.astype("category")
    return p.dropna(subset=["lag_8", "y_h4"]).reset_index(drop=True)

COLUMNAS_X = (["log_casos"] + [f"lag_{k}" for k in REZAGOS] + ["media_4", "media_8", "sem_sin", "sem_cos"])

# ------------------------------------------------------------ 3) partición
def particionar(d):
    """Partición cronológica por año de la semana de origen."""
    return (d[d.anio <= 2022], d[d.anio == 2023], d[d.anio >= 2024])

# ------------------------------------------------------------- 4) baselines
def mae_baselines(d, p_completo):
    """MAE (casos por departamento-semana) de persistencia y estacional ingenuo."""
    ref = p_completo.set_index(["cod_dep", "fecha"]).casos
    out = {}
    for h in HORIZONTES:
        pers = (d.casos - d[f"casos_h{h}"]).abs().mean()
        objetivo = d.fecha + pd.to_timedelta(7 * h - 364, unit="D")   # misma SE del año anterior
        est = ref.reindex(list(zip(d.cod_dep, objetivo))).to_numpy()
        out[h] = (pers, np.nanmean(np.abs(est - d[f"casos_h{h}"].to_numpy())))
    return out


# -------------------------------------------------------------- métricas
def a_casos(pred_log):
    return np.clip(np.expm1(pred_log), 0, None)           # se revierte log1p

def objetivo(d, h, delta=True):
    """delta=True: se predice la variación log(1+casos[t+h]) - log(1+casos[t]);
    permite que los árboles extrapolen por encima de los niveles vistos en entrenamiento."""
    return d[f"d_h{h}"] if delta else d[f"y_h{h}"]

def reconstruir(pred, d, delta=True):
    return pred + d.log_casos.to_numpy() if delta else pred

def metricas(d, pred_log, h):
    real, pred = d[f"casos_h{h}"].to_numpy(), a_casos(pred_log)
    mae, rmse = np.abs(real - pred).mean(), np.sqrt(((real - pred) ** 2).mean())
    mase = mae / (d.casos - real).abs().mean()            # frente a persistencia (<1 = mejora)
    return {"MAE": mae, "RMSE": rmse, "MASE": mase}

def metricas_alerta(d, pred_log, h):
    """Aumento relevante: la predicción supera el umbral del canal endémico (y >= 5 casos)."""
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
    m = d[f"aumento_h{h}"].notna().to_numpy()
    y = d.loc[m, f"aumento_h{h}"].astype(int)
    yhat = ((a_casos(pred_log)[m] > d.loc[m, f"umbral_h{h}"]) & (a_casos(pred_log)[m] >= 5)).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    return {"precision": pr, "recall": rc, "F1": f1}, confusion_matrix(y, yhat, labels=[0, 1])

# ---------------------------------------------------------------- 5) modelos
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import lightgbm as lgb

def matriz_lineal(d, deps):
    """One-hot del departamento para Ridge y Random Forest (categórica nativa en XGBoost/LightGBM)."""
    X = d[COLUMNAS_X].copy()
    for dep in deps:
        X[f"dep_{dep}"] = (d.departamento.astype(str) == dep).astype(float)
    return X

def modelo_ridge(alpha=1.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))   # el escalador se ajusta solo con entrenamiento

PARAMS_XGB = dict(
    n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
    objective="reg:squarederror",         # alternativa: "count:poisson" (objetivo sobre casos)
    enable_categorical=True,              # departamento como variable categórica nativa
    tree_method="hist", random_state=SEMILLA)

def entrenar_xgb(tr, va, h, delta=True, **params):
    cols = COLUMNAS_X + ["departamento"]
    cfg = {**PARAMS_XGB, **params, "eval_metric": "rmse"}
    if "n_estimators_fijo" not in params:
        cfg["early_stopping_rounds"] = 30
    m = XGBRegressor(**cfg)
    ev = [(tr[cols], objetivo(tr, h, delta)), (va[cols], objetivo(va, h, delta))]
    m.fit(tr[cols], objetivo(tr, h, delta), eval_set=ev, verbose=False)
    return m                                              # m.evals_result() = curva de aprendizaje

def entrenar_xgb_poisson(tr, va, h, **params):
    """Objetivo de Poisson sobre los casos, con log(1 + casos[t]) como desplazamiento (offset)."""
    cols = COLUMNAS_X + ["departamento"]
    cfg = {**PARAMS_XGB, **params, "objective": "count:poisson", "eval_metric": "poisson-nloglik"}
    m = XGBRegressor(**cfg)
    m.fit(tr[cols], tr[f"casos_h{h}"], base_margin=tr.log_casos,
          eval_set=[(va[cols], va[f"casos_h{h}"])], base_margin_eval_set=[va.log_casos], verbose=False)
    return m

def entrenar_lgbm(tr, va, h, delta=True, **params):
    cols = COLUMNAS_X + ["departamento"]
    cfg = dict(n_estimators=1000, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
               colsample_bytree=0.8, random_state=SEMILLA, verbose=-1)
    cfg.update(params)
    m = lgb.LGBMRegressor(**cfg)
    ev = {}
    m.fit(tr[cols], objetivo(tr, h, delta),
          eval_set=[(tr[cols], objetivo(tr, h, delta)), (va[cols], objetivo(va, h, delta))],
          callbacks=[lgb.early_stopping(30, verbose=False), lgb.record_evaluation(ev)])
    return m, ev

def entrenar_rf(tr, deps, h, delta=True, **params):
    cfg = dict(n_estimators=300, max_depth=12, min_samples_leaf=3, n_jobs=-1, random_state=SEMILLA)
    cfg.update(params)
    return RandomForestRegressor(**cfg).fit(matriz_lineal(tr, deps), objetivo(tr, h, delta))

# ------------------------------------------- 6) optimización con TimeSeriesSplit
from sklearn.model_selection import TimeSeriesSplit
import optuna

def splits_por_semana(tr, n_splits=5, gap=4):
    """Ventana expansiva sobre semanas (todos los departamentos de una semana van juntos).
    gap = 4 semanas: el objetivo a t+4 del entrenamiento no se solapa con la validación."""
    semanas = np.sort(tr.fecha.unique())
    for a, b in TimeSeriesSplit(n_splits=n_splits, gap=gap).split(semanas):
        yield (np.flatnonzero(tr.fecha.isin(semanas[a]).to_numpy()),
               np.flatnonzero(tr.fecha.isin(semanas[b]).to_numpy()))

def optimizar_xgb(tr, h, n_trials=30, delta=True):
    cols = COLUMNAS_X + ["departamento"]
    def objetivo_optuna(trial):
        params = dict(max_depth=trial.suggest_int("max_depth", 3, 10),
                      learning_rate=trial.suggest_float("lr", 0.01, 0.2, log=True),
                      n_estimators=trial.suggest_int("n_estimators", 200, 800, step=100),
                      subsample=trial.suggest_float("subsample", 0.6, 1.0),
                      colsample_bytree=trial.suggest_float("colsample", 0.6, 1.0),
                      min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
                      reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 10, log=True))
        errores = []
        for i_tr, i_va in splits_por_semana(tr):
            a, b = tr.iloc[i_tr], tr.iloc[i_va]
            m = XGBRegressor(**{**PARAMS_XGB, **params})
            m.fit(a[cols], objetivo(a, h, delta))
            pred = reconstruir(m.predict(b[cols]), b, delta)
            errores.append(np.abs(a_casos(pred) - b[f"casos_h{h}"]).mean())
        return float(np.mean(errores))                    # MAE medio en casos
    estudio = optuna.create_study(direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    estudio.optimize(objetivo_optuna, n_trials=n_trials)
    return estudio                                        # estudio.trials_dataframe() = registro de iteraciones

# ------------------------------------------------------------------ 7) LSTM
import torch, torch.nn as nn
COLS_SEC = ["log_casos", "sem_sin", "sem_cos"]            # + clima rezagado cuando esté integrado

def fijar_semillas(s=SEMILLA):
    np.random.seed(s); torch.manual_seed(s)

def ventanas(d_completo, d_sel, deps, ventana=12):
    """Tensor (n, ventana, n_var) con las semanas que terminan en t, y variación a 4 horizontes."""
    X, E, Y, idx = [], [], [], []
    for dep, g in d_completo.groupby("departamento", observed=True):
        arr = g[COLS_SEC].to_numpy(dtype="float32")
        pos = {f: i for i, f in enumerate(g.fecha)}
        sel = d_sel[d_sel.departamento == dep]
        for ix, r in zip(sel.index, sel.itertuples()):
            i = pos[r.fecha]
            if i >= ventana - 1:
                X.append(arr[i - ventana + 1:i + 1]); E.append(deps.index(dep)); idx.append(ix)
                Y.append([getattr(r, f"d_h{h}") for h in HORIZONTES])   # variación log
    return (torch.tensor(np.stack(X)), torch.tensor(E), torch.tensor(np.array(Y, dtype="float32")), idx)

class LSTMDengue(nn.Module):
    """ventana x n_var -> LSTM(64) -> Dropout(0.2) -> Dense(32, ReLU) -> Dense(4)."""
    def __init__(self, n_var, n_dep, ocultas=64, dropout=0.2, emb=4):
        super().__init__()
        self.emb = nn.Embedding(n_dep, emb)
        self.lstm = nn.LSTM(n_var, ocultas, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Sequential(nn.Linear(ocultas + emb, 32), nn.ReLU(),
                                nn.Linear(32, len(HORIZONTES)))
    def forward(self, x, dep):
        _, (h, _) = self.lstm(x)
        return self.fc(torch.cat([self.drop(h[-1]), self.emb(dep)], dim=1))

def entrenar_lstm(Xtr, Etr, Ytr, Xva=None, Eva=None, Yva=None, epocas=200, paciencia=15,
                  lr=1e-3, lote=128, ocultas=64, dropout=0.2, epocas_fijas=None):
    """Con validación: parada temprana. Sin validación: entrena `epocas_fijas` épocas."""
    fijar_semillas()
    mu, sd = Xtr.mean((0, 1)), Xtr.std((0, 1)) + 1e-6    # normalización solo con entrenamiento
    f = lambda X: (X - mu) / sd
    modelo = LSTMDengue(Xtr.shape[2], int(Etr.max()) + 1, ocultas, dropout)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    perdida = nn.HuberLoss(delta=1.0)
    hist, mejor, sin_mejora, estado, mejor_ep = [], np.inf, 0, None, 0
    for ep in range(epocas_fijas or epocas):
        modelo.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), lote):
            b = perm[i:i + lote]
            opt.zero_grad()
            perdida(modelo(f(Xtr[b]), Etr[b]), Ytr[b]).backward()
            opt.step()
        if Xva is None: continue
        modelo.eval()
        with torch.no_grad():
            l_tr = perdida(modelo(f(Xtr), Etr), Ytr).item()
            l_va = perdida(modelo(f(Xva), Eva), Yva).item()
        hist.append((ep + 1, l_tr, l_va))                  # registro por época
        if l_va < mejor - 1e-4:
            mejor, sin_mejora, mejor_ep = l_va, 0, ep + 1
            estado = {k: v.clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia: break              # parada temprana
    if estado is not None: modelo.load_state_dict(estado)
    cols = ["epoca", "perdida_entrenamiento", "perdida_validacion"]
    return modelo, pd.DataFrame(hist, columns=cols), (mu, sd), mejor_ep

def predecir_lstm(modelo, norm, X, E):
    modelo.eval()
    with torch.no_grad():
        return modelo((X - norm[0]) / norm[1], E).numpy() + X[:, -1, 0:1].numpy()   # nivel = variación + log_casos actual

if __name__ == "__main__":
    import sys
    p = construir_panel(sys.argv[1])
    d = construir_variables(p)
    tr, va, te = particionar(d)
    for n, s in [("train", tr), ("valid", va), ("test", te)]:
        print(n, len(s), s.fecha.nunique(), int(s.casos.sum()), round(100 * s.aumento.mean(), 1))
