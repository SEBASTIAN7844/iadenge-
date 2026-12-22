# -*- coding: utf-8 -*-
"""Entrenamiento completo: validación, Optuna, LSTM, evaluación única en prueba y guardado de modelos."""
import os, sys, json, time, pickle, threading, warnings
warnings.filterwarnings("ignore")
import argparse
import numpy as np, pandas as pd, joblib, torch
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
import entrenamiento_dengue as E
from entrenamiento_dengue import (HORIZONTES, COLUMNAS_X, objetivo, reconstruir, metricas, metricas_alerta, a_casos,
                                  matriz_lineal, modelo_ridge, entrenar_xgb, entrenar_xgb_poisson, entrenar_lgbm,
                                  entrenar_rf, optimizar_xgb, splits_por_semana, ventanas, entrenar_lstm,
                                  predecir_lstm, LSTMDengue)
from xgboost import XGBRegressor
import lightgbm as lgb

ap = argparse.ArgumentParser(description="Entrena y evalúa los modelos de pronóstico de dengue.")
ap.add_argument("--datos", required=True, help="CSV de vigilancia de dengue (datos abiertos MINSA-CDC)")
ap.add_argument("--salida", default="resultados", help="carpeta de salida (modelos, tablas, registro)")
ap.add_argument("--trials", type=int, default=40, help="pruebas de Optuna por horizonte")
ap.add_argument("--rapido", action="store_true", help="prueba rápida del flujo (pocas pruebas)")
A = ap.parse_args()
QUICK = A.rapido
N_TRIALS = 3 if QUICK else A.trials
OUT = A.salida + ("_rapido" if QUICK else "")
os.makedirs(OUT + "/modelos", exist_ok=True)
torch.set_num_threads(2)
LOG = open(OUT + "/log.txt", "a")
def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

P = E.construir_panel(A.datos)
P.to_csv(OUT + "/panel_dengue.csv", index=False)
D = E.construir_variables(P).reset_index(drop=True)
TR, VA, TE = E.particionar(D)
TRVA = pd.concat([TR, VA])
DEPS = sorted(D.departamento.astype(str).unique())
COLS = COLUMNAS_X + ["departamento"]
R = {"n_trials": N_TRIALS, "registro": [], "val": {}, "test": {}, "costo": {}, "alerta": {}, "info": {}}
log("datos", len(TR), len(VA), len(TE), "trials", N_TRIALS)

# --------------------------------------------------------------------- utilidades
class Pico:
    """Muestrea la memoria residente del proceso durante un bloque de código."""
    def __enter__(self):
        self.max, self.stop = 0, False
        def run():
            while not self.stop:
                with open("/proc/self/statm") as f: rss = int(f.read().split()[1]) * 4096
                self.max = max(self.max, rss); time.sleep(0.05)
        self.t = threading.Thread(target=run, daemon=True); self.t.start(); self.t0 = time.time(); return self
    def __exit__(self, *a):
        self.stop = True; self.t.join(); self.seg = time.time() - self.t0; self.gb = self.max / 1e9

def mae_casos(d, pred_log, h): return float(np.abs(a_casos(pred_log) - d[f"casos_h{h}"].to_numpy()).mean())

def cv_mae(fit_predict, h):
    """MAE (casos) medio en TimeSeriesSplit de 5 bloques con brecha de 4 semanas sobre el entrenamiento."""
    e = []
    for i_tr, i_va in splits_por_semana(TR):
        a, b = TR.iloc[i_tr], TR.iloc[i_va]
        e.append(mae_casos(b, fit_predict(a, b, h), h))
    return float(np.mean(e))

# ------------------------------------------------------------ especificaciones de modelos
def fp_ridge(alpha, delta=True):
    def f(a, b, h):
        m = modelo_ridge(alpha).fit(matriz_lineal(a, DEPS), objetivo(a, h, delta))
        return reconstruir(m.predict(matriz_lineal(b, DEPS)), b, delta)
    return f

def fp_rf(delta=True, **kw):
    def f(a, b, h):
        m = entrenar_rf(a, DEPS, h, delta, **kw)
        return reconstruir(m.predict(matriz_lineal(b, DEPS)), b, delta)
    return f

def fp_xgb(params, delta=True):
    def f(a, b, h):
        m = XGBRegressor(**{**E.PARAMS_XGB, **params}).fit(a[COLS], objetivo(a, h, delta))
        return reconstruir(m.predict(b[COLS]), b, delta)
    return f

def fp_lgbm(params, delta=True):
    def f(a, b, h):
        cfg = dict(learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                   random_state=E.SEMILLA, verbose=-1); cfg.update(params)
        m = lgb.LGBMRegressor(**cfg).fit(a[COLS], objetivo(a, h, delta))
        return reconstruir(m.predict(b[COLS]), b, delta)
    return f

def fp_poisson(params):
    def f(a, b, h):
        m = XGBRegressor(**{**E.PARAMS_XGB, **params, "objective": "count:poisson"})
        m.fit(a[COLS], a[f"casos_h{h}"], base_margin=a.log_casos)
        return np.log1p(m.predict(b[COLS], base_margin=b.log_casos))
    return f

def registrar(n, modelo, config, cv, val_h3, decision=""):
    R["registro"].append(dict(n=n, modelo=modelo, config=config, cv=cv, val=val_h3, decision=decision))
    log("REGISTRO", n, modelo, config, cv, val_h3)

pers_val = {h: float((VA.casos - VA[f"casos_h{h}"]).abs().mean()) for h in HORIZONTES}
R["val"]["Persistencia"] = {h: pers_val[h] for h in HORIZONTES}
VALPRED, VALM = {}, {}                 # predicciones y MAE de validación por modelo

def evalua_val(nombre, fit_predict):
    VALPRED[nombre] = {}
    R["val"][nombre] = {}
    for h in HORIZONTES:
        pr = fit_predict(TR, VA, h); VALPRED[nombre][h] = pr; R["val"][nombre][h] = mae_casos(VA, pr, h)
    log("VAL", nombre, {h: round(v, 1) for h, v in R["val"][nombre].items()})

# =========================================================================== 1) Ridge
t0 = time.time()
alfas = [0.01, 0.1, 1, 10, 100, 1000]
cvs = {a: cv_mae(fp_ridge(a), 3) for a in alfas}
a_opt = min(cvs, key=cvs.get); R["info"]["ridge_alfa"] = a_opt; R["info"]["ridge_cv"] = cvs
log("ridge cv", cvs, "alfa", a_opt)
evalua_val("Ridge (nivel, α=1)", fp_ridge(1.0, delta=False))
evalua_val("Ridge", fp_ridge(a_opt))
registrar(1, "Ridge", "Nivel log1p, α = 1.0", cv_mae(fp_ridge(1.0, False), 3), R["val"]["Ridge (nivel, α=1)"][3])
registrar(2, "Ridge", f"Variación logarítmica, α = {a_opt} (CV)", cvs[a_opt], R["val"]["Ridge"][3], "Se conserva")

# ============================================================== 2) XGBoost nivel vs. variación
cfg_ini = dict(E.PARAMS_XGB)
evalua_val("XGBoost (nivel, inicial)",
           lambda a, b, h: entrenar_xgb(a, b, h, delta=False).predict(b[COLS]))
registrar(3, "XGBoost", "Configuración inicial, objetivo nivel log1p",
          cv_mae(fp_xgb({}, delta=False), 3), R["val"]["XGBoost (nivel, inicial)"][3], "Falla al extrapolar 2023")
VALPRED["XGBoost (delta, inicial)"] = {}; R["val"]["XGBoost (delta, inicial)"] = {}
for h in HORIZONTES:
    m = entrenar_xgb(TR, VA, h, delta=True)
    pr = reconstruir(m.predict(VA[COLS]), VA, True)
    R["val"]["XGBoost (delta, inicial)"][h] = mae_casos(VA, pr, h)
log("VAL xgb delta inicial", R["val"]["XGBoost (delta, inicial)"])
registrar(4, "XGBoost", "Configuración inicial, objetivo variación logarítmica",
          cv_mae(fp_xgb({}, True), 3), R["val"]["XGBoost (delta, inicial)"][3], "Mejora clara: se adopta")

# ====================================================================== 3) Optuna
tune = {}
t_opt0 = time.time()
for h in HORIZONTES:
    est = optimizar_xgb(TR, h, n_trials=N_TRIALS, delta=True)
    est.trials_dataframe().to_csv(f"{OUT}/optuna_h{h}.csv", index=False)
    bp = est.best_params
    tune[h] = dict(max_depth=bp["max_depth"], learning_rate=bp["lr"], n_estimators=bp["n_estimators"],
                   subsample=bp["subsample"], colsample_bytree=bp["colsample"],
                   min_child_weight=bp["min_child_weight"], reg_lambda=bp["reg_lambda"])
    log("OPTUNA h", h, round(est.best_value, 2), tune[h], round(time.time() - t_opt0), "s")
R["info"]["optuna_seg"] = time.time() - t_opt0; R["info"]["xgb_params"] = tune
R["info"]["optuna_best_cv"] = {}
VALPRED["XGBoost"] = {}; R["val"]["XGBoost"] = {}; CURVAS = {}
for h in HORIZONTES:
    m = XGBRegressor(**{**E.PARAMS_XGB, **tune[h], "eval_metric": "rmse"})
    ev = [(TR[COLS], objetivo(TR, h)), (VA[COLS], objetivo(VA, h))]
    m.fit(TR[COLS], objetivo(TR, h), eval_set=ev, verbose=False)
    pr = reconstruir(m.predict(VA[COLS]), VA); VALPRED["XGBoost"][h] = pr
    R["val"]["XGBoost"][h] = mae_casos(VA, pr, h); CURVAS[h] = m.evals_result()
log("VAL xgb tuned", R["val"]["XGBoost"])
cvbest = cv_mae(fp_xgb(tune[3]), 3)
registrar(5, "XGBoost", f"Mejor prueba de Optuna ({N_TRIALS} pruebas, h = 3)", cvbest, R["val"]["XGBoost"][3], "Seleccionado")

# ======================================================= 4) XGBoost Poisson, LightGBM, RF
evalua_val("XGBoost-Poisson", fp_poisson({}))
registrar(6, "XGBoost", "Objetivo de Poisson sobre casos (offset log1p)", cv_mae(fp_poisson({}), 3),
          R["val"]["XGBoost-Poisson"][3])
BEST_ITER = {}
VALPRED["LightGBM"] = {}; R["val"]["LightGBM"] = {}
for h in HORIZONTES:
    m, ev = entrenar_lgbm(TR, VA, h, delta=True)
    pr = reconstruir(m.predict(VA[COLS], num_iteration=m.best_iteration_), VA)
    VALPRED["LightGBM"][h] = pr; R["val"]["LightGBM"][h] = mae_casos(VA, pr, h); BEST_ITER[h] = int(m.best_iteration_ or 100)
log("VAL lgbm", R["val"]["LightGBM"], BEST_ITER)
registrar(7, "LightGBM", "Configuración inicial, variación logarítmica",
          cv_mae(fp_lgbm(dict(n_estimators=300), True), 3), R["val"]["LightGBM"][3])
evalua_val("Random Forest", fp_rf(True))
registrar(8, "Random Forest", "300 árboles, profundidad 12, variación logarítmica", cv_mae(fp_rf(True, n_estimators=100), 3),
          R["val"]["Random Forest"][3])

# ================================================================================ 5) LSTM
rng = np.random.default_rng(E.SEMILLA)
configs = [(64, 0.2, 12)] + [(int(rng.choice([32, 64, 128])), float(rng.choice([0.1, 0.2, 0.3])), int(rng.choice([8, 12, 16])))
                             for _ in range(2 if QUICK else 5)]
configs = list(dict.fromkeys(configs))
res_l = []
for k, (u, dr, w) in enumerate(configs):
    Xtr, Etr, Ytr, itr = ventanas(D, TR, DEPS, w); Xva, Eva, Yva, iva = ventanas(D, VA, DEPS, w)
    t = time.time()
    mod, hist, norm, mejor_ep = entrenar_lstm(Xtr, Etr, Ytr, Xva, Eva, Yva, epocas=5 if QUICK else 200,
                                              ocultas=u, dropout=dr)
    pred = predecir_lstm(mod, norm, Xva, Eva)
    maes = [mae_casos(VA.loc[iva], pred[:, i], h) for i, h in enumerate(HORIZONTES)]
    res_l.append(dict(cfg=(u, dr, w), maes=maes, hist=hist, ep=mejor_ep, mod=mod, norm=norm, pred=pred, iva=iva))
    log("LSTM", (u, dr, w), [round(x, 1) for x in maes], "epoca", mejor_ep, round(time.time() - t), "s")
    if k == 0:
        registrar(9, "LSTM", f"Configuración inicial ({u} unidades, dropout {dr}, ventana {w})", None, maes[2])
mejor = min(res_l, key=lambda r: np.mean(r["maes"]))
registrar(10, "LSTM", f"Mejor configuración ({mejor['cfg'][0]} unidades, dropout {mejor['cfg'][1]}, ventana {mejor['cfg'][2]})",
          None, mejor["maes"][2], "Seleccionada entre %d" % len(res_l))
R["val"]["LSTM"] = {h: mejor["maes"][i] for i, h in enumerate(HORIZONTES)}
R["info"]["lstm_cfg"] = dict(unidades=mejor["cfg"][0], dropout=mejor["cfg"][1], ventana=mejor["cfg"][2], epoca=mejor["ep"])
R["info"]["lstm_busqueda"] = [dict(cfg=r["cfg"], mae=[round(x, 2) for x in r["maes"]], epoca=r["ep"]) for r in res_l]
mejor["hist"].to_csv(OUT + "/lstm_hist.csv", index=False)
pickle.dump(dict(curvas_xgb=CURVAS, lstm=mejor["hist"], ep=mejor["ep"]), open(OUT + "/curvas.pkl", "wb"))

# ======================================================= selección con validación (MASE medio)
FINALISTAS = ["Ridge", "Random Forest", "XGBoost", "LightGBM", "LSTM"]
mase_val = {m: float(np.mean([R["val"][m][h] / pers_val[h] for h in HORIZONTES])) for m in FINALISTAS + ["XGBoost-Poisson"]}
SEL = min(FINALISTAS, key=mase_val.get)
R["info"]["mase_val"] = mase_val; R["info"]["seleccionado"] = SEL
log("SELECCIONADO", SEL, mase_val)
pickle.dump(R, open(OUT + "/R_parcial.pkl", "wb"))

# ===================================================== 6) reentrenar con 2010–2023 y evaluar en prueba (una vez)
persist_test = {h: (TE.casos - TE[f"casos_h{h}"]).abs().mean() for h in HORIZONTES}
TESTPRED, MODELOS = {}, {}
def lat(fn, n=100):
    fn(); t = time.time()
    for _ in range(n): fn()
    return (time.time() - t) / n * 1000

def final(nombre, fabrica, tam):
    """fabrica(h) -> (modelo, f_predecir_te, f_predecir_una_fila)"""
    TESTPRED[nombre] = {}; MODELOS[nombre] = {}
    with Pico() as pk:
        for h in HORIZONTES:
            m, ft, fu = fabrica(h)
            TESTPRED[nombre][h] = ft(); MODELOS[nombre][h] = m
            if h == 3: l = lat(fu)
    R["test"][nombre] = {h: metricas(TE, TESTPRED[nombre][h], h) for h in HORIZONTES}
    R["costo"][nombre] = dict(min=pk.seg / 60, gb=pk.gb, ms=l, tam=tam)
    log("TEST", nombre, {h: round(R["test"][nombre][h]["MAE"], 1) for h in HORIZONTES}, "t=%.1f min" % (pk.seg / 60))

row = TE.iloc[[0]]
def f_ridge(h):
    m = modelo_ridge(a_opt).fit(matriz_lineal(TRVA, DEPS), objetivo(TRVA, h, True))
    return m, lambda: reconstruir(m.predict(matriz_lineal(TE, DEPS)), TE), lambda: m.predict(matriz_lineal(row, DEPS))
final("Ridge", f_ridge, len(COLUMNAS_X) + len(DEPS))
def f_rf(h):
    m = entrenar_rf(TRVA, DEPS, h, True)
    return m, lambda: reconstruir(m.predict(matriz_lineal(TE, DEPS)), TE), lambda: m.predict(matriz_lineal(row, DEPS))
final("Random Forest", f_rf, 300)
def f_xgb(h):
    m = XGBRegressor(**{**E.PARAMS_XGB, **tune[h]}).fit(TRVA[COLS], objetivo(TRVA, h))
    return m, lambda: reconstruir(m.predict(TE[COLS]), TE), lambda: m.predict(row[COLS])
final("XGBoost", f_xgb, tune[3]["n_estimators"])
def f_pois(h):
    m = XGBRegressor(**{**E.PARAMS_XGB, "objective": "count:poisson"})
    m.fit(TRVA[COLS], TRVA[f"casos_h{h}"], base_margin=TRVA.log_casos)
    return m, lambda: np.log1p(m.predict(TE[COLS], base_margin=TE.log_casos)), lambda: m.predict(row[COLS], base_margin=row.log_casos)
final("XGBoost-Poisson", f_pois, E.PARAMS_XGB["n_estimators"])
def f_lgbm(h):
    m = lgb.LGBMRegressor(n_estimators=BEST_ITER[h], learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, random_state=E.SEMILLA, verbose=-1).fit(TRVA[COLS], objetivo(TRVA, h))
    return m, lambda: reconstruir(m.predict(TE[COLS]), TE), lambda: m.predict(row[COLS])
final("LightGBM", f_lgbm, BEST_ITER[3])

# LSTM (un modelo para los 4 horizontes)
u, dr, w = mejor["cfg"]
TESTPRED["LSTM"] = {}
with Pico() as pk:
    Xa, Ea, Ya, _ = ventanas(D, TRVA, DEPS, w); Xt, Et, Yt, it = ventanas(D, TE, DEPS, w)
    modl, _, norml, _ = entrenar_lstm(Xa, Ea, Ya, epocas_fijas=max(mejor["ep"], 5), ocultas=u, dropout=dr)
    predl = predecir_lstm(modl, norml, Xt, Et)
    l = lat(lambda: predecir_lstm(modl, norml, Xt[:1], Et[:1]))
assert len(it) == len(TE)
for i, h in enumerate(HORIZONTES): TESTPRED["LSTM"][h] = predl[:, i]
R["test"]["LSTM"] = {h: metricas(TE.loc[it], predl[:, i], h) for i, h in enumerate(HORIZONTES)}
R["costo"]["LSTM"] = dict(min=pk.seg / 60, gb=pk.gb, ms=l, tam=sum(p.numel() for p in modl.parameters()))
log("TEST LSTM", {h: round(R["test"]["LSTM"][h]["MAE"], 1) for h in HORIZONTES})
# alinear predicciones LSTM con el orden de TE
orden = {ix: k for k, ix in enumerate(it)}
for h in HORIZONTES:
    pr = np.empty(len(TE)); pr[[orden[ix] for ix in TE.index]] = TESTPRED["LSTM"][h]; TESTPRED["LSTM"][h] = pr

# ===================================================================== 7) métricas de detalle
R["test"]["Persistencia"] = {h: float(persist_test[h]) for h in HORIZONTES}
for nombre in FINALISTAS + ["XGBoost-Poisson"]:
    R["alerta"][nombre] = {}
    for h in HORIZONTES:
        met, cm = metricas_alerta(TE, TESTPRED[nombre][h], h)
        R["alerta"][nombre][h] = dict(**{k: float(v) for k, v in met.items()}, cm=cm.tolist())
R["alerta"]["Persistencia"] = {}
for h in HORIZONTES:
    met, cm = metricas_alerta(TE, TE.log_casos.to_numpy(), h)
    R["alerta"]["Persistencia"][h] = dict(**{k: float(v) for k, v in met.items()}, cm=cm.tolist())
R["info"]["base_aumento_prueba"] = {h: float(TE[f"aumento_h{h}"].mean()) for h in HORIZONTES}
# por año (modelo seleccionado)
R["anio"] = {}
for a in (2024, 2025):
    s = TE[TE.anio == a]; mk = (TE.anio == a).to_numpy()
    R["anio"][a] = {}
    for h in HORIZONTES:
        mae_m = float(np.abs(a_casos(TESTPRED[SEL][h][mk]) - s[f"casos_h{h}"]).mean())
        mae_p = float((s.casos - s[f"casos_h{h}"]).abs().mean())
        R["anio"][a][h] = dict(mae=mae_m, pers=mae_p)
# por departamento (h=3)
dd = TE.assign(pred=a_casos(TESTPRED[SEL][3]))
R["dep"] = {}
for dep, s in dd.groupby(dd.departamento.astype(str)):
    mm = float((s.pred - s.casos_h3).abs().mean()); mp = float((s.casos - s.casos_h3).abs().mean())
    R["dep"][dep] = dict(casos=int(s.casos_h3.sum()), mae=mm, pers=mp)
# curvas para figura: pronóstico h=3 (departamentos seleccionados)
fc = TE[["departamento", "fecha", "casos", "casos_h3"]].copy(); fc["pred"] = a_casos(TESTPRED[SEL][3])
fc["pers"] = fc.casos; fc.to_pickle(OUT + "/pronostico_h3.pkl")
# importancia de variables (XGBoost, h = 3, ganancia)
imp = MODELOS["XGBoost"][3].get_booster().get_score(importance_type="gain")
R["importancia"] = sorted(imp.items(), key=lambda kv: -kv[1])
# errores: semanas con mayor subestimación (modelo seleccionado, h=3)
dd["err"] = dd.pred - dd.casos_h3
R["peores"] = dd.reindex(dd.err.abs().sort_values(ascending=False).index).head(8)[
    ["departamento", "fecha", "casos", "casos_h3", "pred"]].assign(departamento=lambda x: x.departamento.astype(str)).astype(
    {"fecha": str}).to_dict("records")
R["sesgo"] = {h: float((a_casos(TESTPRED[SEL][h]) - TE[f"casos_h{h}"]).mean()) for h in HORIZONTES}

# ================================================================================= guardado
for nombre in ("XGBoost",):
    for h in HORIZONTES: MODELOS[nombre][h].save_model(f"{OUT}/modelos/xgb_h{h}.json")
joblib.dump(dict(tune=tune, deps=DEPS, cols=COLS, sel=SEL), f"{OUT}/modelos/meta.joblib")
torch.save(dict(state=modl.state_dict(), cfg=mejor["cfg"], norm=norml), f"{OUT}/modelos/lstm.pt")
for k in ("Ridge", "Random Forest", "LightGBM"):
    joblib.dump(MODELOS[k], f"{OUT}/modelos/{k.replace(' ', '_')}.joblib")
pickle.dump(R, open(OUT + "/R.pkl", "wb"))
json.dump(R, open(OUT + "/R.json", "w"), default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o), ensure_ascii=False, indent=1)
log("FIN")
