# -*- coding: utf-8 -*-
"""Interfaz de demostración (Gradio) del sistema de pronóstico semanal de dengue por departamento.

Carga el modelo LightGBM ya entrenado (seleccionado en validación) y el panel departamento × semana.
No reentrena. Ejecutar:  python app_dengue.py   (abre http://127.0.0.1:7860)
"""
import os, warnings
import numpy as np, pandas as pd, joblib
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
AQUI = os.path.dirname(os.path.abspath(__file__))
HORIZONTES = (1, 2, 3, 4)

META = joblib.load(os.path.join(AQUI, "modelos", "meta.joblib"))
MODELOS = joblib.load(os.path.join(AQUI, "modelos", "LightGBM.joblib"))      # {h: LGBMRegressor}
DEPS, COLS = META["deps"], META["cols"]
PANEL = pd.read_csv(os.path.join(AQUI, "panel_dengue.csv"), dtype={"cod_dep": str})
PANEL["fecha"] = pd.to_datetime(PANEL.fecha)
PANEL = PANEL[PANEL.departamento.isin(DEPS)].sort_values(["departamento", "fecha"]).reset_index(drop=True)
SEMANAS_ANIO = PANEL.groupby("anio").semana.max().to_dict()
SERIE = {d: g.set_index("fecha").casos for d, g in PANEL.groupby("departamento")}
FECHA_MIN = SERIE[DEPS[0]].index[8 + 4]            # se necesitan 8 semanas de historia
FECHA_MAX = PANEL.fecha.max()


CONTEXTO = pd.read_csv(os.path.join(AQUI, "contexto_2026.csv"))   # casos acumulados hasta la SE 45 (CDC Perú, corte 14/11/2026)


def situacion_2026():
    c = CONTEXTO.copy()
    ref = c[["2021", "2022", "2023", "2024", "2025"]]
    c["Máx. 2021–2025"] = ref.max(axis=1)
    c["2026 vs 2025"] = np.where(c["2025"] > 0, (c["2026"] / c["2025"].where(c["2025"] > 0)).round(1).astype(str) + "×", "—")
    c["Nivel 2026"] = np.where(c["2026"] > ref.max(axis=1), "Récord 2021–2026",
                      np.where(c["2026"] > ref.median(axis=1), "Alto", "Habitual/bajo"))
    c = c.sort_values("2026", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 6.2))
    t = c.head(12).iloc[::-1]
    ax.barh(t.departamento.str.title(), t["2026"], color="#1f6fb2", label="2026 (hasta SE 45)")
    ax.scatter(t["Máx. 2021–2025"], t.departamento.str.title(), color="#d9534f", zorder=3, label="Máximo anual 2021–2025 (hasta SE 45)")
    ax.set_xlabel("Casos acumulados hasta la SE 45"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("Dengue 2026: 12 departamentos con más casos"); fig.tight_layout()
    return fig, c[["departamento", "2023", "2024", "2025", "2026", "2026 vs 2025", "Nivel 2026"]]


def pronostico_vivo():
    filas = []
    for d in DEPS:
        s = SERIE[d]; p = pronosticar(d, FECHA_MAX)
        filas.append({"Departamento": _nombre(d), "Casos SE 45 (provisional)": int(s.iloc[-1]),
                      **{f"SE {45 + h}": int(round(p.pred.iloc[h - 1])) for h in HORIZONTES},
                      "Alertas (de 4)": int(p.alerta.sum())})
    t = pd.DataFrame(filas).sort_values("SE 46", ascending=False).reset_index(drop=True)
    top = t.head(6)
    fig, ax = plt.subplots(figsize=(8, 4))
    for _, r in top.iterrows():
        ax.plot([45, 46, 47, 48, 49], [r["Casos SE 45 (provisional)"], r["SE 46"], r["SE 47"], r["SE 48"], r["SE 49"]], marker="o", label=r.Departamento)
    ax.set_xlabel("Semana epidemiológica 2026"); ax.set_ylabel("Casos semanales"); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Pronóstico en vivo SE 46–49 (6 departamentos con más casos)"); fig.tight_layout()
    return fig, t


VALIDACION = pd.read_csv(os.path.join(AQUI, "validacion_2026.csv"))


def _nombre(d):
    return d.title().replace("Ica", "Ica")


def variables(dep, origen):
    """Variables del modelo en la semana de origen (solo información hasta esa semana)."""
    s = np.log1p(SERIE[dep].loc[:origen])
    fila = {"log_casos": s.iloc[-1]}
    for k in range(1, 9):
        fila[f"lag_{k}"] = s.iloc[-1 - k]
    fila["media_4"], fila["media_8"] = s.iloc[-4:].mean(), s.iloc[-8:].mean()
    sem = int(PANEL[(PANEL.departamento == dep) & (PANEL.fecha == origen)].semana.iloc[0])
    fila["sem_sin"], fila["sem_cos"] = np.sin(2 * np.pi * sem / 52), np.cos(2 * np.pi * sem / 52)
    X = pd.DataFrame([fila])
    X["departamento"] = pd.Categorical([dep], categories=DEPS)
    return X[COLS], sem


def umbral_objetivo(dep, origen, h):
    """Umbral del canal endémico de la semana objetivo: Q3 de la misma SE en los 5 años previos."""
    f = PANEL[(PANEL.departamento == dep) & (PANEL.fecha == origen)].iloc[0]
    anio, sem = int(f.anio), int(f.semana) + h
    while sem > SEMANAS_ANIO.get(anio, 52):
        sem -= SEMANAS_ANIO.get(anio, 52); anio += 1
    hist = PANEL[(PANEL.departamento == dep) & (PANEL.semana == sem) & (PANEL.anio.between(anio - 5, anio - 1))]
    return float(hist.casos.quantile(0.75)) if len(hist) == 5 else np.nan


def pronosticar(dep, origen):
    X, _ = variables(dep, origen)
    nivel = X.log_casos.iloc[0]
    out = []
    for h in HORIZONTES:
        pred = float(np.clip(np.expm1(nivel + MODELOS[h].predict(X)[0]), 0, None))
        u = umbral_objetivo(dep, origen, h)
        alerta = (not np.isnan(u)) and pred > u and pred >= 5
        out.append(dict(h=h, fecha=origen + pd.Timedelta(weeks=h), pred=pred, umbral=u, alerta=alerta))
    return pd.DataFrame(out)


def ejecutar(departamento, fecha):
    dep = next(d for d in DEPS if _nombre(d) == departamento)
    pedido = pd.Timestamp(fecha)
    s = SERIE[dep]
    aviso = ""
    if pedido > FECHA_MAX:
        aviso = (f"ℹ️ **Última semana con datos: {FECHA_MAX:%d/%m/%Y} (SE 45 de 2026).** Se usó como origen: es un **pronóstico en vivo** "
                 "de las 4 semanas siguientes.\n\n")
    origen = s.index[s.index.get_indexer([min(pedido, FECHA_MAX)], method="nearest")[0]]
    if origen < FECHA_MIN:
        return None, f"La semana elegida no tiene 8 semanas de historia previa; elija una fecha desde el {FECHA_MIN:%d/%m/%Y}.", None
    prono = pronosticar(dep, origen)
    hist = s.loc[origen - pd.Timedelta(weeks=26): origen]
    real = s.loc[origen + pd.Timedelta(weeks=1): origen + pd.Timedelta(weeks=4)]

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.plot(hist.index, hist.values, color="#1F4E79", label="Casos observados (26 semanas previas)")
    if len(real):
        ax.plot(real.index, real.values, color="#1F4E79", ls=":", marker="o", ms=3, label="Casos observados posteriores")
    ax.plot([origen] + list(prono.fecha), [hist.iloc[-1]] + list(prono.pred), color="#C0504D", marker="o", ms=4, label="Pronóstico del modelo")
    ax.axvline(origen, color="#888", lw=.8, ls="--")
    ax.set_ylabel("Casos semanales"); ax.set_title(f"{departamento}: pronóstico a 1–4 semanas desde la semana del {origen:%d/%m/%Y}", fontsize=10)
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=.25)
    for l in ax.get_xticklabels(): l.set_rotation(30)
    fig.tight_layout()

    reales = [int(s.loc[f]) if f in s.index else None for f in prono.fecha]
    tabla = pd.DataFrame({
        "Horizonte": [f"{h} semana(s)" for h in prono.h],
        "Semana objetivo (domingo)": [f"{f:%d/%m/%Y}" for f in prono.fecha],
        "Casos pronosticados": prono.pred.round(0).astype(int),
        "Casos reales": [("sin dato" if r is None else r) for r in reales],
        "Error absoluto": [("—" if r is None else int(abs(round(p) - r))) for r, p in zip(reales, prono.pred)],
        "Umbral del canal endémico": [("sin referencia" if np.isnan(u) else int(round(u))) for u in prono.umbral],
        "Alerta": ["⚠ Aumento relevante" if a else "Sin aumento" for a in prono.alerta]})
    n_al = int(prono.alerta.sum())
    if n_al:
        msg = (f"⚠ **Alerta:** el modelo pronostica un aumento relevante en {n_al} de los 4 horizontes "
               "(casos por encima del umbral del canal endémico).")
    else:
        msg = "Sin alerta: ningún horizonte supera el umbral del canal endémico."
    if origen == FECHA_MAX:
        aviso += ("⚠ La última semana es **provisional** (la notificación aún se completa), por lo que el pronóstico puede **subestimar**; "
                  "en 2026 el modelo subestimó la subida (ver pestaña «Validación 2026»).\n\n")
    msg = aviso + f"Semana de origen usada: **{origen:%d/%m/%Y}**. " + msg
    return fig, msg, tabla


AVISO = ("**Advertencia.** Herramienta de apoyo a la vigilancia; **no sustituye** el juicio epidemiológico. El pronóstico es puntual, "
         "sin intervalos de predicción. El modelo (LightGBM, solo historial de casos) tiende a **subestimar los picos** de brotes de "
         "magnitud inédita y su ventaja sobre repetir el último valor es modesta a 1 semana. Datos de vigilancia del MINSA/CDC Perú, "
         "2010–2026 (SE 45); el modelo se entrenó con 2010–2023. Los datos de 2026 por departamento se leyeron del gráfico oficial de tendencia del CDC "
         "y se calibraron con los totales oficiales (error típico < 1–3 % en los departamentos grandes).")

with gr.Blocks(title="Pronóstico de dengue por departamento (Perú)") as demo:
    gr.Markdown("# Pronóstico semanal de casos de dengue por departamento — Perú\n"
                "Elija un departamento y una semana de origen para ver el pronóstico a 1–4 semanas.\n\n"
                f"Los datos llegan hasta el **{FECHA_MAX:%d/%m/%Y}** (SE 45 de 2026). Con una semana pasada la herramienta reproduce el pronóstico y lo compara "
                "con los casos reales; con la última semana (o una fecha posterior) entrega el **pronóstico en vivo**.")
    with gr.Tab("Pronóstico retrospectivo"):
        with gr.Row():
            dd = gr.Dropdown([_nombre(d) for d in DEPS], value="Piura", label="Departamento")
            fe = gr.DateTime(value=FECHA_MAX.strftime("%Y-%m-%d"), include_time=False, type="string", label="Semana de origen (fecha; se ajusta a la SE más cercana)")
            bt = gr.Button("Pronosticar", variant="primary")
        mensaje = gr.Markdown()
        grafico = gr.Plot()
        tabla = gr.Dataframe(label="Pronóstico", interactive=False)
        gr.Examples(
            examples=[["Piura", "2024-03-17"], ["Ica", "2024-03-17"], ["Loreto", "2025-06-01"],
                      ["Lima", "2025-11-23"], ["Lima", "2024-03-10"]],
            inputs=[dd, fe], label="Ejemplos (clic para cargar; el último muestra un caso donde el modelo subestima el pico)")
        gr.Markdown("**Umbral del canal endémico:** nivel habitual de esa semana del año, calculado con el tercer cuartil de los 5 años previos. "
                    "«Sin referencia» aparece cuando esa semana no existe en los años previos (por ejemplo, la semana 53).")
        gr.Markdown(AVISO)
        bt.click(ejecutar, [dd, fe], [grafico, mensaje, tabla])
    with gr.Tab("Pronóstico en vivo (SE 46–49)"):
        gr.Markdown("Pronóstico de **todos los departamentos** a 1–4 semanas desde la última semana con datos (SE 45, 08/11/2026). "
                    "La SE 45 es provisional y el modelo tiende a subestimar la subida: interprete las cifras como un **piso**, no como un techo.")
        b3 = gr.Button("Calcular pronóstico en vivo"); g3 = gr.Plot(); t3 = gr.Dataframe(interactive=False)
        b3.click(pronostico_vivo, None, [g3, t3])
    with gr.Tab("Validación 2026"):
        gr.Markdown("Prueba **completamente nueva**: el modelo se entrenó con 2010–2023 y se evaluó con las semanas de 2026 (SE 2–45). "
                    "MASE < 1 significa mejor que repetir la semana anterior. Resultado: **no supera a la persistencia** en el crecimiento de 2026 "
                    "(el modelo subestima la subida), pero las **alertas** sí funcionan (precisión 0.96, sensibilidad 0.80).")
        gr.Dataframe(VALIDACION, interactive=False)
    with gr.Tab("Situación 2026 (CDC)"):
        gr.Markdown("Casos acumulados de dengue por departamento **hasta la SE 45 de 2026** (corte 14/11/2026), comparados con 2021–2025 "
                    "hasta la misma semana. Fuente: Sala situacional del CDC Perú. Son totales anuales, no series semanales, "
                    "por eso no alimentan el pronóstico de 1–4 semanas.")
        b2 = gr.Button("Mostrar situación 2026")
        g2 = gr.Plot(); t2 = gr.Dataframe(interactive=False)
        b2.click(situacion_2026, None, [g2, t2])

if __name__ == "__main__":
    demo.launch()
