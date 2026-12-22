# -*- coding: utf-8 -*-
"""Prueba rápida: las variables de la app coinciden con las del entrenamiento y el modelo predice."""
import numpy as np, pandas as pd
import app_dengue as A, entrenamiento_dengue as E

P = pd.read_csv("panel_dengue.csv", dtype={"cod_dep": str})
P["fecha"] = pd.to_datetime(P.fecha).dt.date
D = E.construir_variables(P)
D["fecha"] = pd.to_datetime(D.fecha)
fila = D[(D.departamento == "PIURA") & (D.fecha == "2024-03-17")]
X, _ = A.variables("PIURA", pd.Timestamp("2024-03-17"))
cols = A.COLS[:-1]
assert np.abs(fila[cols].to_numpy(float) - X[cols].to_numpy(float)).max() < 1e-9, "variables distintas"
pr = A.pronosticar("PIURA", pd.Timestamp("2024-03-17"))
assert len(pr) == 4 and (pr.pred >= 0).all() and pr.alerta.all(), "pronóstico inesperado"
print("OK: variables idénticas al entrenamiento y pronóstico de Piura 2024-03-17 con alerta en los 4 horizontes.")
