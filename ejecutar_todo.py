# -*- coding: utf-8 -*-
"""Reproduce todo el proyecto con un solo comando:
   python ejecutar_todo.py --datos datos_abiertos_vigilancia_dengue.csv [--rapido]
"""
import subprocess, sys, argparse
ap = argparse.ArgumentParser()
ap.add_argument("--datos", required=True)
ap.add_argument("--salida", default="resultados")
ap.add_argument("--trials", type=int, default=40)
ap.add_argument("--rapido", action="store_true")
a = ap.parse_args()
sal = a.salida + ("_rapido" if a.rapido else "")
cmd = [sys.executable, "run_entrenamiento.py", "--datos", a.datos, "--salida", a.salida, "--trials", str(a.trials)]
if a.rapido: cmd.append("--rapido")
subprocess.run(cmd, check=True)
subprocess.run([sys.executable, "generar_figuras.py", "--salida", sal], check=True)
print("Listo. Resultados en:", sal)
