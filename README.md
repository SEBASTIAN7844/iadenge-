# Pronóstico semanal de casos de dengue por departamento (Perú)

Proyecto de SIS070 Inteligencia Artificial (EPIS – UAC), FESTACON 2026, categoría Proyecto Tecnológico.
Pronostica con 1 a 4 semanas de anticipación los casos de dengue de 20 departamentos y marca una alerta cuando se espera un
aumento relevante. Modelo seleccionado: LightGBM sobre la variación logarítmica de los casos.

## Contenido

| Carpeta / archivo | Qué es |
|---|---|
| `app/` | Interfaz web (Gradio) lista para usar, con el modelo entrenado y los datos agregados |
| `entrenamiento_dengue.py` | Módulo: panel, variables, partición, baselines, modelos, Optuna y LSTM |
| `run_entrenamiento.py` | Entrena, compara y evalúa todos los modelos (la prueba 2024–2025 se usa una sola vez) |
| `generar_figuras.py` | Verifica los modelos guardados y genera las figuras de resultados |
| `ejecutar_todo.py` | Ejecuta las dos etapas anteriores con un solo comando |
| `resultados/resultados_prueba.json` | Resultados de la ejecución del informe |

## Usar la interfaz

```
pip install -r app/requirements.txt
cd app
python app_dengue.py
```
Abra http://127.0.0.1:7860. Elija un departamento y una semana de origen.
Ejemplos: Piura 2024-03-17 (brote, alerta en los 4 horizontes), Loreto 2025-06-01 (sin alerta), Lima 2024-03-10 (el modelo subestima el pico).

Importante: los datos llegan hasta el **28/12/2025**. La interfaz es una **prueba retrospectiva**: reproduce semanas pasadas y las
compara con los casos reales. Para pronosticar el presente hay que agregar los reportes de 2026 y reentrenar.

Prueba rápida de la interfaz: `python prueba_app.py` (dentro de `app/`).

## Reproducir el entrenamiento

Requiere el CSV de vigilancia de dengue de datos abiertos (MINSA–CDC Perú, 2000–2025), que no se incluye por su tamaño.
```
pip install -r requirements.txt
python ejecutar_todo.py --datos RUTA/al/archivo.csv
```
Tarda unos 15 minutos en CPU. Use `--rapido` para probar el flujo en pocos minutos (resultados no comparables).
Los modelos, tablas, curvas y figuras se guardan en `resultados/`.

## Notas
- Solo se usan datos agregados por departamento y semana; no hay información personal.
- Se fijan las semillas, pero los resultados pueden variar ligeramente entre versiones de las bibliotecas.
- Limitaciones: subestima picos inéditos, no incluye clima y entrega un pronóstico puntual sin intervalos.

## Datos de 2026 (añadido)
`app/panel_dengue.csv` ahora incluye las semanas 1–45 de 2026. Esas semanas **no vienen de un CSV nominal**: se leyeron del gráfico
oficial «Tendencia por departamentos 2025–2026» de la Sala situacional del CDC Perú (corte SE 45, 14/11/2026) y se calibraron con los totales
oficiales por departamento (`datos/digitalizar_grafico_cdc.py`, `datos/serie_2026_digitalizada.csv`). Validación: La Libertad SE 45 = 1594 (oficial 1591).
La SE 45 es provisional. Con el CSV oficial de 2026 bastaría reemplazar esas filas.
