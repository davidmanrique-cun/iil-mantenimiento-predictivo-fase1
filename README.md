# Prototipo de mantenimiento predictivo con datos sintéticos y aprendizaje automático
### Fase I — Industrial Intelligence Lab · CUN

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/davidmanrique-cun/iil-mantenimiento-predictivo-fase1/blob/main/NOVA_ML_FaseI.ipynb)
![Licencia MIT](https://img.shields.io/badge/licencia-MIT-green)
![Python](https://img.shields.io/badge/python-3-blue)

Prueba de concepto de un sistema de mantenimiento predictivo para activos electromecánicos (bombas y motores) que detecta el estado operativo de cada máquina (normal, advertencia, anomalía) y estima su vida útil remanente (RUL) a partir de variables de condición. Se entrena con un dataset sintético que conserva el formato de lectura del prototipo web NOVA, de modo que en una Fase II los datos puedan reemplazarse por lecturas de sensores reales.

Proyecto de la convocatoria interna de la Dirección Nacional de Investigación (DNI) de la CUN, 2026. Tipo: desarrollo de software. Eje: Industrias 5.0, Big Data y manejo de datos.

---

## Objetivos

| Objetivo específico | Entregable en este repositorio |
|---|---|
| OE1. Diseñar un dataset sintético representativo de bombas y motores | `datos/` · sección 1–2 del notebook |
| OE2. Desarrollar y validar un modelo de ML para detección de anomalías y estimación de RUL | `modelos/` · `resultados/` · secciones 4–8 del notebook |
| OE3. Integrar el modelo en un prototipo y documentar los requerimientos de la Fase II | Formato de lecturas NOVA (`datos/lecturas_formato_nova.csv`) · documento de Fase II |

**Hipótesis:** un modelo entrenado con datos sintéticos con escenarios de degradación progresiva clasifica el estado operativo con una precisión superior al 85 % sobre el conjunto de prueba. → **Validada (96,5 %).**

---

## Datos sintéticos

- **20 máquinas**, una lectura por hora durante 60 días → **21.222 lecturas** (14 máquinas llegan a falla).
- **Variables:** vibración (mm/s), temperatura (°C), corriente (A), presión (bar) y horas de operación, con valores típicos de bombas centrífugas de 7,5–22 kW (ISO 10816).
- **Degradación:** inicio de falla sorteado con distribución de **Weibull** (β = 2, desgaste); deterioro cuadrático durante 240 h; ruido gaussiano de sensor.
- **Etiquetas:** `normal`, `advertencia` (primera mitad de la degradación), `anomalia` (segunda mitad) y `rul_h` (horas hasta la falla).

## Metodología

1. **Ingeniería de características** con ventanas móviles por máquina: media 24 h, desviación 24 h, media 6 h y tendencia (media 6 h − media 24 h) por variable, más RMS y curtosis de vibración → 22 características.
2. **Partición por máquina** (16 de entrenamiento / 4 de prueba: M01, M09, M15, M17) para evitar fuga de información entre ventanas solapadas.
3. **Validación cruzada GroupKFold (k = 4)** para comparar Random Forest, SVM y XGBoost; selección por F1 ponderado.
4. **Isolation Forest** entrenado solo con datos normales (enfoque no supervisado).
5. **Random Forest Regressor** para estimar la RUL en la etapa de degradación.

## Resultados

**Comparación de modelos (validación cruzada, entrenamiento)**

| Modelo | Precisión | Recall | F1 ponderado | F1 macro |
|---|---|---|---|---|
| **Random Forest** | **0,960** | **0,960** | **0,955** | **0,891** |
| XGBoost | 0,957 | 0,958 | 0,953 | 0,888 |
| SVM | 0,917 | 0,906 | 0,911 | 0,813 |

**Evaluación final — Random Forest sobre máquinas no vistas**

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| normal | 0,963 | 1,000 | 0,981 |
| advertencia | 0,953 | 0,602 | 0,738 |
| anomalía | 1,000 | 0,969 | 0,984 |
| **Ponderado** | **0,965** | **0,966** | **0,962** |

- **0 falsas alarmas** y **0 anomalías clasificadas como normales**.
- **Aporte de las ventanas temporales:** F1 de advertencia 0,468 (lecturas crudas) → 0,738 (ventanas).
- **Isolation Forest (sin etiquetas):** detecta el 100 % de las anomalías y el 55,6 % de las advertencias (F1 = 0,837 frente a 0,888 del modelo supervisado).
- **Vida útil remanente:** MAE = 3,7 h · RMSE = 5,9 h · R² = 0,993.

| Evolución de una máquina | Matriz de confusión |
|---|---|
| ![](figuras/fig1_evolucion_maquina.png) | ![](figuras/fig3_matriz_confusion.png) |
| **Distribución por estado** | **RUL real vs. estimada** |
| ![](figuras/fig2_boxplots_estado.png) | ![](figuras/fig4_rul_real_vs_estimado.png) |

## Limitaciones

- Los datos sintéticos siguen una misma curva de degradación; el R² de la RUL será menor con datos reales, donde cada falla evoluciona distinto.
- La advertencia temprana se detecta con algunas horas de retraso (recall 0,602), porque al inicio el cambio se confunde con el ruido del sensor.
- Los umbrales y rangos se definieron a partir de literatura técnica y deben validarse con expertos y con sensores en campo.

## Estructura del repositorio

```
├── NOVA_ML_FaseI.ipynb      # notebook completo, ejecutado y con salidas
├── requirements.txt         # versiones de librerías
├── datos/                   # dataset sintético, características y formato NOVA
├── modelos/                 # modelos entrenados (joblib comprimido)
├── figuras/                 # figuras del análisis
└── resultados/              # tablas de métricas y resumen_metricas.json
```

## Cómo reproducirlo

1. Clic en el botón **Abrir en Colab** (arriba).
2. **Entorno de ejecución → Ejecutar todas.** Con la semilla `42` se obtienen exactamente las mismas cifras.

Para cargar un modelo ya entrenado:
```python
import joblib
modelo = joblib.load("modelos/random_forest_estado.joblib")
codificador = joblib.load("modelos/codificador_etiquetas.joblib")
```

Versiones utilizadas: numpy 2.4.6 · pandas 2.2.3 · scikit-learn 1.6.1 · xgboost 3.4.1.

## Fase II

Reemplazar los datos sintéticos por lecturas reales integradas a NOVA (gateway o PLC con OPC UA / IO-Link / MQTT), comenzar con Isolation Forest mientras no exista historial de fallas y reentrenar los modelos supervisados cuando haya fallas registradas.

## Equipo

- **Investigador principal y docente tutor:** David Manrique Pérez — [ORCID 0009-0002-7904-8826](https://orcid.org/0009-0002-7904-8826)
- **Semillero Industrial Intelligence Lab (Ingeniería de Sistemas, CUN):** Adriana Yaneth Gutiérrez Triana, Nicolás Stiven Fonseca Sierra, Katherine Viviana Carrión Chaparro, Juan David Rincón Ropero y Johnatan David Castrillón Oviedo.

## Uso de herramientas de IA

Conforme a lo declarado en la propuesta, se usaron asistentes de IA generativa (Claude, de Anthropic) como apoyo en la estructuración del código y de la documentación. El diseño experimental, la ejecución, la verificación de resultados y su interpretación fueron realizados y validados por el equipo investigador.

## Licencia

Código publicado bajo licencia [MIT](LICENSE). La propiedad intelectual se rige por el Reglamento de Propiedad Intelectual de la CUN.
