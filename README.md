# Sesgo de identidad y explicabilidad en clasificación de toxicidad

Proyecto final de *Ética y Explicabilidad (XAI)*. Se estudia si un clasificador de toxicidad
(Jigsaw / Civil Comments) puntúa peor los comentarios no tóxicos que mencionan ciertos grupos,
se prueban dos mitigaciones y se usan técnicas de explicabilidad para comprobar si el modelo
cambia en lo que mira.

## Qué se hace

1. **Modelos.** Ridge sobre TF–IDF y DistilBERT, con umbral elegido en validación (mejor F1).
2. **Sesgo por grupo.** FPR y BPSN AUC en nueve grupos de identidad, con intervalos bootstrap.
3. **Mitigación.** Reponderado (*reweight*), aumento contrafactual (*augment*) y ambos (*both*).
4. **Explicabilidad.** Integrated Gradients, Occlusion y SHAP a nivel de palabra, con fidelidad
   (compAOPC / suffAOPC), sanity check con pesos aleatorios, acuerdo entre métodos y prueba
   contrafactual de quitar la palabra de identidad.

Etiqueta tóxica: `target >= umbral`. Falsos positivos para el análisis local: `target < 0.1`.

## Estructura
├── data/ # datos descargados y divisiones
├── notebooks/ # análisis, se ejecutan en orden
├── outputs/ # modelos, predicciones, tablas y figuras generadas
├── src/
│ ├── download_data.py # descarga de los datos
│ ├── data.py # carga de datos y definición de grupos (IDENTITIES)
│ ├── metrics.py # FPR, BPSN AUC y métricas globales
│ ├── train.py # entrenamiento
│ ├── train_distilled.py # entrenamiento de DistilBERT
│ └── mitigate.py # reponderado y aumento contrafactual
├── README.md
└── requirements.txt


## Instalación

Se probó con Python 3.11. Se recomienda GPU, pero funciona en CPU (más lento).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Cómo ejecutarlo

Todos los comandos se lanzan desde la raíz del repositorio.

1. **Descargar los datos.**
   ```bash
   python src/download_data.py 
   ```
   Requiere acceso a Jigsaw Unintended Bias in Toxicity Classification (Civil Comments).
   División usada: 150 000 comentarios de entrenamiento y 55 513 de test, más validación.

2. **Entrenar el modelo base y la línea base.**
   ```bash
   python src/train.py            
   python src/train_distilled.py  
   ```
   Deja en `outputs/` el Ridge TF–IDF (`baseline/`) y DistilBERT (`distilbert_base/`).

3. **Entrenar las versiones mitigadas.**
   ```bash
   python src/mitigate.py
   ```
   Deja `distilbert_rw/`, `distilbert_aug/` y `distilbert_both/` en `outputs/`.

4. **Ejecutar los notebooks**, desde la carpeta `notebooks/`, en este orden:

| Orden | Notebook | Contenido |
|---|---|---|
| 1 | `01_bias_examples` | Ejemplos de comentarios y primer vistazo al sesgo |
| 2 | `02_models_comparison` | Ridge frente a DistilBERT: métricas globales, FPR y BPSN por grupo |
| 3 | `03_explainability_analysis` | IG, Occlusion y SHAP en el modelo base |
| 4 | `04_mitigation_results` | Base, reponderado, aumento y ambos: coste y beneficio |
| 5 | `05_mitigated_rw_explainability_analysis` | Mismo análisis de explicabilidad en el modelo reponderado |
| 6 | `06_paired_explainability` | Mismos 36 falsos positivos del base, comparados con el reponderado |


## Autor

Ignacio Viadero Canduela, Máster en Ética y Explicabilidad (XAI).