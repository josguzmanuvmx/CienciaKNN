# Orientación profesional con datos académicos

El proyecto enlaza tres CSV sintéticos para analizar a 150 egresados. Estudia el perfil laboral observado, la relación entre promedio y desempeño y una propuesta de orientación para estudiantes activos.

## Ejecutar en Jupyter

En Windows, abre PowerShell en la carpeta del proyecto y usa Python 3.12. Los tres CSV deben estar junto al cuaderno.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab Proyecto_final_Jupyter.ipynb
```

En JupyterLab, ejecuta todas las celdas con el kernel Python 3 (ipykernel) del entorno. En la celda de configuración puedes cambiar `carpeta_datos`, `carpeta_figuras` o `id_estudiante`. También puedes consultar las cuatro áreas de otro estudiante activo con `orientar_estudiante("P0001")` después del apartado 5.

La comparación en el conjunto de prueba también puede ejecutarse desde la terminal. `--datos` indica la carpeta de los CSV, `--id` el estudiante activo y `--figuras` la carpeta donde se guardan las tres gráficas PNG. El script busca los CSV junto a su archivo por defecto.

```powershell
.\.venv\Scripts\python.exe proyecto_final.py --datos . --id P0001 --figuras figuras
```

## Temas del curso

| Apartado del cuaderno | Método |
|---|---|
| 1 y 2. Calidad de los datos y análisis exploratorio | Limpieza, cruce por `id_persona`, distribuciones y correlación de Pearson. [Consigna](proyectoFinal.pdf) |
| 3 y 4. Aplicación y evaluación de la clasificación | KNN con cinco vecinos, árbol de decisión con Gini, validación cruzada, F1 macro y matriz de confusión. [KNN](knn.pdf#page=3), [árboles](arbolesDecision.pdf#page=4), [clasificación](clasificacion.pdf#page=4) |
| 3 y 4. Aplicación y evaluación de las regresiones | Regresión lineal simple y múltiple frente a la media de entrenamiento. La validación repetida compara el MSE de las regresiones. También se evalúa la cobertura de las dos áreas sugeridas. [Regresión lineal](diapositivasRegresion.pdf#page=5) |
| 5. Propuesta de recomendación | Hasta dos perfiles para explorar, sus intereses declarados y una actividad por área. |

## Elección entre los modelos del curso

La base enlazada contiene cuatro perfiles laborales etiquetados y un índice de desempeño numérico. Con los 105 egresados de entrenamiento se eligen el clasificador por F1 macro y la regresión por MSE en validación cruzada. Los otros 45 egresados se reservan para evaluar los resultados.

| Tema y modelos | Decisión | Motivo para este proyecto |
|---|---|---|
| Datos, limpieza, exploración y Pearson | Usar | El análisis empieza con el cruce de los tres archivos, la revisión de calidad y la relación entre el promedio y el índice laboral. |
| Árbol de decisión | Elegir para el perfil y la orientación | Obtuvo el mayor F1 macro entre los clasificadores académicos evaluados. Sus reglas ayudan a explicar las áreas sugeridas. |
| KNN con cinco vecinos | Usar como comparación | Mide qué tan útil es clasificar por semejanza. La variante con intereses es exploratoria porque se desconoce la fecha de medición de los intereses. |
| Regresión lineal simple y múltiple | Elegir la simple y comparar con la múltiple | La simple tuvo el menor MSE medio en validación repetida dentro del entrenamiento. |
| Clase más frecuente y media de entrenamiento | Usar como referencias | Dan un punto de comparación común para el perfil categórico y el índice numérico. |
| Discriminante lineal de Fisher y SVM | Dejar fuera de esta entrega | Son alternativas supervisadas. La comparación entre el árbol y KNN ya contrasta reglas con semejanza. Probar Fisher o SVM ampliaría el estudio a fronteras lineales o con kernel. |
| Naive Bayes gaussiano, multinomial, Bernoulli, Complement y categórico | Dejar fuera de esta entrega | El gaussiano es el más cercano al tipo de mediciones del expediente. Agregaría un supuesto de independencia condicional entre predictores, con medidas académicas que pueden estar relacionadas. |
| Perceptrón y redes neuronales multicapa | Dejar fuera de esta entrega | El perceptrón agregaría otra frontera lineal. Una red multicapa ampliaría el ajuste y dificultaría explicar las sugerencias con los 105 casos de entrenamiento disponibles. |
| Bagging, Random Forest, AdaBoost, Gradient Boosting, XGBoost y stacking | Dejar fuera de esta entrega | Los ensambles son alternativas supervisadas que combinan varios modelos. El árbol individual permite explicar una sugerencia siguiendo sus reglas. |
| PCA | Dejar fuera de esta entrega | Con ocho predictores se pueden interpretar las variables directamente. PCA las combinaría en componentes, con lo que sería más difícil explicar una regla en términos del promedio o la asistencia. |
| K-means, agrupamiento jerárquico aglomerativo y DBSCAN | Dejar fuera de esta entrega | Sirven para descubrir agrupaciones. La pregunta actual se formula con cuatro perfiles ya etiquetados. |
| Cadenas y modelos ocultos de Markov | Dejar fuera de esta entrega | Su aplicación requiere secuencias de observaciones. La base del proyecto tiene una fila por egresado. |

## Modelos seleccionados y resultados

- **Árbol de decisión para el perfil.** Se eligió por el F1 macro medio en validación con el expediente (0,287 frente a 0,208 de KNN). El F1 macro da el mismo peso a cada perfil. El árbol acertó 15 de los 45 casos de prueba y la clase mayoritaria acertó 16. Sus reglas ayudan a explicar las áreas sugeridas.
- **Regresión simple para el desempeño.** Su MSE medio en validación repetida fue 0,624 frente a 0,675 de la múltiple. En los 45 casos de prueba, la simple obtuvo un MSE de 0,485 y la múltiple, de 0,455. La correlación de Pearson entre promedio e índice fue 0,460 en 150 egresados.
- **Comparación con intereses.** KNN con intereses obtuvo un F1 macro de 0,379 en validación. La fecha de medición de los intereses es desconocida. La orientación usa el árbol académico y muestra los intereses junto a sus puntajes.
- El ejemplo P0002 sugiere ciencia de datos y experiencia de usuario. En prueba, las dos opciones del árbol incluyeron el perfil observado en 29 de 45 casos. La referencia de los dos perfiles más frecuentes lo incluyó en 27. En validación repetida, la referencia obtuvo una cobertura de 58,9 % y el árbol, de 52,3 %.

Para preparar la demostración, revisen la matriz de confusión, comparen los errores de regresión e interpreten el ejemplo de orientación junto con la cobertura de las sugerencias. Completen los nombres de los tres integrantes antes de entregar.
