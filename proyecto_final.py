"""Orientación profesional con tres fuentes sintéticas."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython import get_ipython
from IPython.display import display
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


SEMILLA = 42
META_PERFIL = "perfil_profesional"
META_INDICE = "indice_desempeno"
ARCHIVOS = {
    "Estudiantes": "estudiantes.csv",
    "Competencias": "competencias_intereses.csv",
    "Empleados": "empleados.csv",
}
PREDICTORES = [
    "promedio_general", "materias_reprobadas", "porcentaje_asistencia",
    "materias_aprobadas_primera", "promedio_materias_programacion",
    "promedio_materias_matematicas", "promedio_materias_especialidad",
    "proyectos_academicos",
]
AREAS = {
    "Desarrollador": (
        ["programacion", "desarrollo_web", "bases_datos", "ingenieria_software"],
        ["interes_desarrollo_software", "interes_desarrollo_web_movil"],
        "Construir una aplicación web pequeña con persistencia y pruebas.",
    ),
    "Ciencia de datos": (
        ["estadistica", "analisis_datos", "machine_learning", "visualizacion_datos"],
        ["interes_analisis_datos", "interes_inteligencia_artificial"],
        "Analizar un conjunto de datos público y documentar los hallazgos.",
    ),
    "Ciberseguridad": (
        ["redes", "seguridad_informatica", "sistemas_operativos", "analisis_vulnerabilidades"],
        ["interes_seguridad_sistemas", "interes_analisis_amenazas"],
        "Preparar un inventario y una guía de endurecimiento para un equipo propio.",
    ),
    "Experiencia de usuario": (
        ["diseno_interfaces", "investigacion_usuarios", "usabilidad", "prototipado"],
        ["interes_diseno_interfaces", "interes_investigacion_usuarios"],
        "Diseñar un prototipo y realizar una prueba de usabilidad con voluntarios.",
    ),
}
ETIQUETAS = ["Desarrollo", "Datos", "Ciberseguridad", "UX"]


def mostrar(tabla):
    if get_ipython() is None:
        print(tabla.to_string(), end="\n\n")
    else:
        display(tabla)


def publicar_figura(figura, nombre, carpeta):
    if carpeta is not None:
        destino = Path(carpeta)
        destino.mkdir(parents=True, exist_ok=True)
        figura.savefig(destino / f"{nombre}.png", dpi=160, bbox_inches="tight")
    if get_ipython() is not None:
        plt.show()
    plt.close(figura)


def cargar_datos(carpeta):
    return {
        nombre: pd.read_csv(Path(carpeta) / archivo, dtype="string", encoding="utf-8-sig")
        for nombre, archivo in ARCHIVOS.items()
    }


def inventariar(crudos):
    inventario = pd.DataFrame.from_dict({
        nombre: {
            "Filas": len(tabla),
            "Columnas": tabla.shape[1],
            "Celdas faltantes": tabla.isna().sum().sum(),
            "Filas duplicadas": tabla.duplicated().sum(),
        }
        for nombre, tabla in crudos.items()
    }, orient="index")
    mostrar(inventario)


def limpiar_fuente(tabla, categorias):
    limpia = tabla.apply(lambda serie: serie.str.strip().replace("", pd.NA))
    limpia = limpia.drop_duplicates().copy()
    llave = limpia["id_persona"]
    if llave.isna().any() or llave.duplicated().any():
        raise ValueError("Hay identificadores vacíos o repetidos que requieren revisión.")

    comas = 0
    ilegibles = 0
    for columna in limpia.columns.difference(categorias):
        texto = limpia[columna]
        valores = pd.to_numeric(texto.str.replace(",", ".", regex=False), errors="coerce")
        comas += int(texto.str.contains(",", regex=False, na=False).sum())
        ilegibles += int((texto.notna() & valores.isna()).sum())
        limpia[columna] = valores.astype(float)
    return limpia, {"Comas decimales corregidas": comas, "Textos marcados como faltantes": ilegibles}


def depurar_rango(tabla, columnas, inferior, superior):
    valores = tabla[columnas]
    invalidos = valores.lt(inferior) | valores.gt(superior)
    tabla[columnas] = valores.mask(invalidos)
    return int(invalidos.sum().sum())


def preparar_datos(crudos):
    estudiantes, calidad_est = limpiar_fuente(crudos["Estudiantes"], {"id_persona", "situacion_academica"})
    competencias, calidad_comp = limpiar_fuente(crudos["Competencias"], {"id_persona"})
    empleados, calidad_emp = limpiar_fuente(crudos["Empleados"], {
        "id_persona", "perfil_profesional", "puesto_actual", "modalidad_trabajo",
        "tamano_empresa", "desempeno_laboral",
    })

    estudiantes["situacion_academica"] = estudiantes["situacion_academica"].str.lower().map({
        "estudiante": "Estudiante", "egresado": "Egresado",
    })
    empleados["modalidad_trabajo"] = empleados["modalidad_trabajo"].str.lower().replace({
        "hibrido": "híbrido", "home office": "remoto",
    }).str.capitalize()
    if estudiantes["situacion_academica"].isna().any():
        raise ValueError("Hay situaciones académicas vacías o desconocidas.")

    porcentajes = [
        columna for columna in PREDICTORES if columna not in {"materias_reprobadas", "proyectos_academicos"}
    ] + ["avance_creditos"]
    escalas_laborales = [
        "carga_trabajo", "calidad_trabajo", "cumplimiento_objetivos", "productividad",
        "colaboracion_laboral", "iniciativa", META_INDICE,
    ]
    calidad = pd.DataFrame([calidad_est, calidad_comp, calidad_emp], index=list(ARCHIVOS))
    calidad["Fuera de escala a faltante"] = [
        depurar_rango(estudiantes, porcentajes, 0, 100),
        depurar_rango(competencias, competencias.columns.drop("id_persona"), 1, 5),
        depurar_rango(empleados, escalas_laborales, 1, 5),
    ]
    mostrar(calidad)
    return estudiantes, competencias, empleados


def cruzar_fuentes(estudiantes, competencias, empleados):
    activas = estudiantes.loc[estudiantes["situacion_academica"].eq("Estudiante")].copy()
    egresados = estudiantes.loc[estudiantes["situacion_academica"].eq("Egresado")].copy()
    laboral_comp = empleados.merge(competencias, on="id_persona", validate="one_to_one")
    cohorte = (
        egresados.merge(laboral_comp, on="id_persona", validate="one_to_one")
        .sort_values("id_persona").set_index("id_persona")
    )
    if cohorte[[META_PERFIL, META_INDICE]].isna().any().any():
        raise ValueError("Los egresados del cruce requieren perfil e índice laboral observados.")

    cobertura = pd.Series({
        "Estudiantes activos": len(activas),
        "Egresados con expediente": len(egresados),
        "Empleados con cuestionario": len(laboral_comp),
        "Egresados en las tres fuentes": len(cohorte),
        "Egresados del cruce con ocho predictores observados": cohorte[PREDICTORES].notna().all(axis=1).sum(),
    }, name="Personas")
    mostrar(cobertura.to_frame())
    return activas, egresados, laboral_comp, cohorte


def medias_por_area(tabla, tipo):
    return pd.DataFrame({
        perfil: tabla[columnas[tipo]].mean(axis=1)
        for perfil, columnas in AREAS.items()
    }, index=tabla.index)


def describir_poblaciones(activas, egresados, laboral_comp, cohorte, carpeta_figuras=None):
    bloque_tecnico = medias_por_area(laboral_comp, 0).groupby(laboral_comp[META_PERFIL]).mean()
    frecuencias = cohorte[META_PERFIL].value_counts()
    mostrar(pd.DataFrame({
        "Empleados con competencias": laboral_comp[META_PERFIL].value_counts(),
        "Egresados en el cruce": frecuencias,
        "Bloque técnico con mayor media": bloque_tecnico.idxmax(axis=1),
    }).reindex(AREAS))

    fig, ejes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    ejes[0].hist(
        [activas["promedio_general"].dropna(), egresados["promedio_general"].dropna()],
        bins=8, color=["#168879", "#4466a5"], label=["Activos", "Egresados"],
    )
    ejes[0].set(title="Promedio general", xlabel="Promedio (0 a 100)", ylabel="Personas")
    ejes[0].legend(frameon=False)
    orden = frecuencias.sort_values()
    ejes[1].barh(orden.index, orden, color="#4466a5")
    ejes[1].set(title="Perfiles en el cruce", xlabel="Egresados")
    publicar_figura(fig, "01_poblaciones", carpeta_figuras)


def analizar_asociaciones(cohorte, carpeta_figuras=None):
    pares = cohorte[["promedio_general", META_INDICE]].dropna()
    correlacion = pares.corr(method="pearson").iloc[0, 1]
    print(f"Pearson entre promedio e índice laboral: {correlacion:.3f} con {len(pares)} egresados.")

    fig, ax = plt.subplots(figsize=(6.3, 3.6), layout="constrained")
    ax.scatter(pares["promedio_general"], pares[META_INDICE], color="#168879", alpha=.65, s=24)
    ax.set(title="Promedio e índice de desempeño", xlabel="Promedio general (0 a 100)",
           ylabel="Índice laboral (1 a 5)")
    publicar_figura(fig, "03_promedio_desempeno", carpeta_figuras)
    return correlacion


def modelo_vecinos():
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="uniform"),
    )


def partir_cohorte(cohorte):
    entrenamiento, prueba = train_test_split(
        cohorte.index, test_size=.30, random_state=SEMILLA, stratify=cohorte[META_PERFIL],
    )
    print(f"Entrenamiento: {len(entrenamiento)} egresados. Prueba: {len(prueba)}.")
    return entrenamiento, prueba


def evaluar_clasificacion(cohorte, entrenamiento, prueba, carpeta_figuras=None):
    X_entrenamiento = cohorte.loc[entrenamiento, PREDICTORES]
    X_prueba = cohorte.loc[prueba, PREDICTORES]
    y_entrenamiento = cohorte.loc[entrenamiento, META_PERFIL]
    y_prueba = cohorte.loc[prueba, META_PERFIL]
    referencia = "Clase más frecuente"
    modelos = {
        referencia: DummyClassifier(strategy="most_frequent"),
        "KNN (k=5)": modelo_vecinos(),
        "Árbol de decisión": make_pipeline(
            SimpleImputer(strategy="median"),
            DecisionTreeClassifier(criterion="gini", max_depth=3, min_samples_leaf=5, random_state=SEMILLA),
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    validacion = {
        nombre: cross_val_score(
            modelo, X_entrenamiento, y_entrenamiento, cv=cv, scoring="f1_macro", error_score="raise",
        ).mean()
        for nombre, modelo in modelos.items()
    }
    candidatos = ("KNN (k=5)", "Árbol de decisión")
    elegido = max(candidatos, key=validacion.get)

    intereses = [pregunta for _, preguntas, _ in AREAS.values() for pregunta in preguntas]
    X_con_intereses = cohorte.loc[entrenamiento, PREDICTORES + intereses]
    validacion["KNN con intereses"] = cross_val_score(
        modelo_vecinos(), X_con_intereses, y_entrenamiento, cv=cv, scoring="f1_macro", error_score="raise",
    ).mean()
    tabla_validacion = pd.Series(validacion, name="F1 macro medio en validación").to_frame()
    mostrar(tabla_validacion.round(3))

    modelo_perfil = modelos[elegido].fit(X_entrenamiento, y_entrenamiento)
    perfil_estimado = modelo_perfil.predict(X_prueba)
    perfil_frecuente = modelos[referencia].fit(X_entrenamiento, y_entrenamiento).predict(X_prueba)
    puntajes = modelo_perfil.predict_proba(X_prueba)
    indices = np.argsort(-puntajes, axis=1, kind="stable")[:, :2]
    dos_areas = modelo_perfil.classes_[indices]
    positivas = np.take_along_axis(puntajes, indices, axis=1) > 0
    aciertos_dos = ((dos_areas == y_prueba.to_numpy()[:, None]) & positivas).any(axis=1)
    frecuentes = y_entrenamiento.value_counts().nlargest(2).index

    tabla_prueba = pd.DataFrame({
        "Aciertos": [int((y_prueba == perfil_estimado).sum()), int((y_prueba == perfil_frecuente).sum())],
        "Exactitud": [accuracy_score(y_prueba, pred) for pred in [perfil_estimado, perfil_frecuente]],
        "F1 macro": [f1_score(y_prueba, pred, average="macro", zero_division=0)
                     for pred in [perfil_estimado, perfil_frecuente]],
        "Aciertos con hasta dos áreas": [int(aciertos_dos.sum()), int(y_prueba.isin(frecuentes).sum())],
    }, index=[elegido, referencia])
    mostrar(tabla_prueba.round(3))

    fig, ax = plt.subplots(figsize=(5.4, 3.8), layout="constrained")
    ConfusionMatrixDisplay.from_predictions(
        y_prueba, perfil_estimado, labels=list(AREAS), display_labels=ETIQUETAS,
        colorbar=False, cmap="Blues", ax=ax,
    )
    ax.set(title=elegido, xlabel="Perfil predicho", ylabel="Perfil registrado")
    ax.tick_params(axis="x", rotation=17)
    publicar_figura(fig, "04_confusion", carpeta_figuras)
    return modelo_perfil, tabla_prueba, tabla_validacion


def evaluar_desempeno(cohorte, entrenamiento, prueba):
    y_entrenamiento = cohorte.loc[entrenamiento, META_INDICE]
    y_prueba = cohorte.loc[prueba, META_INDICE]
    predicciones = {"Media del entrenamiento": np.full(len(prueba), y_entrenamiento.mean())}
    variantes = {"Lineal simple": ["promedio_general"], "Lineal múltiple": PREDICTORES}
    for nombre, columnas in variantes.items():
        modelo = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
        modelo.fit(cohorte.loc[entrenamiento, columnas], y_entrenamiento)
        predicciones[nombre] = modelo.predict(cohorte.loc[prueba, columnas])

    tabla_prueba = pd.DataFrame.from_dict({
        nombre: {"MSE": mean_squared_error(y_prueba, valores), "R²": r2_score(y_prueba, valores)}
        for nombre, valores in predicciones.items()
    }, orient="index")
    mostrar(tabla_prueba.round(3))
    return tabla_prueba


def preparar_estudiantes_activos(activas, competencias):
    return activas.merge(
        competencias, on="id_persona", how="left", validate="one_to_one",
    ).set_index("id_persona")


def calcular_orientacion(id_persona, activas_comp, modelo_perfil):
    if id_persona not in activas_comp.index:
        raise ValueError("El ID debe corresponder a un estudiante activo del CSV.")
    ficha = activas_comp.loc[[id_persona]]
    academicas = ficha[PREDICTORES]
    if academicas.isna().all(axis=1).iloc[0]:
        raise ValueError("El estudiante requiere al menos una variable académica observada.")

    puntajes = pd.Series(modelo_perfil.predict_proba(academicas)[0],
                        index=modelo_perfil.classes_, name="Puntaje académico")
    tabla = puntajes.sort_values(ascending=False, kind="stable").to_frame()
    tabla["Interés declarado (1–5)"] = medias_por_area(ficha, 1).iloc[0]
    tabla["Preguntas de interés válidas (de 2)"] = {
        perfil: int(ficha[preguntas].notna().sum(axis=1).iloc[0])
        for perfil, (_, preguntas, _) in AREAS.items()
    }
    tabla["Actividad de exploración"] = [AREAS[perfil][2] for perfil in tabla.index]
    return tabla


def mostrar_ejemplo(activas_comp, modelo_perfil, id_estudiante=None):
    if activas_comp.empty:
        raise ValueError("La fuente académica no contiene estudiantes activos.")
    if id_estudiante is None:
        avanzados = activas_comp.loc[activas_comp["semestre"].ge(7)]
        candidatos = avanzados if not avanzados.empty else activas_comp
        id_estudiante = candidatos.index.min()

    orientacion = calcular_orientacion(id_estudiante, activas_comp, modelo_perfil)
    opciones = orientacion.loc[orientacion["Puntaje académico"].gt(0)].head(2)
    print(f"Estudiante {id_estudiante}. Hasta dos áreas para explorar.")
    mostrar(opciones.round(3))
    return id_estudiante, orientacion


def ejecutar(carpeta_datos, id_estudiante=None, carpeta_figuras=None):
    crudos = cargar_datos(carpeta_datos)
    inventariar(crudos)
    estudiantes, competencias, empleados = preparar_datos(crudos)
    activas, egresados, laboral_comp, cohorte = cruzar_fuentes(estudiantes, competencias, empleados)
    describir_poblaciones(activas, egresados, laboral_comp, cohorte, carpeta_figuras)
    analizar_asociaciones(cohorte, carpeta_figuras)
    entrenamiento, prueba = partir_cohorte(cohorte)
    modelo_perfil, _, _ = evaluar_clasificacion(cohorte, entrenamiento, prueba, carpeta_figuras)
    evaluar_desempeno(cohorte, entrenamiento, prueba)
    activas_comp = preparar_estudiantes_activos(activas, competencias)
    mostrar_ejemplo(activas_comp, modelo_perfil, id_estudiante)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=Path(__file__).resolve().parent,
                        help="Carpeta que contiene los tres CSV.")
    parser.add_argument("--id", dest="id_estudiante", help="ID de un estudiante activo, por ejemplo P0002.")
    parser.add_argument("--figuras", type=Path, help="Carpeta para guardar las tres figuras PNG.")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    try:
        ejecutar(args.datos, args.id_estudiante, args.figuras)
    except (FileNotFoundError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
