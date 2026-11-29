import os
import tempfile
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from normalizacion import limpiar_texto

st.set_page_config(
    page_title="Asistente Virtual UPQ | PLN Supervisado",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .upq-banner {
        background: linear-gradient(135deg, #0B2545 0%, #134074 100%);
        color: #FFFFFF;
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        border-left: 6px solid #B5173B;
        margin-bottom: 1.2rem;
    }
    .upq-banner h2 {
        margin: 0 0 0.25rem 0;
        font-size: 1.4rem;
        color: #FFFFFF;
    }
    .upq-banner p {
        margin: 0;
        font-size: 0.9rem;
        color: #E0E8F5;
    }
    .badge-pln {
        display: inline-block;
        background-color: #F0F4F8;
        color: #0B2545;
        border: 1px solid #CBD5E1;
        border-radius: 6px;
        padding: 0.2rem 0.55rem;
        font-size: 0.78rem;
        font-family: monospace;
        margin-top: 0.35rem;
    }
</style>
""", unsafe_allow_html=True)

def guardar_pregunta_pendiente(pregunta: str, confianza: float, top_3: list) -> bool:
    texto_normalizado = limpiar_texto(pregunta)
    if not texto_normalizado:
        return False

    preguntas = cargar_preguntas_pendientes()
    estados = preguntas["estado"].fillna("").astype(str).str.strip().str.casefold()
    preguntas_normalizadas = (
        preguntas["pregunta"].fillna("").astype(str).map(limpiar_texto)
    )
    claves_decididas = set(
        preguntas_normalizadas[~estados.isin(["pendiente", "duplicada"])]
    ) - {""}
    claves_pendientes = set()
    indices_eliminar = []
    for indice, estado in enumerate(estados):
        clave = preguntas_normalizadas.iloc[indice]
        indice_fila = preguntas.index[indice]
        if estado == "duplicada":
            indices_eliminar.append(indice_fila)
        elif estado == "pendiente" and clave:
            if clave in claves_decididas or clave in claves_pendientes:
                indices_eliminar.append(indice_fila)
            else:
                claves_pendientes.add(clave)

    preguntas_limpias = preguntas.drop(index=indices_eliminar).reset_index(drop=True)
    hubo_duplicados = bool(indices_eliminar)
    claves_existentes = set(
        preguntas_limpias["pregunta"].fillna("").astype(str).map(limpiar_texto)
    )
    if texto_normalizado in claves_existentes:
        if hubo_duplicados:
            guardar_dataframe_csv_atomico(
                preguntas_limpias,
                RUTA_PREGUNTAS_PENDIENTES
            )
        return False

    intenciones_probables = "; ".join(
        f"{intencion}: {probabilidad:.2%}"
        for intencion, probabilidad in top_3
    )
    nueva_pregunta = pd.DataFrame([{
        "fecha": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pregunta": pregunta,
        "confianza": f"{confianza:.6f}",
        "intenciones_probables": intenciones_probables,
        "estado": "Pendiente",
        "intencion_asignada": ""
    }])
    preguntas_limpias = pd.concat([preguntas_limpias, nueva_pregunta], ignore_index=True)
    guardar_dataframe_csv_atomico(preguntas_limpias, RUTA_PREGUNTAS_PENDIENTES)
    return True

RUTA_PREGUNTAS_PENDIENTES = os.path.join(
    os.path.dirname(__file__),
    "preguntas_pendientes.csv"
)
RUTA_DATASET_FINAL = os.path.join(os.path.dirname(__file__), "dataset_final.csv")
COLUMNAS_PREGUNTAS_PENDIENTES = [
    "fecha",
    "pregunta",
    "confianza",
    "intenciones_probables",
    "estado",
    "intencion_asignada"
]
INTENCION_SIN_CLASIFICAR = "__sin_clasificar__"

def cargar_preguntas_pendientes() -> pd.DataFrame:
    if not os.path.exists(RUTA_PREGUNTAS_PENDIENTES) or os.path.getsize(RUTA_PREGUNTAS_PENDIENTES) == 0:
        return pd.DataFrame(columns=COLUMNAS_PREGUNTAS_PENDIENTES)

    preguntas = pd.read_csv(RUTA_PREGUNTAS_PENDIENTES, encoding="utf-8")
    columnas_requeridas = set(COLUMNAS_PREGUNTAS_PENDIENTES) - {"intencion_asignada"}
    faltantes = columnas_requeridas - set(preguntas.columns)
    if faltantes:
        raise ValueError(
            f"Faltan columnas en {RUTA_PREGUNTAS_PENDIENTES}: {', '.join(sorted(faltantes))}"
        )
    if "intencion_asignada" not in preguntas.columns:
        preguntas["intencion_asignada"] = ""
        guardar_dataframe_csv_atomico(
            preguntas[COLUMNAS_PREGUNTAS_PENDIENTES],
            RUTA_PREGUNTAS_PENDIENTES
        )
    preguntas["intencion_asignada"] = preguntas["intencion_asignada"].fillna("").astype(str)
    return preguntas

def guardar_dataframe_csv_atomico(datos: pd.DataFrame, ruta: str) -> None:
    ruta_temporal = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tmp",
            dir=os.path.dirname(ruta),
            delete=False
        ) as archivo:
            ruta_temporal = archivo.name
            datos.to_csv(archivo, index=False)
        os.replace(ruta_temporal, ruta)
    finally:
        if ruta_temporal and os.path.exists(ruta_temporal):
            os.remove(ruta_temporal)

def aprobar_pregunta_pendiente(indice: int, intencion: str, mapa_respuestas: dict) -> tuple:
    preguntas = cargar_preguntas_pendientes()
    if indice not in preguntas.index:
        return False, "La pregunta ya no está disponible en el registro."
    if str(preguntas.at[indice, "estado"]).strip().casefold() != "pendiente":
        return False, "Esta pregunta ya fue revisada."
    if intencion not in mapa_respuestas:
        return False, "Selecciona una intención válida."

    pregunta = str(preguntas.at[indice, "pregunta"])
    dataset = pd.read_csv(RUTA_DATASET_FINAL, encoding="utf-8")
    columnas_dataset = ["texto", "intencion", "respuesta_oficial"]
    if not set(columnas_dataset).issubset(dataset.columns):
        raise ValueError(f"{RUTA_DATASET_FINAL} no contiene las columnas esperadas.")

    texto_normalizado = limpiar_texto(pregunta)
    coincidencias = dataset["texto"].fillna("").astype(str).map(limpiar_texto) == texto_normalizado
    filas_coincidentes = dataset.loc[coincidencias]
    respuesta = "Pregunta aprobada y agregada al dataset."
    if not filas_coincidentes.empty:
        intenciones_existentes = set(filas_coincidentes["intencion"].astype(str))
        if intenciones_existentes != {intencion}:
            return False, (
                "No se puede aprobar: una pregunta igual ya existe con otra intención "
                "en el dataset."
            )
        respuesta = "Pregunta aprobada; ya existía en el dataset con esta intención."
    else:
        nuevo_ejemplo = pd.DataFrame([{
            "texto": pregunta,
            "intencion": intencion,
            "respuesta_oficial": mapa_respuestas[intencion]
        }])
        dataset = pd.concat([dataset, nuevo_ejemplo], ignore_index=True)
        guardar_dataframe_csv_atomico(dataset, RUTA_DATASET_FINAL)

    preguntas.at[indice, "estado"] = "Aprobada"
    preguntas.at[indice, "intencion_asignada"] = intencion
    guardar_dataframe_csv_atomico(preguntas, RUTA_PREGUNTAS_PENDIENTES)
    return True, respuesta

def rechazar_pregunta_pendiente(indice: int) -> tuple:
    preguntas = cargar_preguntas_pendientes()
    if indice not in preguntas.index:
        return False, "La pregunta ya no está disponible en el registro."
    if str(preguntas.at[indice, "estado"]).strip().casefold() != "pendiente":
        return False, "Esta pregunta ya fue revisada."

    preguntas.at[indice, "estado"] = "Rechazada"
    guardar_dataframe_csv_atomico(preguntas, RUTA_PREGUNTAS_PENDIENTES)
    return True, "Pregunta marcada como rechazada."

def reclasificar_pregunta_rechazada(
    indice: int,
    intencion: str,
    mapa_respuestas: dict
) -> tuple:
    preguntas = cargar_preguntas_pendientes()
    if indice not in preguntas.index:
        return False, "La pregunta ya no está disponible en el registro."
    if str(preguntas.at[indice, "estado"]).strip().casefold() != "rechazada":
        return False, "Solo se pueden reclasificar preguntas rechazadas."
    if intencion != INTENCION_SIN_CLASIFICAR and intencion not in mapa_respuestas:
        return False, "Selecciona una intención válida."

    preguntas.at[indice, "estado"] = "Pendiente"
    preguntas.at[indice, "intencion_asignada"] = intencion
    guardar_dataframe_csv_atomico(preguntas, RUTA_PREGUNTAS_PENDIENTES)
    if intencion == INTENCION_SIN_CLASIFICAR:
        return True, "Pregunta devuelta a pendientes sin clasificación."
    return True, f"Pregunta reclasificada en «{intencion}» y devuelta a pendientes."

def asignar_intencion_pendiente(
    indice: int,
    intencion: str,
    mapa_respuestas: dict
) -> tuple:
    preguntas = cargar_preguntas_pendientes()
    if indice not in preguntas.index:
        return False, "La pregunta ya no está disponible en el registro."
    if str(preguntas.at[indice, "estado"]).strip().casefold() != "pendiente":
        return False, "Solo se puede asignar intención a preguntas pendientes."
    if preguntas.at[indice, "intencion_asignada"] != INTENCION_SIN_CLASIFICAR:
        return False, "Esta pregunta ya no está en la sección «Sin clasificar»."
    if intencion not in mapa_respuestas:
        return False, "Selecciona una intención válida."

    preguntas.at[indice, "intencion_asignada"] = intencion
    guardar_dataframe_csv_atomico(preguntas, RUTA_PREGUNTAS_PENDIENTES)
    return True, f"Intención «{intencion}» asignada a la pregunta."

def sugerir_intencion(pregunta: str, modelo, vectorizador) -> tuple:
    texto_limpio = limpiar_texto(pregunta)
    if not texto_limpio:
        return "", 0.0, []

    probabilidades = modelo.predict_proba(vectorizador.transform([texto_limpio]))[0]
    indices_top = np.argsort(probabilidades)[::-1][:3]
    top_3 = [(modelo.classes_[i], float(probabilidades[i])) for i in indices_top]
    intencion, confianza = top_3[0]
    return intencion, confianza, top_3

def aplicar_decisiones_pendientes(decisiones: dict, intenciones: dict, mapa_respuestas: dict) -> str:
    exitosas = 0
    errores = []
    for indice, decision in decisiones.items():
        if decision == "Aprobar":
            completada, mensaje = aprobar_pregunta_pendiente(
                indice,
                intenciones[indice],
                mapa_respuestas
            )
        elif decision == "Rechazar":
            completada, mensaje = rechazar_pregunta_pendiente(indice)
        else:
            continue

        if completada:
            exitosas += 1
        else:
            errores.append(f"Fila {indice + 1}: {mensaje}")

    resumen = f"Decisiones aplicadas: {exitosas}."
    if errores:
        resumen += "\n" + "\n".join(errores)
    return resumen

def construir_decisiones_aprobar_seccion(decisiones_editadas: pd.DataFrame) -> tuple:
    seleccionadas = decisiones_editadas["Decisión"]
    excluidas = [
        int(indice)
        for indice, decision in seleccionadas.items()
        if decision == "No aprobar"
    ]
    decisiones = {
        int(indice): "Aprobar"
        for indice, decision in seleccionadas.items()
        if decision != "No aprobar"
    }
    return decisiones, excluidas

@st.dialog("Panel de administración", width="large")
def mostrar_panel_administracion(mapa_respuestas: dict, modelo, vectorizador) -> None:
    st.markdown(
        "Las preguntas se agrupan según la intención sugerida por el modelo o la que hayas "
        "asignado manualmente. "
        "Puedes aprobar toda una sección o quitar preguntas de ella. Al quitarlas, se marcan "
        "como Rechazadas y permanecen en el registro."
    )
    if st.session_state.get("admin_feedback"):
        st.success(st.session_state.pop("admin_feedback"))

    preguntas = cargar_preguntas_pendientes()
    pendientes = preguntas[
        preguntas["estado"].fillna("").str.strip().str.casefold() == "pendiente"
    ]
    revisadas = preguntas[
        preguntas["estado"].fillna("").str.strip().str.casefold().isin(
            ["aprobada", "rechazada"]
        )
    ]
    st.metric("Preguntas pendientes", len(pendientes))

    intenciones_sugeridas = {}
    grupos_por_intencion = {}
    for indice, fila in pendientes.iterrows():
        pregunta = str(fila["pregunta"])
        intencion_modelo, confianza, top_3 = sugerir_intencion(
            pregunta,
            modelo,
            vectorizador
        )
        valor_intencion_asignada = fila.get("intencion_asignada", "")
        intencion_manual = (
            "" if pd.isna(valor_intencion_asignada)
            else str(valor_intencion_asignada).strip()
        )
        sin_clasificar = intencion_manual == INTENCION_SIN_CLASIFICAR
        if (
            intencion_manual
            and not sin_clasificar
            and intencion_manual not in mapa_respuestas
        ):
            raise ValueError(
                f"La intención asignada «{intencion_manual}» ya no existe en el dataset."
            )
        intencion = (
            "Sin clasificar"
            if sin_clasificar
            else intencion_manual or intencion_modelo
        )
        indice = int(indice)
        intenciones_sugeridas[indice] = intencion
        alternativas = "; ".join(
            f"{clase}: {probabilidad:.2%}"
            for clase, probabilidad in top_3
        )
        grupo = intencion or "Sin clasificar"
        if sin_clasificar:
            etiqueta_intencion = "Sin clasificación (manual)"
        elif intencion_manual:
            etiqueta_intencion = f"{intencion} (manual)"
        else:
            etiqueta_intencion = intencion or "Sin sugerencia"
        grupos_por_intencion.setdefault(grupo, []).append({
            "indice": indice,
            "fila": {
                "Decisión": "Sin revisar",
                "Pregunta": pregunta,
                "Fecha": fila["fecha"],
                "Intención (modelo/manual)": etiqueta_intencion,
                "Confianza del modelo (%)": round(confianza * 100, 2),
                "Top 3 del modelo": alternativas
            }
        })

    if grupos_por_intencion:
        for intencion, filas_grupo in sorted(grupos_por_intencion.items()):
            indices_grupo = [elemento["indice"] for elemento in filas_grupo]
            clave_grupo = "_".join(map(str, indices_grupo))
            filas_tabla = [elemento["fila"] for elemento in filas_grupo]

            with st.expander(f"{intencion} ({len(filas_grupo)})"):
                st.caption(
                    "Marca «No aprobar» en las preguntas que quieras excluir de la aprobación "
                    "masiva; permanecerán pendientes en esta sección. Al aplicar selecciones, "
                    "esas preguntas se marcarán como Rechazadas."
                )
                tabla = pd.DataFrame(filas_tabla, index=indices_grupo)
                opciones_decision = ["Sin revisar", "Aprobar", "No aprobar"]
                if intencion == "Sin clasificar":
                    opciones_decision.remove("Aprobar")
                decisiones_editadas = st.data_editor(
                    tabla,
                    key=f"decisiones_admin_{clave_grupo}",
                    hide_index=True,
                    num_rows="fixed",
                    width="stretch",
                    disabled=[
                        "Fecha",
                        "Pregunta",
                        "Intención (modelo/manual)",
                        "Confianza del modelo (%)",
                        "Top 3 del modelo"
                    ],
                    column_config={
                        "Pregunta": st.column_config.TextColumn(width="large"),
                        "Intención (modelo/manual)": st.column_config.TextColumn(width="medium"),
                        "Top 3 del modelo": st.column_config.TextColumn(width="large"),
                        "Decisión": st.column_config.SelectboxColumn(
                            options=opciones_decision,
                            required=True
                        )
                    }
                )
                if intencion == "Sin clasificar":
                    st.caption(
                        "Esta pregunta no se puede aprobar todavía. Asigna una intención para "
                        "moverla a su sección correspondiente."
                    )
                    for elemento in filas_grupo:
                        indice_sin_clasificar = elemento["indice"]
                        with st.container(border=True):
                            st.text(elemento["fila"]["Pregunta"])
                            columna_asignacion, columna_accion = st.columns([4, 1])
                            intencion_asignada = columna_asignacion.selectbox(
                                "Asignar intención",
                                options=["Selecciona una intención"] + sorted(mapa_respuestas),
                                key=f"asignar_intencion_pendiente_{indice_sin_clasificar}",
                                format_func=lambda valor: (
                                    valor.replace("_", " ")
                                    if valor != "Selecciona una intención"
                                    else valor
                                )
                            )
                            if columna_accion.button(
                                "Asignar",
                                key=f"asignar_pendiente_{indice_sin_clasificar}",
                                disabled=intencion_asignada == "Selecciona una intención",
                                use_container_width=True
                            ):
                                completada, mensaje = asignar_intencion_pendiente(
                                    indice_sin_clasificar,
                                    intencion_asignada,
                                    mapa_respuestas
                                )
                                if completada:
                                    st.session_state.admin_feedback = mensaje
                                    st.rerun(scope="fragment")
                                st.error(mensaje)
                col_aprobar, col_quitar, col_aplicar = st.columns(3)
                if col_aprobar.button(
                    "Aprobar sección",
                    key=f"aprobar_seccion_{clave_grupo}",
                    type="primary",
                    use_container_width=True,
                    disabled=intencion == "Sin clasificar"
                ):
                    decisiones, excluir = construir_decisiones_aprobar_seccion(
                        decisiones_editadas
                    )
                elif col_quitar.button(
                    "Quitar de sección",
                    key=f"quitar_seccion_{clave_grupo}",
                    use_container_width=True
                ):
                    excluir = []
                    decisiones = {indice: "Rechazar" for indice in indices_grupo}
                elif col_aplicar.button(
                    "Aplicar selecciones",
                    key=f"aplicar_seccion_{clave_grupo}",
                    use_container_width=True
                ):
                    excluir = []
                    decisiones = {
                        int(indice): "Aprobar" if decision == "Aprobar" else "Rechazar"
                        for indice, decision in decisiones_editadas["Decisión"].items()
                        if decision in ["Aprobar", "No aprobar"]
                    }
                else:
                    excluir = []
                    decisiones = {}

                if decisiones:
                    mensaje = aplicar_decisiones_pendientes(
                        decisiones,
                        intenciones_sugeridas,
                        mapa_respuestas
                    )
                    if excluir:
                        mensaje += (
                            f" {len(excluir)} pregunta(s) excluida(s) de la aprobación "
                            "permanecen pendientes."
                        )
                    st.session_state.admin_feedback = mensaje
                    st.rerun(scope="fragment")
                elif excluir:
                    st.session_state.admin_feedback = (
                        f"Las {len(excluir)} pregunta(s) seleccionada(s) para no aprobar "
                        "permanecen pendientes."
                    )
                    st.rerun(scope="fragment")
    else:
        st.info("No hay preguntas pendientes.")

    with st.expander(f"Preguntas revisadas ({len(revisadas)})"):
        if revisadas.empty:
            st.caption("Aún no hay preguntas aprobadas o rechazadas.")
        else:
            revisadas_mostrar = revisadas[[
                "fecha",
                "pregunta",
                "confianza",
                "intenciones_probables",
                "estado",
                "intencion_asignada"
            ]].fillna("").rename(columns={
                "fecha": "Fecha",
                "pregunta": "Pregunta",
                "confianza": "Confianza",
                "intenciones_probables": "Intenciones probables",
                "estado": "Estado",
                "intencion_asignada": "Intención asignada"
            })
            revisadas_mostrar["Intención asignada"] = revisadas_mostrar[
                "Intención asignada"
            ].replace({INTENCION_SIN_CLASIFICAR: "Sin clasificación"})
            st.dataframe(
                revisadas_mostrar,
                hide_index=True,
                width="stretch"
            )
            rechazadas = revisadas[
                revisadas["estado"].fillna("").str.strip().str.casefold() == "rechazada"
            ]
            if not rechazadas.empty:
                st.markdown("#### Reclasificar preguntas rechazadas")
                st.caption(
                    "Elige manualmente una intención. La pregunta volverá a pendientes en esa "
                    "sección, pero no se agregará al dataset hasta que la apruebes."
                )
                opciones_intencion = (
                    ["Selecciona una intención"]
                    + sorted(mapa_respuestas)
                    + [INTENCION_SIN_CLASIFICAR]
                )
                for indice, fila in rechazadas.iterrows():
                    indice = int(indice)
                    with st.container(border=True):
                        st.info("Pregunta para reclasificar", icon="📝")
                        st.text(str(fila["pregunta"]))
                        columna_intencion, columna_accion = st.columns([4, 1])
                        intencion_elegida = columna_intencion.selectbox(
                            "Intención manual",
                            options=opciones_intencion,
                            key=f"reclasificar_intencion_{indice}",
                            format_func=lambda valor: (
                                "No tiene clasificación"
                                if valor == INTENCION_SIN_CLASIFICAR
                                else valor.replace("_", " ")
                                if valor != "Selecciona una intención"
                                else valor
                            )
                        )
                        if columna_accion.button(
                            "Reclasificar",
                            key=f"reclasificar_pregunta_{indice}",
                            disabled=intencion_elegida == "Selecciona una intención",
                            use_container_width=True
                        ):
                            completada, mensaje = reclasificar_pregunta_rechazada(
                                indice,
                                intencion_elegida,
                                mapa_respuestas
                            )
                            if completada:
                                st.session_state.admin_feedback = mensaje
                                st.rerun(scope="fragment")
                            st.error(mensaje)

@st.cache_resource
def cargar_artefactos():
    requeridos = ["modelo.pkl", "vectorizador.pkl", "dataset_upq.csv", "dataset2_upq.csv"]
    faltantes = [f for f in requeridos if not os.path.exists(f)]
    if faltantes:
        return None, None, None, faltantes

    modelo = joblib.load("modelo.pkl")
    vectorizador = joblib.load("vectorizador.pkl")

    df = pd.read_csv("dataset_final.csv", encoding="utf-8")

    mapa_respuestas = (
        df.drop_duplicates("intencion")
        .set_index("intencion")["respuesta_oficial"]
        .to_dict()
    )
    return modelo, vectorizador, mapa_respuestas, []

modelo, vectorizador, mapa_respuestas, faltantes = cargar_artefactos()

with st.sidebar:
    st.markdown("### Panel de Control PLN")
    if modelo is None:
        nombre_modelo = "No disponible"
        cantidad_intenciones = 0
    elif type(modelo).__name__ == "CalibratedClassifierCV":
        nombre_modelo = "SVM Lineal Calibrado"
        cantidad_intenciones = len(modelo.classes_)
    elif type(modelo).__name__ == "LogisticRegression":
        nombre_modelo = "Regresión Logística"
        cantidad_intenciones = len(modelo.classes_)
    elif type(modelo).__name__ == "MultinomialNB":
        nombre_modelo = "Naive Bayes Multinomial"
        cantidad_intenciones = len(modelo.classes_)
    else:
        nombre_modelo = type(modelo).__name__
        cantidad_intenciones = len(modelo.classes_)
    st.caption(f"Inferencia local con TF-IDF + {nombre_modelo} (sin APIs externas).")

    umbral_confianza = st.slider(
        "Umbral de confianza (Fallback)",
        min_value=0.15,
        max_value=0.75,
        value=0.35,
        step=0.05,
        help="Si la probabilidad máxima es menor a este valor, se activa el mensaje de fuera de dominio."
    )

    mostrar_diagnostico = st.checkbox("Mostrar intención y confianza", value=True)

    st.divider()
    st.markdown(
        "**Pipeline activo:**\n"
        "- **Dataset:** `dataset_final.csv`\n"
        f"- **Intenciones:** {cantidad_intenciones} categorías UPQ\n"
        "- **Vectorizador:** TF-IDF char_wb (2-5 caracteres)\n"
        f"- **Clasificador:** {nombre_modelo}"
    )

    st.divider()
    abrir_administracion = st.button(
        "Abrir panel de administración",
        use_container_width=True,
        disabled=bool(faltantes)
    )

    st.divider()
    if st.button("Limpiar chat", use_container_width=True):
        st.session_state.mensajes = []
        st.rerun()

if abrir_administracion:
    mostrar_panel_administracion(mapa_respuestas, modelo, vectorizador)

st.markdown("""
<div class="upq-banner">
    <h2>Asistente Virtual — Universidad Politécnica de Querétaro</h2>
    <p>Consultas académicas y administrativas mediante Procesamiento de Lenguaje Natural</p>
</div>
""", unsafe_allow_html=True)

if faltantes:
    st.error(f"Faltan archivos en la carpeta actual: {', '.join(faltantes)}")
    st.stop()

RESPUESTA_FALLBACK = (
    "Lo siento, solo cuento con información oficial de la **Universidad Politécnica de Querétaro (UPQ)**. "
    "Puedo ayudarte con dudas sobre:\n\n"
    "- **Oferta educativa** (ingenierías y licenciaturas)\n"
    "- **Admisión, fichas y curso propedéutico**\n"
    "- **Costos, reinscripción y becas**\n"
    "- **Estancias, estadías, inglés y titulación**\n"
    "- **Trámites en el SII, ubicación, transporte y contacto**"
)

def responder_consulta(pregunta: str, umbral: float):
    texto_limpio = limpiar_texto(pregunta)
    if not texto_limpio:
        return RESPUESTA_FALLBACK, "entrada_vacia", 0.0, []

    vector_tfidf = vectorizador.transform([texto_limpio])
    probabilidades = modelo.predict_proba(vector_tfidf)[0]
    clases = modelo.classes_

    indices_top = np.argsort(probabilidades)[::-1][:3]
    top_3 = [(clases[i], float(probabilidades[i])) for i in indices_top]
    intencion_predicha, confianza_max = top_3[0]

    if confianza_max < umbral:
        if "inscrip" in texto_limpio and "reinscrip" not in texto_limpio:
            return (
                "¿Buscas el proceso de admisión para ingresar por primera vez o las fechas "
                "de reinscripción para estudiantes actuales? Dime cuál y te doy la información "
                "correspondiente.",
                "fuera_de_dominio (fallback)",
                confianza_max,
                top_3
            )
        return RESPUESTA_FALLBACK, "fuera_de_dominio (fallback)", confianza_max, top_3

    respuesta = mapa_respuestas.get(intencion_predicha, RESPUESTA_FALLBACK)
    return respuesta, intencion_predicha, confianza_max, top_3

if "mensajes" not in st.session_state:
    st.session_state.mensajes = [
        {
            "rol": "assistant",
            "contenido": "¡Hola! Soy el asistente virtual de la **UPQ**. Pregúntame sobre carreras, admisiones, costos, becas, estancias, estadías, SII o titulación.",
            "meta": None
        }
    ]

cols = st.columns(4)
sugerencias = [
    ("Carreras", "¿Qué ingenierías tienen en la UPQ?"),
    ("Estadías", "¿Cuántas horas son de estadía en décimo?"),
    ("Becas", "¿Qué promedio piden para beca académica?"),
    ("Fuera de tema", "¿Cómo se hacen los chilaquiles?")
]

consulta_boton = None
for col, (etiqueta, texto_pregunta) in zip(cols, sugerencias):
    if col.button(etiqueta, use_container_width=True):
        consulta_boton = texto_pregunta

for msg in st.session_state.mensajes:
    with st.chat_message(msg["rol"]):
        st.markdown(msg["contenido"])
        if msg.get("meta") and mostrar_diagnostico:
            meta = msg["meta"]
            st.markdown(
                f"<span class='badge-pln'>Intención: {meta['intencion']} | "
                f"Confianza: {meta['confianza']:.2%}</span>",
                unsafe_allow_html=True
            )
            with st.expander("Ver Top-3 de probabilidades"):
                for clase, prob in meta["top_3"]:
                    st.write(f"- `{clase}`: **{prob:.2%}**")

prompt = st.chat_input("Escribe tu consulta sobre la UPQ...") or consulta_boton

# Solo las preguntas recien enviadas llegan aqui; volver a mostrar el historial no las registra.
if prompt:
    st.session_state.mensajes.append({"rol": "user", "contenido": prompt, "meta": None})
    with st.chat_message("user"):
        st.markdown(prompt)

    respuesta, intencion, confianza, top_3 = responder_consulta(prompt, umbral_confianza)
    if confianza < umbral_confianza:
        guardar_pregunta_pendiente(prompt, confianza, top_3)
    meta_info = {"intencion": intencion, "confianza": confianza, "top_3": top_3}

    with st.chat_message("assistant"):
        st.markdown(respuesta)
        if mostrar_diagnostico:
            st.markdown(
                f"<span class='badge-pln'>Intención: {intencion} | "
                f"Confianza: {confianza:.2%}</span>",
                unsafe_allow_html=True
            )
            with st.expander("Ver Top-3 de probabilidades"):
                for clase, prob in top_3:
                    st.write(f"- `{clase}`: **{prob:.2%}**")

    st.session_state.mensajes.append({
        "rol": "assistant",
        "contenido": respuesta,
        "meta": meta_info
    })
    if consulta_boton:
        st.rerun()