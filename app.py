import os
import re
import unicodedata
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Asistente Virtual UPQ | PLN Supervisado",
    page_icon="🎓",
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

def limpiar_texto(texto: str) -> str:
    texto = str(texto).lower().strip()
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

@st.cache_resource
def cargar_artefactos():
    requeridos = ["modelo.pkl", "vectorizador.pkl", "dataset_upq.csv", "dataset2_upq.csv"]
    faltantes = [f for f in requeridos if not os.path.exists(f)]
    if faltantes:
        return None, None, None, faltantes

    modelo = joblib.load("modelo.pkl")
    vectorizador = joblib.load("vectorizador.pkl")
    df = pd.concat([
        pd.read_csv("dataset_upq.csv", encoding="utf-8"),
        pd.read_csv("dataset2_upq.csv", encoding="utf-8")
    ], ignore_index=True)
    mapa_respuestas = (
        df.drop_duplicates("intencion")
        .set_index("intencion")["respuesta_oficial"]
        .to_dict()
    )
    return modelo, vectorizador, mapa_respuestas, []

modelo, vectorizador, mapa_respuestas, faltantes = cargar_artefactos()

with st.sidebar:
    st.markdown("### Panel de Control PLN")
    st.caption("Inferencia local con TF-IDF + Regresión Logística (sin APIs externas).")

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
        "- **Dataset:** `dataset_upq.csv` (350 ejemplos)\n"
        "- **Intenciones:** 14 categorías UPQ\n"
        "- **Vectorizador:** TF-IDF (1-2 gramas + stop words)\n"
        "- **Clasificador:** Regresión Logística"
    )

    st.divider()
    if st.button("Limpiar chat", use_container_width=True):
        st.session_state.mensajes = []
        st.rerun()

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

if prompt:
    st.session_state.mensajes.append({"rol": "user", "contenido": prompt, "meta": None})
    with st.chat_message("user"):
        st.markdown(prompt)

    respuesta, intencion, confianza, top_3 = responder_consulta(prompt, umbral_confianza)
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