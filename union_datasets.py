"""Une dataset_upq.csv + dataset2_upq.csv + ejemplos_nuevos.csv.

Genera:
  dataset_final.csv  -> texto,intencion,respuesta_oficial (para entrenar y para la app)
  respuestas.csv     -> una sola respuesta por intencion
Ejecutar desde la carpeta raiz del proyecto:  python unir_datasets.py
"""
import unicodedata
import pandas as pd


def clave(t):
    t = unicodedata.normalize("NFD", str(t).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return "".join(c for c in t if c.isalnum() or c == " ").strip()


d1 = pd.read_csv("dataset_upq.csv")
d2 = pd.read_csv("dataset2_upq.csv")
nuevos = pd.read_csv("ejemplos_nuevos.csv")

# 1) Frases cuya respuesta NO corresponde a lo que preguntan (se eliminan)
ELIMINAR = [
    "¿Quién da Programación Estructurada o Bases de Datos?",
    "¿Quién da Aplicaciones Web o Estructura de Datos?",
    "¿Quién da Internet de las Cosas o Ciencia de Datos?",
    "Docente y carrera de Programación Orientada a Objetos",
    "Docente y carrera de Bases de Datos",
    "Docente y carrera de Desarrollo de Aplicaciones Móviles",
    "Docente y carrera de Aplicaciones Web",
    "Docente y carrera de Informática Forense",
    "Docente y carrera de Administración de Servidores",
]
# 2) Frases mal etiquetadas (se reasignan)
REASIGNAR = {
    "¿Cuántos años tiene desde su fundación la UPQ?": "antiguedad_upq",
    "¿Cuántos años tiene de fundada la UPQ?": "antiguedad_upq",
}

d1["origen"] = "d1"
d2["origen"] = "d2"
nuevos["origen"] = "nuevo"

# 3) Una sola respuesta por intencion; fundacion_upq se toma de dataset_upq.csv
base = pd.concat([d1, d2], ignore_index=True)
resp = base.drop_duplicates("intencion").set_index("intencion")["respuesta_oficial"]
resp["fundacion_upq"] = d1.loc[d1.intencion == "fundacion_upq", "respuesta_oficial"].iloc[0]
resp.rename("respuesta_oficial").to_csv("respuestas.csv")

df = pd.concat([d1, d2, nuevos], ignore_index=True)
df = df[~df["texto"].isin(ELIMINAR)]
df["intencion"] = [REASIGNAR.get(t, i) for t, i in zip(df["texto"], df["intencion"])]
df["_k"] = df["texto"].map(clave)

# 4) Frases que quedan en mas de una intencion: se quitan las nuevas y se avisa
n = df.groupby("_k")["intencion"].nunique()
conf = df[df["_k"].isin(n[n > 1].index)]
if len(conf):
    print("CONFLICTOS (frase en varias intenciones):")
    print(conf.sort_values("_k")[["texto", "intencion", "origen"]].to_string(index=False))
df = df[~((df["_k"].isin(n[n > 1].index)) & (df["origen"] == "nuevo"))]

# 5) Duplicados exactos (ignorando mayusculas, acentos y signos)
df = df.drop_duplicates(subset=["_k", "intencion"])

# 6) Intenciones sin respuesta
falt = set(df["intencion"]) - set(resp.index)
if falt:
    print("SIN RESPUESTA:", falt)

df["respuesta_oficial"] = df["intencion"].map(resp)
df[["texto", "intencion", "respuesta_oficial"]].to_csv("dataset_final.csv", index=False)

print("\nFilas finales:", len(df))
print(df["intencion"].value_counts().to_string())