import re
import unicodedata


ABREV = {
    "q": "que",
    "k": "que",
    "xq": "porque",
    "pq": "porque",
    "xk": "porque",
    "tmb": "tambien",
    "x": "por",
    "uni": "universidad",
    "lic": "licenciatura",
    "ing": "ingenieria",
    "cuatri": "cuatrimestre",
    "profe": "profesor"
}


def limpiar_texto(texto: object) -> str:
    texto = str(texto).lower().strip()
    texto = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("utf-8")
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)

    def reducir_repeticiones(coincidencia: re.Match) -> str:
        repeticion = coincidencia.group(0)
        if repeticion == "iii":
            return repeticion
        return repeticion[0] * 2

    texto = re.sub(r"(.)\1{2,}", reducir_repeticiones, texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return " ".join(ABREV.get(palabra, palabra) for palabra in texto.split())
