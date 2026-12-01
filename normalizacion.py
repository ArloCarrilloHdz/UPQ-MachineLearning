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

STOPWORDS_ES = frozenset("""
a al algo algunas algunos ante antes como con contra cual cuando de del desde
donde durante e el ella ellas ellos en entre era erais eran eres es esa esas
ese eso esos esta estaba estaban estado estamos estan estar estas este esto
estos fue fueron ha habia han hasta hay la las le les lo los mas me mi mis
mientras mucho muchos muy nos nosotros nuestra nuestras nuestro nuestros o os
otra otras otro otros para pero poco por porque que quien se sea ser sobre su
sus te tiene tienen todo todos tu tus un una unas uno unos y ya
""".split())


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


def filtrar_stopwords_es(texto: object) -> str:
    palabras = str(texto).split()
    return " ".join(palabra for palabra in palabras if palabra not in STOPWORDS_ES)
