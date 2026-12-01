# Asistente Virtual UPQ

Clasificador supervisado de consultas frecuentes de la Universidad Politécnica de Querétaro. El entrenamiento y la inferencia se ejecutan localmente con TF-IDF de caracteres y scikit-learn; la interfaz web se sirve con Streamlit.

## Requisitos

- Windows 10/11
- Python **3.14.10** (versión con la que se validó el proyecto)
- Visual Studio Code con las extensiones **Python** y **Jupyter** para ejecutar el notebook
- Los archivos de datos y artefactos indicados en [Archivos necesarios](#archivos-necesarios)

Las versiones de las dependencias están fijadas en [`requirements.txt`](./requirements.txt). Mantén `normalizacion.py` junto a los artefactos serializados: el vectorizador guarda una referencia a su función de filtrado.

## Preparar el entorno en PowerShell

Abre PowerShell en la carpeta raíz del proyecto y ejecuta:

```powershell
py -3.14 --version
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Comprueba que `python --version` muestre Python 3.14.10. Si PowerShell bloquea la activación del entorno, puedes omitirla y usar directamente `.\.venv\Scripts\python.exe` en los comandos siguientes.

## Entrenar el clasificador

1. Abre la carpeta del proyecto en Visual Studio Code.
2. Selecciona el intérprete `.venv` desde **Python: Select Interpreter**.
3. Abre `entrenamiento.ipynb` y selecciona el kernel `.venv (3.14.10)`.
4. Usa **Restart Kernel** y luego **Run All**. Reiniciar el kernel evita que quede cargada una versión anterior de `normalizacion.py`.
5. El notebook analiza `dataset_upq.csv`, entrena y evalúa con `dataset_final.csv`, y guarda `modelo.pkl` y `vectorizador.pkl` en la raíz.

El entrenamiento compara Regresión Logística, SVM lineal calibrada y Naive Bayes mediante validación cruzada estratificada de cinco pliegues. Puede tardar varios minutos.

> **Importante:** no ejecutes `union_datasets.py` como paso rutinario antes del entrenamiento. Ese script vuelve a generar y sobrescribe `dataset_final.csv` desde los archivos fuente; ejecútalo solo cuando quieras reconstruir el dataset y hayas actualizado esos archivos.

## Iniciar la interfaz local

Después de entrenar (o si ya existen los artefactos), abre otra terminal de PowerShell en la raíz del proyecto y ejecuta:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

Streamlit mostrará una dirección local, normalmente `http://localhost:8501`. Ábrela en el navegador. Para detener la aplicación, vuelve a la terminal y presiona `Ctrl+C`.

Si vuelves a entrenar mientras Streamlit está abierto, detén y reinicia la aplicación para que vuelva a cargar los artefactos.

## Archivos necesarios

La aplicación debe iniciarse desde la raíz del proyecto y requiere:

- `app.py` y `normalizacion.py`
- `modelo.pkl` y `vectorizador.pkl`
- `dataset_final.csv`
- `dataset_upq.csv` y `dataset2_upq.csv` (la aplicación comprueba que existan al cargar los artefactos)

El notebook también utiliza `dataset_final.csv` para el entrenamiento y `dataset_upq.csv` para el análisis del corpus oficial.

## Solución de problemas

- **No se encuentra `filtrar_stopwords_es`:** selecciona el kernel `.venv`, reinícialo y ejecuta todo el notebook desde el principio.
- **Faltan archivos en la aplicación:** verifica que ejecutaste Streamlit desde la raíz del repositorio y que están presentes todos los archivos de la lista anterior.
- **Cambiaste versiones de scikit-learn o Python:** vuelve a entrenar los artefactos con el entorno fijado en `requirements.txt`; los modelos `pickle`/`joblib` no garantizan compatibilidad entre versiones.
