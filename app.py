import re
import html
import joblib
import numpy as np
import streamlit as st

st.set_page_config(
    page_title="Analizador de Sentimientos (NLP)",
    page_icon="💬",
    layout="centered"
)

def limpiar_texto(texto: str) -> str:
    texto = str(texto)
    texto = html.unescape(texto)
    texto = re.sub(r"<[^>]+>", " ", texto)
    texto = re.sub(r"http\S+|www\.\S+", " ", texto)
    texto = texto.lower()
    texto = re.sub(r"[^a-z0-9\s']", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

@st.cache_resource
def cargar_modelo(ruta_modelo: str = "modelo_sentimientos.joblib"):
    return joblib.load(ruta_modelo)

st.title("Analizador de Sentimientos de Reseñas, Eduin Zelaya UNAH-CURC")
st.write(
    "Ingresa una reseña o comentario de producto para clasificar su sentimiento "
    "en **Positivo**, **Neutral** o **Negativo**."
)

try:
    modelo = cargar_modelo()
except Exception as e:
    st.error(f"No se pudo cargar el modelo 'modelo_sentimientos.joblib': {e}")
    st.stop()

resena = st.text_area(
    "Escribe o pega una reseña aquí:",
    height=150,
    placeholder="Ejemplo: This organic honey tastes great and arrived on time..."
)

if st.button("Analizar Sentimiento", type="primary"):
    if not resena.strip():
        st.warning("Por favor, escribe o pega una reseña antes de analizar.")
    else:
        texto_procesado = limpiar_texto(resena)
        if not texto_procesado:
            st.warning("El texto ingresado no contiene caracteres válidos tras la limpieza.")
        else:
            prediccion = modelo.predict([texto_procesado])[0]
            probabilidades = modelo.predict_proba([texto_procesado])[0]
            clases = modelo.classes_
            confianza = float(np.max(probabilidades)) * 100

            st.subheader("Resultado del análisis")
            col1, col2 = st.columns(2)
            col1.metric("Sentimiento predicho", prediccion)
            col2.metric("Confianza del modelo", f"{confianza:.2f}%")

            st.markdown("**Probabilidad por categoría:**")
            for clase, prob in sorted(zip(clases, probabilidades), key=lambda x: x[1], reverse=True):
                st.write(f"- {clase}: **{prob * 100:.2f}%**")
                st.progress(float(prob))
