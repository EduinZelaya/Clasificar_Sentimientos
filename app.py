import streamlit as st
import joblib
import re
import numpy as np

# Configuración de la página
st.set_page_config(page_title="Analizador de Sentimientos NLP", page_icon="💬", layout="centered")

# Función de limpieza (idéntica a la usada en el entrenamiento)
def limpiar_texto(texto):
    texto = str(texto).lower()
    texto = re.sub(r'<.*?>', ' ', texto)
    texto = re.sub(r'[^a-z\s]', '', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

# Cargar el modelo cacheado para optimizar rendimiento
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_sentimientos.joblib")

modelo = cargar_modelo()

# Interfaz de usuario
st.title("💬 Servicio Web de Análisis de Sentimientos")
st.write("Ingresa una reseña o comentario de producto (en inglés) para clasificar automáticamente su sentimiento.")

reseña = st.text_area(
    "Escribe o pega tu reseña aquí:",
    height=150,
    placeholder="Ejemplo: The delivery was super fast and the quality exceeded my expectations!"
)

if st.button("Analizar Sentimiento", type="primary"):
    if reseña.strip() == "":
        st.warning("⚠️ Por favor, ingresa un texto antes de analizar.")
    else:
        texto_procesado = limpiar_texto(reseña)
        prediccion = modelo.predict([texto_procesado])[0]
        probabilidades = modelo.predict_proba([texto_procesado])[0]
        confianza = np.max(probabilidades) * 100

        st.subheader("Resultado del Análisis")
        
        if prediccion == "Positivo":
            st.success(f"**Sentimiento:** {prediccion} 😊 | **Confianza:** {confianza:.2f}%")
        elif prediccion == "Negativo":
            st.error(f"**Sentimiento:** {prediccion} 😞 | **Confianza:** {confianza:.2f}%")
        else:
            st.info(f"**Sentimiento:** {prediccion} 😐 | **Confianza:** {confianza:.2f}%")

        # Desglose de probabilidades por clase
        with st.expander("Ver detalle de probabilidades"):
            for clase, prob in zip(modelo.classes_, probabilidades):
                st.write(f"- **{clase}:** {prob * 100:.2f}%")