import streamlit as st
import nbformat
from nbclient import NotebookClient
import tensorflow as tf
import numpy as np
from PIL import Image

st.title(" analisar imagem")

NOTEBOOK_PATH = "Deep learning.ipynb"  

@st.cache_resource
def run_notebook():
    try:
        nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
        client = NotebookClient(nb, timeout=600, kernel_name="python3")
        client.execute()
        return nb
    except Exception as e:
        st.error(f"Erro ao executar notebook: {e}")
        return None

if st.button("Executar Notebook"):
    st.write("Executando notebook…")
    nb = run_notebook()
    if nb:
        st.success("Notebook executado com sucesso!")
        st.write("Saídas do notebook:")
        for cell in nb["cells"]:
            if cell["cell_type"] == "code" and "outputs" in cell:
                for out in cell["outputs"]:
                    if "text" in out:
                        st.code(out["text"])

st.header("Analisar com o Modelo Treinado")

MODEL_PATH = "model.h5"

@st.cache_resource
def load_model():
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception as e:
        st.error(f"Erro ao carregar o modelo: {e}")
        return None

model = load_model()

uploaded_file = st.file_uploader("Envie uma imagem (28×28 para MNIST)", type=["png", "jpg", "jpeg"])

if uploaded_file and model:
    img = Image.open(uploaded_file).convert("L")
    img = img.resize((28, 28)) 
    arr = np.array(img) / 255.0
    arr = arr.reshape(1, 28, 28)

    st.image(img, caption="Imagem enviada", width=150)

    pred = model.predict(arr)
    result = np.argmax(pred)

    st.subheader(f"Predição do modelo: **{result}**")