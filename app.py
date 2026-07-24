import streamlit as st
import pickle
import os
import shutil

from PIL import Image

import sys
import os

sys.path.append(
    os.path.join(
        os.path.dirname(__file__),
        "src"
    )
)

from src.feature_extraction import extract_features



# =====================================================
# Configuration
# =====================================================

st.set_page_config(
    page_title="Maïs Disease Detector",
    page_icon="🌽",
    layout="wide"
)



MODEL_PATH = "models/maize_tree.pkl"

UPLOAD_FOLDER = "uploads"



# Création dossier historique

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)



# =====================================================
# Chargement du modèle
# =====================================================

@st.cache_resource
def load_model():

    with open(
        MODEL_PATH,
        "rb"
    ) as file:

        model = pickle.load(file)

    return model



model = load_model()



# =====================================================
# Interface principale
# =====================================================


st.title(
    "🌽 Détection des maladies du maïs"
)


st.write(
    "Application basée sur un Decision Tree From Scratch"
)



st.divider()



# =====================================================
# Upload image
# =====================================================


st.header(
    "📷 Analyse d'une nouvelle feuille"
)



uploaded_file = st.file_uploader(

    "Téléverser une image de feuille de maïs",

    type=[
        "jpg",
        "jpeg",
        "png"
    ]

)



if uploaded_file is not None:



    # Affichage image

    image = Image.open(
        uploaded_file
    )


    st.image(
        image,
        caption="Image analysée",
        width=400
    )



    # Sauvegarde historique

    save_path = os.path.join(

        UPLOAD_FOLDER,

        uploaded_file.name

    )


    with open(
        save_path,
        "wb"
    ) as f:

        f.write(
            uploaded_file.getbuffer()
        )



    # Extraction features

    features = extract_features(
        save_path
    )


    st.subheader(
        "Caractéristiques extraites"
    )


    col1, col2, col3 = st.columns(3)



    col1.metric(
        "Rouille (%)",
        round(features[0]*100,2)
    )


    col2.metric(
        "Rugosité",
        round(features[1],2)
    )


    col3.metric(
        "Uniformité verte",
        round(features[2],2)
    )



    # Prediction

    prediction = model.predict(
        [features]
    )



    st.divider()



    if prediction[0] == 1:


        st.error(
            "⚠️ ATTENTION : Feuille malade (Rouille détectée)"
        )


    else:


        st.success(
            "✅ Feuille saine"
        )



# =====================================================
# Historique
# =====================================================


st.divider()


st.header(
    "📚 Historique des détections"
)



images = os.listdir(
    UPLOAD_FOLDER
)



if len(images) == 0:


    st.info(
        "Aucune image analysée pour le moment."
    )


else:


    columns = st.columns(3)



    for index, img_name in enumerate(images):


        path = os.path.join(

            UPLOAD_FOLDER,

            img_name

        )


        with columns[index % 3]:


            st.image(

                path,

                caption=img_name,

                width=200

            )


            # recalcul diagnostic historique

            features = extract_features(
                path
            )


            result = model.predict(
                [features]
            )


            if result[0] == 1:

                st.error(
                    "Malade"
                )

            else:

                st.success(
                    "Saine"
                )