import pandas as pd
import pickle

from sklearn.model_selection import train_test_split

from decision_tree import DecisionTree



# ===============================
# Chargement dataset
# ===============================

df = pd.read_csv(
    "dataset.csv"
)



# Suppression colonnes inutiles

X = df.drop(
    [
        "label",
        "image"
    ],
    axis=1
).values


y = df["label"].values



feature_names = [
    "pct_rouille",
    "rugosite",
    "green_uniformity"
]



# ===============================
# Séparation données
# ===============================


X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)



# ===============================
# Entraînement modèle
# ===============================


tree = DecisionTree(

    max_depth=5,

    feature_names=feature_names

)



tree.fit(
    X_train,
    y_train
)



# ===============================
# Sauvegarde pickle
# ===============================


with open(
    "models/maize_tree.pkl",
    "wb"
) as file:

    pickle.dump(
        tree,
        file
    )



print(
    "Modèle sauvegardé avec succès !"
)