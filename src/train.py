import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

from decision_tree import DecisionTree



# ==========================================================
# 1. Chargement du dataset
# ==========================================================

df = pd.read_csv(
    "dataset.csv"
)


print("\nAperçu du dataset :")
print(df.head())


print("\nDistribution des classes :")
print(df["label"].value_counts())



# ==========================================================
# 2. Séparation des features et du label
# ==========================================================

# X contient les caractéristiques extraites des images
#
# Exemple :
# [
#   pct_rouille,
#   rugosite,
#   green_uniformity
# ]

X = df.drop(
    [
        "label",
        "image"
    ],
    axis=1
).values

print(X.shape)
print(X[0])

# y contient la classe à prédire
#
# 0 = maïs sain
# 1 = maïs malade

y = df["label"].values



print("\nNombre total d'images :", len(X))



# ==========================================================
# 3. Séparation Train / Test
# ==========================================================


X_train, X_test, y_train, y_test = train_test_split(
    
    X,
    y,

    # 20% pour tester
    test_size=0.2,

    # reproductibilité
    random_state=42,

    # conserve la proportion des classes
    stratify=y
)



print("\nDonnées entraînement :", len(X_train))

print("Données test :", len(X_test))



# ==========================================================
# 4. Création du Decision Tree From Scratch
# ==========================================================


tree = DecisionTree(
    max_depth=5,
    feature_names=[
        "pct_rouille",
        "rugosite",
        "green_uniformity"
    ]
)


# ==========================================================
# 5. Entraînement
# ==========================================================


print("\nConstruction de l'arbre...")


tree.fit(
    X_train,
    y_train
)


print("\nStructure de l'arbre :")
tree.print_tree()
print("Arbre construit avec succès !")



# ==========================================================
# 6. Prédictions
# ==========================================================


y_pred = tree.predict(
    X_test
)



# ==========================================================
# 7. Evaluation du modèle
# ==========================================================


accuracy = accuracy_score(
    y_test,
    y_pred
)



print(
    "\n=============================="
)

print(
    "Accuracy :",
    round(accuracy * 100, 2),
    "%"
)


print(
    "=============================="
)



# Matrice de confusion


cm = confusion_matrix(
    y_test,
    y_pred
)


print(
    "\nMatrice de confusion :"
)


print(cm)



# Rapport complet

print(
    "\nRapport de classification :"
)


print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Saine",
            "Malade"
        ]
    )
)