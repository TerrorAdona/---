import pandas as pd
import time


from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier


from decision_tree import DecisionTree



# ==========================================================
# 1. Chargement du dataset
# ==========================================================


df = pd.read_csv(
    "dataset.csv"
)



# Suppression des colonnes inutiles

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



# ==========================================================
# 2. Séparation train / test
# ==========================================================


X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)



# ==========================================================
# 3. Notre Decision Tree From Scratch
# ==========================================================


print("\n==============================")
print("Decision Tree From Scratch")
print("==============================")


my_tree = DecisionTree(

    max_depth=5,

    feature_names=feature_names

)



start = time.time()



my_tree.fit(
    X_train,
    y_train
)



end = time.time()



my_prediction = my_tree.predict(
    X_test
)



my_accuracy = accuracy_score(
    y_test,
    my_prediction
)



print(
    "Accuracy :",
    round(my_accuracy * 100,2),
    "%"
)


print(
    "Temps entraînement :",
    round(end-start,4),
    "secondes"
)



# ==========================================================
# 4. Decision Tree sklearn
# ==========================================================


print("\n==============================")
print("Sklearn Decision Tree")
print("==============================")


sk_tree = DecisionTreeClassifier(

    max_depth=5,

    random_state=42

)



start = time.time()



sk_tree.fit(
    X_train,
    y_train
)



end = time.time()



sk_prediction = sk_tree.predict(
    X_test
)



sk_accuracy = accuracy_score(
    y_test,
    sk_prediction
)



print(
    "Accuracy :",
    round(sk_accuracy * 100,2),
    "%"
)


print(
    "Temps entraînement :",
    round(end-start,4),
    "secondes"
)



print(
    "Profondeur :",
    sk_tree.get_depth()
)


print(
    "Nombre de feuilles :",
    sk_tree.get_n_leaves()
)



# ==========================================================
# 5. Résumé
# ==========================================================


print("\n==============================")
print("Résumé comparaison")
print("==============================")


print(
    f"""
Notre arbre :
    Accuracy = {my_accuracy*100:.2f} %

Sklearn :
    Accuracy = {sk_accuracy*100:.2f} %
"""
)