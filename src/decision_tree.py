import numpy as np
from collections import Counter

from max_minority import find_best_threshold


# ==========================================================
# Classe Node
# Représente un noeud dans notre arbre de décision
# ==========================================================

class Node:

    def __init__(
        self,
        feature=None,
        threshold=None,
        left=None,
        right=None,
        prediction=None
    ):

        # Feature utilisée pour la séparation
        # Exemple : pct_rouille
        self.feature = feature

        # Valeur du seuil
        # Exemple : pct_rouille < 0.125
        self.threshold = threshold


        # Sous-arbre gauche
        self.left = left


        # Sous-arbre droit
        self.right = right


        # Classe prédite si le noeud est une feuille
        # 0 = sain
        # 1 = malade
        self.prediction = prediction



# ==========================================================
# Classe DecisionTree
# Implémentation d'un arbre de décision from scratch
# ==========================================================


class DecisionTree:


    def __init__(
        self,
        max_depth=10,
        feature_names=None
    ):

        self.max_depth = max_depth

        self.feature_names = feature_names

        self.root = None



    # ------------------------------------------------------
    # Entraînement du modèle
    # ------------------------------------------------------

    def fit(self, X, y):

        self.root = self.build_tree(
            X,
            y
        )



    # ------------------------------------------------------
    # Construction récursive de l'arbre
    # ------------------------------------------------------

    def build_tree(
        self,
        X,
        y,
        depth=0
    ):


        # Condition d'arrêt 1 :
        # profondeur maximale atteinte

        if depth >= self.max_depth:

            return Node(
                prediction=self.majority_class(y)
            )



        # Condition d'arrêt 2 :
        # Toutes les données appartiennent
        # à une seule classe

        if len(set(y)) == 1:

            return Node(
                prediction=y[0]
            )



        # Condition d'arrêt 3 :
        # Pas assez d'exemples

        if len(y) <= 1:

            return Node(
                prediction=self.majority_class(y)
            )



        # Recherche du meilleur découpage
        # grâce à max_minority.py

        feature, threshold = find_best_threshold(
            X,
            y
        )



        # Aucun split possible

        if feature is None:

            return Node(
                prediction=self.majority_class(y)
            )



        # Séparation des données


        left_indices = X[:, feature] < threshold


        right_indices = X[:, feature] >= threshold



        X_left = X[left_indices]

        y_left = y[left_indices]


        X_right = X[right_indices]

        y_right = y[right_indices]



        # Construction récursive
        # de la branche gauche

        left_child = self.build_tree(
            X_left,
            y_left,
            depth + 1
        )



        # Construction récursive
        # de la branche droite

        right_child = self.build_tree(
            X_right,
            y_right,
            depth + 1
        )



        # Création du noeud actuel

        return Node(
            feature=feature,
            threshold=threshold,
            left=left_child,
            right=right_child
        )



    # ------------------------------------------------------
    # Classe majoritaire
    # ------------------------------------------------------

    def majority_class(self,y):

        counter = Counter(y)

        return counter.most_common(1)[0][0]



    # ------------------------------------------------------
    # Prédiction sur plusieurs images
    # ------------------------------------------------------

    def predict(self,X):

        predictions=[]


        for sample in X:

            prediction = self.predict_sample(
                sample,
                self.root
            )


            predictions.append(prediction)


        return np.array(predictions)



    # ------------------------------------------------------
    # Parcours récursif de l'arbre
    # pour une donnée unique
    # ------------------------------------------------------

    def predict_sample(
        self,
        x,
        node
    ):


        # Si on arrive sur une feuille

        if node.prediction is not None:

            return node.prediction



        # Question du noeud

        if x[node.feature] < node.threshold:


            return self.predict_sample(
                x,
                node.left
            )


        else:


            return self.predict_sample(
                x,
                node.right
            )
    
    # ------------------------------------------------------
    # Affichage récursif de l'arbre
    # ------------------------------------------------------

    def print_tree(
        self,
        node=None,
        depth=0
    ):


        # Premier appel :
        # on commence à la racine

        if node is None:
            node = self.root



        # Indentation selon la profondeur

        indent = "    " * depth



        # Si on arrive à une feuille

        if node.prediction is not None:

            print(
                indent +
                "Prediction : " +
                str(node.prediction)
            )

            return



        # Sinon c'est une règle de décision

        if self.feature_names:

            feature_name = self.feature_names[node.feature]

        else:

            feature_name = f"Feature {node.feature}"


        print(
            indent +
            f"{feature_name} <= {node.threshold:.4f}"
        )


        print(
            indent +
            "├── Gauche:"
        )


        self.print_tree(
            node.left,
            depth + 1
        )



        print(
            indent +
            "└── Droite:"
        )


        self.print_tree(
            node.right,
            depth + 1
        )