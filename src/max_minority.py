import numpy as np


def purete(y):
    """
    Calcule la pureté Max-Minority d'un nœud.

    Parameters
    ----------
    y : array-like
        Labels (0 ou 1)

    Returns
    -------
    float
        Pureté comprise entre 0 et 1.
    """

    y = np.asarray(y)

    if len(y) == 0:
        return 0.0

    count_0 = np.sum(y == 0)
    count_1 = np.sum(y == 1)

    return max(count_0, count_1) / len(y)


def weighted_purity(y_left, y_right):
    """
    Calcule la pureté pondérée d'un split.
    """

    n_left = len(y_left)
    n_right = len(y_right)
    n_total = n_left + n_right

    if n_total == 0:
        return 0.0

    return (
        (n_left / n_total) * purete(y_left)
        + (n_right / n_total) * purete(y_right)
    )


def find_best_split(X_column, y):
    """
    Recherche le meilleur seuil pour une variable continue.

    Parameters
    ----------
    X_column : array-like
        Valeurs de la variable à tester.

    y : array-like
        Labels correspondants.

    Returns
    -------
    best_threshold : float
        Seuil optimal.

    best_score : float
        Pureté pondérée maximale.
    """

    X_column = np.asarray(X_column)
    y = np.asarray(y)

    # Tri des données
    order = np.argsort(X_column)
    X_sorted = X_column[order]
    y_sorted = y[order]

    # Seuils candidats
    unique_values = np.unique(X_sorted)

    if len(unique_values) < 2:
        return None, 0.0

    thresholds = (
        unique_values[:-1] + unique_values[1:]
    ) / 2

    best_threshold = None
    best_score = -1

    for threshold in thresholds:

        left_mask = X_sorted <= threshold
        right_mask = X_sorted > threshold

        y_left = y_sorted[left_mask]
        y_right = y_sorted[right_mask]

        score = weighted_purity(y_left, y_right)

        if score > best_score:
            best_score = score
            best_threshold = threshold

    return best_threshold, best_score

def find_best_threshold(X, y):
    """
    Recherche la meilleure feature et le meilleur seuil
    pour tout le dataset.

    Parameters
    ----------
    X : array-like
        Matrice des features.
        Exemple :
        [
            pct_rouille,
            rugosite,
            green_uniformity
        ]

    y : array-like
        Labels.

    Returns
    -------
    best_feature : int
        Index de la meilleure feature.

    best_threshold : float
        Meilleur seuil trouvé.
    """


    X = np.asarray(X)
    y = np.asarray(y)


    best_feature = None
    best_threshold = None
    best_score = -1



    # Tester chaque colonne
    for feature in range(X.shape[1]):


        threshold, score = find_best_split(
            X[:, feature],
            y
        )


        if threshold is None:
            continue



        if score > best_score:

            best_score = score
            best_feature = feature
            best_threshold = threshold



    return (
        best_feature,
        best_threshold
    )

if __name__ == "__main__":

    X = np.array([0.01, 0.02, 0.05, 0.20, 0.25, 0.30])
    y = np.array([0, 0, 0, 1, 1, 1])

    threshold, score = find_best_split(X, y)

    print(f"Meilleur seuil : {threshold:.3f}")
    print(f"Pureté : {score:.3f}")