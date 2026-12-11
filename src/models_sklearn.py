
from sklearn.metrics import f1_score
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

def train_best_svm(X_train, y_train, X_val, y_val):
    best_model = None
    best_val_f1 = -1.0

    for c_val in [0.1, 1.0, 10.0]:
        for kernel in ["rbf", "linear"]:
            model = SVC(C=c_val, kernel=kernel, random_state=42)
            model.fit(X_train, y_train)
            val_preds = model.predict(X_val)
            score = f1_score(y_val, val_preds, zero_division = 0)
            if score > best_val_f1:
                best_val_f1 = score
                best_model = model

    return best_model

def train_best_decision_tree(X_train, y_train, X_val, y_val):
    best_model = None
    best_val_f1 = -1.0

    for max_depth in [3, 5, 8, None]:
        for min_samples_split in [2, 5, 10]:
            model = DecisionTreeClassifier(
                max_depth = max_depth,
                min_samples_split = min_samples_split,
                random_state=42
            )
            model.fit(X_train, y_train)
            val_preds = model.predict(X_val)
            score = f1_score(y_val, val_preds, zero_division = 0)
            if score > best_val_f1:
                best_val_f1 = score
                best_model = model

    return best_model