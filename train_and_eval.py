
from src.preprocess import load_and_split_data
from src.models_sklearn import train_best_svm, train_best_decision_tree
from src.model_ann import train_ann, predict_ann
from src.evaluate import compute_metrics

def main():
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split_data(
        "data/diabetes.csv", val_size=0.15, test_size=0.15, random_state=42
    )

    svm_model = train_best_svm(X_train, y_train, X_val, y_val)
    dt_model = train_best_decision_tree(X_train, y_train, X_val, y_val)
    ann_model, device = train_ann(X_train, y_train, X_val, y_val)

    results = {
        "SVM": compute_metrics(y_test, svm_model.predict(X_test)),
        "Decision Tree": compute_metrics(y_test, dt_model.predict(X_test)),
        "Neural Network": compute_metrics(y_test, predict_ann(ann_model, device, X_test))
    }

    print(f"{'Classifier':<16} {'Precision':<10} {'Recall':<10} {'F1-score':<10}")
    for name, m in results.items():
        print(
            f"{name:<16} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f}"
        )


if __name__ == "__main__":
    main()