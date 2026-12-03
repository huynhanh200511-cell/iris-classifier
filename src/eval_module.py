import time
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from data_module import load_data, split_data, FEATURE_COLUMNS, TARGET_COLUMN
from train_module import get_models, train_all

CLASSES = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]


def measure_predict_time(model, X_test, repeats=1000):
    """Đo thời gian dự đoán trung bình trên tập test (đơn vị: ms)."""
    model.predict(X_test)  # chạy thử 1 lần để làm nóng
    t0 = time.perf_counter()
    for _ in range(repeats):
        y_pred = model.predict(X_test)
    t1 = time.perf_counter()
    return y_pred, (t1 - t0) / repeats * 1000.0


def evaluate_models(models, X_test, y_test):
    """Accuracy, thời gian dự đoán và confusion matrix cho từng mô hình."""
    rows = []
    conf_matrices = {}
    for name, model in models.items():
        y_pred, pred_ms = measure_predict_time(model, X_test)
        cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
        conf_matrices[name] = cm
        rows.append({
            "Mô hình": name,
            "Số mẫu đúng": f"{int(np.trace(cm))}/{len(y_test)}",
            "Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
            "Thời gian dự đoán (ms)": round(pred_ms, 4),
        })
    return pd.DataFrame(rows), conf_matrices


def evaluate_cross_validation(X, y, folds_list=(5, 10)):
    """Cross-validation để so sánh độ ổn định giữa các thuật toán."""
    rows = []
    for name, model in get_models().items():
        row = {"Mô hình": name}
        for k in folds_list:
            cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=42)
            scores = cross_val_score(model, X, y, cv=cv)
            row[f"{k}-Fold Mean (%)"] = round(scores.mean() * 100, 2)
            row[f"{k}-Fold Std (±%)"] = round(scores.std() * 100, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_improvements(X, y, X_train, X_test, y_train, y_test):
    """Thử 2 mô hình đề xuất cải tiến: SVM và mạng Neural (MLP)."""
    improved = {
        "SVM (RBF + Scaler)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", C=1.0, random_state=42)),
        "Neural Net (MLP + Scaler)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=1000, random_state=42)),
    }
    cv10 = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    rows = []
    for name, model in improved.items():
        model.fit(X_train, y_train)
        y_pred, pred_ms = measure_predict_time(model, X_test)
        cv_scores = cross_val_score(model, X, y, cv=cv10)
        rows.append({
            "Mô hình cải tiến": name,
            "Test Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
            "10-Fold Mean (%)": round(cv_scores.mean() * 100, 2),
            "10-Fold Std (±%)": round(cv_scores.std() * 100, 2),
            "Thời gian dự đoán (ms)": round(pred_ms, 4),
        })
    return pd.DataFrame(rows)


def plot_comparison(df_eval, df_cv, path="bieu_do_so_sanh_p4.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = df_eval["Mô hình"].tolist()
    x = np.arange(len(names))
    w = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].bar(x - w, df_eval["Accuracy (%)"], w, label="Test (80/20)")
    axes[0].bar(x, df_cv["5-Fold Mean (%)"], w,
                yerr=df_cv["5-Fold Std (±%)"], capsize=3, label="5-Fold CV")
    axes[0].bar(x + w, df_cv["10-Fold Mean (%)"], w,
                yerr=df_cv["10-Fold Std (±%)"], capsize=3, label="10-Fold CV")
    axes[0].set_ylim(80, 105)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy và độ ổn định (CV)")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(names, df_eval["Thời gian dự đoán (ms)"], width=0.5)
    axes[1].set_ylabel("Thời gian (ms)")
    axes[1].set_title("Thời gian dự đoán trên tập test")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


if __name__ == "__main__":
    df = load_data()                       # load_data() trả về 1 DataFrame
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    X_tr, X_te, y_tr, y_te = split_data(df)

    print("=" * 65)
    print("PHẦN 4: MODULE ĐÁNH GIÁ MÔ HÌNH & ĐỀ XUẤT CẢI TIẾN")
    print("=" * 65)

    models = train_all(X_tr, y_tr)
    df_eval, cms = evaluate_models(models, X_te, y_te)
    print("\n--- 1. Kết quả trên tập test (80/20) ---")
    print(df_eval.to_string(index=False))

    print("\n--- 2. Ma trận nhầm lẫn (Confusion Matrix) ---")
    for name, cm in cms.items():
        print(f"\n[{name}]")
        print(pd.DataFrame(
            cm,
            index=[f"Thực tế: {c}" for c in CLASSES],
            columns=[f"Dự đoán: {c}" for c in CLASSES]).to_string())

    df_cv = evaluate_cross_validation(X, y)
    print("\n--- 3. Cross-Validation (5-Fold & 10-Fold) ---")
    print(df_cv.to_string(index=False))

    df_imp = evaluate_improvements(X, y, X_tr, X_te, y_tr, y_te)
    print("\n--- 4. Thử nghiệm cải tiến (SVM & MLP) ---")
    print(df_imp.to_string(index=False))

    df_eval.to_csv("ket_qua_danh_gia_test.csv", index=False, encoding="utf-8-sig")
    df_cv.to_csv("ket_qua_cross_validation.csv", index=False, encoding="utf-8-sig")
    df_imp.to_csv("ket_qua_cai_tien.csv", index=False, encoding="utf-8-sig")
    print("\nĐã lưu: ket_qua_danh_gia_test.csv, ket_qua_cross_validation.csv, ket_qua_cai_tien.csv")

    try:
        plot_comparison(df_eval, df_cv)
        print("Đã lưu biểu đồ: bieu_do_so_sanh_p4.png")
    except ImportError:
        print("Chưa cài matplotlib nên bỏ qua biểu đồ.")