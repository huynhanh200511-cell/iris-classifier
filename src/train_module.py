import joblib
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold

COLS = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]

def _load(path="data/bezdekIris.data"):
    df = pd.read_csv(path, header=None, names=COLS).dropna()
    return df.iloc[:, :4].values, df["species"]

def get_models():
    return {
        "KNN (k=3)": KNeighborsClassifier(n_neighbors=3),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }

def train_all(X_train, y_train):
    models = get_models()
    for m in models.values():
        m.fit(X_train, y_train)
    return models

def save_model(model, path="model.joblib"):
    joblib.dump(model, path)

def load_model(path="model.joblib"):
    return joblib.load(path)

def experiment_k(X, y, ks=(1, 3, 5, 7), folds=10):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    rows = []
    for k in ks:
        s = cross_val_score(KNeighborsClassifier(n_neighbors=k), X, y, cv=cv)
        rows.append({"K": k, "mean_acc": s.mean(), "std": s.std()})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    X, y = _load()
    print("=" * 55)
    print("PHẦN 3: HUẤN LUYỆN MÔ HÌNH")
    print("=" * 55)
    print(f"Số mẫu: {len(X)} | Số thuộc tính: {X.shape[1]}")
    print(f"Các lớp: {sorted(set(y))}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Chia 80/20 (stratify, seed=42): train={len(X_tr)}, test={len(X_te)}\n")

    # 1) Kết quả 3 mô hình
    models = train_all(X_tr, y_tr)
    print("--- Kết quả 3 mô hình trên tập test ---")
    rows = [{"Mô hình": n, "Accuracy (%)": round(m.score(X_te, y_te) * 100, 2)}
            for n, m in models.items()]
    print(pd.DataFrame(rows).to_string(index=False))

    # 2) Thực nghiệm chọn K
    print("\n--- Thực nghiệm chọn K cho KNN (10-fold CV) ---")
    df_k = experiment_k(X, y)
    out = pd.DataFrame({
        "K": df_k["K"],
        "Accuracy TB (%)": (df_k["mean_acc"] * 100).round(2),
        "Độ lệch chuẩn (%)": (df_k["std"] * 100).round(2),
    })
    best = out["Accuracy TB (%)"].idxmax()
    out["Ghi chú"] = ""
    out.loc[best, "Ghi chú"] = "cao nhất"
    out.loc[out["K"] == 3, "Ghi chú"] = (
        out.loc[out["K"] == 3, "Ghi chú"] + " | K theo đề").str.strip(" |")
    print(out.to_string(index=False))

    out.to_csv("ket_qua_K.csv", index=False, encoding="utf-8-sig")
    print("\nĐã lưu bảng: ket_qua_K.csv")

    # 3) Biểu đồ
    try:
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 4))
        plt.errorbar(out["K"], out["Accuracy TB (%)"],
                     yerr=out["Độ lệch chuẩn (%)"], marker="o", capsize=4)
        plt.xticks(out["K"])
        plt.xlabel("K")
        plt.ylabel("Accuracy (%)")
        plt.title("KNN: Accuracy theo K (10-fold CV)")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("bieu_do_K.png", dpi=150)
        print("Đã lưu biểu đồ: bieu_do_K.png")
    except ImportError:
        print("Chưa cài matplotlib nên bỏ qua biểu đồ.")