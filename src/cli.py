import argparse
import sys
from pathlib import Path
import pandas as pd

# Đảm bảo luôn import được các module trong src/ dù chạy từ thư mục nào
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_module import load_data, split_data, FEATURE_COLUMNS
from train_module import train_all

try:
    from eval_module import evaluate
except ImportError:
    from eval_module import evaluate_models

    def evaluate(models, X_test, y_test):
        df_res, cms = evaluate_models(models, X_test, y_test)
        out = {}
        for _, row in df_res.iterrows():
            name = row["Mô hình"]
            out[name] = {
                "accuracy": row["Accuracy (%)"] / 100.0,
                "predict_time_ms": row["Thời gian dự đoán (ms)"],
                "confusion": cms[name],
            }
        return out


SAMPLE_FLOWERS = [
    ("Mẫu chuẩn Setosa", [5.1, 3.5, 1.4, 0.2]),
    ("Mẫu chuẩn Versicolor", [6.0, 2.9, 4.5, 1.5]),
    ("Mẫu chuẩn Virginica", [6.7, 3.0, 5.2, 2.3]),
]


def validate_features(values):
    """Kiểm tra 4 thông số kích thước hoa hợp lệ (số thực dương)."""
    if len(values) != 4:
        raise ValueError("Cần nhập đủ 4 thông số: sepal_length, sepal_width, petal_length, petal_width.")
    nums = [float(v) for v in values]
    if any(pd.isna(v) or v <= 0 for v in nums):
        raise ValueError("Tất cả kích thước hoa phải là số dương lớn hơn 0.")
    return nums


def predict_sample(models, values):
    """Dự đoán loài hoa trên cả 3 mô hình bằng DataFrame đúng tên cột."""
    nums = validate_features(values)
    sample_df = pd.DataFrame([nums], columns=FEATURE_COLUMNS)
    predictions = {}
    for name, model in models.items():
        predictions[name] = str(model.predict(sample_df)[0])
    return predictions


def print_evaluation(results, total_test):
    print("\n" + "=" * 62)
    print(f"{'MÔ HÌNH':<18} | {'ACCURACY':<12} | {'THỜI GIAN DỰ ĐOÁN (30 MẪU)'}")
    print("-" * 62)
    for name, info in results.items():
        acc_pct = info["accuracy"] * 100.0
        correct = round(info["accuracy"] * total_test)
        ms = info["predict_time_ms"]
        print(f"{name:<18} | {acc_pct:>6.2f}% ({correct}/{total_test}) | {ms:.4f} ms")
    print("=" * 62)


def print_predictions(values, predictions):
    print(f"\nThông số đầu vào: SL={values[0]}, SW={values[1]}, PL={values[2]}, PW={values[3]} (cm)")
    print("-" * 52)
    for name, label in predictions.items():
        tag = "  <-- Khuyên dùng (Accuracy cao nhất)" if "KNN" in name else ""
        print(f"  * {name:<15}: {label}{tag}")
    print("-" * 52)


def input_flower_interactive():
    prompts = [
        "1. Chiều dài đài hoa - Sepal Length (cm, vd 5.1): ",
        "2. Chiều rộng đài hoa - Sepal Width  (cm, vd 3.5): ",
        "3. Chiều dài cánh hoa - Petal Length (cm, vd 1.4): ",
        "4. Chiều rộng cánh hoa - Petal Width  (cm, vd 0.2): ",
    ]
    raw_values = []
    for p in prompts:
        raw_values.append(input(p).strip())
    return validate_features(raw_values)


def run_interactive():
    print("Đang tải dữ liệu và huấn luyện 3 mô hình...")
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    models = train_all(X_train, y_train)
    results = evaluate(models, X_test, y_test)
    print("Hệ thống phân loại hoa Iris đã sẵn sàng!")

    while True:
        print("\n================ MENU PHÂN LOẠI HOA IRIS ================")
        print("1. Xem bảng đánh giá độ chính xác & tốc độ 3 mô hình")
        print("2. Nhập thông số hoa mới để dự đoán")
        print("3. Chạy demo nhanh 3 mẫu hoa đại diện")
        print("0. Thoát")
        choice = input("Chọn chức năng (0-3): ").strip()

        if choice == "1":
            print_evaluation(results, len(y_test))
        elif choice == "2":
            try:
                vals = input_flower_interactive()
                preds = predict_sample(models, vals)
                print_predictions(vals, preds)
            except ValueError as err:
                print(f"[Lỗi nhập liệu] {err}")
        elif choice == "3":
            for title, vals in SAMPLE_FLOWERS:
                print(f"\n>>> {title}")
                preds = predict_sample(models, vals)
                print_predictions(vals, preds)
        elif choice == "0":
            print("Đã thoát chương trình.")
            break
        else:
            print("Lựa chọn không hợp lệ, vui lòng nhập 0, 1, 2 hoặc 3.")


def main():
    parser = argparse.ArgumentParser(description="Hệ thống phân loại hoa Iris (KNN, Naive Bayes, Random Forest)")
    parser.add_argument(
        "--predict",
        nargs=4,
        type=float,
        metavar=("SL", "SW", "PL", "PW"),
        help="Dự đoán nhanh với 4 thông số: sepal_length sepal_width petal_length petal_width",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Chỉ in bảng đánh giá mô hình trên tập test rồi thoát",
    )
    args = parser.parse_args()

    if args.predict is not None or args.eval:
        df = load_data()
        X_train, X_test, y_train, y_test = split_data(df)
        models = train_all(X_train, y_train)
        if args.eval:
            results = evaluate(models, X_test, y_test)
            print_evaluation(results, len(y_test))
        if args.predict is not None:
            preds = predict_sample(models, args.predict)
            print_predictions(args.predict, preds)
    else:
        run_interactive()


if __name__ == "__main__":
    main()