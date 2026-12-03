import sys
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_module import load_data, split_data, FEATURE_COLUMNS, TARGET_COLUMN, VALID_SPECIES
from train_module import train_all
from cli import validate_features, predict_sample

try:
    from eval_module import evaluate
except ImportError:
    from eval_module import evaluate_models

    def evaluate(models, X_test, y_test):
        df_res, cms = evaluate_models(models, X_test, y_test)
        return {
            row["Mô hình"]: {
                "accuracy": row["Accuracy (%)"] / 100.0,
                "predict_time_ms": row["Thời gian dự đoán (ms)"],
                "confusion": cms[row["Mô hình"]],
            }
            for _, row in df_res.iterrows()
        }


# --- 1. UNIT TEST: MODULE DỮ LIỆU ---
def test_load_data_structure():
    df = load_data()
    assert df.shape == (150, 5)
    assert list(df.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert not df.isna().any().any()
    assert set(df[TARGET_COLUMN].unique()) == VALID_SPECIES


def test_load_data_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_data(filepath="khong_ton_tai.data", zip_fallback="khong_ton_tai.zip")


def test_split_data_stratified():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, random_state=42)
    assert X_train.shape == (120, 4)
    assert X_test.shape == (30, 4)
    assert y_train.value_counts().to_dict() == {s: 40 for s in VALID_SPECIES}
    assert y_test.value_counts().to_dict() == {s: 10 for s in VALID_SPECIES}


# --- 2. UNIT TEST: HUẤN LUYỆN & ĐÁNH GIÁ ---
def test_train_and_evaluate_models():
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    models = train_all(X_train, y_train)

    assert set(models.keys()) == {"KNN (k=3)", "Naive Bayes", "Random Forest"}

    results = evaluate(models, X_test, y_test)
    for name, metrics in results.items():
        assert 0.85 <= metrics["accuracy"] <= 1.0
        assert metrics["predict_time_ms"] > 0
    assert results["KNN (k=3)"]["accuracy"] == 1.0


# --- 3. SYSTEM TEST: LUỒNG DỰ ĐOÁN & KIỂM TRA ĐẦU VÀO CLI ---
@pytest.mark.parametrize(
    "features, expected_species",
    [
        ([5.1, 3.5, 1.4, 0.2], "Iris-setosa"),
        ([6.0, 2.9, 4.5, 1.5], "Iris-versicolor"),
        ([6.7, 3.0, 5.2, 2.3], "Iris-virginica"),
    ],
)
def test_end_to_end_prediction(features, expected_species):
    df = load_data()
    X_train, _, y_train, _ = split_data(df)
    models = train_all(X_train, y_train)

    preds = predict_sample(models, features)
    assert preds["KNN (k=3)"] == expected_species
    assert all(label in VALID_SPECIES for label in preds.values())


@pytest.mark.parametrize(
    "bad_input",
    [
        [-1.0, 3.5, 1.4, 0.2],   # Số âm
        [5.1, 0.0, 1.4, 0.2],    # Bằng 0
        [5.1, 3.5, 1.4],         # Thiếu cột
        ["abc", 3.5, 1.4, 0.2],  # Nhập chữ
    ],
)
def test_validate_features_rejects_invalid_input(bad_input):
    with pytest.raises(ValueError):
        validate_features(bad_input)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))