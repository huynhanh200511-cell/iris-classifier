from pathlib import Path, PurePosixPath
import zipfile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TARGET_COLUMN = "species"
COLUMN_NAMES = FEATURE_COLUMNS + [TARGET_COLUMN]
ALL_COLUMNS = COLUMN_NAMES
VALID_SPECIES = {"Iris-setosa", "Iris-versicolor", "Iris-virginica"}
BASE_DIR = Path(__file__).resolve().parent


def _find_file(filepath):
    path = Path(filepath)
    for candidate in (path, BASE_DIR / path):
        if candidate.is_file():
            return candidate
    if path in (Path("bezdekIris.data"), Path("iris.zip")):
        for candidate in (Path("data") / path, BASE_DIR / "data" / path):
            if candidate.is_file():
                return candidate
    return None


def _read_raw(source):
    df = pd.read_csv(source, header=None)
    if df.shape[1] != 5:
        raise ValueError("Dữ liệu phải có 5 cột.")
    df.columns = COLUMN_NAMES
    return df


def load_data(filepath="bezdekIris.data", zip_fallback="iris.zip", *, file_path=None):
    if file_path is not None:
        filepath = file_path
    data_path = _find_file(filepath)

    if data_path is not None:
        df = _read_raw(data_path)
    else:
        zip_path = _find_file(zip_fallback)
        if zip_path is None:
            raise FileNotFoundError("Không tìm thấy file Iris hoặc ZIP.")
        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.infolist() if not m.is_dir()
                       and PurePosixPath(m.filename).name == Path(filepath).name]
            if len(members) != 1:
                raise ValueError("Không tìm thấy duy nhất một file dữ liệu trong ZIP.")
            with zf.open(members[0]) as source:
                df = _read_raw(source)

    if len(df) != 150 or df.isna().any().any():
        raise ValueError("Cần đủ 150 mẫu và không có giá trị thiếu.")

    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    values = df[FEATURE_COLUMNS].to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Kích thước hoa phải là số dương hữu hạn.")

    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()
    if df[TARGET_COLUMN].value_counts().to_dict() != {s: 50 for s in VALID_SPECIES}:
        raise ValueError("Cần đúng 3 loài hợp lệ, mỗi loài 50 mẫu.")

    return df.reset_index(drop=True)


def split_data(df=None, test_size=0.2, random_state=42, filepath="bezdekIris.data"):
    if df is None:
        df = load_data(filepath=filepath)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=test_size,
                            random_state=random_state, stratify=y)


if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    print("Dữ liệu:", df.shape)
    print("Train:", X_train.shape, y_train.value_counts().to_dict())
    print("Test:", X_test.shape, y_test.value_counts().to_dict())
