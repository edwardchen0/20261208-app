"""Titanic 資料清理與分類模型。"""
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "sibsp", "parch", "fare"]
CATEGORICAL = ["pclass", "sex", "embarked"]
FEATURES = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
TARGET = "survived"


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """選取特徵、轉型及清除無效值；缺失值留給訓練 Pipeline 處理。"""
    df = raw[FEATURES + [TARGET]].copy()
    for name in NUMERIC + ["pclass", TARGET]:
        df[name] = pd.to_numeric(df[name], errors="coerce")
    df["pclass"] = df["pclass"].where(df["pclass"].isin([1, 2, 3]))
    for name in ["age", "sibsp", "parch", "fare"]:
        df[name] = df[name].where(df[name].ge(0) & df[name].lt(float("inf")))
    df["sex"] = df["sex"].astype("object")
    df["embarked"] = df["embarked"].astype("object")
    df["sex"] = df["sex"].where(df["sex"].isin(["male", "female"]))
    df["embarked"] = df["embarked"].where(df["embarked"].isin(["C", "Q", "S"]))
    df = df.loc[df[TARGET].isin([0, 1])].copy()
    df[TARGET] = df[TARGET].astype(int)
    # 不以特徵重複為理由刪除乘客：不同乘客可能有相同資料。
    return df.reset_index(drop=True)


def load_data() -> pd.DataFrame:
    return clean_data(sns.load_dataset("titanic"))


def make_model() -> Pipeline:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, CATEGORICAL),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])


def train_model(df: pd.DataFrame):
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2, random_state=42,
        stratify=df[TARGET],
    )
    model = make_model()
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    return model, {
        "accuracy": float(accuracy_score(y_test, prediction)),
        "auc": float(roc_auc_score(y_test, probabilities)),
        "train_size": len(X_train), "test_size": len(X_test),
    }


def predict_survival(model: Pipeline, passenger: dict) -> float:
    row = pd.DataFrame([passenger], columns=FEATURES)
    return float(model.predict_proba(row)[0, list(model.classes_).index(1)])
