import pandas as pd
import streamlit as st
from model import FEATURES, load_data, train_model, predict_survival

st.set_page_config(page_title="Titanic 生存預測", page_icon="🚢", layout="wide")

SEX = {"male": "男性", "female": "女性"}
PCLASS = {1: "頭等艙", 2: "二等艙", 3: "三等艙"}
PORT = {"S": "Southampton（南安普敦）", "C": "Cherbourg（瑟堡）", "Q": "Queenstown（皇后鎮）"}
LABELS = {"pclass": "艙等", "sex": "性別", "age": "年齡", "sibsp": "兄弟姊妹／配偶數", "parch": "父母／子女數", "fare": "船票價格", "embarked": "登船港口", "survived": "生存"}


@st.cache_data(show_spinner="正在讀取 Titanic 資料集…")
def get_data():
    return load_data()


@st.cache_resource(show_spinner="正在訓練模型…")
def get_model(df):
    return train_model(df)


def rate_chart(df, field, mapping=None, order=None):
    """按已知欄位值分組，生存率以百分比呈現。"""
    grouped = df.groupby(field, observed=True)["survived"].agg(["mean", "size"])
    if order is not None:
        grouped = grouped.reindex(order).dropna(subset=["size"])
    if mapping:
        grouped = grouped.rename(index=mapping)
    grouped.index = grouped.index.astype(str)
    grouped["生存率 (%)"] = grouped["mean"] * 100
    st.bar_chart(grouped[["生存率 (%)"]])
    st.caption("各組樣本數：" + "、".join(f"{key} {int(n)}" for key, n in grouped["size"].items()))


st.title("🚢 Titanic 鐵達尼號生存預測系統")
st.caption("歷史乘客資料探索 · 機器學習二元分類 · 互動預測")
try:
    df = get_data()
except Exception as exc:
    st.error("無法讀取 Seaborn Titanic 資料集。首次執行需要連線到 GitHub 資料來源。")
    st.caption(f"錯誤類型：{type(exc).__name__}")
    st.stop()

model, metrics = get_model(df)

st.header("1. 歷史資料分析")
a, b, c, d = st.columns(4)
a.metric("乘客樣本數", f"{len(df):,}")
b.metric("生存人數", f"{df['survived'].sum():,}")
c.metric("未生存人數", f"{(df['survived'] == 0).sum():,}")
d.metric("整體生存率", f"{df['survived'].mean():.1%}")

left, right = st.columns(2)
with left:
    st.subheader("性別與生存率")
    rate_chart(df, "sex", SEX, ["male", "female"])
with right:
    st.subheader("艙等與生存率")
    rate_chart(df, "pclass", PCLASS, [1, 2, 3])

left, right = st.columns(2)
with left:
    st.subheader("年齡與生存率")
    age_groups = ["0–12 歲", "13–19 歲", "20–39 歲", "40–59 歲", "60 歲以上"]
    age_df = df.assign(age_group=pd.cut(df["age"], bins=[0, 13, 20, 40, 60, float("inf")], labels=age_groups, right=False))
    rate_chart(age_df, "age_group", order=age_groups)
    st.caption("年齡未知者不列入此圖，避免補值扭曲歷史統計。")
with right:
    st.subheader("登船港口與生存率")
    rate_chart(df, "embarked", {"S": "南安普敦 S", "C": "瑟堡 C", "Q": "皇后鎮 Q"}, ["S", "C", "Q"])
    st.caption("登船港口未知者不列入此圖。")

with st.expander("資料清理結果與模型評估"):
    st.write("保留七項輸入特徵及生存標籤。缺失值由訓練 Pipeline 補齊；下表顯示補值前的缺失筆數。")
    st.dataframe(df.isna().sum().rename("缺失筆數").rename(index=LABELS).to_frame())
    st.dataframe(df.rename(columns=LABELS).head(20), hide_index=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("測試集準確率", f"{metrics['accuracy']:.1%}")
    m2.metric("ROC-AUC", f"{metrics['auc']:.3f}")
    m3.metric("訓練 / 測試筆數", f"{metrics['train_size']} / {metrics['test_size']}")
    st.caption("80/20 分層切分，固定 random_state=42；補值、編碼與標準化僅在訓練資料上擬合。")

st.divider()
st.header("2. 乘客生存預測")
st.write("請輸入一位假想乘客的資料，按下按鈕取得模型預測。")

with st.form("prediction_form"):
    left, right = st.columns(2)
    with left:
        sex = st.selectbox("性別", ["female", "male"], format_func=SEX.get)
        age = st.number_input("年齡（歲）", min_value=0.0, max_value=100.0, value=25.0, step=0.5)
        sibsp = st.number_input("船上兄弟姊妹及配偶數", min_value=0, max_value=20, value=0, step=1)
        embarked = st.selectbox("登船港口", ["S", "C", "Q"], format_func=PORT.get)
    with right:
        pclass = st.selectbox("船艙等級", [1, 2, 3], format_func=PCLASS.get)
        fare = st.number_input("船票價格（歷史票價，英鎊）", min_value=0.0, max_value=10000.0, value=80.0, step=1.0)
        parch = st.number_input("船上父母及子女數", min_value=0, max_value=20, value=0, step=1)
    submitted = st.form_submit_button("開始生存預測", type="primary", use_container_width=True)

if submitted:
    passenger = dict(pclass=pclass, sex=sex, age=age, sibsp=sibsp, parch=parch, fare=fare, embarked=embarked)
    p = predict_survival(model, passenger)
    st.session_state["prediction"] = (passenger, p)

if "prediction" in st.session_state:
    passenger, p = st.session_state["prediction"]
    st.subheader("3. 預測結果")
    if p >= 0.5:
        st.success("模型預測：生存")
    else:
        st.warning("模型預測：未生存")
    a, b = st.columns(2)
    a.metric("生存機率（模型估計）", f"{p:.1%}")
    b.metric("未生存機率（模型估計）", f"{1-p:.1%}")
    st.progress(p)
    st.caption(f"本次輸入：{SEX[passenger['sex']]}、{passenger['age']:g} 歲、{PCLASS[passenger['pclass']]}、票價 £{passenger['fare']:g}、兄弟姊妹／配偶 {passenger['sibsp']} 人、父母／子女 {passenger['parch']} 人、{PORT[passenger['embarked']]}。")
    st.caption("分類門檻：50%。機率為模型估計值，未經獨立校準；不代表個人歷史命運或真實安全風險。")

st.divider()
st.caption("資料來源：Seaborn Titanic dataset（歷史乘客樣本，非全船完整名冊）。本專案僅供資料分析與機器學習教學使用。")
