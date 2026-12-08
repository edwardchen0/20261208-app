# 🚢 Titanic 鐵達尼號生存預測系統

使用 Seaborn Titanic、Scikit-learn 邏輯斯迴歸與 Streamlit 的教學專案。

## 專案結構

- `app.py`：繁體中文 Streamlit 儀表板、模型評估、預測表單。
- `model.py`：資料讀取、清理、特徵轉換、訓練及預測。
- `requirements.txt`：Python 相依套件。
- `tests/test_model.py`：不需要網路的模型單元測試。

## 本機執行（建議 Python 3.11 或 3.12）

```bash
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux：

```bash
source .venv/bin/activate
```

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

瀏覽器開啟 http://localhost:8501 。首次讀取 `sns.load_dataset('titanic')` 需要連線至 Seaborn 的 GitHub 資料來源；Seaborn 會快取資料。若讀取失敗，介面將提示原因。

## Streamlit Community Cloud 部署

1. 建立 GitHub repository，將本目錄內檔案上傳到 repo 根目錄。
2. 到 https://share.streamlit.io/ 登入並建立 App。
3. 選擇該 repository 與實際分支（例如 `main`）。
4. Main file path 填寫 `app.py`；如需選擇 Python 版本，可使用仍受平台支援的 3.11 或 3.12。
5. 按 Deploy。平台會讀取 `requirements.txt` 安裝依賴。

官方文件：https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## 資料與模型

- 特徵：pclass、sex、age、sibsp、parch、fare、embarked；目標：survived。
- 保留未知值供 Pipeline 處理：數值用中位數補值及標準化，類別用眾數補值及 One-Hot Encoding。
- 80/20 分層切分，random_state=42，前處理只在訓練集擬合。
- Logistic Regression，50% 分類門檻；測試集顯示 accuracy、ROC-AUC。
- 視覺化使用清理後、尚未補值的已知欄位，避免補值改變歷史分布。
- 不是全船完整乘客名冊；模型機率未經獨立校準，不可用於真實安全決策。

## 測試

```bash
python -m unittest discover -s tests -v
```

單元測試使用人工小型資料，涵蓋清理、模型擬合及預測；不需下載 Titanic 資料。完整介面需安裝 Streamlit 後啟動驗證。
