# 植物病蟲害智慧辨識系統

本專案以 DINOv3 ViT Large 影像分類模型，提供釋迦、茶葉、豆科及設施小葉菜的病蟲害辨識。FastAPI 負責非同步辨識任務；Streamlit 提供選擇作物、上傳圖片與查看結果的介面。

原始碼套件版本為 `1.1.0`。本分支已調整 API 的路由對應，目前請以原生 FastAPI 和 Streamlit 一起測試。Docker Hub 的 `rong0130/fruit-dl-api:2.0.1` 是上一次發布的雙架構映像，仍沿用交換前的路由對應。

## API v1 與 v2 的差異

| 比較項目 | v1：多角度合併診斷 | v2：逐張診斷 |
| --- | --- | --- |
| 主要用途 | 同一病徵的不同角度，合併成一份診斷 | 同一作物的多張照片，各自顯示病蟲害結果 |
| 建立與查詢 | `POST /v1/tasks`、`GET /v1/tasks/{task_id}` | `POST /v2/tasks`、`GET /v2/tasks/{task_id}` |
| 輸入 | 上傳同一植株、同一病徵的 1～10 張不同角度照片（JPEG 或 PNG，每張不超過 20 MB） | 上傳同一作物的 1～10 張照片，每張可有不同病徵（JPEG 或 PNG，每張不超過 20 MB） |
| 分數計算 | 將每個類別的多張機率取平均，再取前三名 | 直接使用每張自己的機率，各取前三名 |
| 回應結構 | 一份 `academy_model_result.v1` 診斷物件 | `academy_model_result.v2` 批次物件，`results` 依上傳順序排列 |
| 單張下載或驗證失敗 | 整筆任務回傳 `FAILED` | 只有該張回傳 `FAILED`，其他有效圖片仍可產出結果 |
| FAISS 與耗時 | 一份合併診斷可回傳最多 3 張參考縮圖，並提供 GPU 批次推論及 FAISS 查詢耗時 | 每張可回傳最多 3 張參考縮圖，整批提供 GPU 批次推論及 FAISS 查詢耗時 |

例如，同一病害在兩張圖的分數是 80% 和 60%，v1 用平均 70% 參與候選排序，v2 保留兩張各自的分數。兩版共用後端的批次推論。Streamlit 由側邊欄選擇版本，預設為 v1 多角度合併診斷。

若從上一版更新，原本用 `/v2` 取得合併診斷的呼叫須切換到 `/v1`，原本用 `/v1` 取得逐張診斷的則切到 `/v2`。JSON 的 `schema_version` 代表資料結構，識別碼保持原值。已儲存的任務保留辨識模式，請用重新對應後的路徑查詢。

## 支援作物與類別

四個部署模型均不含 `healthy` 類別。模型分類結果不能取代現場調查或病原鑑定。

| 作物 | API 代碼 | 模型標籤 | 中文名稱 |
| --- | --- | --- | --- |
| 釋迦 | `annona` | `Algal_leaf_spot` | 藻斑病 |
| 釋迦 | `annona` | `Anthracnose` | 炭疽病 |
| 釋迦 | `annona` | `Mealybug` | 粉介殼蟲 |
| 釋迦 | `annona` | `Oligonychus_coffeae` | 葉螨 |
| 釋迦 | `annona` | `Rust` | 銹病 |
| 釋迦 | `annona` | `Sugar_apple_whitefly` | 番荔枝粉蝨 |
| 茶葉 | `tea` | `Agromyzidae` | 潛葉蠅 |
| 茶葉 | `tea` | `Caloptilia_theivora` | 茶細蛾 |
| 茶葉 | `tea` | `Empoasca_onukii` | 小綠葉蟬 |
| 茶葉 | `tea` | `Oligonychus_coffeae` | 葉螨 |
| 茶葉 | `tea` | `Tortrix` | 捲葉蛾 |
| 豆科 | `legume` | `Agromyzidae` | 潛葉蠅 |
| 豆科 | `legume` | `Bemisia_tabaci` | 銀葉粉蝨 |
| 豆科 | `legume` | `Liriomyza_spp` | 斑潛蠅 |
| 豆科 | `legume` | `Rust` | 銹病 |
| 豆科 | `legume` | `Scale_insects` | 介殼蟲 |
| 豆科 | `legume` | `Small_green_leafhopper` | 小綠葉蟬 |
| 豆科 | `legume` | `bean_aphid` | 蚜蟲 |
| 設施小葉菜 | `facility_leafy_greens` | `Aphids` | 蚜蟲 |
| 設施小葉菜 | `facility_leafy_greens` | `Liriomyza_spp` | 斑潛蠅 |
| 設施小葉菜 | `facility_leafy_greens` | `Phaedon_brassicae_Baly` | 十字花科小猿葉蟲 |
| 設施小葉菜 | `facility_leafy_greens` | `Pieris_rapae` | 紋白蝶 |
| 設施小葉菜 | `facility_leafy_greens` | `Striped_flea_beetle` | 黃條葉蚤 |
| 設施小葉菜 | `facility_leafy_greens` | `White_rust` | 白銹病 |

API 以「作物＋模型標籤」查中文名稱、問題類型與學名，避免不同作物的同名標籤互相混用。釋迦的 `Oligonychus_coffeae` 類別合併了神澤氏葉螨與茶葉螨來源，對外僅標示「葉螨／Tetranychidae」；模型標籤本身不能證明所有圖片都是 *O. coffeae*。其他部分標籤也只能支持屬、科或目層級的學名；對照依據見 `docs/scientific_name_sources.md`。

## 系統組成

- **FastAPI**：Bearer Token 驗證、非同步任務、SQLite 任務紀錄及標準化 `result_blocks`。
- **模型管理器**：依作物切換模型，同一時間只持有一個 predictor，以配合 8 GB GPU。
- **Streamlit**：選擇作物、上傳 1～10 張 JPEG／PNG 圖片（每張不超過 20 MB）、輪詢任務及顯示結果。
- **Docker image**：只封裝 FastAPI 與四組推論模型；Streamlit 在 image 外執行。

## 模型檔案

從原始碼啟動 API 或建置 Docker image 前，以下每個目錄都必須有 `best_model.pth` 與 `classes.json`：

```text
runs/
├── annona/20261102-175010_batch8-lr2e-5/
├── tea/20261102-205448_batch8-lr2e-5/
├── legume/20261102-231927_batch8-lr2e-5/
└── facility_leafy_greens/20261103-202056_batch8-lr2e-5/
```

GitHub 不包含模型權重、資料集或執行中的 SQLite 資料庫。依本專案 Dockerfile 建置的 image 會包含上述四組推論模型。

## 開發環境

- Python 3.10 以上；本機 `.python-version` 指定 3.12。
- `uv` 套件管理器。
- NVIDIA GPU 建議用於模型推論及訓練；目前 Docker 設定使用 NVIDIA CUDA 與 `--gpus all`。
- 本機 API、圖片伺服器及 Streamlit 分別使用 8000、9000、8501 port。

在 VS Code PowerShell 終端機進入專案後：

```powershell
# 安裝鎖定的專案依賴
uv sync

# 從可提交的範例建立本機訓練設定
Copy-Item .\config.yaml.example .\config.yaml
```

## 資料集準備與分割

沿用原專案「先依類別整理照片，再分割為訓練、驗證、測試集」的流程。四種作物須各自準備資料夾，**類別資料夾名稱必須使用上表的模型標籤**，不要以中文資料夾名稱直接訓練。例如茶葉資料：

```text
disease/
└── tea/
    ├── Agromyzidae/
    ├── Caloptilia_theivora/
    ├── Empoasca_onukii/
    ├── Oligonychus_coffeae/
    └── Tortrix/
```

釋迦、豆科及設施小葉菜分別放在 `disease/annona/`、`disease/legume/`、`disease/facility_leafy_greens/`，並依上表建立各自的類別資料夾。目前部署的四個模型均不含 `healthy`，因此重現這四組模型時不要將 `healthy` 放進來源資料。

`split_dataset.py` 會讀取 `config.yaml` 的分割比例；目前範例設定為訓練 70%、驗證 15%、測試 15%。以下使用 `--copy` 保留原始照片。請在專案根目錄執行，每次使用新的目標目錄，避免混入舊資料：

```powershell
# 分割釋迦資料
uv run python .\split_dataset.py --source-dir .\disease\annona --target-dir .\datasets\annona\v1 --copy

# 分割茶葉資料
uv run python .\split_dataset.py --source-dir .\disease\tea --target-dir .\datasets\tea\v1 --copy

# 分割豆科資料
uv run python .\split_dataset.py --source-dir .\disease\legume --target-dir .\datasets\legume\v1 --copy

# 分割設施小葉菜資料
uv run python .\split_dataset.py --source-dir .\disease\facility_leafy_greens --target-dir .\datasets\facility_leafy_greens\v1 --copy
```

每個分割後的資料集應有相同的類別目錄：

```text
datasets/tea/v1/
├── train/
│   ├── Agromyzidae/
│   ├── Caloptilia_theivora/
│   ├── Empoasca_onukii/
│   ├── Oligonychus_coffeae/
│   └── Tortrix/
├── val/
│   └── 與 train 相同的類別目錄
└── test/
    └── 與 train 相同的類別目錄
```

分割後可先檢查各資料集。每個類別在 `train`、`val`、`test` 都應有足夠圖片；照片太少時，分割或後續訓練可能失敗。

```powershell
# 檢查釋迦資料集
uv run python .\check_data.py --data-dir .\datasets\annona\v1

# 檢查茶葉資料集
uv run python .\check_data.py --data-dir .\datasets\tea\v1

# 檢查豆科資料集
uv run python .\check_data.py --data-dir .\datasets\legume\v1

# 檢查設施小葉菜資料集
uv run python .\check_data.py --data-dir .\datasets\facility_leafy_greens\v1
```

## 版本化訓練

訓練前確認專案根目錄已有由 `config.yaml.example` 複製而來的 `config.yaml`。範例設定的批次大小為 8、學習率為 `0.00002`。`train_versioned.py` 預設使用 CUDA；若明確要使用 CPU，才加入 `--device cpu`。

四種作物分開執行訓練：

```powershell
# 訓練釋迦模型
uv run python .\train_versioned.py --plant annona --data-dir .\datasets\annona\v1 --run-name batch8-lr2e-5 --config .\config.yaml

# 訓練茶葉模型
uv run python .\train_versioned.py --plant tea --data-dir .\datasets\tea\v1 --run-name batch8-lr2e-5 --config .\config.yaml

# 訓練豆科模型
uv run python .\train_versioned.py --plant legume --data-dir .\datasets\legume\v1 --run-name batch8-lr2e-5 --config .\config.yaml

# 訓練設施小葉菜模型
uv run python .\train_versioned.py --plant facility_leafy_greens --data-dir .\datasets\facility_leafy_greens\v1 --run-name batch8-lr2e-5 --config .\config.yaml
```

每次訓練會建立新的 `runs/<作物>/<時間>_<run-name>/`，不覆蓋舊 run。輸出包含 `best_model.pth`、`classes.json`、逐 epoch 的 `metrics.csv`，以及 `evaluation/` 中的訓練／驗證 loss 曲線、驗證集和獨立測試集報告。訓練期間只使用驗證集選出最佳模型；訓練結束後才用同一份 `best_model.pth` 各評估一次 val 和 test。test 成績不參與選模。

`config.yaml` 的 `dataset.resample` 預設啟用每類固定 **300 次／epoch** 的取樣。原圖多於 300 張時，每個 epoch 無放回抽取 300 張；不足時，每張原圖先取一次，再有放回抽樣補足。抽樣索引每個 epoch 重新產生，重複取到的原圖會各自套用隨機資料增強；不會複製圖片檔案。只有 `train/` 使用此設定，`val/` 和 `test/` 維持原有圖片。訓練取樣次數可能高於原圖張數，因此訓練時間也可能增加。

若單次訓練要改用其他張數，在主要訓練入口加入 `--samples-per-class N`，例如 `--samples-per-class 150`。這個參數會覆蓋設定檔的重採樣方式與目標，啟用每類固定張數；省略時使用 `config.yaml`。實際設定寫入 run 的 `effective_config.yaml`，每個 epoch 的取樣總數記錄在 `summary.json`。

訓練期間以驗證集 **Macro Avg Recall**（各類別 recall 的簡單平均）選出 `best_model.pth`。報表同時保留整體 Accuracy、各類 precision／recall／F1／support、Weighted Avg、Loss 與混淆矩陣；Weighted Avg 僅供參考。

新訓練的 run 會自動產生 `evaluation/validation_report.txt`、`confusion_matrix.png`、`val_summary.json`、`test_report.txt`、`test_summary.json`、`test_confusion_matrix.png` 與 `loss_curve.png`。曲線讀取 `metrics.csv`，標示最佳 checkpoint 的 epoch，呈現完整訓練過程。報告包含主要 Macro Avg Recall、checkpoint／epoch、Loss、Accuracy，以及完整 classification report（含 Accuracy、Macro Avg、Weighted Avg）。缺少某類 test 圖片時，主要 Macro Avg Recall 標為 N/A；單類 support 少於 20 張時會附低樣本數提示。每個作物仍使用各自的 train／val／test 目錄與模型，不合併圖片。

新訓練的 run **不會自動成為 API 使用的模型**。若要更新部署模型，須先確認 `classes.json` 的類別與順序，並更新 `api/model_registry.py` 中對應的 run 路徑，再重新建置 Docker image。

## API 相似參考照片（FAISS）

API 一次批次推論上傳的圖片，並用同一次模型運算取得的特徵查詢 FAISS。v1 在有明確合併診斷時，以對首要病徵分數最高的上傳照片查詢一組參考縮圖。v2 為每張有明確診斷的照片查詢最多三張同作物、同病徵的參考縮圖。

兩版都會排除與本次任務任一上傳照片內容相同的索引原圖，即使檔名不同也會排除。符合條件的參考照少於三張時，會顯示實際找到的張數。

索引只收錄同作物 `train/` 裡的原圖。先安裝 FAISS 依賴，再用目前 API 的模型建立索引：

```powershell
uv sync --locked --extra demo
uv run --extra demo python .\build_faiss_demo.py --plant all
```

可將 `all` 改成單一作物。更換模型權重或參考照片後，請為對應作物重建索引。API 會用模型權重雜湊核對索引。若索引、資料或 FAISS 套件無法使用，該張診斷仍會回傳，參考照片狀態為 `UNAVAILABLE`。

API 讀取 `FRUIT_FAISS_INDEX_ROOT`（預設 `runtime/faiss`）和 `FRUIT_FAISS_DATA_ROOT`（預設 `datasets`）。後者需保留 `<作物>/v1/train/<類別>/<圖片>` 結構。API 只使用 manifest 的相對圖片路徑，因此可直接沿用同版模型與圖片建立的 Windows 索引，不必在容器內改 manifest 的 `data_dir`。

在 Docker 中用唯讀掛載提供參考資料，SQLite 任務 volume 則照原設定保留：

```bash
# 加入現有 docker run 指令的選項，放在映像名稱前
--mount "type=bind,source=$PWD/runtime/faiss,target=/app/reference/faiss,readonly"
--mount "type=bind,source=$PWD/datasets,target=/app/reference/datasets,readonly"
-e FRUIT_FAISS_INDEX_ROOT=/app/reference/faiss
-e FRUIT_FAISS_DATA_ROOT=/app/reference/datasets
```

正式環境只應掛載有權對外展示的參考圖片。合作平台後端可用同一組 Bearer Token 取得 JPEG 縮圖。API 的 `image_url` 是相對於 API 網域的路徑，連結在原任務保存期間內有效。Streamlit 由伺服器端取得縮圖，再把圖片顯示在瀏覽器。

## 本機啟動 FastAPI 與 Streamlit

以下三個程序請分別放在三個 PowerShell 終端機，並保持終端機開啟。執行前請確認四組模型檔案已放在上述 `runs/` 路徑。

**終端機 1：FastAPI**

```powershell
# 設定本機測試用 Token；其他終端機須使用相同值
$env:ACADEMY_API_TOKEN = "<自行設定的測試 Token>"

# 只啟動一個 worker，避免重複載入大型模型
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

**終端機 2：圖片伺服器**

```powershell
# 建立圖片暫存目錄
New-Item -ItemType Directory -Force ".\runtime\streamlit_uploads" | Out-Null

# 提供 Streamlit 上傳圖片，供本機 FastAPI 下載
uv run python -m http.server 9000 --bind 127.0.0.1 --directory ".\runtime\streamlit_uploads"
```

**終端機 3：Streamlit**

```powershell
# 與 FastAPI 使用相同的 Token
$env:ACADEMY_API_TOKEN = "<與終端機 1 相同的測試 Token>"

# 指定本機 API 與圖片伺服器
$env:FRUIT_API_BASE_URL = "http://127.0.0.1:8000"
$env:STREAMLIT_IMAGE_BASE_URL = "http://127.0.0.1:9000"

# 啟動前端
uv run --extra demo streamlit run .\app_api.py
```

開啟 `http://127.0.0.1:8501`，選擇作物並上傳相同作物的 1～10 張圖片。

## 使用 Docker image 與本機 Streamlit

Docker image 只提供 API。使用這份原始碼與上述四組模型檔案在專案根目錄建置 image：

```powershell
docker build -t fruit-dl-api:2.0.1 .
```

也可以執行 `docker pull rong0130/fruit-dl-api:2.0.1`，Docker 會選擇符合主機架構的版本。下方使用 Docker Hub 的映像；若要測試本機剛建置的映像，請改用 `fruit-dl-api:2.0.1`。目前的 `docker-compose.yml` 仍指定舊標籤及 AMD64，GB10 請使用 `docker run` 明確選擇新版映像。

在執行 `docker run` 的目錄建立 `.env`，至少包含一行：

```text
ACADEMY_API_TOKEN=<自行設定的 Token>
```

請勿提交或公開 `.env`。在 PowerShell 執行：

```powershell
# 啟動 API；SQLite 資料保存於 Docker volume
docker run -d --name fruit-dl-api --restart unless-stopped --gpus all --env-file ".\.env" -p 127.0.0.1:8000:8000 -v fruit-dl-runtime:/app/runtime rong0130/fruit-dl-api:2.0.1

# 查看容器狀態
docker ps --filter "name=fruit-dl-api"
```

此範例假設 8000 port 尚未被其他 API 佔用，且沒有同名 container。若已啟動舊版 `fruit-dl-api` 容器，重新建置或拉取 image 後須停止並移除舊容器，再執行上述 `docker run`；`fruit-dl-runtime` volume 仍保存 SQLite 資料。

本版 Streamlit 需搭配同一版原始碼建置的 API 映像。若要顯示相似照片，請把索引與參考照片掛載到 API 容器。只執行 Streamlit 的主機不必準備模型權重、資料集或 FAISS 索引。

若 Streamlit 和圖片伺服器在 Windows 主機上執行，圖片伺服器改用以下指令，讓 Docker 容器能下載圖片：

```powershell
# 在專案目錄建立上傳圖片目錄
New-Item -ItemType Directory -Force ".\runtime\streamlit_uploads" | Out-Null

# 讓容器可經由主機網址連接 9000 port
uv run python -m http.server 9000 --bind 0.0.0.0 --directory ".\runtime\streamlit_uploads"
```

啟動 Streamlit 前，設定：

```powershell
# Token 必須與 Docker 容器 .env 中的 ACADEMY_API_TOKEN 相同
$env:ACADEMY_API_TOKEN = "<與 Docker 容器相同的 Token>"

# Streamlit 從 Windows 主機連到 API
$env:FRUIT_API_BASE_URL = "http://127.0.0.1:8000"

# FastAPI 從 Docker 容器連回主機上的圖片伺服器
$env:STREAMLIT_IMAGE_BASE_URL = "http://host.docker.internal:9000"

# 啟動 Streamlit
uv run --extra demo streamlit run .\app_api.py
```

## API 使用方式

所有端點都需要 Bearer Token。`/v1` 和 `/v2` 使用相同的請求格式。

| Method | Path | 用途 |
| --- | --- | --- |
| `GET` | `/v1/health`、`/v2/health` | 檢查模型及背景 Worker 是否可服務 |
| `POST` | `/v1/tasks`、`/v2/tasks` | 建立非同步辨識任務 |
| `GET` | `/v1/tasks/{task_id}`、`/v2/tasks/{task_id}` | 用建立任務時的模式查詢狀態、進度或結果 |

`task.plant` 可填 `annona`、`tea`、`legume`、`facility_leafy_greens`；省略時預設為 `annona`。請求可包含 1～10 張 JPEG 或 PNG 圖片的可下載 URL。`expires_at` 必須包含時區。每張檔案預設最多 20 MB（20,971,520 位元組），同時仍受單張 2,500 萬像素限制。

兩版 POST 接受選填的 `confidence_threshold`（0～100 的整數）。它只套用於本次任務，低於該門檻時回傳補拍建議並略過 FAISS。省略或傳 `null` 時沿用 API 的 `MIN_DIAGNOSIS_CONFIDENCE`（未設定時為 50%）。Streamlit 會帶入送出時的滑桿值，調整後須重新辨識。

請求結構範例：

```json
{
  "platform_task_id": "example-tea-001",
  "task": {
    "academy_type": "plant_diagnosis",
    "plant": "tea"
  },
  "images": [
    {
      "image_url": "https://example.org/example.jpg",
      "expires_at": "2026-12-31T23:59:59+08:00",
      "mime_type": "image/jpeg"
    }
  ]
}
```

POST 回傳 `task_id` 和 `PENDING`。接著以 GET 查詢，直到狀態為 `SUCCEEDED` 或 `FAILED`。`PROCESSING` 時可能附帶 `progress`；成功時有 `result`，失敗時有 `error`。成功結果包含標準化的 `result_blocks`。

HTTP 錯誤使用 `{"code": "...", "message": "..."}` 格式，例如認證失敗的 `401 UNAUTHORIZED`、請求驗證失敗的 `400 VALIDATION_ERROR`、模型不可用的 `503 MODEL_UNAVAILABLE`，以及未預期錯誤的 `500 INTERNAL_ERROR`。


## API v2 逐張辨識

- `GET /v2/health` 使用相同的服務就緒檢查。
- `POST /v2/tasks` 一批可提交同作物的 1～10 張圖片。
- `GET /v2/tasks/{task_id}` 保留 `task_id`、`status` 和處理中的 `progress`。完成後的 `result` 包含 `schema_version: academy_model_result.v2`、`plant`、`results` 和 `timings`。
- `results` 依原上傳順序排列，`image_index` 從 1 開始。每筆有獨立的 `status`。成功時回傳 `diagnosis`、`similar_images` 和 `similarity_status`；單張圖片下載或驗證失敗時只回傳該張的 `error`。整批的 `SUCCEEDED` 代表已完成處理，仍應檢查各張的狀態。
- `similarity_status` 為 `SUCCEEDED`、低信心時的 `SKIPPED` 或參考資料異常時的 `UNAVAILABLE`。每個相似照片項目含 `filename`、餘弦相似度 `similarity` 和 `image_url`。對 `image_url` 發送同樣經過 Bearer Token 驗證的 GET 即可取得 JPEG 縮圖。
- `timings.model_inference_seconds` 是 API 端批次推論秒數，`timings.faiss_seconds` 是整批參考照片查詢秒數，未執行為 `null`。Demo 頁尾的模型耗時另計入按下按鈕到取得回應的等待時間。
- 同一 `platform_task_id` 以相同模式重送仍會取得原有任務。若要改用另一種模式，請使用新的平台任務編號，否則回傳 `TASK_VERSION_CONFLICT`。

## API v1 多角度合併辨識

`POST /v1/tasks` 提交同一植株、同一病徵的多角度照片。後端先批次推論，再按病害類別取平均。查詢 `GET /v1/tasks/{task_id}` 時，成功會回傳一份 `academy_model_result.v1` 診斷，含 `model`、`summary`、`result_blocks`、`need_more_info` 和 `raw_output`。

診斷也回傳 `similar_images`、`similarity_status` 與 `timings`。執行相似查詢時，`reference_image_index` 表示採用第幾張上傳圖編號（從 1 開始）。縮圖由 `GET /v1/tasks/{task_id}/references/{rank}` 提供，需相同的 Bearer Token。低信心或索引不可用時，合併診斷仍可查看。

## 測試

```powershell
# 執行專案測試
uv run pytest -q
```
