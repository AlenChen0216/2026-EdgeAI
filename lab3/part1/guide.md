# Part 1｜量測生成時間與 KV cache 大小

這一部分有兩個實驗。第一個固定生成 64 個 token，比較不同 prompt 長度下的生成時間。第二個固定資料型別，觀察四個模型各需要多少空間來保存同樣長度的上下文。把你實際量到的結果填入 [報告模板](../report_template.md)，配分與題意以 [HW.md](../HW.md) 為準。

## 準備環境

從專案根目錄進入已解壓的 lab3。準備至少 16 GB 顯示記憶體、約 25 GB 可用磁碟空間，並確認 Hugging Face 帳號已獲准讀取 Llama-3.2-1B-Instruct、Llama-3.2-3B-Instruct 和 Gemma-2B。

```bash
cd lab3
nvidia-smi
uv sync --locked
source .venv/bin/activate
hf auth login
python check_env.py
```

本機 RTX 5090 使用目前目錄的 PyTorch 2.7.0+cu128。老師的 `check_env.py` 在本機會提示 torch 版本預期為 2.6.0+cu124，最後回報檢查失敗。請逐項確認 Transformers 版本、GPU 型號、float16 matmul 與三個模型的存取權。

完成實作後，在 T4 的 lab3 副本中執行以下命令，使用相同程式碼重跑實驗。同步檔案時略過本機的 `.venv/`。

```bash
cp env/t4/{pyproject.toml,uv.lock} .
uv sync --locked
uv run --locked python check_env.py
```

在 T4 上確認最後一行是 `All checks passed.`。若失敗，依輸出的 CUDA、模型存取權或套件名稱對照 HW 的 Setup 表。後面兩份指南的命令都從 `lab3/` 執行。重開終端機時，記得重新啟用環境。

## 1.1 同一個模型，開關 cache

```bash
python part1/time_generation.py
```

1. 打開產生的 `part1/generation_time.png`。挑最短與最長的 prompt，各記下 cache 開、關時的秒數，再算兩次加速比（關閉時間除以開啟時間）。用這兩組數字描述兩條曲線如何變化。程式量到的是整次生成，包含 prefill 和 decode。
2. 在紙上畫一個三個 token 的 prompt，再生成兩步。每一步圈出需要重新計算的 K、V，分別畫出 cache 開、關的情況。用這張草圖解釋時間差，再想想有哪些張量必須跨步保留，以及這會占用哪一項資源。
3. 為了回答 query 的問題，單獨畫出「目前位置」的一列 attention 分數。左側放產生這一列需要的 query，上方放它會比對的 keys。進到下一步後，哪些舊張量還會出現在新的那一列？

**報告檢查**：放入自己的時間圖，並逐一回答曲線、代價、query 三個問題。

## 1.2–1.3 從 tensor shape 驗證記憶體用量

```bash
python part1/profile_models.py
```

保留終端機輸出及 `part1/kv_cache_size.png`。先完成一個模型的一整列，再用相同方法處理 Llama-3.2-3B、Gemma-2B、SmolLM2-1.7B、Llama-3.2-1B 四列。

| 題目 | 從哪裡讀數字 | 如何檢查自己的推論 |
|---|---|---|
| 1.3a 辨認 attention variant | 從 config 抄下 query heads 與 KV heads，再看 keys 的 shape（batch、KV heads、tokens、head dimension）。 | 對照 HW §1.2 的 MHA、MQA、GQA 定義。讓每一列的理由同時引用 config 和實際 shape。 |
| 1.3b 計算 1024-token cache | 從單層 key tensor 的元素數開始，依序考慮 value、層數和每元素的 bytes。 | 在報告列出數字代入過程，以 bytes 除以 2²⁰ 換算 MiB，再跟腳本印出的 measured MiB 核對。若不符，先查 head 數、head dimension 與單位。 |
| 1.3c 解讀斜率 | 在同一條線上取兩點，算 ΔMiB / Δtokens。對 SmolLM2-1.7B 和 Llama-3.2-1B 各做一次。 | 在 §1.2 公式中固定模型，只令長度增加一個 token。哪些因子決定增量？用兩個模型的 config 算出增量之比，看看能否解釋圖上的約六倍差距。 |

**完成條件**：報告有兩張實驗圖、四個模型的分類依據與理論／實測對照，並回答斜率的單位和意義。接著進入 [Part 2 指南](../part2/guide.md)。
