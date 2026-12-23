# Lab 4 Speculative Decoding：完成指南

這份指南只整理做法、相關函式庫與思考方向，不直接提供測試程式或完整解答。請只在 notebook 標記的
`YOUR CODE STARTS HERE` 與 `YOUR CODE ENDS HERE` 之間修改。

## 一、環境與核心概念

### 相關套件

- `torch` / `torch.cuda`：Tensor、CUDA 設備、同步、benchmark、CUDA graph。
- `torch.profiler`：取得 wall time、GPU busy time、kernel launches 與最耗時 kernel。
- `torch.compile`：編譯 decoder；本實驗只編譯 `model.model`，不編譯大型 LM head。
- `transformers.AutoModelForCausalLM`：載入 draft/target 模型。
- `transformers.StaticCache`：預先配置固定長度的 KV cache。
- `datasets.load_dataset`：載入 MT-Bench、HumanEval、GSM8K。
- `matplotlib.pyplot`：繪製 roofline plot 和實驗圖表。

本 lab 使用的核心模型與流程：

- Draft：Qwen2.5-0.5B，負責快速提出候選 token。
- Target：Qwen2.5-3B，負責一次驗證多個候選。
- 靜態 KV cache：固定 shape 與記憶體位置，供 CUDA graph 使用。
- Greedy decoding：只接受 target 在該位置的最可能 token。
- Lossless 的意義：理論上產出 target 的 greedy 選擇；FP16、多候選一次 forward 的數值 rounding 可能造成近似 tie，但測試允許 logit 差距小於 `1.0` 的情況。

Notebook 中會經常用到：

- `forward(model, cache, ids, start, keep=1, mask=None, pos=None)`
- `eager_step(model, cache, ids, start, keep=1)`
- `set_cache_len(cache, n)`
- `new_cache(model, max_len, batch=1)`
- `eager_step(...)`：普通 eager forward 後取 `argmax`
- `timed(...)`、`bench_ms(...)`、`measure_rate(...)`：測量時間與 throughput

每次 forward 前要確認：

1. `ids` 放的是「新輸入」而不是已驗證完畢的完整序列。
2. `start` 是這次輸入要寫入 cache 的起始 slot。
3. `keep=1` 或其他值是否符合需要的 logits 長度。
4. batch、context、mask、position ids 是否仍具有固定 shape。

---

## Part 1：Roofline 與 decoding 成本（15 分）

### 1.1 Know your GPU

**Implement**

- 設定：
  - `SPEC_BANDWIDTH_GBPS`：GPU datasheet 的 peak DRAM bandwidth。
  - `SPEC_FP16_TFLOPS`：GPU datasheet 的 dense FP16 tensor-core throughput，不是 sparse 值。
- 實作：
  - `measure_bandwidth()`：把 copy 時間轉成 GB/s。
  - `measure_fp16_tflops()`：把 FP16 matmul 時間轉成 TFLOP/s。

計算方向：

- D2D copy 的總流量是讀取加寫入：$2n_{\text{bytes}}$。
- FP16 matmul 的 FLOPs 是 $2n^3$。
- 毫秒轉秒時要除以 `1000`；bytes 轉 GB 要除以 $10^9$，TFLOPs 要除以 $10^{12}$。
- `test_measure()` 會檢查實測值不應遠低於 datasheet，也不應超過 datasheet。

相關 notebook API：

- `bench_ms(fn, iters=20)`：回傳平均毫秒。
- `nvidia-smi`/`watch_gpu()`：取得 SM clock、power、clock limit 原因。
- `matplotlib`：繪製 datasheet 與 measured roofline。

**Report Question 1.1**

分成兩個輸出表或兩段：

1. Datasheet bandwidth、measured bandwidth、實測比例。
2. Datasheet FP16 dense throughput、measured throughput、實測比例。
3. 從 `watch_gpu()` 報告實際 SM clock、最大 SM clock，以及 `clock limited by` 原因。

每個數字都要來自自己的 notebook output。

### 1.2 KV cache 與 intensity

**Implement**

- `kv_bytes_per_token(config, p=2)`
- `decode_intensity(W, kv_bytes, B, T, C, p=2)`

公式：

$$
\text{KV per token}
=2LH_{\text{kv}}d_{\text{head}}p
$$

其中：

- `L = config.num_hidden_layers`
- `H_kv = config.num_key_value_heads`
- `d_head = config.hidden_size // config.num_attention_heads`
- `p = 2`

一次 forward 的公式：

$$
\text{FLOPs}=2WBT
$$

$$
\text{Bytes}=Wp+2LBCH_{\text{kv}}d_{\text{head}}p
$$

$$
I=\text{FLOPs}/\text{Bytes}
$$

思考重點：

- `T` 不出現在 KV bytes：同一 batch/sequence 的所有新 token 共用讀取到的 cache。
- Batch 只讓 KV bytes 和 FLOPs 都線性成長，但 weights 部分只讀一次。
- Test 已定義兩個公式的明確數值，先跑 test 再畫圖。

**驗證方式**

- Draft `kv_bytes_per_token(draft.config)` 應得到 12288 bytes。
- Target 應得到 36864 bytes。
- 再跑 `test_decode_intensity()`。

### 1.3 Ridge point

**Implement**

- 找一個 batch size `B`，使 target 在 `C=MAX_LEN`、`T=1` 時的 intensity 接近
  `I_star = FP16_TFLOPS * 1e3 / BANDWIDTH_GBPS`。
- 可先解析公式再小範圍試幾個整數，目標是約 10% 誤差內。

關鍵觀察：

- `W*p` 是整個 batch 共用的 weight read。
- `KV bytes` 正比於 `B*C`。
- 增大 `B` 時，FLOPs 與 weight/KV traffic 的比例會變化，因此 intensity 上升。

**Report Question 1.3**

報告：

1. 選出的 `B`。
2. 包含 `B=1` 與選定 `B` 兩個點的 roofline plot。
3. 一句話解釋：larger batch 為何提高 intensity。

建議核心句：weight 只讀一次，但更大的 batch 讓同一 pass 完成更多個線性運算，因此 FLOPs 相對於 bytes 增加。

---

## Part 2：Speculative Decoding（25 分）

### 核心資料流

每一 round：

1. Draft 逐個產生 $\gamma$ 個候選；Draft cache 和 Target cache 分開維護。
2. Target 用一個 verification pass 處理最後一個已知 token 加上 $\gamma$ 個 draft token。
3. 從 verification logits 找第一個不符合 target choice 的位置。
4. 接受該位置之前的 matching prefix，再加上 target 自己在該位置的 token。
5. Compaction 讓 cache 保持連續、序列繼續生成。

### 2.1 Greedy speculative decoding

**Implement**

- 完成 `spec_decode(ids, gamma=4, n=N)`。
- 每 round 需要做的事情：
  - 從 Draft cache 產生候選。
  - 用 Target cache 一次驗證。
  - 找出 matching prefix 的長度 `a`。
  - 將接受的 token、target 的額外 token 接到序列。
  - 更新 Draft/Target cache 長度與輸出。
  - 遇到 EOS 要立即停止。

相關 PyTorch API：

- `torch.argmax(...)`
- `torch.equal(...)`
- `torch.cat(...)`
- `torch.tensor.tolist()`，僅在邏輯需要時回 CPU。
- `cut_at_eos(...)`：測試前會用來處理 EOS。

思考方向：

- Draft 和 Target 的 cache 不能共用。
- 一個 round 不一定接受所有 $\gamma$ 個候選。
- `a + 1` 是 target 最多可一次產出的 token數。
- Target verification 的 logits 位置要對齊：它是依照當下 prefix 預測下一個 token。
- 每次接受後，要把 cache 中的 accepted prefix compact 到正確位置。

`test_spec_decode()` 對每個 dataset 做：

- 將 prompt 加上實際 output，一次送入 target。
- 檢查每個位置的 output 是否接近 target 的 top logit。
- 允許 1.0 以內的 near-tie，因為批次 forward 和逐 token FP16 forward可能有 rounding 差異。

**Report Question 2.1**

用一兩句話解釋：雖然演算法是 greedy，但一次 scoring 多個位置與逐 token scoring 的 FP16 rounding可能翻轉 near-tie；測試因此允許 top logit 差距小於 `1.0`。

### 2.2 Predicted vs. measured speedup

**Implement**

- 計算 Draft 相對 Target step 的 cost：

$$
c=\frac{\text{Bytes}_{draft}}{\text{Bytes}_{target}}
$$

- 計算 $\gamma+1$ 個新 token 的 verification 相對 cost：

$$
v_\gamma=\frac{\text{Bytes}_{target,\gamma+1}}
{\text{Bytes}_{target,1}}
$$

- 計算 predicted speedup：

$$
\text{speedup}_{pred}=
\frac{\tau}{\gamma c+v_\gamma}
$$

- 測量每個 dataset 的：
  - `tau = 1 + sum(a)/round_count`
  - plain throughput
  - speculative throughput
  - measured speedup

**Report Question 2.2**

用三個 dataset 建立一張表，欄位至少包含：

- $\tau$
- measured speedup
- predicted speedup

再回答：

- 哪個 dataset 的 $\tau$最高、最低，以及可能原因。
- measured speedup 是否高於或低於 prediction。
- 預測較高時，下一步可用 profiler 和 CUDA graph 解釋。

一般思考方向：可預測度高的文本會讓 draft 更常猜中，故 $\tau$較高；但本 lab 最終結論仍必須以自己的測量為準。

---

## Part 3：CUDA Graph 與 `torch.compile`（35 分）

### 3.1 Profiling：找出 overhead

此處沒有需要實作的內容，重點是用 `torch.profiler.profile` 解讀。

收集四個量：

- Wall-clock time：CPU 到整個呼叫結束的時間。
- GPU busy time：kernel 真正執行的時間。
- GPU/wall ratio：越接近 `1`，越少 GPU 等 CPU launch。
- kernel launches per generated token：每產生一個 token 的平均 launch 次數。

**測量 Draft cost `c`**

比較三個比率：

- parameter ratio：$W_{draft}/W_{target}$。
- layer ratio：$24/36$ 或實際 `num_hidden_layers` 比率。
- measured `c`：Draft step time / Target step time。

思考方向：

- 每個 decoder layer 都會 launch 很多小 kernel。
- Small kernel repeated launch 會讓 CPU launch overhead 變重要。
- 同層數型模型的參考點應接近 layer ratio；但實際硬體也受 kernel launch overhead影響。

**Report Question 3.1**

至少列出：

- 64 tokens 的 wall time。
- GPU busy time。
- wall/busy 或 busy/wall ratio。
- kernel launches per generated token。
- measured `c`、parameter ratio、layer ratio。

結論要回答：若目標是讓 Draft 更快，減少參數或減少 layer 哪個通常更直接。Hint：EAGLE 類 draft 常用單 layer，因為 CPU launch 次數與 layer數高度相關。

### 3.2 CUDA Graph

**Implement `GraphStep`**

GraphStep 的用途：

- 只服務固定 `n_new` 的 forward。
- `ids`、cache、start、mask、position ids 都讀取固定地址或固定 shape 緩衝區。
- Warmup 不能在 capture 中執行。
- Capture 時記錄所有 kernel launch。
- Replay 時只複製新的 input 到 static buffer，再 replay graph。

相關 PyTorch API：

- `torch.cuda.graph(...)`
- `torch.cuda.Stream()`：warmup on a side stream。
- `torch.cuda.synchronize()`
- `tensor.copy_(...)`
- `set_cache_len(...)`

實作時分成兩部分：

1. `__init__()`：
   - 建立 static input buffers 和 mask/pos（若需要）。
   - Side stream warmup。
   - Capture forward graph。
2. `__call__(ids, start)`：
   - Warm-up 已完成後，複製 `ids`、`start` 等資料到 static buffer。
   - Replay graph。
   - 回傳 logits/argmax。

圖形捕捉期間不能有：

- 新的 tensor allocation。
- Python 分支依賴於動態值。
- 動態 cache 地址或 cache 大小變更。
- 一般的 lazy initialization。

**Report Question 3.2**

列出 `measure('no compile')` 的 target/draft step time 和 verify 5 tokens time，再回答：

- target 或 draft 哪個使用 CUDA graph 後節省比例較大。
- 結合 3.1 的 kernel launch 結論解釋原因。

### 3.3 `torch.compile`

**Implement**

- 完成 `compile_model(model)`：
  - 對 `model.model` 呼叫 `.compile()`。
  - 不編譯 LM head。
- Notebook 另會把模型 attention implementation 設成 `gqa`。

相關 API：

- `module.compile()`
- `torch._dynamo.config.recompile_limit`
- custom `gqa_attention()`：讓每個 KV head 只讀一次，再服務多個共享 query heads。

思考重點：

- `torch.compile` 主要 fuse small element-wise kernels，減少 GPU kernel count 和記憶體 traffic。
- CUDA graph 主要消除 CPU kernel launch overhead。
- 兩者不是互相取代：可以在 graph capture 中記錄 compiled kernels。
- Attention 必須固定靜態 shape；實驗中會讀到所有 `MAX_LEN` slots，包含未使用位置。

**Report Question 3.3**

建立表格：

- normal / graph × compile on/off。
- target step time。
- draft step time。
- verify 5 tokens time。
- compile time。

回答：

1. target 最快的組合。
2. draft 最快的組合。
3. CUDA graph removes CPU launch overhead；compile removes/fuses GPU small kernels。

### 3.4 Speculative decoding with CUDA graphs

**Implement**

- 完成 `spec_graph(ids, gamma=4, n=N)`。
- 演算法與 `spec_decode()` 相同，但 draft/target forward 全部換成 graph replay。
- Notebook 已建立：
  - Draft graph：`n_new=1` 和 `n_new=2`。
  - Verification graph：`gamma+1` 固定 tokens。

思考重點：

- Draft 是 memory-bound：一次產生兩個連續 draft token的成本接近一步。
- Graph replay 需要固定 memory address；每 round 結束時只更新 cache counter 與 static input。
- 不要隨意呼叫會動態配置 Tensor或改變 shape 的 eager helper。

**Report Question 3.4**

建立 plain/speculative γ=2/4 的三 dataset table。

計算近似驗證：

$$
\text{predicted speedup}
=\frac{\tau}{\gamma c+v_\gamma}
$$

比較：

- 使用 `c`、`v_4` 與自己的 $\tau$。
- 判斷它是否比 Part 2 更接近 graph-measured speedup。
- 此實驗以 plain+CUDA graph 作 baseline，而不是 Part 2 的 eager plain，因為要隔離 algorithm gain 與 CUDA graph acceleration。

---

## Part 4：Tree vs. Batch（25 分）

### 4.1 Extra tokens 到 ridge point

**Implement**

- 完成 `tokens_to_ridge(C, vary)`：
  - `vary='T'`：`B=1`，增加每序列新 token `T`。
  - `vary='B'`：`T=1`，增加 batch size `B`。
- 從 `T=1` 或 `B=1` 開始找最小值，使 intensity $\ge I^*$。
- 超過上限 `LIMIT=4096` 時可回傳 `None`。

計算時重複使用：

```python
decode_intensity(W, kv_bytes, B, T, C)
```

**Report Question 4.1**

列出 context `C = MAX_LEN, 1024, 2048, 4096, 16384` 的 T/B table。

思考方向：

- $T$增加只增加 FLOPs，不增加單序列的 KV cache read；extra tokens 很接近 free。
- $B$增加同時增加每個序列的 KV cache read；batch變長後仍需讀更多獨立 cache。
- 因此，長 context 下 extra sequences 不一定 free，extra token on one sequence 仍可被 weight read/KV cache share。

### 4.2 Tree speculative decoding

#### `rerank()`

**Implement**

輸入：

- `score[k]`：目前 level 每個 node 的 cumulative log-probability。
- `child_lp[k, c]`：每個 node 的 top-c child log-probability。
- `child_tok[k, c]`：對應 child token。

需要產生：

- top `k` children 的 cumulative score。
- 每個 child 在目前 level 的 parent index。
- 每個 child 的 token。

思考方向：

- For every possible child：

$$
\text{new score}
=\text{parent cumulative score}
+\text{child log-probability}
$$

- Flatten $k\times c$ 的候選。
- 用穩定排序或 `argsort(descending=True)` 選最高的 `k`。
- Tensor 必須回傳與輸入一致的 shape；測試會檢查 `[11,21]` 等精確順序。
- NumPy 不是主要套件：優先使用 `torch.topk` 或排序。

相關 PyTorch API：

- `torch.topk`
- `torch.argsort(..., descending=True)`
- `torch.gather`
- `reshape` / `flatten`

#### `accept_path()`

**Implement**

從 root 開始沿著 target 最愛的 token 尋找 child：

1. 找 depth=1 中哪個 node 的 `token == best[0]`。
2. 若找到，把該 node 加入 accepted path。
3. 下一步只看這個 node 的 children，matching `best[node]`。
4. 不需要考慮不是 accepted node 子樹的其他 child。
5. 若 depth=1 無匹配，回傳空 path。

資料結構：

- `parents[node]`：node 的 parent。
- `tokens[node]`：node 本身的 token。
- `best[node]`：target choice at node。
- Node 0 是 root，並不在 accepted output 中。

`rerank()` 和 `accept_path()` 不只要實作正確，也要配合 KV compaction：

- Accepted nodes 的 KV 被搬到緊接 root 的 cache slots。
- Draft cache 也需要 compaction。

**Report Question 4.2**

建立 chain γ=4、tree D=4,k=2、tree D=4,k=3 的三 dataset table，至少含：

- $\tau$
- throughput/speed

回答：

1. Tree 是否提高 $\tau$。
2. Higher $\tau$ 是否自動等於 faster，是否因 verification token數不同。
3. 哪個 dataset 最受益於 tree。

思考方向：tree 驗證更多候選，可能提高接受長度，但每次 verification pass也處理 9 或 13 個 nodes；只有當 τ 的提升足以抵消額外 cost，才更快。

### 4.3 Batched speculative decoding

#### `make_batch()`

**Implement**

- 將每個 prompt left-pad 到 batch 最長 prompt 長度。
- 返回：
  - `ids[B,C]`
  - `pad[B]`
- Padding id 為 `tok.pad_token_id`。
- Right side 要以真實 prompt 結尾。

相關 PyTorch API：

- `torch.full`
- `torch.tensor`
- `ids[row, pad[b]:] = prompt`
- `torch.cuda` 直接配置 device。

#### `BatchDecoder.spec()`

有兩個標記區塊：

**Step 1：計算每一 row 的 accepted draft count `a`**

- 找每一 row target verification result `best` 與 draft proposals 的 match prefix。
- finished row 不再 accept。
- 每一 row 可能接受不同數量。
- Target 的額外 next token 需要加到每個 running row。

提示：

- `torch.gather`
- `torch.where`
- `torch.clamp`
- `torch.isin`

**Step 2：更新每一 row 的 length**

- 所有 running row 的 length 會加上 `a+1`。
- Finished row 的 length 不變。
- EOS 或達到最大新 token數時停止。

`BatchDecoder` 的設計重點：

- 每 row 有自己的 `pad_b` 和 `len_b`。
- Attention mask/position ids per row。
- Target/ Draft static cache 分開。
- Cache compaction 和 moved slots 使用 CUDA graph/SlotMover。
- `a_b` 不應假設所有 row 相同。

**Report Question 4.3**

建立 `B=1,4,16` × 三 dataset 的表格，至少有：

- plain throughput（所有 row 合計）
- speculative throughput
- speedup
- $\tau$

回答：

1. Batch grows with speedup increase or decrease。
2. 使用 4.1 的 ridge point 解釋：batch 接近 compute/ridge point後，extra draft cost 不再 free。
3. 報告其中一個 dataset 的實際 τ 與 minimum-row τ（若 notebook 印出），並說明哪個較大。

一般情況下，per-row acceptance 的平均通常比所有行都被最短 acceptance 限制的 estimate 更樂觀；最終仍以 `τ` 和 `τ if all rows took the minimum`輸出為準。

---

## 報告與提交清單

1. 所有 yellow box / `Question` questions依序回答。
2. 每題最多 150 words；table/plot 不計字數。
3. 每個 claim 都要有自己的 notebook table、plot 或數字支援。
4. Notebook 從 top to bottom 執行，儲存所有 outputs。
5. 每個實作 test 在 submitted notebook 中都要印出 `* Test passed.`
6. 報告存為 `report.pdf`；語言可用英文或 Traditional Chinese。
7. Zip 只能包含兩個檔案，不可包含資料夾：

```text
Lab4_<student_id>.zip
├── <student_id>.ipynb
└── report.pdf
```

不要把 `.venv/`、model weights、cache 或其他檔案放進 zip。
