# Lab 3: KV Cache Compression — Report

- **Name**: 陳佑丞
- **Student ID**: 314552017
- **GPU** (the one you ran the lab on): RTX 5090

> Keep the headings, fill in every answer, and export this file as `report.pdf` (for example from HackMD or VS Code; in HackMD, upload the two plots of Part 1).

---

## Part 1: KV Cache Basics

### Question 1.1 (3 points)

![Generation time with and without the cache](part1/generation_time.png)

1. *(1 point)* How the two curves differ, and why the gap grows with the prompt length:

沒有用 cache 的花費的時間隨著 prompt length 增加， 而有用 cache 的無論 prompt length，花費的時間都幾乎相同。

沒有使用 KV cache 時，每個 decode 都要重新處理前面的 token 。使用 cache 時，模型可以重用先前 tokens 的 K、V，只需計算當前位置的 hidden state 。較長的 prompt 仍需要較久 prefill，而且每一步的 attention 都要讀取更多 K、V，因此總時間仍略微增加。隨著 prompt 變長，cache 省下的重複計算越多，兩條曲線的差距也越大。

2. *(1 point)* What the cache costs:

需要更多的 GPU VRAM 來存每一層中各個 token 的 K、V。

3. *(1 point)* Why the queries of previous tokens are not cached:

因為過去的 token 只能關注在它們之前出現的內容，它們的 Query 早在先前的生成步驟中就已經完成各自的 Attention 計算並向後傳遞了，不會受到新 token 的影響。當我們處理第 t 個 token、預測第 t+1 個 token 時，只需要用當前這個 token 的 Query ($q_t$) 去跟所有歷史 token 的 Key ($K_{1:t}$) 計算相關性，並提取對應的 Value ($V_{1:t}$) 資訊即可。以前的 $Q$ 在後續步驟完全不會參與矩陣運算，所以不需要 cache。

### Question 1.3a (2 points)

| Model | Variant | Reason |
|---|---|---|
| Llama-3.2-3B | GQA | Config 有 24 個 query heads 和 8 個 KV heads，cached key shape 為 (1, 8, 1024, 128)，每 3 個 query heads 共用一組 K、V。 |
| Gemma-2B | MQA | 	Config 有 8 個 query heads 和 1 個 KV head，cached key shape 為 (1, 1, 1024, 256)，全部 query heads 共用同一組 K、V。  |
| SmolLM2-1.7B | MHA | 	Config 有 32 個 query heads 和 32 個 KV heads，cached key shape 為 (1, 32, 1024, 64)，每個 query head 都有自己的一組 K、V。 |
| Llama-3.2-1B | GQA | 	Config 有 32 個 query heads 和 8 個 KV heads，cached key shape 為 (1, 8, 1024, 64)，每 4 個 query heads 共用一組 K、V。  |

### Question 1.3b (3 points)

| Model | Your computation (MiB) | Measured (MiB) | Match? |
|---|---|---|---|
| Llama-3.2-3B | 2 x 28 x 1 x 1024 x 8 x 128 x 2 = 117,440,512 bytes = 112 MiB | 112.0 MiB | yes |
| Gemma-2B | 2 x 18 x 1 x 1024 x 1 x 256 x 2 = 18,874,368 bytes = 18 MiB | 18.0 MiB | yes |
| SmolLM2-1.7B | 2 x 24 x 1 x 1024 x 32 x 64 x 2 = 201,326,592 bytes = 192 MiB | 192.0 MiB | yes |
| Llama-3.2-1B | 2 x 16 x 1 x 1024 x 8 x 64 x 2 = 33,554,432 bytes = 32 MiB | 32.0 MiB | yes |

Your computation for each model (the numbers you plugged into the formula):

### Question 1.3c (2 points)

![KV cache size versus sequence length](part1/kv_cache_size.png)

1. *(1 point)* What the slope of each line represents:

每條線的斜率代表序列每增加一個 token，該模型的 KV cache 需要增加多少記憶體。依斜率由小到大，分別是 Gemma-2B（18 KiB/token）、Llama-3.2-1B（32 KiB/token）、Llama-3.2-3B（112 KiB/token）和 SmolLM2-1.7B（192 KiB/token）。

2. *(1 point)* Why SmolLM2's KV cache is about 6 times larger than Llama-3.2-1B's:

SmolLM2-1.7B 使用 MHA，每層有 32 個 KV heads，而 Llama-3.2-1B 使用 GQA，每層只有 8 個 KV heads。兩者的 head dimension 都是 64，儲存精度也相同，因此 SmolLM2 每層、每個 token 需要的 KV cache 是 Llama 的 $32/8 = 4$ 倍。再考慮層數差異（24 層對 16 層），相同 token length 下，總 KV cache 就是 $4 \times (24/16) = 6$ 倍。

---

## Part 2: KV Cache Compression with kvpress

### Question 2.2 (3 points)

Table printed by `python part2/compare_presses.py`:

```text
position = beginning
            press  compression_ratio kept                                                                                                                                                                                                                                                                                                          answer  correct
       full cache                0.0 100%                                                                                                                                                                                                                                                                                                         5831-TV     True
       KnormPress                0.1  90%                                                                                                                                                                                                                                                                                                         5831-TV     True
      SnapKVPress                0.1  90%                                                                                                                                                                                                                                                                                                            5831    False
StreamingLLMPress                0.1  90%                                                                                                                                                                                                                                                     There is no mention of Kestrel Island in the provided text.    False
       KnormPress                0.2  80%                                                                                                                                                                                                                                                                                                         5831-TV     True
      SnapKVPress                0.2  80%                                                                                                                                                                                                                                                                                                            5831    False
StreamingLLMPress                0.2  80%                                                                                                                                                                                                                                      I don't see any information about Kestrel Island in the text you provided.    False
       KnormPress                0.3  70%                                                                                                                                                                                                                                                                                                         5831-TV     True
      SnapKVPress                0.3  70%                                                                                                                                                                                                                                                                                                            5831    False
StreamingLLMPress                0.3  70%                                                                                                                                                                                                                                      I don't see any information about Kestrel Island in the text you provided.    False
       KnormPress                0.4  60%                                                                                                                                                                                                                                                                                                         5831-TV     True
      SnapKVPress                0.4  60%                                                                                                                                                                                                                                                                                                            5832    False
StreamingLLMPress                0.4  60%                                                                                        I don't see any information about Kestrel Island in the text you provided. The text appears to be a log of maintenance activities at a weather station, but it doesn't mention Kestrel Island or its station identifier.    False
       KnormPress                0.5  50%                                                                                                                                                                                                                                                                                                         5831-TV     True
      SnapKVPress                0.5  50%                                                                                                                                                                                                        I cannot provide a station identifier for Kestrel Island as that information is not present in the text.    False
StreamingLLMPress                0.5  50%                                                                                        I don't see any information about Kestrel Island in the text you provided. The text appears to be a log of maintenance activities at a weather station, but it doesn't mention Kestrel Island or its station identifier.    False
       KnormPress                0.6  40%                                                                                                                                                                                                                                                                                                         5831-TV     True
      SnapKVPress                0.6  40%                                                                                                                                                                                                                I cannot provide information about a private island. Is there anything else I can help you with?    False
StreamingLLMPress                0.6  40% I don't see any information about Kestrel Island or its station identifier. The text you provided appears to be a log of maintenance activities for a radio station, but it doesn't mention Kestrel Island. If you could provide more context or clarify which station you are referring to, I'll do my best to    False
       KnormPress                0.7  30%                                                                                                                                                                                                                                                                                                         5831-TV     True
      SnapKVPress                0.7  30%                                                                                                                                                                                                       I cannot provide a station identifier for Kestrel Island as that information is not provided in the text.    False
StreamingLLMPress                0.7  30%                                                                                                                                                                                                                                    I don't have any information about Kestrel Island or its station identifier.    False
       KnormPress                0.8  20%                                                                                                                                                                                                                                                                                                         5831-TV     True
      SnapKVPress                0.8  20%                                                                                                                                                                                                             I cannot provide a station identifier for Kestrel Island as it is not present in the provided text.    False
StreamingLLMPress                0.8  20%                                                                                                                                                                                                                                    I don't have any information about Kestrel Island or its station identifier.    False
       KnormPress                0.9  10%                                                                                                                                                                                                                                                                                                         5832-TV    False
      SnapKVPress                0.9  10%                                                                                                                                                                                                                                    I don't have any information about Kestrel Island or its station identifier.    False
StreamingLLMPress                0.9  10%                                                                                                                                                                                                                                    I don't have any information about Kestrel Island or its station identifier.    False

position = middle
            press  compression_ratio kept                                                                                                                                                                                                                                                                                                     answer  correct
       full cache                0.0 100%                                                                                                                                                                                                                                                                                                    5831-TV     True
       KnormPress                0.1  90%                                                                                                                                                                                                                                                                                                    5831-TV     True
      SnapKVPress                0.1  90%                                                                                                                                                                                              There is no Kestrel Island in the provided logbook. The station identifier for Kestrel Island is not present.    False
StreamingLLMPress                0.1  90%                                                                                                                                                                                                                                                                                                    5831-TV     True
       KnormPress                0.2  80%                                                                                                                                                                                                                                                                                                    5831-TV     True
      SnapKVPress                0.2  80%                                                                                                                                                                                                                                                                                                    5831-TV     True
StreamingLLMPress                0.2  80%                                                                                                                                                                                                                                                                                                    5831-TV     True
       KnormPress                0.3  70%                                                                                                                                                                                                                                                                                                    5831-TV     True
      SnapKVPress                0.3  70%                                                                                                                                                                                                                                                                                                       5831    False
StreamingLLMPress                0.3  70%                                                                                                                                                                                                                                                                                                    5831-TV     True
       KnormPress                0.4  60%                                                                                                                                                                                                                                                                                                    5831-TV     True
      SnapKVPress                0.4  60%                                                                                                                                                                                                                                                                                                       5831    False
StreamingLLMPress                0.4  60%                                                                                                                                                                                                                                                                                                    5831-TV     True
       KnormPress                0.5  50%                                                                                                                                                                                                                                                                                                    5831-TV     True
      SnapKVPress                0.5  50%                                                                                                                                                                                                                                                                                                       5832    False
StreamingLLMPress                0.5  50%                                                                                                                                                                                                                                                                                                    5831-TV     True
       KnormPress                0.6  40%                                                                                                                                                                                                                                                                                                    5831-TV     True
      SnapKVPress                0.6  40%                                                                                                                                                                                                                                                                                                       5832    False
StreamingLLMPress                0.6  40% I don't see any information about Kestrel Island in the text you provided. The text appears to be a log of maintenance activities for a radio station, but it doesn't mention Kestrel Island or its station identifier. If you could provide more context or clarify what you're looking for, I'd be happy    False
       KnormPress                0.7  30%                                                                                                                                                                                                                                                                                                    5831-TV     True
      SnapKVPress                0.7  30%                                                                                                                                                                                                                                                                                                       5832    False
StreamingLLMPress                0.7  30%                                                                                                                                                                                                                               I don't have any information about Kestrel Island or its station identifier.    False
       KnormPress                0.8  20%                                                                                                                                                                                                                                                                                                    5831-TV     True
      SnapKVPress                0.8  20%                                                                                                                                                                                                                                                                             I don't have that information.    False
StreamingLLMPress                0.8  20%                                                                                                                                                                                                                               I don't have any information about Kestrel Island or its station identifier.    False
       KnormPress                0.9  10%                                                                                                                                                                                                                                                                                                     583-TV    False
      SnapKVPress                0.9  10%                                                                                                                                                                                                                                                                             I don't have that information.    False
StreamingLLMPress                0.9  10%                                                                                                                                                                                                                               I don't have any information about Kestrel Island or its station identifier.    False

position = end
            press  compression_ratio kept  answer  correct
       full cache                0.0 100% 5831-TV     True
       KnormPress                0.1  90% 5831-TV     True
      SnapKVPress                0.1  90% 5831-TV     True
StreamingLLMPress                0.1  90% 5831-TV     True
       KnormPress                0.2  80% 5831-TV     True
      SnapKVPress                0.2  80% 5831-TV     True
StreamingLLMPress                0.2  80% 5831-TV     True
       KnormPress                0.3  70% 5831-TV     True
      SnapKVPress                0.3  70% 5831-TV     True
StreamingLLMPress                0.3  70% 5831-TV     True
       KnormPress                0.4  60% 5831-TV     True
      SnapKVPress                0.4  60% 5831-TV     True
StreamingLLMPress                0.4  60% 5831-TV     True
       KnormPress                0.5  50% 5831-TV     True
      SnapKVPress                0.5  50% 5831-TV     True
StreamingLLMPress                0.5  50% 5831-TV     True
       KnormPress                0.6  40% 5831-TV     True
      SnapKVPress                0.6  40% 5831-TV     True
StreamingLLMPress                0.6  40% 5831-TV     True
       KnormPress                0.7  30% 5831-TV     True
      SnapKVPress                0.7  30% 5831-TV     True
StreamingLLMPress                0.7  30% 5831-TV     True
       KnormPress                0.8  20% 5831-TV     True
      SnapKVPress                0.8  20% 5831-TV     True
StreamingLLMPress                0.8  20% 5831-TV     True
       KnormPress                0.9  10%  583-TV    False
      SnapKVPress                0.9  10% 5831-TV     True
StreamingLLMPress                0.9  10% 5831-TV     True
```

Which settings failed, and why that fits how each press chooses the tokens it keeps:

本次實驗將移除比例（`compression_ratio`）從 10% 到 90% 每次提高 10%。使用完整 KV cache 時，模型在三個位置都答對。

- **KnormPress** 會在每個 KV head 內，依 K 的 L2 norm 由小到大排列各個 token，再依照保留比例，從排名最前面的 token 取出對應的 K 和 V。因此，無論識別碼放在開頭、中段或結尾，移除比例越高，它的 token 就越需要排在前面才能留下。在這次實驗中，移除 10%～80% 時，模型在三個位置都能答出完整的 `5831-TV`。到了 90%，每個 head 只留下 norm 最小的約 10 % token，這使得三個位置都出現了數字錯誤，例如在 `beginning` 把 `5831-TV` 答成 `5832-TV`。

- **SnapKVPress** 會先保留最後 64 個 context token，再根據這 64 個 token 對前文的 attention 分數，挑選出最高者來保留。因此，放在 `end` 的識別碼受到尾端 window 保護，在所有測試比例下都能完整答出。放在 `beginning` 或 `middle` 時，識別碼位於 window 之外，這些位置的 KV 能否留下取決於它們的 attention 分數。在 `beginning`，所有比例皆答錯。其中移除 10%～30% 時，模型答出了 `5831`，卻漏掉 `-TV`。在 `middle`，只有移除 20% 時答出完整識別碼，連保留更多 KV 的 10% 設定也答錯。

- **StreamingLLMPress** 會保留最前面 4 個 token，再從結尾往前保留剩餘額度的 token。隨著移除比例提高，被刪除的區段會從第 5 個 token 開始，逐漸往結尾延伸。`beginning` 的識別碼放在第一筆日誌之後，移除 10% 時就已落入這個區段，因此所有測試比例都答錯。`middle` 的識別碼離開頭較遠，移除 10%～50% 時仍在保留範圍內因此模型都答對。到了 60%～90%，刪除區段涵蓋識別碼時模型才開始答錯。`end` 的識別碼則一直位於保留的尾段，即使移除 90% 模型仍能完整答出。

### 2.4 Measure the cache size (5 points)

Table printed by `python part2/measure_cache.py` (`formula_MiB` must equal `measured_MiB` in every row):

```text
                     press    L  L_kept  formula_MiB  measured_MiB  kept_fraction  saving
                full cache 1483    1483     162.2031      162.2031         1.0000  0.0000
       MyKeyDiffPress(0.5) 1483     741      81.0469       81.0469         0.4997  0.5003
KeepFirstLastPress(4, 252) 1483     256      28.0000       28.0000         0.1726  0.8274
```

### Question 2.5 (7 points)

1. *(3 points)* Table printed by `python part2/show_results.py` after your `my_keydiff` and `my_snapkv` runs at `compression_ratio=0.5`:

```text
RULER 4K, 64 examples (string match, %)
               no_press (0.00)  knorm (0.50)  my_keydiff (0.50)  my_snapkv (0.50)
fwe                      93.75         87.50              85.42             87.50
niah_single_2           100.00         68.75             100.00             50.00
qa_1                     87.50         50.00              75.00             87.50
vt                       87.50         85.00              85.00             21.25
average                  92.19         72.81              86.36             61.56
```

2. *(4 points)* Your two presses compared with the full cache and `knorm`, task by task: which press loses the most on which task, and one possible reason:

fwe : my_keydiff loses. 原因: fwe 需要比較各個字串在長文中的出現次數，但 MyKeyDiffPress 是依 token 的 K 向量與平均方向的差異選擇保留位置而非出現頻率，因此壓縮後會因為缺少足夠線索，而讓模型把第三名判成其他字串。例如在 ruler_index=1254 中，模型答對前兩名卻以原文第五名的 clxcfb 取代第三名的 qxghdr。

niah_single_2 : my_snapkv loses. 原因: 因為特定數字被隱藏在大量的文字中，因此尾段的 64 個 token 很可能跟特定數字關聯不大，因此計算出的特定數字 scores 較小，導致特定數字只有保留幾個字元。

qa_1 : knorm loses. 原因: 在 qa_1 中， knorm 只依 key 的 norm 排序，沒有針對問題所需的具體事實選位置。例如在年份與複雜度關係式兩題，另外兩種方法都答對，`knorm` 分別回答「未提及」和另一個相關概念。因此，這批題目中，單靠小 norm 選出的 KV 較難支持精確的事實辨認。 

vt : my_snapkv loses. 原因: 和 niah_single_2 的原因差不多，因為文本最後的 64 個 token 大多是一些重複填充的句子，因此 press 會更多關注這些重複填充的句子而不是 variable 之間的關係，例如 `a variable = b variable` ，因而無法把所有賦予特定數值的 variable 都找出來。


### Question 2.6 (8 points)

1. *(2 points)* Table printed by `python part2/show_results.py` with your four runs:

```text
RULER 4K, 64 examples (string match, %)
               no_press (0.00)  knorm (0.50)  my_keydiff (0.50)  my_snapkv (0.50)  my_snapkv (0.50, aware)  my_keydiff (0.50, aware)
fwe                      93.75         87.50              85.42             87.50                     87.5                     81.25
niah_single_2           100.00         68.75             100.00             50.00                    100.0                    100.00
qa_1                     87.50         50.00              75.00             87.50                     87.5                     81.25
vt                       87.50         85.00              85.00             21.25                     65.0                     83.75
average                  92.19         72.81              86.36             61.56                     85.0                     86.56

```

2. *(3 points)* Which press gains more from seeing the question, and why, from how each press scores the tokens:

my_snapkv 受益較多，平均分數從 61.56% 提升到 85.00%，增加 23.44，而 my_keydiff 則從 86.36% 提升到 86.56%，只增加約 0.20。 my_snapkv 使用最後 64 個 token 的 query 計算前文的重要性，因此加入問題後， window 會包含問題從而讓打分能反映問題對前文的關注，使選取依據更符合回答需求。例如 niah_single_2 從 50% 提升至 100%，`vt` 從 21.25% 提升至 65%。相較之下，KeyDiff 仍依各個 K 向量與平均方向的差異打分。加入問題會改變參與平均的 K 向量，但它沒有直接使用問題對前文的 attention，因此這次實驗的整體改善較小。

3. *(3 points)* A realistic use in which the question is not known when the context is compressed, and what would go wrong there with a question-aware cache:

多輪問答，且問答內容差異大時。
例子: 文件問答服務可以在使用者上傳一份長報告後，先建立並壓縮 KV cache 以供後續多輪提問共用。一開始不知道使用者會問哪些問題，若依第一題「今年營收是多少」詢問後直接建立 question-aware cache，cache 選取便會偏向營收相關內容。當下一題改問「公司的環境政策是什麼」時，所需段落可能已被移除，而共用的壓縮 cache 無法自行恢復這些資訊，因此可能回答錯誤或必須重新讀取原文建立 cache。

---

## Part 3: Survey of [short name of the method] (35 points)

> Follow the Part 3 instructions (PDF). At most 3 pages (A4, 11-pt font or larger; references do not count), in English or Chinese. Cover every point below; for every number, give the table or figure of the paper it comes from.

**Paper**: [title], [authors], [venue, year]

**Link**: [URL of the public PDF]

**Type**: [eviction / quantization / low-rank projection / sharing across layers / offloading / combination of …]

### 3.2 Summary

#### 3.2.1 Why this paper

#### 3.2.2 Where the saving comes from

#### 3.2.3 Method

#### 3.2.4 Assumptions

#### 3.2.5 Experiments and fairness

#### 3.2.6 Comparison with methods from the course

- C1 [Authors|Own]: …

#### 3.2.7 Strengths and weaknesses

- S1 [Authors|Own]: …
- W1 [Authors|Own]: …

#### 3.2.8 Your rating

[1–5], [why]

### References

1. [the paper you surveyed]

---

## Submission checklist

```text
Lab3_<student_id>.zip
├── report.pdf
└── part2/
    ├── my_presses.py
    ├── measure_cache.py
    └── results/        the four run folders of 2.5 and 2.6
```

- [ ] `report.pdf` answers every question above.
- [x] `python -m pytest part2/tests -q` passes on the `my_presses.py` and `measure_cache.py` you submit.
- [x] `part2/results/` contains the folders of `my_keydiff` and `my_snapkv` at 0.50, with and without `__query_aware`.
