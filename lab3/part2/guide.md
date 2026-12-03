# Part 2｜實作 KV cache 壓縮並評估答案品質

沿用 [Part 1 的環境](../part1/guide.md)，在已啟用虛擬環境的 `lab3/` 終端機執行以下命令。先用一個可核對答案的例子理解 eviction，再實作四個 press，最後分開量測記憶體與答題品質。[作業要求](../HW.md) 與 [報告模板](../report_template.md)

## 2.1–2.2 先觀察一個 station identifier 能否被找回

讀 [common.py](../common.py) 中的 logbook 和問題，找出識別碼放在哪個位置。接著執行：

```bash
python part2/compare_presses.py
python part2/knorm_example.py
```

把第一個腳本的完整表格放進 Q2.2。先看 full cache 能否答對，再逐列圈出失敗的 press 與 ratio。ratio 表示**移除比例**。對每個失敗設定，回到 §2.2 查看它按位置、key norm 還是尾端視窗的 attention 選 token，想想識別碼附近的資訊有沒有理由被保留。只觀察到答錯時，將原因寫成推測。第二個腳本可用來檢查你對分數方向的理解：挑一個 norm 最小的 key，追蹤它在分數排序的位置。

## 2.3 每完成一個 press，就檢查一次

在 [my_presses.py](my_presses.py) 的 TODO 編寫，保留既有類別名稱與函式簽名。先看 [公開測試](tests/test_my_presses.py) 的輸入和 assertion。令 B 為 batch size、H 為 KV head 數、L 為序列長度、D 為 head dimension。輸入 K、V 各是 (B,H,L,D)。先判斷你的方法要交回每個位置的**分數**，還是交回實際保留的 **K、V**。

| 順序 | 動手前的小練習 | 實作檢查點 |
|---|---|---|
| MyKeyDiffPress.score | 畫出兩個同方向、長度不同的 key。先正規化再平均，與先平均再正規化會有什麼差異？ | 分清 D 軸上的向量運算與 L 軸上的平均。各 batch、head 獨立計分，輸出 (B,H,L)，精度至少 float32。用零向量檢查是否產生 NaN。 |
| KeepFirstLastPress.compress | 列出一個短序列的首段、尾段索引，試試兩段重疊，以及尾段長度為零。 | 每個位置只取一次並維持順序。K、V 的位置要配對。檢查輸出底層 storage 的大小；光看 shape 無法判斷舊 storage 是否仍被引用。 |
| MySnapKVPress.score | 畫一個長度 5、視窗 2 的 attention 表格。標出兩個 query 的原始位置，各自遮住未來位置。 | 沿 TODO 核對視窗 query 的投影、給定的 RoPE 位置、query 與 KV heads 對應。softmax 的分母涵蓋所有可見 keys。再對照 §2.3.4 檢查視窗平均、前綴 pooling、head 分組與視窗分數。最後確認 float32 的 (B,H,L)。 |
| MyPyramidKVPress.layer_budget / compress | 依 §2.3.5 畫出首尾層之間的理想直線。挑一組中間層預算含小數的例子，核對取整後的總和。 | 預算單調不增、每層距理想值不超過一個 token、總和恰為 N × n。再以固定分數檢查每個 head 是否取到該層預算的最高分位置，且 K、V 配對、storage 緊實。 |

分別實作題目指定的方法。KeyDiff 與 SnapKV 的內建 press 可供比對，作業要求自行計算分數；SnapKV 也須自行從視窗 hidden states 重建 query。依序執行對應測試，失敗時先看第一個 assertion 比的是分數、shape、索引還是 storage。

```bash
python -m pytest part2/tests -q -k keydiff
python -m pytest part2/tests -q -k keepfirstlast
python -m pytest part2/tests -q -k snapkv
python -m pytest part2/tests -q -k pyramid
python part2/try_my_presses.py
```

四組應分別通過 6、9、6、10 個測試。最後一個腳本會印出真實模型的答案與 PyramidKV 各層保留量。比較它與 SnapKV 在相同 ratio 下的總記憶體，再看每層分配有何不同。

## 2.4 驗證實際省下的 bytes

打開 [measure_cache.py](measure_cache.py)，追蹤呼叫端傳給 `formula_bytes(config, n_tokens)` 的 token 數。回到 Part 1 自己算過的一列，把相同的計數方式套到壓縮後的長度。函式回傳 bytes，表格才換算成 MiB。

```bash
python -m pytest part2/tests -q -k formula_bytes
python part2/measure_cache.py
```

應通過 4 個測試。將完整表格放入 §2.4，逐列確認 `formula_MiB` 等於 `measured_MiB`。量測點在 context prefill 與壓縮之後、送入問題之前；若只有壓縮列不符，先核對使用的是 L 還是 L_kept。

## 2.5–2.6 固定壓縮比例，改變提問時機

先跑問題與 context 分開處理的兩組實驗。**此時就保存第一張表**，供 Q2.5 使用。

```bash
python part2/run_ruler.py --press_name my_keydiff --compression_ratio 0.5
python part2/run_ruler.py --press_name my_snapkv --compression_ratio 0.5
python part2/show_results.py
```

逐列看 niah_single_2、vt、fwe、qa_1，將自己的兩欄與 full cache、knorm 比較。用百分點記下差距，指出哪個 press 在哪個任務損失最大。從該次 run 的 predictions.csv 找一筆失敗案例，對照任務需要找回的資訊，提出一個可能原因。每題型只有 16 筆，解讀時保留這個限制。

接下來讓問題參與 prefill 與壓縮，其餘設定維持相同。

```bash
python part2/run_ruler.py --press_name my_snapkv --compression_ratio 0.5 --query_aware
python part2/run_ruler.py --press_name my_keydiff --compression_ratio 0.5 --query_aware
python part2/show_results.py
```

Q2.6 放入含四次自跑結果的第二張表。同一個 press 的 aware 分數減去原分數，哪種 press 受益較多？回看兩個 score 函式各讀取哪些資訊，問題加入尾端後哪個輸入改變了？最後自己選一個「先存 context，之後才收到問題」的使用情境，按時間順序說明何時壓縮、何時收到問題，以及沿用先前選出的 tokens 可能遺失什麼。

**交件核對**：Part 2 的報告應有 Q2.2、§2.4、Q2.5、Q2.6 四張輸出表與相應討論。提交兩個實作檔，以及 part2/results/ 下的四個 run 資料夾，每個都保留 config.yaml、metrics.json、predictions.csv。最終 zip 的目錄層級請對照 HW.md 的 Submission。
