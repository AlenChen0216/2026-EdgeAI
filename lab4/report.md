# Lab 4: Speculative Decoding

## Q1.1

### (1 point) Report the datasheet and the measured values of the bandwidth and of the FP16 throughput, and what fraction of the datasheet value you measured for each.

我是跑在 RTX 5090 上的。

| 指標 | Datasheet peak | Measured | Fraction of peak |
| --- | ---: | ---: | ---: |
| Bandwidth| 1,792 GB/s | 1,520 GB/s | 84.8% |
| FP16_TFLOPS | 209.5 TFLOP/s | 199.8 TFLOP/s | 95.4% |

Datasheet 的數據是來自於 [NVIDIA's RTX Blackwell architecture whitepaper, Appendix A](https://images.nvidia.cn/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf).

### (1 point) From the output of watch_gpu(): at which SM clock did the GPU run, compared with its maximum, and what limited the clock (the line "clock limited by")?

使用 watch_gpu() 時， SM clock 為 2,392 MHz 約為最大值 3,135 MHz 的 76.3% 。
clock 是被 "SW power cap (0x4)" limit 的。

## Q1.3

### (4 points) Report your $B$ and include the roofline plot of the cell. Your point should sit near the corner of your roofline; any $B$  within about 10% of the exact value is accepted, so you may also find it by trying a few values.

![png](./q1-3.png)

設定 `B` 為 `176` 時， I 為 131.7 ， 接近測量出來的 ridge point 



### (2 points) In one sentence: why does a larger batch raise the arithmetic intensity? (Hint: in Formula 2, which part of the bytes is read only once for the whole batch?)

B 越大，單次 decode 讀取 W 的成本就由越多 sequence 分攤，使每一條 sequence 平均讀取的 bytes 下降，因此 arithmetic intensity 上升。

## Q2.1

### The algorithm is exact, yet the test accepts an output that differs from plain decoding. Explain why in one or two sentences. (Hint: "How the test works" in the notebook.)

一次驗證多個 token 以及逐個 decode 時， FP16 rounding 可能讓分數接近的兩個 token 互換排名，進而改變後續輸出。因此，測試會逐位置檢查所選 token 的 logit，只要它與該位置最高 logit 的差值小於 1.0 就會通過。

## Q2.2

### (2 points) Report $\tau$ , the measured and the predicted speedup for the three datasets in one table.

| 資料集 | $\tau$（token／輪） | Plain（token/s） | Speculative（token/s） | 實測加速比 | 預測加速比 |
| --- | ---: | ---: | ---: | ---: | ---: |
| chat | 2.81 | 108.6 | 82.1 | 0.76× | 1.71× |
| code | 3.95 | 107.8 | 114.9 | 1.07× | 2.41× |
| math | 4.04 | 108.2 | 117.2 | 1.08× | 2.46× |

### (2 points) Which dataset reaches the highest $\tau$, and which the lowest? Give one reason in one or two sentences. (Hint: how predictable is the text of each dataset?)

本次實驗中，math 的 $\tau$ 最高（4.04），chat 最低（2.81）。可能是因為這批數學題的解答常沿著固定的算式和步驟展開，draft 和 target 較容易選到相同的後續 token，而開放式對話有更多合理的接續方式。

### (1 point) Is the measured speedup higher or lower than the prediction? (Question 3.1 finds out why.)

三個資料集的實測加速比都低於預測，其中 chat 的實測加速比為 0.76×，使用 speculative decoding 後比 plain decoding 慢。

## Q3.1

### (3 points) Report the wall time, the GPU busy time and their ratio, and the number of kernel launches per generated token (the profiled call generates 64 tokens).

wall time : 627 ms
GPU busy time 415 ms
ratio : 66%
kernel launches : 1,977.47

### (4 points) Report your measured $c$, the parameter ratio and the layer ratio. Which ratio is $c$ closer to? Explain in one or two sentences. (Hint: at batch size 1 the GPU waits for the CPU to launch kernels, and every layer launches the same kernels.)

measures $c$ : 0.66
parameter ratio : 0.16
layer ratio : 0.67
$c$ 跟 layer ratio 最近。 這是可能是因為 CPU 啟動 kernel 的開銷對執行時間影響較大。由於每層需要啟動相近數量的 kernels，總啟動開銷大致與層數成正比。


### (3 points) Based on your answer to 2: to make a draft model fast, is it more important to have fewer parameters or fewer layers? One sentence. (The draft of EAGLE has a single decoder layer.)

fewer layers。
因為這能直接減少每次 forward 的 kernel 啟動次數。


## Q3.2

### (1 point) Report the output of measure('no compile').

no compile | normal     | target  11.7 ms | draft   7.7 ms | verify 5 tokens  12.5 ms | c = 0.66, v_4 = 1.06
no compile | CUDA graph | target   8.0 ms | draft   3.2 ms | verify 5 tokens   9.5 ms | c = 0.40, v_4 = 1.19

### (2 points) Which model saves a larger fraction of its step time with a CUDA graph, the target or the draft? Explain in one sentence with your answer to Question 3.1.

target 的比值為 11.7 / 8 = 1.4625 小於 draft 的 7.7 / 3.2 = 2.40625， 因此 `draft` 節省較多。

透過 cuda graph 使 kernel 的啟動次數降低後， draft 和 target 相比， kernel 啟動成本接近的情況下， draft 的運算開銷因 parameter 較小而筆 target 少一些，因此節省的較多。

## Q3.3

### (1 point) Report the compile time, and the step time of each model in the four combinations (normal / CUDA graph × with / without torch.compile), from the outputs of measure('no compile') and measure('compile').

compile time: 72 s

no compile | normal     | target  11.7 ms | draft   7.7 ms | verify 5 tokens  12.5 ms | c = 0.66, v_4 = 1.06
no compile | CUDA graph | target   8.0 ms | draft   3.2 ms | verify 5 tokens   9.5 ms | c = 0.40, v_4 = 1.19
compile    | normal     | target   5.7 ms | draft   2.5 ms | verify 5 tokens   6.8 ms | c = 0.43, v_4 = 1.18
compile    | CUDA graph | target   5.4 ms | draft   1.7 ms | verify 5 tokens   6.3 ms | c = 0.31, v_4 = 1.18


### (1 point) Which combination is the fastest for the target, and which for the draft?

對於 target 和 draft 來說， `compile + CUDA graph` 都是最快的組合。

### (1 point) In one sentence each: what does a CUDA graph remove, and what does torch.compile remove? (Hint: the table at the beginning of Part 3.)

CUDA Graph 透過一次 replay 執行預先錄製的 kernels，降低 CPU 逐一啟動 kernel 的開銷。

torch.compile 透過 kernel fusion 合併多個小型運算，減少 kernel 數量及中間結果的記憶體讀寫。

## Q3.4

### (1 point) Report the speed of plain decoding and speculative decoding ( $\gamma$ = 2 and 4) with CUDA graphs, for the three datasets.

[chat] plain with CUDA graphs: 183.2 tok/s
    gamma=2: 208.6 tok/s (x1.14) | tau 2.21
    gamma=4: 205.9 tok/s (x1.12) | tau 2.68
[code] plain with CUDA graphs: 182.7 tok/s
    gamma=2: 239.6 tok/s (x1.31) | tau 2.60
    gamma=4: 296.0 tok/s (x1.62) | tau 3.95
[math] plain with CUDA graphs: 183.2 tok/s
    gamma=2: 250.1 tok/s (x1.37) | tau 2.69
    gamma=4: 302.8 tok/s (x1.65) | tau 4.03

### (2 points) For one dataset and $\gamma = 4$: plug the $c$ and $v_4$   printed by the cell and your $\tau$ into the formula of 2.2. Is this prediction closer to the measured speedup than the prediction of Question 2.2?

以 code 資料集為例，$\gamma=4$ 時，將 Q3.4 輸出的 $c=0.31$、$v_4=1.17$ 和 $\tau=3.95$ 代入 Q2.2 的公式，得到

$$
\text{predicted speedup}=\frac{\tau}{\gamma c+v_4}=\frac{3.95}{4\times 0.31+1.17}\approx 1.64\times
$$

這次預測的 $1.64\times$ 更接近實測的 $1.62\times$，相差約 $0.02\times$。 而 Q2.2 時預測為 $2.41\times$，與當時的實測值 $1.07\times$ 相差約 $1.34\times$。

### (1 point) In one sentence: why do we compare with plain decoding with CUDA graphs here, and not with the plain decoding of Part 2?

為了單獨衡量 speculative decoding 帶來的加速效果，必須讓兩者使用相同的優化設定，否則與 Part 2 比較時，測得的加速比也會包含 CUDA Graph 和 torch.compile 等優化的貢獻。

## Q4.1

### (1 point) Include the table.

Ridge point $I^* = 131$ FLOP/byte，搜尋上限為 4096。

| Context 長度 $C$ | 最小 $T$（$B=1$） | 最小 $B$（$T=1$） |
| ---: | ---: | ---: |
| 320 | 132 | 176 |
| 1024 | 133 | 671 |
| 2048 | 134 | 未達到 |
| 4096 | 135 | 未達到 |
| 16384 | 145 | 未達到 |

### (1 point) How do the two numbers change as $C$ grows?

隨著 C 增加，達到 ridge point 所需的 T 僅從 132 增加至 145，而 B 則從 176 快速增加至 671，並在 C >= 2048 時，即使 B = 4096 也無法達到 ridge point。

### (1 point) In one sentence: why do extra sequences stop being free at long contexts, while extra tokens of one sequence stay almost free? (Hint: in Formula 2, the KV cache bytes grow with $B$ but not with $T$.)

根據 Formula 2，增加 T 只會增加 FLOPs，而增加 B 還需要額外讀取每條 sequence 的 KV cache，因此隨著 C 增大，新增 sequence 的記憶體讀取成本也會隨之增加。

## Q4.2

The notebook compares chain speculation ($\gamma = 4$) with trees of the same depth ($D = 4$, $k = 2$ and $3$): the same number of draft passes, but 5, 9 and 13 tokens per verification pass.

### (2 points) Report $\tau$ and the speed for the three datasets in one table.

| 資料集 | 方法 | Plain（tok/s） | Speculative（tok/s） | 加速比 | $\tau$ |
| --- | --- | ---: | ---: | ---: | ---: |
| chat | Chain（$\gamma=4$） | 183.3 | 206.0 | 1.12× | 2.68 |
| chat | Tree（$k=2$） | 183.3 | 206.3 | 1.13× | 3.25 |
| chat | Tree（$k=3$） | 183.3 | 221.7 | 1.21× | 3.53 |
| code | Chain（$\gamma=4$） | 182.6 | 295.8 | 1.62× | 3.95 |
| code | Tree（$k=2$） | 182.6 | 276.2 | 1.51× | 4.43 |
| code | Tree（$k=3$） | 182.6 | 290.6 | 1.59× | 4.69 |
| math | Chain（$\gamma=4$） | 183.2 | 302.9 | 1.65× | 4.03 |
| math | Tree（$k=2$） | 183.2 | 274.5 | 1.50× | 4.41 |
| math | Tree（$k=3$） | 183.2 | 288.5 | 1.57× | 4.65 |

### (2 points) Does the tree reach a higher $\tau$ than the chain? Is it also always faster? Answer in one or two sentences. (Hint: a tree verifies 9 or 13 tokens per pass instead of 5.) 

在所有 dataset 中，tree 的  $\tau$ 都高於 chain，但只有 chat 的速度超過 chain。這是因為 tree 每輪需要驗證 9 或 13 個 tokens，而 chain 只需驗證 5 個，因此當  $\tau$ 的提升幅度不足以抵銷額外的驗證成本時，整體速度反而會下降。

### (1 point) For which dataset does the tree raise $\tau$ the most?

chat dataset, 提升約 `(3.53 - 2.68) / 2.68 = 31.7%`

## Q4.3

### (2 points) Report plain and speculative throughput (tokens per second over all rows), the speedup, and $\tau$ for $B$ = 1, 4 and 16 and the three datasets, in one table.

| 資料集 | $B$ | Plain（tok/s） | Speculative（tok/s） | 加速比 | $\tau$ | 每輪取最小值的 $\tau$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chat | 1 | 187.9 | 150.5 | 0.80× | 2.17 | 2.17 |
| chat | 4 | 639.5 | 465.7 | 0.73× | 2.54 | 1.36 |
| chat | 16 | 2265.9 | 1613.2 | 0.71× | 2.50 | 1.08 |
| code | 1 | 187.5 | 257.2 | 1.37× | 3.82 | 3.82 |
| code | 4 | 634.2 | 784.3 | 1.24× | 3.97 | 2.53 |
| code | 16 | 2267.1 | 2595.3 | 1.14× | 4.21 | 1.76 |
| math | 1 | 188.0 | 282.7 | 1.50× | 4.16 | 4.16 |
| math | 4 | 639.4 | 817.7 | 1.28× | 4.02 | 2.48 |
| math | 16 | 2324.4 | 2816.7 | 1.21× | 4.09 | 1.26 |

### (2 points) Does the speedup of speculative decoding grow or shrink as $B$ grows? Explain in one or two sentences. (Hint: Question 4.1. A larger batch brings the pass closer to the ridge point, so the extra draft tokens are no longer free.)

所有 dataset 的 speedup 都隨著 B 增大而下降。這是因為 B 增大會提高 arithmetic intensity，使 forward pass 更接近 ridge point，因此額外驗證 draft tokens 的運算成本逐漸增加，降低 speculative decoding 的加速效益。


### (1 point) For one dataset, report $\tau$ and the $\tau$ "if all rows took the minimum" printed by the notebook. Which is larger?

math dataset , B = 16 為例，實際的 $\tau$ = 4.09 高於所有 sequence 都採用最小接受長度時的 1.26。