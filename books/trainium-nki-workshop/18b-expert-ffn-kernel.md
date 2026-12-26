---
title: "MoE の expert を NKI カーネルとして書く"
---

# はじめに

引っ越しの時間を、荷物の総量を 1 時間にトラックが運べる量で割って見積もるとしよう。この見積もりより早く終わることはないが、荷物は一度に積みきれず何度かに分けて運び、着くたびに積み下ろして並べ直すので、実際はもっと長くかかる。

第 49 章 で求めた expert の時間の下限は、この見積もりに当たる。荷物が重み、トラックが運べる量が HBM の帯域である。下限は重みのバイト数だけで決まり、SwiGLU の下限は ReLU² の 1.5 倍になる。この章では、重みを小さく分けて運び、掛け算をし、並べ直す手順を NKI のコードで書き、実測の時間がこの下限にどれだけ近いかを確かめる。

# 1 つの PSUM のバンクに縮約を積む

up の射影の結果は $[T, I]$ の形になり、PSUM の 1 バンクに FP32 で入る 512 列ずつに切って作る。TensorE はバンクの中で部分和を足し込み続けられる。

```python
def _project(s, w, c, accumulate_into):
    """accumulate_into[T, 512] = sum_k s[:, k, :].T @ w[k*128:(k+1)*128, c*512:(c+1)*512]."""
    KB = s.shape[1]
    for k in range(KB):
        m = nl.ndarray((P, CW), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, c * CW:(c + 1) * CW])
        nisa.nc_matmul(dst=accumulate_into, stationary=s[:, k, :], moving=m, accumulate=k > 0)
```

`P` は partition の数 128、`CW` は 1 度に作る列の数 512 である。`KB` はキロバイトではなく、縮約する次元を 128 行ずつに分けたブロックの数を表す。[512 列ぶんの射影](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L17-L23) では、up の入力 `s` は $[128, 32, T]$ の形で、隠れ層の 4096 個の値が 128 個ずつ 32 ブロックに分かれて partition の向きに並ぶ。`nc_matmul` は partition の向きに足し合わせるので、そのまま 32 回の行列積を重ねて縮約できる。$k$ 回目のループは、重みの 128 行 × 512 列を 1 回の DMA で SBUF の `m` に読み、`nc_matmul` で `s[:, k, :]` を stationary、`m` を moving として掛けて $[T, 512]$ を PSUM に足す。`accumulate=k > 0` は 第 34 章 で見た、最初だけ上書きして残りを足す指定である。32 回が終わると、PSUM には $c$ 番目の 512 列が FP32 で残る。重みを読む DMA はこの関数の中にしかなく、1 回は $128 \times 512 \times 2$ バイト $= 128$ KiB である。

# 活性化の分岐が ReLU² と SwiGLU を分ける

2 つの expert は、中間の値 $h$ の作り方だけが違う。

$$h_{\text{ReLU}^2} = \text{ReLU}(xW_{\text{up}})^2, \qquad h_{\text{SwiGLU}} = \text{SiLU}(xW_{\text{gate}}) \odot (xW_{\text{up}})$$

$\odot$ は同じ位置の要素どうしの積である。どちらも最後は $y = hW_{\text{down}}$ で元の幅に戻す。次のコードは PSUM にある射影の結果から $h$ を計算し、SBUF の `hb` に書く。`hb` は $[T, I]$ の形の BF16 の配列である。

```python
    for c in range(I // CW):
        pu = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
        _project(s, w_up, c, pu)
        if act == "relu2":
            r = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=r, op=nl.relu, data=pu)
            nisa.tensor_tensor(dst=hb[:, c * CW:(c + 1) * CW], data1=r, data2=r, op=nl.multiply, engine=nisa.engine.vector)
        else:
            pg = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
            _project(s, w_gate, c, pg)
            g = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=g, op=nl.silu, data=pg)
            nisa.tensor_tensor(dst=hb[:, c * CW:(c + 1) * CW], data1=g, data2=pu, op=nl.multiply, engine=nisa.engine.vector)
```

[活性化の分岐](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L40-L52) の ReLU² 側は、ScalarE の `activation` が PSUM の `pu` を直接読んで ReLU を当て、VectorE の `tensor_tensor` が同じ値どうしを掛けて 2 乗にする。2 乗の結果は BF16 の `hb` に書かれるので、FP32 から BF16 への変換もこの 1 命令で済む。SwiGLU 側は `_project` をもう 1 回呼んで gate の 512 列を別の PSUM のバンク `pg` に作る。ReLU² との違いは 3 点ある。512 列ごとに gate の DMA と行列積が 32 回ずつ増えること、ScalarE が当てる関数が SiLU になること、VectorE の積の相手が `pu` になることである。SwiGLU は積を取るまで `pu` と `pg` の両方を PSUM に残すので、512 列を処理する間に同時に必要な PSUM の量は ReLU² の 2 倍になるが、コンパイラが割り当てるバンク数は未確認である。

# transpose して down の縮約を partition に移す

down の行列積は $I$ の向きに足し合わせるので、$I$ が partition の向きに並んでいなければならない。ところが `hb` は $[T, I]$ で、partition に並ぶのはトークンである。そこで転置して向きを入れ替える。$I = 2048$ は 128 個の partition に一度には並ばないので、128 列ずつ 16 ブロックに分けて転置し、$[128, 16, T]$ の `hT` に置く。これは up の入力 `s` と同じ並べ方なので、同じ `_project` をそのまま使える。

```python
    hT = nl.ndarray((P, I // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(I // P):
        pt = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=hb[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=hT[:, j, :], src=pt, engine=nisa.engine.vector)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    for c in range(H // CW):
        pd = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
        _project(hT, w_down, c, pd)
        nisa.tensor_copy(dst=y[:, c * CW:(c + 1) * CW], src=pd, engine=nisa.engine.vector)
```

[transpose と down の射影](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L53-L62) は、結果をいったん PSUM の `pt` に出し、VectorE で SBUF の `hT` に移す。down の射影は、隠れ層の幅 $H = 4096$ を 8 つの 512 列に切り、16 回の行列積を PSUM に積んで SBUF の `y` に写す。重みを読む DMA をカーネル全体で数えると、ReLU² は up の 128 回と down の $8 \times 16 = 128$ 回で 256 回、SwiGLU は gate の 128 回が足されて 384 回になり、1 回 128 KiB で ReLU² は 32 MiB、SwiGLU は 48 MiB を読む。これは重みの全体のバイト数と等しく、同じ重みを 2 度読む無駄はない。それでも下限より遅いなら、原因は読む量の多さではない。

# ワークショップ: T = 1 と T = 128 で測る

:::message alert
**目標**: 重みのバイト数だけで立てた予想のうち、実機で当たる部分と外れる部分を見分ける。
:::

:::message
**問い**: 時間が重みのバイト数だけで決まるとする。$T$ を 1 から 128 に増やすと、時間は何倍になるだろうか。ReLU² を SwiGLU に替えると何倍になるだろうか。
:::

:::details 答えの一例
重みのバイト数は $T$ によらないので、$T$ を増やしても 1 倍のままと予想できる。SwiGLU は読む重みが 2 枚から 3 枚に増えるので、1.5 倍と予想できる。実測がこの倍率や下限とどれだけ合うかを表で確かめる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドで 4 つのケースを実行し、結果の JSON を `/tmp/nkiw-18b.jsonl` に書く。2 つ目のコマンドで、その JSON から下限を計算し、実測と並べて表にする。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r expert_relu2_t1 expert_relu2_t128 expert_swiglu_t1 expert_swiglu_t128 2>/dev/null" | tee /tmp/nkiw-18b.jsonl
```

```bash
python3 - <<'EOF'
import json
H, I, BW = 4096, 2048, 407e9
mats = {"expert_relu2": 2, "expert_swiglu": 3}
print(f"H = {H}, I = {I}, BW = {BW / 1e9:.0f} GB/s")
print(f"{'case':20} {'correct':>7} {'mats':>5} {'bytes[MiB]':>11} {'bound[us]':>10} {'measured[us]':>13} {'measured/bound':>15}")
for line in open("/tmp/nkiw-18b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    act = r["case"].rsplit("_", 1)[0]
    m = mats[act]
    b = m * H * I * 2
    bound = b / BW * 1e6
    t = r["device_us_mean"]
    print(f"{r['case']:20} {str(r['correct']):>7} {m:5d} {b / 2**20:11.1f} {bound:10.1f} {t:13.1f} {t / bound:15.2f}")
EOF
```
:::

コマンドの結果の一例を示す。1 行目は固定した値で、その下が 1 ケース 1 行の表である。`correct` が `True` なのは、デバイスの結果が NumPy の答えと相対誤差 $3 \times 10^{-2}$ の範囲で一致したことを表す。BF16 は有効桁が 10 進で 2〜3 桁しかなく、丸めの誤差が出るので、完全な一致ではなく範囲で判定する。`mats` が読む重みの枚数、`bytes[MiB]` がそのバイト数、`bound` が帯域 407 GB/s で割った下限、`measured` がデバイスの時計で 20 回測った平均、最後の列が実測が下限の何倍かを表す。

```text
H = 4096, I = 2048, BW = 407 GB/s
case                 correct  mats  bytes[MiB]  bound[us]  measured[us]  measured/bound
expert_relu2_t1         True     2        32.0       82.4         210.7            2.56
expert_relu2_t128       True     2        32.0       82.4         216.3            2.62
expert_swiglu_t1        True     3        48.0      123.7         298.2            2.41
expert_swiglu_t128      True     3        48.0      123.7         304.2            2.46
```

:::message
**穴埋め問題**: 結果の表から計算して、空欄を埋めよう。

$T = 1$ で SwiGLU の `measured` を ReLU² の `measured` で割ると［ア］倍で、予想の 1.5 倍より［イ］。`measured` から `bound` を引いた超過の時間は、ReLU² で約［ウ］µs、SwiGLU で約［エ］µs である。重みを読む DMA が 256 回から［オ］回に増えると、超過の時間も増えている。
:::

:::details 答えと解説
［ア］は 1.42、［イ］は小さい、［ウ］は 128、［エ］は 175、［オ］は 384 である。

$T$ による差が小さいのは、重みを読む量も行列積の回数も $T$ によらず、トークンが TensorE の 128 列の中に収まるからである。わずかに増えた時間には $T$ に比例する入出力の読み書きが含まれると考えられる。倍率が 1.5 に届かないのは重みの枚数によらない時間が含まれるからであり、超過の時間は重みを読む回数とともに増えるので、起動のような固定の時間だけでは説明できない。差の内訳は 第 51 章 で分ける。
:::

# 結果の考察

この章の本質は、重みのバイト数による見積もりが、時間の増え方は言い当てるのに、時間そのものは言い当てられないことである。トークンを増やしても時間はほとんど変わらず、読む重みを増やすと時間も増えた点は見積もりのとおりだが、実測の時間はどの expert でも下限の 2.5 倍前後かかった。

読む重みの量が多すぎるわけではなく、下限を超えた時間は起動のような 1 度きりの時間だけでも、活性化の種類だけでも説明できない。疑うべきは、重みを小さく分けて運び、そのたびに計算する、その繰り返し方である。

次の章では、重みを読む DMA の出し方を変えて測り、超えた時間がどこから来るのかを分けていく。
