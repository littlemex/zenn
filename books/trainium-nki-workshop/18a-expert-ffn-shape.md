---
title: "expert 1 個の計算の形と重みのバイト数による下限"
---

# はじめに

Mixture of Experts を略した MoE の層にある expert 1 個を、1 本の NKI カーネルとして書く。expert は feed-forward network を略した FFN の小さなもので、重みの行列で幅を広げる up の射影、活性化関数、重みの行列で幅を戻す down の射影の 3 つのステップでできている。これまでの章で別々に見てきた DMA、TensorE、ScalarE、VectorE、transpose、PSUM の使い方が、1 本のカーネルの中でつながる。

扱う活性化関数は 2 つある。1 つは ReLU を 2 乗する ReLU² で、重みの行列は up と down の 2 枚で済む。もう 1 つは SwiGLU で、gate という 3 枚目の行列を読み、gate 側に SiLU を当ててから up 側と要素ごとに掛ける。この章では、まずコードを書く前に、重みのバイト数だけから時間の下限を見積もる。

# expert 1 個の計算と形

トークンの数を $T$、隠れ層の幅を $H$、中間の幅を $I$ とする。$x$ は $[T, H]$ の入力、$W_\text{up}$ と $W_\text{gate}$ は $[H, I]$、$W_\text{down}$ は $[I, H]$ の重みである。

$$
\text{ReLU}^2:\quad y = \left(\max(x W_\text{up}, 0)\right)^2 W_\text{down}
$$

$$
\text{SwiGLU}:\quad y = \left(\operatorname{silu}(x W_\text{gate}) \odot x W_\text{up}\right) W_\text{down}
$$

$\odot$ は要素ごとの積、$\operatorname{silu}(z) = z \cdot \sigma(z)$、$\sigma(z) = 1 / (1 + e^{-z})$ はシグモイド関数である。この章のカーネルは $H = 4096$、$I = 2048$、重みと入力は BF16 で、$T = 1$ と $T = 128$ の 2 通りを測る。$T = 1$ は推論の decode で 1 トークンずつ進む場面に、$T = 128$ は 128 トークンをまとめて処理する場面にあたる。

コードを書く前に時間を見積もる。物理コア 1 個の BF16 の行列積は matmul_rate の測定で約 72 TFLOPS、HBM の帯域は約 407 GB/s である。重みは BF16 で 1 要素が 2 バイトなので、ReLU² の 2 枚は $2 \times 4096 \times 2048 \times 2$ バイト $= 32$ MiB になり、読み込みの時間は約 82 µs である。演算は行列 1 枚につき積と和を 1 回ずつ数えて $T \times H \times I \times 2$ 回なので、ReLU² の 2 枚は $T = 128$ で約 4.3 GFLOP、72 TFLOPS で割ると約 60 µs である。SwiGLU は行列が 3 枚なのでどちらも 1.5 倍になる。

| 見積もり | ReLU² | SwiGLU |
|---|---|---|
| 重みのバイト数 | 2 枚、32 MiB | 3 枚、48 MiB |
| 重みの読み込みの時間、帯域 407 GB/s で割る | 約 82 µs | 約 124 µs |
| $T = 128$ の演算の回数 | 約 4.3 GFLOP | 約 6.4 GFLOP |
| $T = 128$ の演算の時間、72 TFLOPS で割る | 約 60 µs | 約 89 µs |

どちらの expert でも、重みの読み込みの時間が演算の時間より長いので、時間の下限を決めるのは重みの読み込みである。roofline の言葉では、下限が memory-bound の側にある。この章では、表の重みの読み込みの時間を重みのバイト数で決まる下限と呼ぶ。この下限は、物理コア 1 個で測った約 407 GB/s を帯域の上限とみなしたときの時間の下限で、カーネルがこの時間で終わるという予測ではない。

![expert 1 個の流れ。SBUF の xT から TensorE の up の行列積で PSUM へ、ScalarE と VectorE の活性化で bf16 に、transpose で hT に、down の行列積で y へ進む。w_up と w_gate と w_down は HBM から 128 × 512 の DMA で読む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/expert-flow-ja.png)
*図 49-1: expert 1 個の流れ*

図のとおり、カーネルは up の行列積、活性化、transpose、down の行列積の 4 つのステップでできている。重みは HBM から 128 行 × 512 列ずつ読み、入力と途中の値はすべて SBUF と PSUM の中に置いたままにする。transpose と down の射影の中身は次の章で読む。

# 入力を partition に並べる

TensorE の行列積は、$[128, M]$ の stationary と $[128, N]$ の moving という 2 つのタイルを掛けて $[M, N]$ の結果を PSUM に書く。2 つのタイルに共通する 128 の向きが partition で、掛けて足し合わせると消える縮約する次元をここに置く。$x W_\text{up}$ の縮約する次元は隠れ層の幅 $H$ なので、入力は転置した $x^\top = [H, T]$ で受け取り、$H$ を 128 行ずつに切って partition に並べる。

```python
def _rows_to_partitions(xt):
    """xt[K, T] -> SBUF [128, K / 128, T]: the contraction dimension K on the partitions, as TensorE needs it."""
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s
```

[入力を partition に並べる関数](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L8-L14) は、SBUF に $[128, K/128, T]$ の置き場を取り、縮約する次元 $K = 4096$ を 128 行ずつ 32 回の DMA で写す。`s[:, k, :]` は形が $[128, T]$ なので、そのまま TensorE の stationary に渡せる。入力は $T \le 128$ の BF16 なので、32 枚を合わせても最大 1 MiB で、up の射影が終わるまで SBUF に置いたまま使う。

# ワークショップ: 重みのバイト数だけから下限を計算する

:::message alert
**目標**: ReLU² と SwiGLU で、重みのバイト数だけから出した時間の下限がどれだけ違うかを、実機でのカーネルの正しさの確認とともに確かめる。
:::

:::message
**問い**: 重みの枚数からバイト数を出し、帯域で割って下限を計算するには、何を用意すればよいだろうか。
:::

:::details 答えの一例
ReLU² は $W_\text{up}$ と $W_\text{down}$ の 2 枚、SwiGLU は $W_\text{gate}$ を足した 3 枚を読む。重みの枚数を $m$ とすると、読むバイト数は $m \times H \times I \times 2$ で、$H = 4096$、$I = 2048$ は固定である。このバイト数を帯域 407 GB/s で割れば下限になる。`expert_relu2_t1`、`expert_relu2_t128`、`expert_swiglu_t1`、`expert_swiglu_t128` を実機で動かして `correct` を確かめつつ、この下限を計算すれば、重みの枚数が 1.5 倍になったときに下限がどれだけ動くかが分かる。実際に測った時間との比べ方は次の章で見る。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 4 つのケースを実行し、結果の JSON を `/tmp/nkiw-18a.jsonl` に書く。2 つ目のコマンドで、重みのバイト数から下限を計算する。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-18a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-18a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r expert_relu2_t1 expert_relu2_t128 expert_swiglu_t1 expert_swiglu_t128 2>/dev/null" | tee /tmp/nkiw-18a.jsonl
```

```bash
python3 - <<'EOF'
import json
H, I, BW = 4096, 2048, 407e9
mats = {"expert_relu2": 2, "expert_swiglu": 3}
print(f"H = {H}, I = {I}, BW = {BW / 1e9:.0f} GB/s")
print(f"{'case':20} {'correct':>7} {'mats':>5} {'bytes[MiB]':>11} {'bound[us]':>10}")
bounds = {}
for line in open("/tmp/nkiw-18a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    act = r["case"].rsplit("_", 1)[0]
    m = mats[act]
    b = m * H * I * 2
    bound = b / BW * 1e6
    bounds[r["case"]] = bound
    print(f"{r['case']:20} {str(r['correct']):>7} {m:5d} {b / 2**20:11.1f} {bound:10.1f}")
ratio = bounds["expert_swiglu_t1"] / bounds["expert_relu2_t1"]
print(f"swiglu bound / relu2 bound = {ratio:.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`mats` が読む重みの枚数、`bytes[MiB]` がそのバイト数、`bound` が帯域 407 GB/s で割った下限である。最後の行は SwiGLU と ReLU² の下限の比を示す。

```text
H = 4096, I = 2048, BW = 407 GB/s
case                 correct  mats  bytes[MiB]  bound[us]
expert_relu2_t1         True     2        32.0       82.4
expert_relu2_t128       True     2        32.0       82.4
expert_swiglu_t1        True     3        48.0      123.7
expert_swiglu_t128      True     3        48.0      123.7
swiglu bound / relu2 bound = 1.50
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$T = 1$ と $T = 128$ で `bound` は［ア］。ReLU² の下限は約［イ］µs、SwiGLU の下限は約［ウ］µs で、比は重みの枚数の比と同じ［エ］倍である。
:::

:::details 答えと解説
［ア］は変わらない、［イ］は 82.4、［ウ］は 123.7、［エ］は 1.5 である。

`bound` が $T$ によらないのは、下限が重みのバイト数だけから決まり、重みの枚数もバイト数もトークンの数 $T$ とは無関係だからである。SwiGLU の下限が ReLU² の 1.5 倍になるのは、読む重みの枚数が 2 枚から 3 枚に増え、$3 / 2 = 1.5$ になるからである。この下限は、カーネルが実際にこの時間で終わるという予測ではなく、帯域の上限から出した理論上の最短時間である。実際の測った時間がこの下限にどれだけ近いかは、次の章でカーネルの残りを書きながら確かめる。
:::

# 結果の考察

この章の本質は、expert の時間の下限が、重みのバイト数だけで決まることである。ReLU² と SwiGLU の違いは、活性化の式の複雑さではなく、読む重みの枚数の違いに現れる。SwiGLU は gate という 3 枚目の重みを読むので、同じ隠れ層の幅と中間の幅なら、下限は ReLU² の 1.5 倍になる。この下限は理論上の最短時間であり、実際のカーネルがここまで速く終わるとは限らない。

次の章では、up の射影、活性化の分岐、transpose、down の射影というカーネルの残りを NKI のコードで書き、実際に測った時間がこの下限からどれだけ離れているかを確かめる。
