---
title: "expert 1 個の計算の形と重みのバイト数による下限"
---

# はじめに

倉庫から道具を運んできて、客の品物を加工する工房を考える。客が 1 人でも 128 人でも、運ぶ道具の量は同じである。客が少ないうちは、加工よりも道具を運ぶ時間の方が長い。客が増えると加工の時間が伸び、やがて運ぶ時間を追い越す。

この章で扱う expert も同じ形をしている。道具が重み、倉庫が HBM、客がトークンにあたる。expert は、Mixture of Experts を略した MoE の層に何個も並ぶ小さなネットワークで、幅を広げる up の射影、活性化関数、幅を戻す down の射影からなる。

活性化関数は 2 つ扱う。ReLU を 2 乗する ReLU² では運ぶ重みは up と down の 2 つで済み、SwiGLU では gate という 3 つ目が要る。この章では、カーネルの残りを書く前に、運ぶ時間と加工の時間のどちらが下限を決めるかを式で予想する。

# expert 1 個の計算と形

トークンの数を $T$、隠れ層の幅を $H$、中間の幅を $I$ とする。$x$ は $[T, H]$ の入力、$W_\text{up}$ と $W_\text{gate}$ は $[H, I]$、$W_\text{down}$ は $[I, H]$ の重みである。

$$
\text{ReLU}^2:\quad y = \left(\max(x W_\text{up}, 0)\right)^2 W_\text{down}
$$

$$
\text{SwiGLU}:\quad y = \left(\operatorname{silu}(x W_\text{gate}) \odot x W_\text{up}\right) W_\text{down}
$$

$\odot$ は要素ごとの積、$\operatorname{silu}(z) = z \cdot \sigma(z)$、$\sigma(z) = 1 / (1 + e^{-z})$ はシグモイド関数である。この章のカーネルは $H = 4096$、$I = 2048$、重みと入力は BF16 で、$T = 1$ と $T = 128$ の 2 通りを測る。MoE の層は expert を何個も持ち、トークンごとに使う expert を少数だけ選ぶ。$T$ は層に入るトークンの総数ではなく、この expert に振り分けられたトークンの数である。$T = 1$ は 1 トークンずつ生成していてこの expert に 1 個だけ届いた場面、$T = 128$ は多くのトークンをまとめて処理し 128 個が届いた場面にあたる。

コードを書く前に時間を見積もる。見積もりには、これまでに物理コア 1 個で測った 2 つの値を使う。BF16 の行列積のスループットは 第 19 章 の約 72 TFLOPS、HBM から SBUF へ読む帯域は 第 6 章 の約 407 GB/s である。重みは BF16 で 1 要素が 2 バイトなので、ReLU² の 2 枚は $2 \times 4096 \times 2048 \times 2$ バイト $= 32$ MiB になり、読み込みの時間は約 82 µs である。演算は行列 1 枚につき積と和を 1 回ずつ数えて $T \times H \times I \times 2$ 回なので、ReLU² の 2 枚は $T = 128$ で約 4.3 GFLOP、72 TFLOPS で割ると約 60 µs である。SwiGLU は行列が 3 枚なのでどちらも 1.5 倍になる。

| 見積もり | ReLU² | SwiGLU |
|---|---|---|
| 重みのバイト数 | 2 枚、32 MiB | 3 枚、48 MiB |
| 重みの読み込みの時間、帯域 407 GB/s で割る | 約 82 µs | 約 124 µs |
| $T = 128$ の演算の時間、72 TFLOPS で割る | 約 60 µs | 約 89 µs |

DMA と TensorE は並行して動けるので、時間の下限は 2 つの時間の和ではなく長い方になる。$T = 128$ でも $T = 1$ でも重みの読み込みの方が長いので、下限を決めるのは重みの読み込みである。これは roofline の横軸で説明できる。行列 1 枚の演算は $2THI$ 回、重みは $2HI$ バイトなので、重み 1 バイトあたりの演算の回数は $2THI / (2HI) = T$ となり、トークンの数そのものである。roofline の折れ曲がる点は $72 \times 10^{12} / (407 \times 10^{9}) \approx 177$ で、行列の枚数は分子分母で消えるため境目は ReLU² でも SwiGLU でも同じである。$T$ が約 177 より小さければ読み込みの側に下限があり、この章で測る $T$ はどちらも小さいので、表の読み込みの時間を重みのバイト数で決まる下限と呼ぶ。この下限は、物理コア 1 個で測った約 407 GB/s より速くは読めないとみなした値で、起動や活性化の時間は含まない。

![expert 1 個の流れ。SBUF の xT から TensorE の up の行列積で PSUM へ、ScalarE と VectorE の活性化で bf16 に、transpose で hT に、down の行列積で y へ進む。w_up と w_gate と w_down は HBM から 128 × 512 の DMA で読む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/expert-flow-ja.png)
*図 49-1: expert 1 個の流れ*

計算としては up の射影、活性化、down の射影の 3 つだが、カーネルではその間に transpose が入り、4 つのステップになる。up の行列積の結果 $[T, I]$ は partition に $T$ が並ぶが、次の down の行列積で足し合わせて消えるのは $I$ なので、向きを入れ替える必要がある。重みは HBM から 128 行 × 512 列ずつ読み、入力は最初に 1 回だけ HBM から SBUF に読む。途中の値は HBM に戻さず SBUF と PSUM の中だけで受け渡し、transpose と down の射影のコードは次の章で読む。

# 入力を partition に並べる

TensorE の行列積は、$[128, M]$ の stationary と $[128, N]$ の moving という 2 つのタイルを掛けて $[M, N]$ の結果を PSUM に書く。2 つのタイルに共通する 128 の向きが partition で、掛けて足し合わせると消える縮約する次元をここに置く。$x W_\text{up}$ の縮約する次元は隠れ層の幅 $H$ なので、入力は転置した $x^\top = [H, T]$ で受け取り、$H$ を 128 行ずつに切って partition に並べる。この章のカーネルは $x^\top$ のタイル $[128, T]$ を stationary、重みのタイル $[128, 512]$ を moving に置き、1 回の行列積で $[T, 512]$ の途中の和を作る。$H$ の向きの 32 枚分を PSUM に足し込むと $x W_\text{up}$ の 512 列分が完成し、$I = 2048$ なのでこれを 4 回繰り返す。

```python
def _rows_to_partitions(xt):
    """xt[K, T] -> SBUF [128, K / 128, T]: the contraction dimension K on the partitions, as TensorE needs it."""
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s
```

[入力を partition に並べる関数](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L8-L14) は、SBUF に $[128, K/128, T]$ の置き場を取り、$K = 4096$ を 128 行ずつ 32 回の DMA で写す。`s[:, k, :]` の形は $[128, T]$ で、そのまま stationary に渡せる。入力は $T \le 128$ の BF16 なので、32 枚を合わせても最大 1 MiB しかない。

# ワークショップ: トークンの数と重みの枚数で下限がどう動くかを予想する

:::message alert
**目標**: トークンの数と重みの枚数を変えたとき、重みのバイト数で決まる時間の下限がどう動くかを式で予想する。あわせて、次の章で時間を比べる 4 つのケースが、実機で正しい答えを出すことを確かめる。
:::

:::message
**問い**: トークンの数を 1 から 128 に増やすと、expert 1 個の時間の下限は何倍になるだろうか。行列を 2 枚から 3 枚に増やすとどうだろうか。計算する前に予想しよう。
:::

:::details 答えの一例
トークンの数を 128 倍にしても下限は変わらない。読む重みの量は同じで、演算の時間が 128 倍になってもまだ読み込みより短い。行列を 3 枚にすると読む重みが 1.5 倍になり、下限も 1.5 倍になる。確かめるには、行列の枚数を $m$ として読み込みの時間 $2mHI / (407 \times 10^9)$ 秒と演算の時間 $2mTHI / (72 \times 10^{12})$ 秒を比べ、長い方を見ればよい。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドで 4 つのケースを実行し、結果の JSON を `/tmp/nkiw-18a.jsonl` に書く。2 つ目のコマンドで、重みのバイト数と演算の回数から時間を計算する。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r expert_relu2_t1 expert_relu2_t128 expert_swiglu_t1 expert_swiglu_t128 2>/dev/null" | tee /tmp/nkiw-18a.jsonl
```

```bash
python3 - <<'EOF'
import json
H, I, BW, PEAK = 4096, 2048, 407e9, 72e12
mats = {"expert_relu2": 2, "expert_swiglu": 3}
print(f"{'case':20} {'correct':>7} {'mats':>4} {'MiB':>5} {'FLOP/B':>6} {'read[us]':>8} {'comp[us]':>8} {'bound/T':>8}")
for line in open("/tmp/nkiw-18a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    act, t = r["case"].rsplit("_t", 1)
    m, T = mats[act], int(t)
    b = m * H * I * 2
    flop = m * T * H * I * 2
    read, comp = b / BW * 1e6, flop / PEAK * 1e6
    print(f"{r['case']:20} {str(r['correct']):>7} {m:4d} {b / 2**20:5.1f} {flop / b:6.1f} {read:8.1f} {comp:8.1f} {max(read, comp) / T:8.2f}")
print(f"read = comp at T = {PEAK / BW:.0f}")
EOF
```
:::

コマンドの結果の一例を示す。`mats` は読む重みの枚数、`MiB` はそのバイト数、`FLOP/B` は重み 1 バイトあたりの演算の回数である。`read[us]` と `comp[us]` は読み込みと演算の時間、`bound/T` は長い方をトークンの数で割った 1 トークンあたりの下限である。最後の行は 2 つの時間が等しくなるトークンの数である。

```text
case                 correct mats   MiB FLOP/B read[us] comp[us]  bound/T
expert_relu2_t1         True    2  32.0    1.0     82.4      0.5    82.44
expert_relu2_t128       True    2  32.0  128.0     82.4     59.7     0.64
expert_swiglu_t1        True    3  48.0    1.0    123.7      0.7   123.66
expert_swiglu_t128      True    3  48.0  128.0    123.7     89.5     0.97
read = comp at T = 177
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$T$ を 1 から 128 に増やすと、`read[us]` は［ア］が、`comp[us]` は増える。それでも $T = 128$ で長いのは［イ］の時間である。`FLOP/B` の値は［ウ］と等しく、これが約［エ］を超えると長い方が入れ替わる。ReLU² の 1 トークンあたりの下限は、82.44 µs から［オ］µs に下がる。
:::

:::details 答えと解説
［ア］は変わらない、［イ］は重みの読み込み、［ウ］はトークンの数 $T$、［エ］は 177、［オ］は 0.64 である。

重みは、トークンが 1 個でも 128 個でも同じ量を 1 回読むため、読み込みの時間は $T$ によらない。演算は $T$ に比例するので、約 177 を超えると演算が下限を決める。SwiGLU は行列が 3 枚で読み込みも演算も 1.5 倍になるため、入れ替わる点は動かない。
:::

# 結果の考察

この章の本質は、expert に届くトークンが少ないうちは、演算ではなく重みの転送が時間の下限を決めることである。重みはトークンが何個でも同じ量を読むので、まとめて処理するほど 1 個あたりの負担は軽くなる。まとめる数を増やし続けるといずれ演算の方が長くなり、下限を決めるものが入れ替わる。

SwiGLU は gate という 3 枚目の重みを読むので、同じ幅の ReLU² より下限が長い。活性化そのものの時間は下限に入っていない。ここまで実機で確かめたのはカーネルが正しい答えを出すことだけで、時間はまだ予想である。

次の章では、活性化の分岐、transpose、down の射影というカーネルの残りを NKI のコードで書き、測った時間がこの下限からどれだけ離れているか、その差がどこから来るかを確かめる。
