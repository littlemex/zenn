---
title: "MoE の expert 1 個を NKI で書き ReLU² と SwiGLU を比べる"
---

# はじめに

この章では、Mixture of Experts を略した MoE の層にある expert 1 個を、1 本の NKI カーネルとして書く。expert は、重みの行列で幅を広げる up の射影、活性化関数、重みの行列で幅を戻す down の射影の 3 段でできた小さな FFN である。ここまでの章で別々に見てきた DMA、TensorE、ScalarE、VectorE、transpose、PSUM の使い方が、1 本のカーネルの中で全部つながる。

扱う活性化関数は 2 つある。1 つは ReLU を 2 乗する ReLU² で、重みの行列は up と down の 2 枚で済む。もう 1 つは SwiGLU で、gate という 3 枚目の行列を読み、gate 側に SiLU を当ててから up 側と要素ごとに掛ける。この章を読み終えると、2 つの違いが NKI のコードのどの行に現れ、実行時間のどこに効くかを、roofline の言葉で説明できるようになる。

# expert 1 個の計算と形

expert 1 個は、トークンの数を $T$、隠れ層の幅を $H$、中間の幅を $I$ として次の式で書ける。$x$ は $[T, H]$ の入力、$W_\text{up}$ と $W_\text{gate}$ は $[H, I]$、$W_\text{down}$ は $[I, H]$ の重みである。

$$
\text{ReLU}^2:\quad y = \left(\max(x W_\text{up}, 0)\right)^2 W_\text{down}
$$

$$
\text{SwiGLU}:\quad y = \left(\operatorname{silu}(x W_\text{gate}) \odot x W_\text{up}\right) W_\text{down}
$$

$\odot$ は要素ごとの積で、$\operatorname{silu}(z) = z \cdot \sigma(z)$ である。この章のカーネルは $H = 4096$、$I = 2048$、重みと入力は BF16 で、$T = 1$ と $T = 128$ の 2 通りを測る。$T = 1$ は推論の decode で 1 トークンずつ進む場面に、$T = 128$ は 128 トークンをまとめて処理する場面にあたる。

数で見ると、2 つの違いははっきりしている。重みのバイト数は、ReLU² が $2 \times 4096 \times 2048 \times 2 = 32$ MiB、SwiGLU が 3 枚分の 48 MiB である。演算の回数は $T = 128$ でも ReLU² が $2 \times 128 \times 4096 \times 2048 \times 2 \approx 4.3$ GFLOP で、物理コア 1 個の BF16 の約 72 TFLOPS で割ると約 60 µs にしかならない。一方、32 MiB を物理コア 1 個で測った HBM の帯域の約 407 GB/s で読むと約 82 µs かかる。$T = 128$ までは演算より重みの読み込みの方が長く、どちらの expert も memory-bound である。

![expert 1 個の流れ。SBUF の xT から TensorE の up の行列積で PSUM へ、ScalarE と VectorE の活性化で bf16 に、transpose で hT に、down の行列積で y へ進む。w_up と w_gate と w_down は HBM から 128 × 512 の DMA で読む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch17-expert-flow.png)

図のとおり、カーネルは 4 つの段でできている。重みは HBM から 128 行 × 512 列ずつ読み、入力と途中の値はすべて SBUF と PSUM の中に置いたままにする。

# 入力を partition に並べる

TensorE は、縮約する次元を SBUF の partition の向きに置いた 2 つの行列を受け取る。$x W_\text{up}$ の縮約する次元は $H$ なので、入力は $[T, H]$ ではなく転置した $x^\top = [H, T]$ で受け取り、$H$ を 128 行ずつに切って partition に並べる。

```python
def _rows_to_partitions(xt):
    """xt[K, T] -> SBUF [128, K / 128, T]: the contraction dimension K on the partitions, as TensorE needs it."""
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s
```

[入力を partition に並べる関数](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L8-L14)は、SBUF に $[128, K/128, T]$ の置き場を 1 つ取り、$K = 4096$ を 128 行ずつ 32 回の DMA で写す。`s[:, k, :]` は k 番目の 128 行で、そのまま TensorE の stationary 側に渡せる形になる。入力は $T \le 128$ なので、32 枚を合わせても SBUF の 28 MiB に対して最大 1 MiB で、この章のあいだずっと SBUF に置いておける。

# 1 つの PSUM バンクに縮約を積む

up の射影の結果 $[T, I]$ は、PSUM のバンクの幅に合わせて 512 列ずつに切って作る。PSUM の 1 つのバンクには FP32 で 512 個の値が並び、TensorE はその中で部分和を足し込み続けられる。

```python
def _project(s, w, c, accumulate_into):
    """accumulate_into[T, 512] = sum_k s[:, k, :].T @ w[k*128:(k+1)*128, c*512:(c+1)*512]."""
    KB = s.shape[1]
    for k in range(KB):
        m = nl.ndarray((P, CW), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, c * CW:(c + 1) * CW])
        nisa.nc_matmul(dst=accumulate_into, stationary=s[:, k, :], moving=m, accumulate=k > 0)
```

[512 列ぶんの射影](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L17-L23)は、縮約する 4096 行を 128 行ずつに分けて 32 回の行列積を重ねる。k 回目のループは、重みの 128 行 × 512 列を 1 回の DMA で SBUF の `m` に読み、`nc_matmul` で `s[:, k, :]` と掛けて PSUM に足す。`accumulate=k > 0` は、最初の 1 回だけ PSUM を上書きし、2 回目からは前の部分和に足すという指定である。32 回が終わると PSUM には $x W[:, 512c : 512(c+1)]$ の 512 列が FP32 で残る。

重みの読み込みは、この関数の DMA だけで決まる。1 回の DMA は $128 \times 512 \times 2 = 128$ KiB で、ReLU² の up は 4 つの 512 列のそれぞれで 32 回、つまり 128 回の DMA になる。

# 活性化の行が ReLU² と SwiGLU の分かれ目

2 つの expert の違いは、PSUM の結果を SBUF の $h$ に変える次の数行に集まっている。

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

[活性化の分岐](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L40-L52)の ReLU² 側は、ScalarE の `activation` が PSUM の `pu` を直接読んで ReLU を当て、VectorE の `tensor_tensor` が同じ値どうしを掛けて 2 乗にする。2 乗の結果は BF16 の `hb` に書かれるので、FP32 から BF16 への変換もこの 1 命令で済む。PSUM から HBM へ一度も戻さずに活性化を当てるところは、カーネル融合の章で見た形そのものである。

SwiGLU 側は、`_project` をもう 1 回呼んで gate の 512 列を別の PSUM バンク `pg` に作る。ScalarE が `pg` に SiLU を当て、VectorE が SiLU の結果と up の `pu` を掛ける。違いは 2 点に絞れる。1 つは gate の行列を読む DMA と行列積が 512 列ごとに 32 回ずつ増えること、もう 1 つは要素ごとの積の相手が自分自身ではなく別の PSUM バンクになることである。ScalarE と VectorE の命令の数はどちらも 512 列ごとに 1 回ずつで変わらない。

PSUM のバンクは 8 個しかない。SwiGLU は 1 つの 512 列のために `pu` と `pg` の 2 バンクを同時に使うので、PSUM の使い方は ReLU² の 2 倍になる。この章の大きさでは 8 バンクに収まるが、`I` の 512 列をいくつも同時に進めて重ね合わせたいときは、この 2 倍が先に効く。

# transpose して down の縮約を partition に移す

down の射影の縮約する次元は $I$ である。ところが `hb` は $[T, I]$ で、$I$ は free の向きに並んでいる。そこで TensorE の transpose で $h^\top = [I, T]$ に直し、$I$ を partition の向きに移してから down の行列積に渡す。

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

[transpose と down の射影](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L53-L62)は、$I = 2048$ を 128 列ずつ 16 回 transpose する。`nc_transpose` は TensorE で単位行列との行列積として動くので、結果はいったん PSUM に出て、VectorE の `tensor_copy` で SBUF の `hT` に移る。そのあと down の射影は $H = 4096$ の 8 つの 512 列のそれぞれで、縮約の 16 回を積む。down の DMA は $8 \times 16 = 128$ 回で、ReLU² と SwiGLU で同じである。

ここまでで DMA の回数を数え直すと、ReLU² は up の 128 回と down の 128 回で 256 回、SwiGLU は gate の 128 回が足されて 384 回になる。どれも 128 KiB の DMA である。

# 測った時間と重みのバイト数の下限

trn2.48xlarge の物理コア 1 個で、`workshop.py` の 4 つのケースを測った。時間はデバイスの時計で 20 回の平均で、1 回の起動に約 16 µs の固定の費用を含む。出力はどれも NumPy の計算と相対誤差 $3 \times 10^{-2}$ の範囲で一致した。

| ケース | 重み | 時間 $T=1$ | 時間 $T=128$ |
|---|---|---|---|
| `expert_relu2` | 2 枚、32 MiB | 239.6 µs | 244.4 µs |
| `expert_swiglu` | 3 枚、48 MiB | 339.2 µs | 344.4 µs |

![expert の時間と重みのバイト数による下限の比較。ReLU² は下限 82 µs に対して 240 µs と 244 µs、SwiGLU は下限 124 µs に対して 339 µs と 344 µs。どちらも達成した帯域は約 150 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch17-expert-bounds.png)

この表から 3 つのことが読み取れる。

1 つ目に、$T = 1$ と $T = 128$ の差は 5 µs ほどしかない。トークンを 128 倍にしても時間がほとんど変わらないのは、時間を決めているのが演算ではなく重みの読み込みだからである。memory-bound の領域では、同じ重みを読むあいだに処理するトークンを増やすほど、1 トークンあたりの費用が下がる。

2 つ目に、SwiGLU は ReLU² より 99.6 µs 長い。差は 3 枚目の行列の 16 MiB と、それを読む 128 回の DMA にあたる。16 MiB を 99.6 µs で読んだと見ると約 168 GB/s で、カーネル全体で達成した帯域とほぼ同じである。活性化の命令の数は変わらないので、増えた時間はほぼすべて gate の重みの読み込みで説明できる。重みのバイト数で決まる roofline の下限で見ても、ReLU² の 82 µs に対して SwiGLU は 124 µs で、比は 1.5 倍になる。測った時間の比は $339.2 / 239.6 \approx 1.42$ で、起動の固定の 16 µs を除くと $323 / 224 \approx 1.44$ と、下限の比に近い。

3 つ目に、測った時間は下限の約 3 倍ある。起動の固定の時間を除いた時間で重みのバイト数を割ると、ReLU² で約 150 GB/s、SwiGLU で約 156 GB/s で、物理コア 1 個が DMA を 1 本の流れとして読むときの約 407 GB/s の 4 割に届かない。差の理由は、このカーネルが 128 KiB の DMA を 1 回ずつ発行し、`_project` のループの中で読み込みの直後にその重みを使う形で書かれていることにある。DMA の章で見たとおり、1 回の DMA が運ぶバイト数が小さいほど命令ごとの固定の費用が目立ち、同時に流れている DMA が少ないほど待ち時間が埋まらない。このカーネルは読みやすさを優先して、重みの先読みも、DMA を大きくまとめることもしていない。

<!-- NEED-CASE: expert with 512 KiB weight DMAs (128 rows x 2048 cols per instruction) and a 2-4 slot prefetch ring for w_up / w_down, T=1 and T=128, ReLU2 and SwiGLU, to show how close the expert gets to the 82 / 124 µs bound. -->

この 3 つ目の差を縮める手は、パイプラインと allocation の章、DMA の章で見た手と同じである。重みの DMA を 512 KiB 以上にまとめ、次の 128 行を前の行列積のあいだに読み始めればよい。どちらの手も、ReLU² と SwiGLU の比は変えない。gate の 3 枚目を読むという仕事が残るかぎり、memory-bound の expert では SwiGLU が ReLU² の約 1.5 倍の重みを読む。

# ReLU² と SwiGLU をどう選ぶか

NKI のコードから見ると、2 つの活性化の違いはモデルの精度ではなく、読むバイト数と使う PSUM のバンクの数に現れる。整理すると次のとおりである。

| 項目 | ReLU² | SwiGLU |
|---|---|---|
| 読む重み | $W_\text{up}$、$W_\text{down}$ の 2 枚 | $W_\text{gate}$ を足した 3 枚 |
| up 側の行列積と DMA | 512 列ごとに 32 回 | 512 列ごとに 64 回 |
| 活性化の命令 | ScalarE の ReLU、VectorE の 2 乗 | ScalarE の SiLU、VectorE の積 |
| 512 列ごとに使う PSUM バンク | 1 | 2 |
| memory-bound の下限の比 | 1 | 1.5 |

同じ中間の幅 $I$ で比べると、SwiGLU は重みが 1.5 倍になる。モデルを設計するときに SwiGLU の $I$ を ReLU² の 3 分の 2 にして重みの総量をそろえる、という考え方もある。その場合は重みのバイト数がそろうので、memory-bound の下限もそろう。どちらを選ぶかは精度で決めることで、カーネルが言えるのは、同じ $I$ なら 1.5 倍の重みを読むという事実と、その 1.5 倍が実行時間にほぼそのまま出るという測定である。

expert の時間を下限に近づけたあとで次に効くのは、そもそも読む重みを減らす手である。次の章では、使われない行を読まずに飛ばす方法を、indirect DMA のコードで見る。

# まとめ

expert 1 個は、up の射影を PSUM に積み、ScalarE と VectorE で活性化を当て、transpose で縮約の向きを変えてから down の射影を積む、という 4 段の NKI カーネルで書ける。$H = 4096$、$I = 2048$ では $T = 128$ までは重みの読み込みで時間が決まり、SwiGLU は gate の 3 枚目の重みを読むぶん、ReLU² より約 1.4 倍長い 339.2 µs になった。
