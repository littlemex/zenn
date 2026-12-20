---
title: "RMSNorm と QKV 射影を 1 つのカーネルにする"
---

# はじめに

前の章では、行列積と relu の 2 つの演算を融合した。この章では、Transformer の各ブロックの入口で実際に隣り合う 2 つの処理、RMSNorm と QKV 射影を 1 つのカーネルにまとめる。

RMSNorm は、トークンのベクトルを、その要素の 2 乗の平均の平方根で割って大きさをそろえる正規化である。RMS は root mean square を略した名前で、2 乗の平均の平方根を指す。QKV 射影は、正規化したベクトルに重みの行列を掛けて、attention で使う query、key、value の 3 つのベクトルを作る行列積である。

この 2 つの融合は、前の章の融合より 2 つの点で難しい。1 つ目は、RMSNorm がベクトルの全要素を足し合わせる集計を含むことである。2 つ目は、RMSNorm に都合のよいデータの並び方と、行列積に必要な並び方が食い違うことである。この章の目的は、この 2 つの難しさを NKI の命令でどう解くかを、コードを 1 行ずつ読んで理解することである。最後に、融合した場合と HBM を往復させた場合の時間を、トークン 1 個と 128 個で比べる。

# 計算の中身

トークン 1 個の入力を $H$ 次元のベクトル $x$ とする。RMSNorm は、まず全要素の 2 乗の平均を取る。

$$
\mathit{ms} = \frac{1}{H} \sum_{i=1}^{H} x_i^2
$$

次に、各要素をその平方根で割り、学習した倍率 $g_i$ を掛ける。$\varepsilon$ は 0 で割らないための小さな値で、この本では $10^{-6}$ にした。

$$
\hat{x}_i = \frac{x_i}{\sqrt{\mathit{ms} + \varepsilon}}\, g_i
$$

最初の式は全要素を 1 つの値に畳む集計で、2 つ目の式は要素ごとの演算である。RMSNorm はこの 2 種類の計算でできている。

QKV 射影は、正規化した $\hat{x}$ に重み $W$ を掛ける行列積である。

$$
\text{out} = \hat{x}\, W
$$

$W$ は $[H, N]$ の行列で、$N$ は query、key、value の次元を合わせた幅である。この本のカーネルでは $H = 4{,}096$、$N = 384$ とした。実際のモデルの $N$ はもっと大きいが、384 なら結果が PSUM の bank 1 個に収まり、カーネルが短くなる。$N$ を大きくする書き方は、タイリングの章で扱う。

RMSNorm は、要素を 1〜2 回触るだけの計算なので、演算強度が低く、単体ではメモリで決まる。正規化した $\hat{x}$ を HBM に書いて、射影のカーネルが読み直すと、その往復が丸ごと足される。そこで、$\hat{x}$ を HBM に出さず、そのまま行列積の入力にする。これがこの章の融合である。

# 2 つの処理の並び方の食い違い

RMSNorm の集計は、トークンごとに $H$ 個の要素を足し合わせる。ScalarE と VectorE は、自由な次元に沿って足し合わせる命令を持っている。前の章までで見たとおり、自由な次元はパーティションの中で要素が並ぶ次元である。つまり、トークンをパーティションの次元に、$H$ を自由な次元に置くと、1 つのパーティションの中でそのトークンの $H$ 個の要素を足し合わせられる。$x$ を $[T, H]$ の形で SBUF に置くのが、RMSNorm には都合がよい。

一方、行列積は TensorE がパーティションの次元で縮約する。$\hat{x} W$ の縮約の次元は $H$ なので、stationary に渡す $\hat{x}$ は $H$ をパーティションの次元に置いた $[H, T]$ の形でなければならない。しかも TensorE の 1 命令はパーティション 128 個分までしか縮約しないので、$[128, T]$ のタイルを $H/128 = 32$ 枚に分けて渡す。

2 つの処理で、必要な並び方が行と列で逆になっている。この食い違いを埋めるのが、行と列を入れ替える転置の命令 `nisa.nc_transpose` である。[nc_transpose の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_transpose.html)によると、この命令はパーティションの次元と自由な次元を入れ替える。TensorE で実行すると、単位行列との行列積として計算され、結果は PSUM に書かれる。TensorE で扱えるのは $[128, 128]$ までのタイルである。VectorE でも実行できるが、扱えるのは $[32, 32]$ までになる。

ほかの解き方もある。DMA は HBM から SBUF へ運ぶときに転置できるので、$x$ を最初から $[H, T]$ の形で読むこともできる。ただしその場合、RMSNorm の集計がパーティションをまたぐ足し算になり、ScalarE と VectorE の自由な次元に沿った集計の命令が使えなくなる。この本のカーネルは、$[T, H]$ で読んで RMSNorm を済ませ、TensorE で転置する方を選んだ。

# コードを読む

カーネルは [kernels/combine.py の rmsnorm_qkv](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/combine.py#L78-L115) である。前半の RMSNorm と、後半の転置と行列積に分けて読む。

![rmsnorm_qkv の命令の流れ。1 は DMA で x と g を SBUF へ、2 は ScalarE の 2 乗と行の和、3 は ScalarE の rsqrt、4 は VectorE で x と r と g の積を BF16 にする、5 は TensorE の 32 枚の転置、6 は TensorE の 32 枚の行列積、7 は VectorE の PSUM からの写し、8 は DMA で HBM へ。hbm の場合は 4 と 5 の間に HBM の往復が入る](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/rmsnorm-qkv-flow.png)

## RMSNorm の部分

```python
    T, H = x.shape
    N = w.shape[1]
    xs = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    gs = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=x)
    nisa.dma_copy(dst=gs, src=g)
    sq = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=xs, reduce_op=nl.add, reduce_res=ss)
    rr = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rr, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=1e-6)
    y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=y, data=xs, op0=nl.multiply, operand0=rr, op1=nl.multiply, operand1=gs)
```

[kernels/combine.py の rmsnorm_qkv の前半](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/combine.py#L84-L96)

入力の `x` は $[T, H]$ の FP32 で、トークンが行に並んでいる。`g` は倍率で、この本のカーネルでは簡単のため `x` と同じ $[T, H]$ の形で渡している。実際のモデルの倍率は $H$ 個の値をすべてのトークンで共有する。

最初の 2 つの `dma_copy` で、`x` と `g` をそのまま SBUF の `xs` と `gs` に運ぶ。SBUF の配列の最初の次元はパーティションなので、トークンがパーティションに、$H$ が自由な次元に並ぶ。トークン 128 個なら、1 回の DMA で 1 パーティションあたり 16 KiB を運ぶことになり、DMA の章の基準で十分に大きい。

`nisa.activation_reduce` が集計の命令である。ScalarE で、`xs` の各要素に `op=nl.square` で 2 乗をかけ、その結果を `reduce_op=nl.add` で自由な次元に沿って足し合わせ、`reduce_res=ss` に書く。`ss` は $[T, 1]$ で、トークンごとの $\sum_i x_i^2$ が入る。2 乗した値そのものは `dst=sq` に書かれるが、このカーネルでは使わない。2 乗と足し合わせが 1 つの命令で済むので、2 乗した値を読み直す命令が要らない。

次の `nisa.activation` は、ScalarE の式 $f(x \cdot \text{scale} + \text{bias})$ を使って、平方根の逆数を 1 命令で計算している。`data=ss`、`scale=1.0 / H`、`bias=1e-6`、`op=nl.rsqrt` なので、計算されるのは次の値である。

$$
r = \frac{1}{\sqrt{\mathit{ss} / H + \varepsilon}}
$$

$H$ で割って平均にすること、$\varepsilon$ を足すこと、平方根を取ること、逆数にすることの 4 つが、1 つの命令に入っている。

`nisa.scalar_tensor_tensor` は、VectorE で $(x \times r) \times g$ を計算する。`op0=nl.multiply, operand0=rr` が 1 つ目の掛け算で、`rr` は $[T, 1]$ なので、各トークンの $r$ がそのパーティションの全要素に配られる。`op1=nl.multiply, operand1=gs` が 2 つ目の掛け算である。前の章で見たとおり、この配りは追加の時間なしで行われる。

書き込み先の `y` は BF16 である。計算は FP32 で行われ、書き込むときに BF16 に丸められる。次の行列積の入力を BF16 にするための型の変換が、この命令の中で済んでいる。

## HBM を往復させる場合

```python
    if mode == "hbm":
        nisa.dma_copy(dst=scratch, src=y)
        y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=y, src=scratch)
```

[kernels/combine.py の rmsnorm_qkv の往復の部分](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/combine.py#L97-L100)

`mode="hbm"` のときだけ、正規化した `y` を HBM の `scratch` に書き、別の SBUF の配列に読み戻す。RMSNorm と射影を別々のカーネルにしたときに起きることを、1 つのカーネルの中で再現した形である。前の章の `mm_relu` と同じ作りで、違いは往復させるのが正規化の結果だという点だけである。

## 転置と行列積の部分

```python
    yT = nl.ndarray((P, H // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(H // P):
        pt = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=y[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=yT[:, j, :], src=pt, engine=nisa.engine.vector)
    ps = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(H // P):
        m = nl.ndarray((P, N), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=yT[:, k, :], moving=m, accumulate=k > 0)
    o = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=o)
    return out
```

[kernels/combine.py の rmsnorm_qkv の後半](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/combine.py#L101-L115)

`yT` は、転置した結果を置く SBUF の $[128, H/128, T]$ の配列である。2 番目の次元が 32 枚のタイルの番号で、`yT[:, j, :]` が $j$ 枚目の $[128, T]$ のタイルになる。前の章の `_load_stationary` と同じ形で、そのまま行列積の stationary に渡せる。

最初のループは 32 回まわる。`y[:, j * P:(j + 1) * P]` は、`y` の $[T, 128]$ の部分で、$H$ のうち $j$ 番目の 128 列にあたる。`nc_transpose` は、これを TensorE で $[128, T]$ に入れ替え、PSUM の `pt` に書く。TensorE の結果は PSUM にしか書けないので、VectorE の `tensor_copy` で SBUF の `yT[:, j, :]` に写す。

2 つ目のループは、前の章の `mm_relu` と同じ行列積である。重み `w` を 128 行ずつ運び、`yT` の $j$ 枚目のタイルを stationary に、重みを moving にして、PSUM の `ps` に 32 回足し込む。最後に VectorE で PSUM から SBUF に写し、DMA で HBM に書く。

正規化した値は、`y` から `pt` を経て `yT` に移り、そのまま行列積に入る。融合した場合、この値は一度も HBM に出ない。

# 測った値

トークン数 $T$ を 1 と 128 にし、融合した場合と HBM を往復させた場合を測った。1 つの物理コアで、起動の約 16 µs を含むデバイスの時計の値である。4 つとも結果は NumPy と一致した。比べる値は、NumPy で RMSNorm を計算し、BF16 に丸めてから重みを掛けたものである。

| トークン数 | 融合した場合 | HBM を往復させた場合 | 差 |
|---|---|---|---|
| 1 | 41.3 µs | 44.5 µs | 3.2 µs |
| 128 | 42.0 µs | 57.1 µs | 15.1 µs |

トークン 128 個では、融合で 15.1 µs、往復させた場合の約 26% が縮んだ。トークン 1 個では 3.2 µs で、約 7% だった。

## トークン数が 128 倍でも時間がほぼ同じ理由

融合した場合、トークン 1 個の 41.3 µs と 128 個の 42.0 µs は、0.7 µs しか違わない。トークン数が 128 倍になっても時間がほぼ変わらない理由を、部品ごとに見積もって確かめる。

重みは $[4096, 384]$ の BF16 で 3 MiB あり、32 回の DMA で運ばれる。1 回は 96 KiB で、1 パーティションあたり 768 B である。DMA の章の基準では小さな DMA なので、時間は回数で決まる。前の章の `mm_relu` で出した 1 回あたり約 0.77 µs を使うと、約 25 µs になる。起動の 16 µs と合わせて約 41 µs で、測った値とほぼ合う。重みの DMA の回数は、トークン数によらない。

TensorE は、行列積が 32 回で、moving の列は 384 本なので、$32 \times 384 \div 2.4\,\text{GHz} \approx 5.1$ µs である。転置も 32 回あり、トークン 128 個なら 1 回 128 サイクル、トークン 1 個なら最小の 64 サイクルで、合わせて 1〜2 µs である。

ScalarE と VectorE の RMSNorm の部分は、パーティションごとに $H = 4{,}096$ 個の要素を処理する。前の章の測定から、ScalarE の 2 乗と集計は約 1.8 µs、VectorE の $(x \times r) \times g$ は FP32 で約 2.1 µs と見積もれる。この時間は、パーティションの数、つまりトークン数によらない。トークン 1 個のときは 128 本の通り道のうち 1 本しか働かず、トークン 128 個のときは 128 本すべてが働くが、どちらも同じ時間がかかる。

つまり、このカーネルの時間は、重みの DMA の回数と起動の時間でほぼ決まり、トークン数に関わる部分は小さい。トークン数を増やしても時間がほとんど増えないので、トークン 1 個あたりの時間は、トークンが多いほど短くなる。

このカーネルをさらに速くするには、重みの DMA をまとめるのが先である。例えば、重みを $[128, 32, 384]$ の形で 1 回の DMA で運べば、1 パーティションあたり 24 KiB になり、DMA の回数は 32 分の 1 になる。DMA を大きくまとめる書き方は、タイリングの章で扱う。

## 往復の時間

HBM を往復させた場合に増えた時間を見る。

トークン 1 個では、往復させる `y` は $[1, 4096]$ の BF16 で 8 KiB しかない。8 KiB を書いて読む時間は、帯域から出すと 0.1 µs にも満たない。それでも 3.2 µs 増えた。前の章の `mm_relu` と同じく、依存の鎖の上にある 2 回の DMA を待つ時間が、増えた時間の大部分である。

トークン 128 個では、`y` は $[128, 4096]$ の BF16 で 1 MiB ある。書いて読むので 2 MiB、約 2.1 MB を運ぶ。約 405 GB/s で割ると約 5.2 µs で、トークン 1 個のときの待ち時間の約 3 µs を足すと約 8 µs になる。実測の 15.1 µs は、この見積もりより約 7 µs 長い。

<!-- NEED-CASE: neuron-explorer capture of rmsnorm_qkv_hbm_t128 and rmsnorm_qkv_fused_t128 on one physical core, to see where the 15.1 µs goes (DMA write, DMA read, the wait before the first transpose) and why it exceeds the 2 MiB / 405 GB/s + ~3 µs estimate by ~7 µs. -->

残りの約 7 µs の内訳は、デバイスの時計で全体の時間を測るこの方法では分けられない。考えられるのは、往復の DMA がほかの DMA、例えば重みの DMA と同じ部品を取り合うこと、往復を待つ間に転置と行列積が始められないことの 2 つである。どちらが効いているかは、命令ごとの時間の帯を取れば分かる。プロファイラの章で、その読み方を扱う。

ここで言えるのは、往復させる量が大きいほど融合の効き目が大きいことである。トークン 1 個では、往復は待ち時間だけで 3.2 µs だった。トークン 128 個では、運ぶバイト数の分が加わって 15.1 µs になった。

# 融合のときに気をつけること

この章のカーネルから、融合を書くときに気をつけることを 3 つ挙げる。

1 つ目は、集計の向きである。ScalarE と VectorE は、自由な次元に沿ってしか集計できない。集計したい次元を自由な次元に置くように、データを読む形を決める。

2 つ目は、並び方の食い違いを埋める命令の時間である。この章のカーネルは、TensorE の転置を 32 回と、PSUM から SBUF への写しを 32 回出している。転置はどちらも小さな命令なので、1 回ごとの固定の時間が積み重なる。並び方の食い違いが大きいと、融合で消えた往復より、転置の時間の方が長くなることもある。

3 つ目は、数値の扱いである。この章のカーネルは、正規化した値を BF16 に丸めてから行列積に入れている。FP32 のまま入れると TensorE の時間が延び、BF16 に丸めると誤差が入る。融合すると計算の順番も変わるので、別々のカーネルで計算した結果と、BF16 ではビットまで一致しないことがある。この本のカーネルは、NumPy の結果と相対誤差 3% 以内で一致することを確かめている。

# まとめ

RMSNorm と QKV 射影の融合では、トークンをパーティションに置いて ScalarE と VectorE で集計し、TensorE の転置で縮約の次元をパーティションに移してから行列積に渡した。HBM の往復を消すと、トークン 128 個で 15.1 µs、往復させた場合の約 26% が縮んだ。次の章では、TensorE と ScalarE に関係のない仕事を同時に与え、2 つの演算器が並んで動くことを測る。
