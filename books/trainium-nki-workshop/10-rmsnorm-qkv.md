---
title: "RMSNorm と QKV 射影を 1 つのカーネルにする"
---

# はじめに

前の章では、行列積と relu の 2 つの演算を融合した。融合は、途中の結果を HBM に出さずに次の演算へ渡すことである。この章では、Transformer の各ブロックの入口で続けて実行される 2 つの処理、RMSNorm と QKV 射影を 1 つのカーネルにまとめる。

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

$W$ は $[H, N]$ の行列で、$N$ は query、key、value の次元を合わせた幅である。この本のカーネルでは $H = 4{,}096$、$N = 384$ とした。実際のモデルの $N$ はもっと大きいが、384 なら結果が PSUM の bank 1 個 (FP32 で 512 列まで) に収まり、出力を分割するループが要らないのでカーネルが短くなる。$N$ を大きくする書き方は、タイリングの章で扱う。

RMSNorm は、要素を 1〜2 回触るだけの計算である。運ぶデータの量に対して演算が少ない、つまり演算強度が低い処理なので、RMSNorm だけのカーネルの時間は、演算ではなく HBM との間でデータを運ぶ時間で決まる。正規化した $\hat{x}$ を HBM に書いて、射影のカーネルが読み直すと、その往復が丸ごと足される。そこで、$\hat{x}$ を HBM に出さず、そのまま行列積の入力にする。これがこの章の融合である。

# 2 つの処理の並び方の食い違い

RMSNorm は $[T, H]$、行列積は $[H, T]$ と、2 つの処理は行と列が逆の並び方を必要とする。$T$ はトークン数である。この節では、その理由と、食い違いを TensorE の転置で埋める方法を見る。

RMSNorm の集計は、トークンごとに $H$ 個の要素を足し合わせる。このカーネルが使う ScalarE の集計の命令は、自由な次元に沿って足し合わせる。前の章までで見たとおり、自由な次元はパーティションの中で要素が並ぶ次元である。つまり、トークンをパーティションの次元に、$H$ を自由な次元に置くと、1 つのパーティションの中でそのトークンの $H$ 個の要素を足し合わせられる。$x$ を $[T, H]$ の形で SBUF に置くのが、RMSNorm には都合がよい。

一方、行列積は TensorE がパーティションの次元で縮約する。縮約は、2 つの入力の同じ位置の要素を掛けて足し合わせ、その次元を消す計算である。$\hat{x} W$ では、$\hat{x}$ の $H$ 個の要素と $W$ の $H$ 行を掛けて足すので、縮約の次元は $H$ である。そのため、TensorE の 2 つの入力のうち stationary に渡す $\hat{x}$ は、$H$ をパーティションの次元に置いた $[H, T]$ の形でなければならない。もう一方の入力の moving には、重み $W$ を渡す。しかも TensorE の 1 命令はパーティション 128 個分までしか縮約しないので、$[128, T]$ のタイルを $H/128 = 32$ 枚に分けて渡す。

この食い違いを埋めるのが、転置の命令 `nisa.nc_transpose` である。この命令は[パーティションの次元と自由な次元を入れ替える](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_transpose.html)。TensorE で実行すると、結果は PSUM に書かれる。TensorE で扱えるのは $[128, 128]$ までのタイルである。VectorE でも実行できるが、扱えるのは $[32, 32]$ までになる。

ほかの解き方もある。前の章の `mm_relu` のように、呼び出す側が $x$ を転置した $[H, T]$ の形で HBM に置いて渡せば、カーネルは最初から $[H, T]$ の形で読める。ただしその場合、RMSNorm の集計がパーティションをまたぐ足し算になり、このカーネルが使う自由な次元に沿った集計の命令が使えなくなる。この本のカーネルは、$[T, H]$ で読んで RMSNorm を済ませ、TensorE で転置する方を選んだ。転置した形で渡す解き方はこの本では書いておらず、2 つの解き方の時間は比べていない。

# コードを読む

カーネルは [kernels/combine.py の rmsnorm_qkv](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/kernels/combine.py#L78-L115) である。前半の RMSNorm と、後半の転置と行列積に分けて読む。下の図の 1 から 4 が前半、5 から 8 が後半にあたる。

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

[kernels/combine.py の rmsnorm_qkv の前半](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/kernels/combine.py#L84-L96)

入力の `x` は $[T, H]$ の FP32 で、トークンが行に並んでいる。$T$ はトークン数、$H$ はベクトルの次元である。`g` は倍率で、この本のカーネルでは簡単のため `x` と同じ $[T, H]$ の形で渡している。実際のモデルの倍率は $H$ 個の値をすべてのトークンで共有する。

最初の 2 つの `dma_copy` で、`x` と `g` をそのまま SBUF の `xs` と `gs` に運ぶ。SBUF の配列の最初の次元はパーティションなので、トークンがパーティションに、$H$ が自由な次元に並ぶ。トークン 128 個なら、1 回の DMA で 1 パーティションあたり $4{,}096 \times 4\ \text{B} = 16$ KiB、全体で $128 \times 16\ \text{KiB} = 2$ MiB を運ぶ。DMA の章で帯域が頭打ちになった 1 命令あたり 512 KiB を超えるので、十分に大きな DMA である。

`nisa.activation_reduce` が集計の命令である。ScalarE で、`xs` の各要素を `op=nl.square` で 2 乗し、その結果を `reduce_op=nl.add` で自由な次元に沿って足し合わせ、`reduce_res=ss` に書く。`ss` は $[T, 1]$ で、トークンごとの $\sum_i x_i^2$ が入る。2 乗した値そのものは `dst=sq` に書かれるが、このカーネルでは使わない。2 乗と足し合わせが 1 つの命令で済むので、2 乗した値を読み直す命令が要らない。

次の `nisa.activation` は、ScalarE の式 $f(\text{data} \cdot \text{scale} + \text{bias})$ を使って、平方根の逆数を 1 命令で計算している。`data=ss`、`scale=1.0 / H`、`bias=1e-6`、`op=nl.rsqrt` なので、計算されるのは次の値である。

$$
r = \frac{1}{\sqrt{\mathit{ss} / H + \varepsilon}}
$$

$\mathit{ss} / H$ は、「計算の中身」の節の 2 乗の平均 $\mathit{ms}$ と同じ値である。$H$ で割って平均にすること、$\varepsilon$ を足すこと、平方根を取ること、逆数にすることの 4 つが、1 つの命令に入っている。

`nisa.scalar_tensor_tensor` は、$(x \times r) \times g$ を計算する。コードは `engine` を指定しておらず、この本では VectorE の命令として数える。`op0=nl.multiply, operand0=rr` が 1 つ目の掛け算で、`rr` は $[T, 1]$ なので、各トークンの $r$ がそのパーティションの全要素に配られる。配るための別の命令は要らず、掛け算と同じ 1 つの命令の中で行われる。`op1=nl.multiply, operand1=gs` が 2 つ目の掛け算である。

書き込み先の `y` は BF16 である。入力の `xs`、`rr`、`gs` は FP32 で、結果は BF16 に丸めて書き込まれる。次の行列積の入力を BF16 にするための型の変換が、この命令の中で済んでいる。

## HBM を往復させる場合

```python
    if mode == "hbm":
        nisa.dma_copy(dst=scratch, src=y)
        y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=y, src=scratch)
```

[kernels/combine.py の rmsnorm_qkv の往復の部分](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/kernels/combine.py#L97-L100)

`mode="hbm"` のときだけ、正規化した `y` を HBM の `scratch` に書き、別の SBUF の配列に読み戻す。RMSNorm と射影を別々のカーネルにしたときに起きることのうち、HBM の往復だけを 1 つのカーネルの中で再現した形である。カーネルを 2 つに分けて別々に実行すると、実行ごとの起動の約 16 µs も 2 回分になるが、この比較には入っていない。前の章の `mm_relu` と同じ考え方で、往復させるのは BF16 に丸めた後の正規化の結果である。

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

[kernels/combine.py の rmsnorm_qkv の後半](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/kernels/combine.py#L101-L115)

`yT` は、転置した結果を置く SBUF の $[128, H/128, T]$ の配列である。2 番目の次元が 32 枚のタイルの番号で、`yT[:, j, :]` が $j$ 枚目の $[128, T]$ のタイルになる。前の章の `_load_stationary` と同じ形で、そのまま行列積の stationary に渡せる。

最初のループは 32 回まわる。`y[:, j * P:(j + 1) * P]` は、`y` の $[T, 128]$ の部分で、$H$ のうち $j$ 番目の 128 列にあたる。`nc_transpose` は、これを TensorE で $[128, T]$ に入れ替え、PSUM の `pt` に書く。TensorE の結果は PSUM にしか書けないので、VectorE の `tensor_copy` で SBUF の `yT[:, j, :]` に写す。

2 つ目のループは、前の章の `mm_relu` と同じ行列積である。重み `w` を 128 行ずつ運び、`yT` の $k$ 枚目のタイルを stationary に、重みを moving にして、PSUM の `ps` に 32 回足し込む。最後に VectorE で PSUM から SBUF に写し、DMA で HBM に書く。

正規化した値は、`y` から `pt` を経て `yT` に移り、そのまま行列積に入る。融合した場合、この値は一度も HBM に出ない。

# 測った値

トークン数 $T$ を 1 と 128 にし、融合した場合と HBM を往復させた場合を測った。どちらも $H = 4{,}096$、$N = 384$ で、入力は FP32、重みは BF16 である。ソフトウェアは、リポジトリの run.sh が固定するイメージと nrtpy 2.36.47 である。値は、trn2.48xlarge の 1 つの物理コアで 20 回実行した平均で、起動の約 16 µs を含むデバイスの時計の値である。4 つとも結果は NumPy と一致した。比べる値は、NumPy で RMSNorm を計算し、BF16 に丸めてから重みを掛けたものである。

| トークン数 | 融合した場合 | HBM を往復させた場合 | 差 |
|---|---|---|---|
| 1 | 41.3 µs | 44.5 µs | 3.2 µs |
| 128 | 42.0 µs | 57.1 µs | 15.1 µs |

トークン 128 個では、融合で 15.1 µs、往復させた場合の約 26% が縮んだ。トークン 1 個では 3.2 µs で、往復させた場合の約 7% だった。

## トークン数が 128 倍でも時間がほぼ同じ理由

融合した場合、トークン 1 個の 41.3 µs と 128 個の 42.0 µs は、0.7 µs しか違わない。その理由を、部品ごとの見積もりで確かめる。

重みは $[4096, 384]$ の BF16 で 3 MiB あり、32 回の DMA で運ばれる。1 回は 96 KiB で、1 パーティションあたり 768 B である。DMA の章で帯域が頭打ちになった 1 命令あたり 512 KiB より小さい DMA なので、時間は運ぶ量よりも DMA の回数で決まると見積もる。1 回あたりの時間は、前の章の `mm_relu` から見積もる。融合した場合の `mm_relu` は 114.8 µs で、DMA は入力と重みが $8{,}192 \div 128 = 64$ 回ずつの約 128 回だった。起動以外の時間がすべて DMA だと仮定し、起動の約 16 µs を引いて割ると $(114.8 - 16) \div 128 \approx 0.77$ µs になる。この 1 回あたりの値を使うと、$32 \times 0.77 \approx 25$ µs になる。起動の約 16 µs と合わせて約 41 µs で、測った 41.3 µs に近い。重みの DMA の回数は、トークン数によらない。

TensorE の行列積は 32 回で、moving の列は 384 本である。低精度の章で測る `matmul_rate` は、moving が 512 列の行列積 1,024 回で約 240 µs、1 回あたり約 0.23 µs である。時間が moving の列数に比例するとして 384 列に直すと 1 回約 0.18 µs で、32 回では約 5.6 µs と見積もれる。転置も 32 回あるが、転置だけの時間はこの本では分けて測っていない。

ScalarE と VectorE の RMSNorm の部分は、パーティションごとに $H = 4{,}096$ 個の要素を処理する。ScalarE と VectorE の章の `act_seq_relu` は、$[128, 512]$ の relu 256 回が 100.5 µs で、起動の約 16 µs を引くと 1 回あたり約 0.33 µs だった。時間が自由な次元の要素数に比例するとして 4,096 要素に直すと、ScalarE の 2 乗と集計は約 2.6 µs と見積もれる。ただし、後の章で使う `stream_exp` の neuron-explorer の記録では、2,048 要素の exp と集計が 1.9 µs で、同じ比例の見積もりの $0.33 \times 4 \approx 1.3$ µs より長かったので、この約 2.6 µs も短めの見積もりである可能性がある。VectorE の $(x \times r) \times g$ も 4,096 要素を 1 回通るが、VectorE の 1 命令だけの時間はこの本では分けて測っていない。この見積もりは自由な次元の要素数だけで決まり、パーティションの数、つまりトークン数を含まない。トークン 1 個のときは 128 個のパーティションのうち 1 個だけにデータがあり、トークン 128 個のときは 128 個すべてにデータがある。使うパーティションの数が 1 命令の時間を変えないとすれば、どちらも同じ時間がかかる。融合した場合の 41.3 µs と 42.0 µs の近さは、この見方と合う。

ここまでの見積もりを表にまとめる。どの値も、ほかのカーネルの測定から比例で出した見積もりで、このカーネルの命令を直接測った値ではない。転置 32 回と VectorE の命令は、分けて測っていないので表に入れていない。

| 部品 | 見積もり |
|---|---|
| 起動 | 約 16 µs |
| 重みの DMA 32 回 | 約 25 µs |
| TensorE の行列積 32 回 | 約 5.6 µs |
| ScalarE の 2 乗と集計 | 約 2.6 µs |

起動と重みの DMA だけで約 41 µs になり、測った 41.3 µs にほぼ届く。TensorE と ScalarE の見積もりも足すと約 49 µs で、測った値を超える。これらの命令は、重みの DMA と重なって進んでいると考えられる。ただし、重なり方は、全体の時間だけを測るこの方法では確かめていない。

トークン 128 個では、$x$ と $g$ の読み込みが 16 KiB ずつから 2 MiB ずつ、合わせて 4 MiB に増える。1 つの物理コアで 256 MiB を約 660 µs で読んだ測定の約 407 GB/s で割ると約 10 µs にあたる量だが、測った差は 0.7 µs だった。neuron-explorer の記録では、トークン 128 個で融合した場合、重みの DMA が 8 µs から 40 µs まで流れる間に、行列積が 25 µs から 36 µs に並んでいて、重みの読み込みと行列積は重なって進んでいた。重みの DMA は 32 回が約 32 µs にわたって並んでいて、上の表の起動 16 µs と DMA 25 µs という分け方は、記録の区切りとは一致しない見積もりである。$x$ と $g$ の読み込みがどの仕事と重なったかは、この記録からは分けていない。128 個までの範囲では、トークン数を増やしても時間がほとんど増えないので、トークン 1 個あたりの時間は、トークンが多いほど短くなる。

上の見積もりでは重みの DMA が最も大きいので、このカーネルの時間をさらに縮める候補は、重みの DMA の回数を減らすことである。例えば、重みを $[128, 32, 384]$ の形にまとめて運べれば、DMA は 1 回になる。1 パーティションあたり 24 KiB、全体で 3 MiB を運ぶので、1 命令あたり 512 KiB を超える大きな DMA になる。この本のカーネルでは、この読み方は試していない。

## 往復の時間

トークン 1 個では、往復させる `y` は $[1, 4096]$ の BF16 で 8 KiB しかない。書いて読むので、運ぶ量は 16 KiB である。1 つの物理コアの帯域の約 407 GB/s で割ると約 0.04 µs で、0.1 µs にも満たない。それでも時間は 3.2 µs 増えた。帯域では説明できない増え方である。往復の 2 回の DMA が終わるまで転置と行列積を始められないことによる待ち時間と考えられる。ただし、内訳はこの測り方では分けていない。

トークン 128 個では、`y` は $[128, 4096]$ の BF16 で 1 MiB ある。書いて読むので 2 MiB、つまり約 2.1 MB を運ぶ。同じ帯域で割ると $2.1\ \text{MB} \div 407\ \text{GB/s} \approx 5.2$ µs で、トークン 1 個のときに増えた 3.2 µs を足すと約 8 µs になる。測った 15.1 µs は、この見積もりより約 7 µs 長い。

全体の時間だけでは、この約 7 µs の内訳は分けられない。そこで、プロファイラの章で扱う neuron-explorer で、トークン 128 個の 2 つのカーネルの実行を 1 つの物理コアで記録した。記録の中の全体の時間は、融合した場合が 41.6 µs、往復させた場合が 57.0 µs で、差は 15.4 µs だった。

差の大部分は、最初の行列積が始まる時刻に出ていた。融合した場合は 24.9 µs、往復させた場合は 35.6 µs で、10.7 µs 遅い。往復させた場合、DMA は正規化の計算が終わるのを待って、20 µs から 26 µs まで止まっていた。そのあと 26 µs から 36 µs までの約 10 µs に、`y` の書き込みと読み戻しが流れた。融合した場合は、同じ時間帯にも重みの DMA が流れ続けていた。残りの約 4.6 µs は、行列積が並ぶ区間の長さの差で、融合した場合の 10.9 µs に対して、往復させた場合は 15.5 µs だった。

つまり、トークン 128 個のこの記録では、往復の DMA が運ぶ量より、往復が正規化の終わりと行列積の始まりの間に一列に挟まり、ほかの仕事と重ならないことのほうが時間に効いている。帯域で割った見積もりは、この待ちを数えていない。

この 2 つの測定では、往復させる量が大きい方が、融合で縮む時間も大きかった。差は、トークン 1 個の 3.2 µs から、トークン 128 個の 15.1 µs に広がった。

# 融合のときに気をつけること

この章のカーネルから、融合を書くときに気をつけることを 3 つ挙げる。

1 つ目は、集計の向きである。この章で使った `activation_reduce` は、自由な次元に沿って集計する。集計したい次元を自由な次元に置くように、データを読む形を決める。

2 つ目は、並び方の食い違いを埋める命令の時間である。この章のカーネルは、TensorE の転置を 32 回と、PSUM から SBUF への写しを 32 回出している。この 64 個の命令は、融合しても残る。この本では転置と写しだけの時間を分けて測っていないので、並び方の食い違いが大きいカーネルでは、融合した場合と往復させた場合の両方を測って比べる必要がある。

3 つ目は、数値の扱いである。この章のカーネルは、正規化した値を BF16 に丸めてから行列積に入れるので、丸めの誤差が入る。比べる NumPy の計算も同じ位置で BF16 に丸めている。この本のカーネルは、誤差の最大値を参照の値の絶対値の最大値で割った値が 3% 以内であることを確かめている。

# まとめ

RMSNorm と QKV 射影の融合では、トークンをパーティションに置いて ScalarE で 2 乗の和を集計し、TensorE の転置で縮約の次元をパーティションに移してから行列積に渡した。HBM の往復を消すと、トークン 128 個で 15.1 µs、往復させた場合の約 26% が縮んだ。次の章では、TensorE と ScalarE に互いにデータの依存がない仕事を同時に与え、2 つの演算器が並んで動くことを測る。
