---
title: "RMSNorm と QKV 射影を 1 つのカーネルにする"
---

# はじめに

伝票の束を、日付ごとに集計したいときと、商品ごとに単価をかけたいときでは積み方を変える必要があり、束をいったんばらして積み直すしかない。ラベルを書き換えるだけでは済まない。第 25 章 で融合した行列積と relu は同じ積み方で良かったが、この章で融合する RMSNorm と QKV 射影は望ましい積み方が逆で、チップの上で実際に積み直す命令が要る。

RMSNorm は、root mean square を略した名前のとおり、トークンのベクトルをその要素の 2 乗の平均の平方根で割って大きさをそろえる正規化である。QKV 射影は、正規化したベクトルに重みの行列を掛けて attention の query、key、value の 3 つのベクトルを作る行列積である。この章の目的は、積み方の食い違いを NKI の命令でどう埋めるかをコードから理解することである。

# 計算の中身と積み方の食い違い

トークン 1 個の入力を $H$ 次元のベクトル $x$ とする。RMSNorm は、まず全要素の 2 乗の平均を取る。

$$
\mathit{ms} = \frac{1}{H} \sum_{i=1}^{H} x_i^2
$$

次に、各要素をその平方根で割り、学習した倍率 $g_i$ を掛ける。$\varepsilon$ は 0 で割らないための小さな値で、この本では $10^{-6}$ にした。

$$
\hat{x}_i = \frac{x_i}{\sqrt{\mathit{ms} + \varepsilon}}\, g_i
$$

最初の式は全要素を 1 つの値に畳む集計で、2 つ目の式は要素ごとの演算である。QKV 射影は、正規化した $\hat{x}$ に重み $W$ を掛ける行列積である。

$$
\text{out} = \hat{x}\, W
$$

$W$ は $[H, N]$ の行列で、$N$ は query、key、value の次元を合わせた幅である。この本のカーネルでは $H = 4{,}096$、$N = 384$ とした。実際のモデルの $N$ はもっと大きいが、384 なら結果が FP32 で 512 列まで入る PSUM の bank 1 個に収まる。$N$ を大きくする書き方は 第 34 章 で扱う。RMSNorm は要素を 1 から 2 回触るだけの計算で演算強度が低く、正規化した $\hat{x}$ を HBM に書いて射影のカーネルが読み直すと往復が丸ごと足される。そこで $\hat{x}$ を HBM に出さず、そのまま行列積の入力にする。これがこの章の融合である。

RMSNorm は $[T, H]$、行列積は $[H, T]$ と行と列が逆の積み方を必要とする。$T$ はトークン数である。RMSNorm の集計は、トークンごとに $H$ 個の要素を足し合わせる。このカーネルが使う ScalarE の集計の命令は、第 21 章 で見た自由な次元に沿って足し合わせる。トークンをパーティションの次元に $H$ を自由な次元に置くと、1 つのパーティションの中でそのトークンの $H$ 個の要素を足し合わせられる。$x$ を $[T, H]$ の形で SBUF に置くのが、RMSNorm には都合がよい。

一方、行列積は 第 17 章 で見たとおり TensorE がパーティションの次元で縮約する。$\hat{x} W$ では $\hat{x}$ の $H$ 個の要素と $W$ の $H$ 行を掛けて足すので、縮約の次元は $H$ である。そのため stationary に渡す $\hat{x}$ は $H$ をパーティションの次元に置いた $[H, T]$ の形でなければならず、moving には重み $W$ を渡す。TensorE の 1 命令はパーティション 128 個分までしか縮約しないので、$[128, T]$ のタイルを $H/128 = 32$ 枚に分けて渡す。

この食い違いを埋めるのが転置の命令 `nisa.nc_transpose` である。この命令は[パーティションの次元と自由な次元を入れ替える](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_transpose.html)。TensorE で実行すると結果は PSUM に書かれ、扱えるのは $[128, 128]$ までのタイルで、VectorE でも実行できるが $[32, 32]$ までになる。

呼び出す側が $x$ を先に $[H, T]$ で渡す道もあるが、その場合は RMSNorm の集計がパーティションをまたぐ。この本のカーネルは $[T, H]$ で読んで RMSNorm を済ませ、TensorE で転置する方を選んだ。

# コードを読む

カーネルは [kernels/combine.py の rmsnorm_qkv](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L78-L115) である。前半の RMSNorm と、後半の転置と行列積に分けて読む。

![rmsnorm_qkv の命令の流れを 8 ステップで示す図。1 の DMA から 2 と 3 の ScalarE、4 の VectorE で正規化を終え、5 と 6 の TensorE で転置と行列積を行い、7 の VectorE で写して 8 の DMA で HBM へ書く](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/rmsnorm-qkv-flow-ja.png)
*図 26-1: rmsnorm_qkv の命令の流れ*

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

[kernels/combine.py の rmsnorm_qkv の前半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L84-L96)

入力の `x` は $[T, H]$ の FP32 で、トークンが行に並んでいる。`g` は倍率で、この本のカーネルでは簡単のため `x` と同じ $[T, H]$ の形で渡している。最初の 2 つの `dma_copy` で `x` と `g` を SBUF の `xs` と `gs` に運ぶ。`nisa.activation_reduce` が集計の命令で、ScalarE が `xs` の各要素を 2 乗し、自由な次元に沿って足し合わせて `ss` に書く。次の `nisa.activation` は、第 21 章 の式に従い $r = 1/\sqrt{\mathit{ss}/H + \varepsilon}$ を計算する。$H$ で割り、$\varepsilon$ を足し、平方根を取り、逆数にする 4 つが 1 つの命令に入っている。

`nisa.scalar_tensor_tensor` は $(x \times r) \times g$ を計算する。`rr` は $[T, 1]$ なので、第 21 章 で見たブロードキャストにより各トークンの $r$ がそのパーティションの全要素に配られる。書き込み先の `y` は BF16 で、入力の `xs`、`rr`、`gs` は FP32 なので、次の行列積の入力を BF16 にする型の変換もこの命令の中で済んでいる。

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

[kernels/combine.py の rmsnorm_qkv の後半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L101-L115)

`yT` は転置した結果を置く SBUF の $[128, H/128, T]$ の配列である。最初のループは 32 回まわり、`y` の $[T, 128]$ の部分を `nc_transpose` で TensorE により $[128, T]$ に入れ替え、PSUM にしか書けない結果を `pt` に受け、VectorE の `tensor_copy` で SBUF の `yT[:, j, :]` に写す。2 つ目のループは 第 25 章 の `mm_relu` と同じ行列積で、重み `w` を 128 行ずつ運び、`yT` の $k$ 枚目のタイルを stationary に、重みを moving にして PSUM の `ps` に 32 回足し込む。最後に VectorE で PSUM から SBUF に写し、DMA で HBM に書く。[`mode="hbm"` のときだけ](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L97-L100)、`y` を先に HBM の `scratch` へ書いて読み戻す往復が挟まる。

# ワークショップ: mode の分岐が転置の回数を変えないことをコードで確かめる

:::message alert
**目標**: `mode="fused"` と `mode="hbm"` の分岐が、転置の回数そのものを変えないことをコードから確かめる。
:::

:::message
**問い**: `if mode == "hbm":` と `nc_transpose` のループ、どちらの行番号が先に出てくるかを調べるには、何を grep すればよいだろうか。
:::

:::details 答えの一例
`rmsnorm_qkv` の中で `if mode`、`nc_transpose`、`nc_matmul` の行番号を並べる。`if mode` が転置のループより前で終わっていれば、`mode` のどちらでも転置は同じ回数だけ呼ばれる。
:::

:::details テストコマンド
付録の準備が終わった trn2.48xlarge で、カーネルは動かさずソースコードだけを読む。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop
grep -n "def rmsnorm_qkv\|if mode\|for j in range\|nc_transpose\|for k in range\|nc_matmul" kernels/combine.py | sed -n '9,14p'
```
:::

grep の結果の一例を示す。行番号の順に、関数の始まり、`mode` の分岐、転置と行列積のループが並ぶ。

```text
78:def rmsnorm_qkv(x, g, w, scratch, mode="fused"):
97:    if mode == "hbm":
102:    for j in range(H // P):
104:        nisa.nc_transpose(dst=pt, data=y[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
107:    for k in range(H // P):
110:        nisa.nc_matmul(dst=ps, stationary=yT[:, k, :], moving=m, accumulate=k > 0)
```

:::message
**穴埋め問題**: 結果を読んで、空欄を埋めよう。

`mode` の分岐は 97 行目から始まり、転置のループは［ア］行目から始まる。分岐のほうが転置のループより［イ］にあるので、`y` が HBM を往復したかどうかに関わらず、転置は $H/P =$［ウ］回呼ばれる。
:::

:::details 答えと解説
［ア］は 102、［イ］は前、［ウ］は 32 である。

`mode` の分岐は `y` の中身を置き換えるだけで、転置のループはその後に 1 つしかない。だから `mode="fused"` でも `mode="hbm"` でも、転置にかかる手間は変わらない。第 27 章 で測る融合と往復の時間の差は、往復させる 2 回の DMA の取り分だけに絞り込める。
:::

# 結果の考察

この章の本質は、積み方が食い違う 2 つの処理を 1 つのカーネルにまとめるには、どちらかの向きを転置で物理的に積み直す命令が要るということである。ラベルを張り替えるだけでは済まない。RMSNorm はトークンを縦に並べて集計したいが、行列積は縮約したい向きを縦に並べたい。この本のカーネルは、都合のよい向きで正規化を終え、そのあとで TensorE の転置によって向きを入れ替えてから行列積に渡した。

転置を挟むという選択は、タダでは済まない。第 27 章 では、いちばん小さいトークン数でこのカーネルを実際に動かし、転置を含む融合がどれだけの代金を取るのかを測る。
