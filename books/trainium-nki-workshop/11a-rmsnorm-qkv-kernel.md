---
title: "RMSNorm と QKV 射影を 1 つのカーネルにする"
---

# はじめに

数字を書いたカードを机に並べ、トークンごとの合計を 2 人の係に頼むとする。1 人目は横一列に並んだカードしか足せず、2 人目は縦一列に並んだカードしか足せない。渡すときは横の列が縦の列になるようカードを並べ直す必要があり、机に貼った「行」と「列」のタグを取り替えてもカードは動かない。1 人目が RMSNorm の集計をする ScalarE、2 人目が QKV 射影の行列積をする TensorE にあたる。第 25 章 で融合した行列積と relu は同じ並べ方のままつなげたが、今度は間に並べ直しの命令が要る。

RMSNorm は、root mean square を略した名前のとおり、トークンのベクトルをその要素の 2 乗の平均の平方根で割って大きさをそろえる正規化である。QKV 射影は、正規化したベクトルに重みを掛けて attention の query、key、value を作る行列積である。この章の目的は、並べ方の食い違いがなぜ起き、NKI のどの命令で埋めるのかを、コードから説明できるようになることである。

# 計算の中身と並べ方の食い違い

トークン 1 個を $H$ 次元のベクトル $x$ とする。RMSNorm は、まず全要素の 2 乗の平均を取る。

$$
\mathit{ms} = \frac{1}{H} \sum_{i=1}^{H} x_i^2
$$

次に、各要素をその平方根で割り、学習した倍率 $g_i$ を掛ける。$\varepsilon$ は 0 で割らないための小さな値で、この本では $10^{-6}$ にした。

$$
\hat{x}_i = \frac{x_i}{\sqrt{\mathit{ms} + \varepsilon}}\, g_i
$$

最初の式は全要素を 1 つの値に畳む集計で、2 つ目の式は要素ごとの演算である。QKV 射影は $\text{out} = \hat{x}\, W$ という行列積で、$W$ は $[H, N]$ の行列、$N$ は query、key、value の次元を合わせた幅である。この本のカーネルでは $H = 4{,}096$、$N = 384$ とし、結果は FP32 で 512 列まで入る PSUM の bank 1 個に収まる。$N$ を大きくする書き方は 第 34 章 で扱う。RMSNorm は要素を 1、2 回触るだけで演算強度が低く、正規化した $\hat{x}$ を HBM に書いて射影のカーネルが読み直すと、HBM に書く DMA と読み戻す DMA が余分に要る。そこで $\hat{x}$ を HBM に出さず、そのまま行列積の入力にする。これがこの章の融合である。

$T$ をトークン数とする。RMSNorm も行列積も、足し合わせるのは同じ $H$ 個の要素である。違うのは、足し算を受け持つエンジンの向きである。ScalarE は 1 つのパーティションの中を自由な次元に沿って足し、TensorE はパーティションをまたいで足す。だから同じ $H$ を、RMSNorm では自由な次元に、行列積ではパーティションの次元に置く必要がある。

| 処理 | 足す次元 | 使うエンジン | $H$ を置く場所 | SBUF での形 |
|---|---|---|---|---|
| RMSNorm の集計 | $H$ | ScalarE | 自由な次元 | $[T, H]$ |
| 行列積 $\hat{x} W$ | $H$ | TensorE | パーティションの次元 | $[H, T]$ を 128 行ずつ |

RMSNorm の集計は 第 21 章 で見た自由な次元に沿って足し合わせる命令で行うので、$x$ を $[T, H]$ の形で SBUF に置くのが都合がよい。行列積は 第 17 章 で見たとおり TensorE がパーティションの次元で縮約するので、stationary に渡す $\hat{x}$ は $H$ をパーティションの次元に置いた $[H, T]$ の形でなければならない。TensorE の 1 命令はパーティション 128 個分までしか縮約しないので、$[128, T]$ のタイルを $H/128 = 32$ 枚に分けて渡す。

この食い違いを埋めるのが転置の命令 `nisa.nc_transpose` である。この命令は[パーティションの次元と自由な次元を入れ替える](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_transpose.html)。公式ドキュメントによると、TensorE で実行すると結果は PSUM に書かれ扱えるのは $[128, 128]$ まで、VectorE でも実行できるが $[32, 32]$ までになる。

$x$ を先に $[H, T]$ で渡す道もあるが、その場合は RMSNorm の集計がパーティションをまたぐ。このカーネルは $[T, H]$ で読んで RMSNorm を済ませ、TensorE で転置する方を選んだ。

# コードを読む

カーネルは [kernels/combine.py の rmsnorm_qkv](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L78-L115) である。

![rmsnorm_qkv の命令の流れを 8 ステップで示す図。1 の DMA から 2 と 3 の ScalarE、4 の VectorE で正規化を終え、5 と 6 の TensorE で転置と行列積を行い、7 の VectorE で写して 8 の DMA で HBM へ書く](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/rmsnorm-qkv-flow-ja.png)
*図 26-1: rmsnorm_qkv の命令の流れ*

図は主な命令を上から順に並べたもので、転置の結果は PSUM に出るため行列積の前に VectorE の写しが 1 回ずつ入り、行列積の前には重みを運ぶ DMA も入る。転置と行列積はそれぞれ 32 回繰り返す。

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

コードの `P` はパーティションの数 128 である。`x` は $[T, H]$ の FP32 で $T \le 128$ までしか扱えない。`g` は倍率で、簡単のため `x` と同じ形で渡す。2 つの `dma_copy` で `x` と `g` を `xs`、`gs` に運び、`nisa.activation_reduce` で ScalarE が各要素を 2 乗して自由な次元に沿って足し `ss` に書く。次の `nisa.activation` は $r = 1/\sqrt{\mathit{ss}/H + \varepsilon}$ を 1 命令で計算する。

`nisa.scalar_tensor_tensor` は $(x \times r) \times g$ を計算する。`rr` は $[T, 1]$ なので、第 21 章 のブロードキャストで各トークンの $r$ が全要素に配られる。`y` は BF16 で書くので、型変換もこの命令で済む。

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

行列積が必要とするのは $[H, T]$ だが $H = 4{,}096$ は 128 パーティションに収まらないので、$H$ を 128 行ずつ 32 枚のタイルに切り、`yT` という SBUF の $[128, 32, T]$ の配列に並べる。`yT[p, j, t]` にはトークン $t$ の $128j + p$ 番目の要素が入る。最初のループは 32 回まわり、`y` の $[T, 128]$ の部分を `nc_transpose` で TensorE により $[128, T]$ に入れ替え、PSUM の結果を VectorE の `tensor_copy` で `yT[:, j, :]` に写す。転置のために増える命令は TensorE の `nc_transpose` 32 回と VectorE の `tensor_copy` 32 回で、`nc_transpose` は行列積と同じ TensorE を使うので転置の間 TensorE は行列積を進められない。2 つ目のループは 第 25 章 の `mm_relu` と同じ行列積で、重み `w` を 128 行ずつ運び `yT` を stationary に PSUM の `ps` へ 32 回足し込み、最後に VectorE で SBUF に写し DMA で HBM に書く。[`mode="hbm"` のときだけ](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L97-L100)、`y` を先に HBM へ書いて読み戻す往復が挟まる。

# ワークショップ: 転置が mode の外にあることを字下げで確かめる

:::message alert
**目標**: `mode` の分岐が、転置の回数そのものを変えないことをコードから確かめる。
:::

:::message
**問い**: `if mode == "hbm":` と転置のループ、どちらが `if` の外にあるかを確かめるには、行番号のほかに何を見ればよいだろうか。
:::

:::details 答えの一例
行頭の字下げの深さを見る。`if` の中に入る行は `if` より深く字下げされるので、転置の `for` が `if` と同じ深さなら転置は分岐の外にあり `mode` によらず実行される。行番号の前後だけでは、転置が `if` の中にある可能性を排除できない。
:::

:::details テストコマンド
付録で取得済みのリポジトリで、カーネルは動かさずソースコードだけを読む。`if mode` と転置の `for` の行頭の空白の数を数える。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop
awk 'NR==97 || NR==102 {match($0, /^[ ]*/); print NR, RLENGTH}' kernels/combine.py
```
:::

結果の一例を示す。

```text
97 4
102 4
```
:::message
**穴埋め問題**: 結果を読んで、空欄を埋めよう。

`if mode` の行頭の空白は［ア］個、転置の `for` の行頭の空白も［イ］個なので、転置のループは `if` の［ウ］にあり、$H/P =$［エ］回、`mode` によらず呼ばれる。
:::

:::details 答えと解説
［ア］は 4、［イ］は 4、［ウ］は外、［エ］は 32 である。

同じ深さは、転置が `if` の外にあることを意味し、`mode="fused"` でも `mode="hbm"` でも転置の手間は変わらない。`mode="hbm"` で増える命令は `y` を HBM に書く DMA と読み戻す DMA の 2 つだけである。ただし時間の差が DMA 2 回分と一致するとは限らない。DMA の終わりを待つ時間が加わり、ほかの命令と重なる部分も変わるからである。実際の差は 第 27 章 で測る。
:::

# 結果の考察

この章の本質は、同じ要素を足す 2 つの処理でも、受け持つエンジンが違えばデータの望ましい並べ方が変わるということである。ScalarE は 1 つのパーティションの中に並んだ要素を足し、TensorE はパーティションをまたいで並んだ要素を足すので、正規化に都合のよい並べ方のままでは行列積に渡せない。

この本のカーネルは、正規化を終えたデータをチップの中で転置してから行列積に渡した。HBM への往復は無くなるが、代わりに転置の命令が増え、その間は TensorE が行列積を進められない。融合とは、データの移動を消すことではなく、遠いメモリとの往復をチップの中の並べ直しに置き換えることである。この置き換えは得か。第 27 章 では、いちばん小さいトークン数でこのカーネルを動かし、融合した場合と HBM を往復した場合の時間を比べる。
