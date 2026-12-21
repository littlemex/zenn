---
title: "FlashAttention でスコアの行列を作らずに attention を計算する"
---

# はじめに

融合の章では、中間の結果を HBM に書き出さず SBUF に留めると、HBM の往復が消えることを見た。この章では、その考え方を attention の全体に当てはめた [FlashAttention](https://arxiv.org/abs/2205.14135) を扱う。素朴な attention は、系列の長さ $S$ に対して $S \times S$ のスコアの行列を作り、HBM に書いては読み直す。FlashAttention は、この $S \times S$ の行列を一度も作らず、クエリ、キー、値 (value) を小さなブロックに分けて、中間の結果をオンチップの SBUF と PSUM の上だけに置いて計算する。鍵になるのは online softmax で、行の一部を見るたびに softmax の途中の結果を更新していく計算の仕方である。

この章を読み終えると、読者は次の 4 つができるようになる。1 つ目に、$S \times S$ の行列がどこで生まれ、なぜ書き出しが無駄なのかを説明できる。2 つ目に、online softmax が行の全体を見ずに正しい softmax を積み上げる理由を、式で説明できる。3 つ目に、この本の attention のカーネルを 1 行ずつ読み、どの命令がどのエンジンで動くかを言える。4 つ目に、測った時間を、TensorE のスループットと DMA の帯域の上限から出した時間の下限と比べられる。この章のカーネルでは測った時間が下限よりずっと長く、その差の候補として、小さな DMA 命令の固定費と、命令の依存の連なりを挙げられる。

# スコアの行列はどこで生まれるか

系列の長さを $S$、ヘッドの次元を $d$ とする。1 つのヘッドの attention は、次の 3 つのステップで計算する。

$$
\mathbf{S} = \frac{Q K^\top}{\sqrt{d}}, \qquad A = \operatorname{softmax}(\mathbf{S}), \qquad O = A V
$$

太字の $\mathbf{S}$ はスコアの行列で、系列の長さの $S$ とは別の記号である。$Q$ はクエリ、$K$ はキー、$V$ は値 (value) を、1 行に 1 トークンずつ並べた行列である。$Q$、$K$、$V$ と出力 $O$ は、どれも $S \times d$ で、大きさは $S$ に比例する。途中のスコア $\mathbf{S}$ と重み $A$ だけが $S \times S$ で、$S$ の 2 乗で膨らむ。すべてのトークンがすべてのトークンを見るので、総当たりの $S \times S$ になる。

大きさを数えてみる。fp32 は 1 要素が 4 バイトなので、$S = 2048$ のとき $\mathbf{S}$ は 1 つのヘッドで $2048 \times 2048 \times 4$ バイト、つまり 16 MiB である。$S = 32768$ なら $32768 \times 32768 \times 4$ バイトで 4 GiB になる。4 GiB はオンチップの SBUF にはとても載らないので、長い系列では $\mathbf{S}$ は HBM に置くしかない。しかもこれは 1 つのヘッド、1 つの系列の分で、実際にはヘッドの数とバッチの数だけ増える。

# 書き出しがなぜ無駄なのか

素朴な attention は、3 つのステップを別々に実行し、そのたびに $S \times S$ の行列を HBM に書いて読み直す。$Q K^\top$ を計算して $\mathbf{S}$ を HBM に書き、$\mathbf{S}$ を読んで softmax を取って $A$ を書き、$A$ を読んで $V$ を掛けて出力を書く。

この書き方には 2 つの損がある。1 つ目は容量の損で、$S \times S$ の行列を丸ごと確保する必要がある。2 つ目は帯域の損で、$S \times S$ の行列を書いて読み直す往復が、HBM の帯域を使う。しかも、attention の中間の行列は一度使えば捨てるので、HBM に置く意味がもともとない。最終的に欲しいのは $S \times d$ の出力 $O$ だけである。

往復の量を比べると、効果の大きさの見当がつく。素朴な実装は、1 つのヘッドで $S^2$ 個の要素を書いて読み直すことを 2 回行う。ブロックに分けた実装が HBM に書くのは、出力の $S \times d$ だけである。行列 1 つの書き出しと出力の書き出しの比は $S^2 / (S d) = S / d$ で、$S = 2048$、$d = 128$ なら 16 倍になる。読み込みまで数えると比は縮む。この本のカーネルは、$S = 2048$ のとき 16 個のクエリのブロックごとに、bf16 のキー 512 KiB と値 512 KiB を読み直すので、$16 \times 1 = 16$ MiB を運ぶ。素朴な実装は、16 MiB の fp32 の行列 2 つをそれぞれ書いて読むので $2 \times 2 \times 16 = 64$ MiB を運び、この本のカーネルの約 4 倍である。どちらも転送の量から出したモデルの比で、測った値ではない。素朴な側は中間の行列の往復だけを数え、$Q$、$K$、$V$ の読み込みと出力の書き出しは数えていない。後の節で見るとおり、このカーネルの時間は転送の量では決まっていないので、この比は時間の比にはならない。


# ブロックに分けて計算する

FlashAttention は、$Q$、$K$、$V$ をブロックに分ける。この本のカーネルでは、クエリのブロックは 128 個、キーと値のブロックは 512 個ずつである。クエリのブロックを 1 つ固定し、キーと値のブロックを順に持ってきて、そのブロック分の部分の attention を SBUF の上で済ませる。すべてのキーと値のブロックを見終わったら、そのクエリのブロックの出力ができあがり、HBM に書く。

![左は S × S のスコアの格子で、クエリのブロック 1 行のうち、処理済みのブロックと処理中のブロックだけが強調され、残りは作られない。右は、クエリのブロックごとに SBUF に持ち続ける 3 つの値、これまでの最大値 m、指数の和 l、正規化前の出力 o](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch16-flash-tiles.png)

図の左の格子が、本来の $S \times S$ のスコアの行列である。素朴な実装はこれを全部作るが、FlashAttention が触るのは、強調したブロックだけである。処理中のブロックのスコアは PSUM に出て、指数を取った重みが SBUF に置かれ、どちらも使ったらすぐ捨てられる。格子の残りの部分が、行列としてまとめて置かれることは一度もない。ある瞬間にオンチップの SBUF と PSUM に載っているのは、処理中のクエリ、キー、値のブロックと、部分のスコアと重み、そして図の右の 3 つの途中の結果 $m$、$\ell$、$o$ だけである。

このループの順番は、クエリのブロックを外側に置き、正規化を最後に 1 回だけ行う形で、[FlashAttention-2](https://arxiv.org/abs/2307.08691) の書き方である。最初の [FlashAttention](https://arxiv.org/abs/2205.14135) は、キーと値を外側、クエリを内側に置き、毎回正規化し直す書き方だった。考え方は同じである。LLM の decoder のように、先のトークンを見ない causal mask がある場合は、対角より右のブロックを計算せずに飛ばせる。この本のカーネルはマスクを実装しておらず、すべてのブロックを計算する。

ただし、ブロックに分けると 1 つの難所にぶつかる。softmax は行の全体を見ないと計算できないのに、ブロックごとでは行の一部しか見えない。

# softmax は行の全体を必要とする

長さ $n$ の行 $x$ の softmax は、次のように計算する。

$$
m = \max_i x_i, \qquad \ell = \sum_i e^{x_i - m}, \qquad \operatorname{softmax}(x)_i = \frac{e^{x_i - m}}{\ell}
$$

最大値 $m$ を引くのは、指数関数が大きくなりすぎるのを防ぐためである。問題は、最大値 $m$ も指数の和 $\ell$ も、行のすべての要素を見ないと決まらないことである。1 つのブロックを処理した時点では、まだ見ていないブロックに、もっと大きな値があるかもしれない。行の全体を見てから softmax を取るには、クエリのブロック 1 つ分の $128 \times S$ のスコアをオンチップに持てばよく、$S \times S$ の全体は要らない。ただし、この量は $S$ に比例して増える。fp32 で $S = 2048$ なら $128 \times 2048 \times 4$ バイトで 1 MiB、$S = 32768$ なら $128 \times 32768 \times 4$ バイトで 16 MiB になるので、長い系列ではキーをブロックに分けた意味が消える。行の一部だけを見て計算し、後から来るブロックで訂正する仕組みが要る。

# online softmax

online softmax は、これまで見た範囲の最大値 $m$ と指数の和 $\ell$、そして正規化する前の出力 $o$ を持ち歩き、新しいブロックを見るたびに更新する。新しいブロックの $j$ 番目のキーに対するスコアを $s_j$、そのキーに対応する値 (value) の行を $v_j$ とする。$s_j$ は $1/\sqrt{d}$ を掛けた後のスコアである。1 つのブロックでの更新は次のとおりである。

$$
m' = \max\left(m,\ \max_j s_j\right), \qquad \alpha = e^{m - m'}
$$

$$
\ell' = \alpha\,\ell + \sum_j e^{s_j - m'}, \qquad o' = \alpha\,o + \sum_j e^{s_j - m'}\, v_j
$$

すべてのブロックを見終わったら、$o / \ell$ が出力になる。

この更新が正しい理由は次のとおりである。softmax は、最大値を引いて指数を取り、和で割るだけの計算である。基準にする最大値が $m$ から $m'$ に変わったとき、それまでに積んだ項はどれも $e^{x - m}$ の形をしている。これに $\alpha = e^{m - m'}$ を掛けると、$e^{x - m} \cdot e^{m - m'} = e^{x - m'}$ となり、新しい最大値 $m'$ を基準にした形にそろう。$m' \ge m$ なので $\alpha$ は 1 以下で、過去の項を割り引く倍率になる。過去の項をすべて同じ倍率で割り引けば、最初から新しい $m'$ で計算したのと数学的に同じになる。したがって、FlashAttention は近似ではない。丸めの誤差を除けば、素朴な実装と同じ答えを出す。行ごとに追加で持ち歩くのは、$m$ と $\ell$ の 2 つの小さな値だけである。

# models.attention を読む

この本の attention のカーネルを、前半と後半に分けて読む。入力は、クエリとキーを転置した $[d, S]$ の `qt` と `kt`、値の $[S, d]$ の `v` で、どれも bf16 である。$d = 128$ で、$S$ は 512 の倍数とする。引用の前の行で、`scale` に $1/\sqrt{d}$ を入れ、HBM に $[S, d]$ の出力 `out` を確保している。`P` は 128 で、SBUF と PSUM の partition の数である。`CW` は 512 で、fp32 で PSUM の 1 つのバンクに入る列の数である。

```python
    for qi in range(S // P):
        q = nl.ndarray((d, P), dtype=qt.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q, src=qt[:, qi * P:(qi + 1) * P])
        m = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf); nisa.memset(dst=m, value=-3.0e38)
        l = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf); nisa.memset(dst=l, value=0.0)
        o = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf); nisa.memset(dst=o, value=0.0)
        for kj in range(S // CW):
            k = nl.ndarray((d, CW), dtype=kt.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=k, src=kt[:, kj * CW:(kj + 1) * CW])
            ps = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=q, moving=k)
            mx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ps, axis=1)
            mn = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=mn, data=mx, op0=nl.multiply, operand0=scale, op1=nl.maximum, operand1=m)
            neg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg, data=mn, op0=nl.multiply, operand0=-1.0, engine=nisa.engine.vector)
            p = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
            rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=p, op=nl.exp, data=ps, bias=neg, scale=scale, reduce_op=nl.add, reduce_res=rs)
```

[kernels/models.py の attention の前半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L116-L135) から、行末のコメントを除いて引用した。

1 行目の外側のループは、クエリを 128 個ずつ進める。2 行目と 3 行目で、128 個のクエリを $[d, 128]$ として SBUF に読み込む。レイアウトの章で見たとおり、ヘッドの次元 $d$ が partition に来る。4 行目から 6 行目で、このクエリのブロックで持ち歩く 3 つの途中の結果 `m`、`l`、`o` を用意する。`m` は最大値で、最初はとても小さな値 $-3 \times 10^{38}$ にしておく。`l` は指数の和、`o` は正規化前の出力で、どちらも 0 にしておく。3 つとも fp32 で、partition がクエリである。

7 行目の内側のループは、キーを 512 個ずつ進める。8 行目と 9 行目で、512 個のキーを $[d, 512]$ として読み込む。10 行目と 11 行目で、TensorE がクエリを stationary、キーを moving にした行列積を行い、PSUM に $[128, 512]$ のスコアを書く。partition がクエリ、free がキーで、ちょうど PSUM の 1 つのバンクに収まる。まだ $1/\sqrt{d}$ は掛けていない。

12 行目と 13 行目で、VectorE が free の方向、つまりキーの方向に最大値を取る。14 行目と 15 行目の `scalar_tensor_tensor` は、1 つの命令で 2 つの演算をする。ブロックの最大値に $1/\sqrt{d}$ を掛け、それとこれまでの最大値 `m` の大きいほうを取って、新しい最大値 `mn` にする。式の $m'$ である。16 行目と 17 行目で、`mn` の符号を反転した `neg` を作る。次の命令の bias に使うためである。

18 行目から 20 行目が、ScalarE の `activation` 1 命令である。PSUM のスコア `ps` を読み、`scale` を掛けて `bias` の `neg` を足し、指数関数を取る。つまり $e^{s/\sqrt{d} - m'}$ を計算して、bf16 の `p` に書く。同じ命令の中で、free の方向の和を `rs` に書く。$1/\sqrt{d}$ を掛ける、最大値を引く、指数を取る、行の和を取る、の 4 つを 1 命令にまとめているので、ScalarE は PSUM を 1 回読むだけで済む。`p` を bf16 にするのは、次の行列積の入力にするためである。

```python
            al = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=al, op=nl.exp, data=m, bias=neg)
            nisa.scalar_tensor_tensor(dst=l, data=l, op0=nl.multiply, operand0=al, op1=nl.add, operand1=rs)
            pT = nl.ndarray((P, CW // P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            for t in range(CW // P):
                pt = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=pt, data=p[:, t * P:(t + 1) * P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=pT[:, t, :], src=pt, engine=nisa.engine.vector)
            po = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.psum)
            for t in range(CW // P):
                vt = nl.ndarray((P, d), dtype=v.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=vt, src=v[kj * CW + t * P:kj * CW + (t + 1) * P, :])
                nisa.nc_matmul(dst=po, stationary=pT[:, t, :], moving=vt, accumulate=t > 0)
            nisa.scalar_tensor_tensor(dst=o, data=o, op0=nl.multiply, operand0=al, op1=nl.add, operand1=po)
            nisa.tensor_copy(dst=m, src=mn, engine=nisa.engine.vector)
        rl = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rl, data=l)
        nisa.tensor_scalar(dst=o, data=o, op0=nl.multiply, operand0=rl, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out[qi * P:(qi + 1) * P, :], src=o)
    return out
```

[kernels/models.py の attention の後半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L136-L155) から、行末のコメントを除いて引用した。

1 行目と 2 行目で、割り引きの倍率 $\alpha = e^{m - m'}$ を ScalarE で計算する。`data=m` に `bias=neg` を足して指数を取れば、ちょうど $e^{m - m'}$ になる。3 行目で、指数の和を $\ell' = \alpha \ell + \sum_j e^{s_j - m'}$ に更新する。ここでも `scalar_tensor_tensor` が、掛け算と足し算を 1 命令で行う。

4 行目から 8 行目は、レイアウトを直す transpose である。次に計算する重み `p` と値の積 $p V$ は、キーの方向に掛けて足し合わせる。TensorE が足し合わせる方向 (縮約する方向) は partition である。ところが `p` は partition がクエリ、free がキーなので、足し合わせたいキーが free に回っている。そこで、`p` を 128 列ずつ 4 回、TensorE で転置し、partition がキーの `pT` を作る。転置の結果は PSUM の `pt` に出るので、VectorE で SBUF に写す。値の `v` は最初から $[S, d]$ の形で受け取っているので、128 行ずつ読めば、partition がキーになる。

9 行目から 13 行目で、$p V$ を計算する。4 つの 128 キーの小片について、`pT` の小片を stationary、値の小片を moving にした行列積を、PSUM の `po` に積み上げる。`accumulate=t > 0` は、タイリングの章で見た、最初だけ上書きして残りを足す指定である。結果は $[128, d]$ で、このブロックの $\sum_j e^{s_j - m'} v_j$ にあたる。

14 行目で、出力を $o' = \alpha o + p V$ に更新する。15 行目で、最大値 `m` を新しい `mn` に置き換え、次のブロックへ進む。すべてのキーのブロックが終わったら、16 行目から 18 行目で、`l` の逆数を取って `o` に掛け、$o / \ell$ を作る。割り算はクエリのブロックごとに 1 回だけで、ブロックごとには行わない。最後に、19 行目でこのクエリのブロックの出力を HBM に書く。$S \times S$ の行列はどこにも書かれていない。

# 測った時間を読む

先に結論を述べる。$S = 2048$ の実測 235.2 µs は、スループットと帯域の上限から出した時間の下限の 5 倍以上である。差の候補は、小さな DMA 命令の固定費と、命令の依存の連なりである。以下、この順に確かめる。

このカーネルを、$S = 512$ と $S = 2048$ の 2 つで、1 つの物理コアで動かした。どちらも NumPy で計算した素朴な attention の答えと、最大の絶対誤差を参照の最大の絶対値で割った値が 3e-2 以下という許容の中で合った。入力が bf16 で、重み `p` も bf16 に丸めてから値に掛けるので、誤差にはその丸めが入る。

| 系列の長さ | クエリのブロック × キーのブロック | 実測 | 1 ステップあたり |
|---|---:|---:|---:|
| 512 | $4 \times 1 = 4$ | 31.4 µs | 約 3.9 µs |
| 2048 | $16 \times 4 = 64$ | 235.2 µs | 約 3.4 µs |

実測は、trn2.48xlarge で LNC=2、grid=1 として 1 つの物理コアを使い、bf16、$d = 128$ の入力を 20 回動かした device clock の平均である。1 ステップは、128 個のクエリと 512 個のキーの組 1 つである。1 ステップあたりの時間は、copy_f512 の 15.9 µs から取った起動の固定費の約 16 µs を引いてステップの数で割った値で、$(31.4 - 16) \div 4$ と $(235.2 - 16) \div 64$ である。

まず、時間の下限を出す。仕事の量をエンジンのスループットか帯域の上限で割った値で、実測はこれより短くならない。行列積 1 つは、掛け算と足し算を $S^2 \times d$ 回ずつ行うので $2 \times S^2 \times d$ FLOP である。演算の回数は、$Q K^\top$ と $p V$ の 2 つを合わせて $2 \times 2 \times S^2 \times d$ で、$S = 2048$ なら約 2.15 GFLOP である。1 つの物理コアで matmul_rate から測った BF16 の演算スループット約 72 TFLOPS で割ると、約 30 µs になる。この 30 µs は行列積だけの下限で、TensorE を通る 4 回の transpose は入っていない。

HBM の転送の量は、クエリのブロックごとにキーと値を全部読み直すので、それぞれ $16 \times 512$ KiB、合わせて約 16 MiB である。1 つの物理コアで大きな DMA 命令を流して測った 407 GB/s を当てると、帯域だけから出る時間の下限は約 41 µs になる。クエリの読み込み 512 KiB と出力の書き出し 1 MiB を足しても約 45 µs である。

演算と転送が完全に重なるなら、下限は 2 つのうち大きいほうの約 45 µs で決まる。測った 235.2 µs は、その 5 倍以上である。

![models.attention の 1 ステップの命令を、依存の順に縦に並べた図。TensorE の QK、VectorE の最大値、新しい最大値、ScalarE の exp と行の和、alpha、TensorE の 4 回の transpose、VectorE のコピー、TensorE の 4 回の pv、VectorE の出力の更新。右に、S = 512 で 4 ステップ 31.4 µs、S = 2048 で 64 ステップ 235.2 µs、1 ステップ約 3.4 から 3.9 µs と書いてある](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch16-flash-chain.png)

1 ステップの中の仕事を、エンジンごとに見積もる。TensorE は、moving の 512 列の行列積 1 回と、128 列ずつの transpose 4 回と行列積 4 回で、合わせて $512 + 8 \times 128 = 1536$ 列を流す。matmul_rate で測った 512 列の行列積 1 回は $240.1 \div 1024$ で約 0.23 µs、起動の固定費の約 16 µs を引くと約 0.22 µs である。この時間が列の数に比例し、transpose も同じだと仮定すると、1536 列で約 0.7 µs になる。128 列の命令 8 回に命令ごとの固定費があれば、これより長くなる。ScalarE の 512 列の指数関数には、act_seq_exp で測った 1 命令あたりの $(100.7 - 16) \div 256$、約 0.33 µs を当てる。

DMA は、キーの 128 KiB が 1 命令、値の 32 KiB が 4 命令で、合わせて 256 KiB である。帯域の 407 GB/s だけなら約 0.64 µs だが、512 KiB より小さい DMA 命令は帯域を使い切らず、1 命令に 0.8 から 0.9 µs ほどの固定費がある。

キーや値と同じ大きさの命令を 2 つのキューで流した実測では、128 KiB の stream_p128_c256_contiguous が 1 命令あたり $(87.2 - 16) \div 128$ で約 0.56 µs、32 KiB の stream_p128_c64_contiguous が $(261.9 - 16) \div 512$ で約 0.48 µs である。これは 2 つのキューで命令を重ねたときの経過時間で、5 命令が同じように重なると仮定すると約 2.5 µs になる。64 KiB の命令を 1 つのキューだけで流した stream_b512_q1 は 1 命令あたり $(496.9 - 16) \div 512$ の約 0.94 µs で、5 命令が 1 つずつ順に流れるなら固定費だけで 4 µs 以上になり、1 ステップの約 3.4 µs に収まらない。attention の `dma_copy` はキューも DGE のモードも指定していないので、どちらに近いかはこのカーネルでは確かめていない。

ここまでの 1 ステップの見積もりを表にまとめる。どの行も、上で述べた仮定を置いたモデルの値である。

| 1 ステップの仕事 | 見積もり | 仮定 |
|---|---:|---|
| TensorE の 1536 列 | 約 0.7 µs | 時間が列の数に比例し、transpose も行列積と同じ |
| ScalarE の指数関数 1 命令 | 約 0.33 µs | act_seq_exp の 1 命令と同じ |
| DMA の 5 命令 | 約 2.5 µs | 2 つのキューで重なる |
| 合計 | 約 3.5 µs | 3 つを単純に足す |

この見積もりでは、TensorE と ScalarE の仕事は 1 ステップで合わせて約 1.0 µs で、DMA の約 2.5 µs を足すと約 3.5 µs になり、測った 1 ステップの約 3.4 から 3.9 µs に近い。ただし、この一致は小さな DMA 命令が時間の大半を占める証拠にはならない。キーと値の読み込みは計算の結果に依存しないので計算と重なりうる。また、1 ステップに 10 個ある小さな命令、つまり `tensor_reduce`、3 回の `scalar_tensor_tensor`、`tensor_scalar`、5 回の `tensor_copy` と、割り引きの倍率 $\alpha$ を計算する 2 つ目の `activation` は、この見積もりに入っていない。

DMA の命令の固定費に加えて、図の命令の並びも 1 ステップの時間を延ばす。1 ステップの命令は、ほとんどが前の命令の結果を使う。最大値を取るにはスコアが要り、指数を取るには新しい最大値が要り、transpose には `p` が要り、$p V$ には `pT` が要り、出力の更新には `po` と $\alpha$ が要る。依存の無い仕事なら、エンジンどうしで重なる。two_engines の実測では、行列積だけが 74.3 µs、活性化だけが 102.0 µs で、両方を同時に流しても 102.1 µs だった。ここでは計算の命令が前の命令の結果を待つので重ならず、計算の命令の時間が足し合わさる。

さらに、次のステップの `mn` から後ろは前のステップが書いた `m` を使うので、同じクエリのブロックの中では、最大値の更新から後ろはステップどうしも順番にしか進めない。次のステップのキーと値の読み込み、$Q K^\top$、ブロックの最大値は `m` を使わないので、依存の上では先に進められる。

この章の仮説は、1 ステップの時間が、帯域や演算のスループットの上限から出した下限ではなく、小さな DMA 命令の固定費とこの依存の連なりで決まっている、というものである。2 つの内訳は、このカーネルでは分けて測っていない。$S = 512$ と $S = 2048$ で 1 ステップあたりの時間が約 3.9 µs と約 3.4 µs で近いことは、1 ステップの費用がほぼ一定であることを示す。$3.85 - 3.43$ の約 0.4 µs の差は、クエリの読み込み、3 回の `memset`、逆数、出力の書き出しというクエリのブロックごとの仕事が、$S = 512$ では 1 ステップに 1 回、$S = 2048$ では 4 ステップに 1 回入ることと向きが合う。

# 次に効く手

プロファイラの章で述べたとおり、改善は 1 つずつ行い、そのたびに測る。このカーネルには、よく知られた改善がすでにいくつか入っている。

1 つ目は、割り算を最後まで遅らせることである。softmax の割り算をブロックごとに行わず、正規化前の出力を積み上げて、最後に 1 回だけ逆数を掛ける。2 つ目は、$1/\sqrt{d}$ を掛ける、最大値を引く、指数を取る、行の和を取る、の 4 つを ScalarE の 1 命令にまとめることである。VectorE に集計を集中させないので、VectorE の負担が減る。3 つ目は、transpose する `p` を bf16 にすることである。転置する前に型を小さくしておくと、PSUM に出る結果も、それを SBUF に写す量も半分になる。

残っている余地は 2 つあり、どちらもこの本では測っていない。1 つ目は、小さな DMA 命令を減らすことである。$S = 2048$ のキーと値は bf16 で合わせて 1 MiB で、[matmul_resident](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py) が SBUF に常駐させた 8 MiB より小さい。キーと値を最初に 1 回だけ SBUF に読み込めば、1 ステップに 5 個ある DMA 命令が無くなり、HBM から読むキーと値の量も約 16 MiB から 1 MiB に減る。$2048^3$ の行列積では、moving の側を常駐させた matmul_resident が 249.0 µs で、読み直す matmul_tiled の 616.3 µs より短かったが、DMA のキューの指定も変えているので常駐だけの効果ではない。

2 つ目は、クエリのブロックの間の重なりである。同じクエリのブロックの中では、最大値の更新から後ろが `m` を通じて順番にしか進めないが、別のクエリのブロックどうしは独立している。2 つのクエリのブロックを交互に進めれば、一方の ScalarE と VectorE の仕事の間に、もう一方の TensorE の仕事を入れられる見込みがある。そのためには、パイプラインの章で見たとおり、2 つのクエリのブロックのスコア、transpose、出力の PSUM のタイルを別々のバンクに置き、コンパイラが重ねても壊れないと証明できるようにする。1 ステップで使う PSUM は、スコアがバンク 1 つ、transpose と出力の小さなタイルが数個なので、8 つのバンクの中で 2 組を分けて持てる。


# メモリの見方でまとめる

FlashAttention が何を減らし、何を減らさないかを表にまとめる。

| 観点 | 素朴な attention | FlashAttention |
|---|---|---|
| 作る中間の行列 | $S \times S$ のスコアと重み | ブロック × ブロックの部分のスコアだけで、使ったら捨てる |
| 追加のメモリ | $S^2$ に比例 | $S$ に比例する、行ごとの $m$ と $\ell$ の分 |
| $S \times S$ の HBM への書き出し | あり | 一度もない |
| softmax | 行の全体を見て一度に | online softmax でブロックを見るたびに更新する |
| 答え | 定義どおり | 丸めの誤差を除いて同じ |
| 演算の回数 | $S^2 d$ に比例 | $S^2 d$ に比例し、割り引きの分だけわずかに増える |

誤解しやすい点は、FlashAttention が演算の回数を減らしていないことである。$Q K^\top$ も $p V$ も、相変わらず $S^2$ に比例する回数だけ行う。FlashAttention が減らすのは演算ではなく、$S \times S$ を HBM に置くことで生じる往復である。

HBM の転送そのものは、ゼロにはならない。この本のカーネルはクエリのブロックごとにキーと値を読み直すので、転送の量には $S^2$ に比例する項が残る。キーと値の全体が SBUF に載る長さなら、1 回だけ読んで常駐させればこの項は無くなり、載らない長さで読み直しが必要になる。最初の FlashAttention では、GPU のオンチップのメモリである SRAM の容量を $M$ として、[HBM の読み書きの量](https://arxiv.org/abs/2205.14135)が $\Theta(S^2 d^2 / M)$、つまり定数倍を除いて $S^2 d^2 / M$ に比例する量になる。SRAM が大きく、ヘッドの次元が小さいほど、削減の割合は大きくなる。最初の FlashAttention を A100 で測った GPT-2 medium の forward と backward では、系列の長さ 1024、ヘッドの次元 64、16 ヘッド、バッチ 64 の条件で、attention の HBM の読み書きが [40.3 GB から 4.4 GB に減った](https://arxiv.org/abs/2205.14135)。Trainium での削減の割合は、実装と形によって変わる。

# まとめ

FlashAttention は、クエリ、キー、値をブロックに分け、online softmax で最大値と指数の和をブロックを見るたびに更新することで、$S \times S$ の行列を一度も作らずに正確な attention を計算する。この本のカーネルは、1 つの物理コアの $S = 2048$ の場合に 235.2 µs で、TensorE のスループットから出した時間の下限の約 30 µs、DMA の帯域から出した下限の約 41 µs のどちらよりもずっと長い。1 ステップ約 3.4 µs の中身の候補は小さな DMA 命令の固定費と命令の依存の連なりで、内訳は分けて測っていない。次に試す候補は、キーと値を SBUF に常駐させて小さな DMA 命令を減らすことと、独立なクエリのブロックどうしを重ねて連なりの待ちを埋めることで、どちらもこの本ではまだ測っていない。
