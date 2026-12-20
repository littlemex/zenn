---
title: "FlashAttention: スコアの行列を作らない"
---

# はじめに

融合の章では、中間の結果を HBM に書き出さず SBUF に留めると、HBM の往復が消えることを見た。この章では、その考え方を attention の全体に当てはめた FlashAttention を扱う。素朴な attention は、系列の長さ $S$ に対して $S \times S$ のスコアの行列を作り、HBM に書いては読み直す。FlashAttention は、この $S \times S$ の行列を一度も作らず、クエリ、キー、値を小さなブロックに分けて、SBUF の上だけで計算する。鍵になるのは online softmax と呼ばれる計算の仕方である。

この章を読み終えると、読者は次のことができるようになる。$S \times S$ の行列がどこで生まれ、なぜ書き出しが無駄なのかを説明すること。online softmax が、行の全体を見ずに正しい softmax を積み上げる理由を、式で説明すること。この本の attention のカーネルを 1 行ずつ読み、どの命令がどのエンジンで動くかを言えること。そして、測った時間が TensorE と DMA のどちらの上限からも遠いことを、命令の依存の連なりから説明することである。

# スコアの行列はどこで生まれるか

系列の長さを $S$、ヘッドの次元を $d$ とする。1 つのヘッドの attention は、次の 3 段で計算する。

$$
\mathbf{S} = \frac{Q K^\top}{\sqrt{d}}, \qquad A = \operatorname{softmax}(\mathbf{S}), \qquad O = A V
$$

$Q$、$K$、$V$ と出力 $O$ は、どれも $S \times d$ で、大きさは $S$ に比例する。途中のスコア $\mathbf{S}$ と重み $A$ だけが $S \times S$ で、$S$ の 2 乗で膨らむ。すべてのトークンがすべてのトークンを見るので、総当たりの $S \times S$ になる。

大きさを数えてみる。$S = 2048$ のとき、fp32 の $\mathbf{S}$ は 1 つのヘッドで 16 MiB である。$S = 32768$ なら 4 GiB になる。NeuronCore-v3 の SBUF は 28 MiB なので、長い系列では $\mathbf{S}$ は SBUF に載らず、HBM に置くしかない。しかもこれは 1 つのヘッド、1 つの系列の分で、実際にはヘッドの数とバッチの数だけ増える。

# 書き出しがなぜ無駄なのか

素朴な attention は、3 段を別々に実行し、そのたびに $S \times S$ の行列を HBM に書いて読み直す。$Q K^\top$ を計算して $\mathbf{S}$ を HBM に書き、$\mathbf{S}$ を読んで softmax を取って $A$ を書き、$A$ を読んで $V$ を掛けて出力を書く。

この書き方には 2 つの損がある。1 つ目は容量の損で、$S \times S$ の行列を丸ごと確保する必要がある。2 つ目は帯域の損で、$S \times S$ の行列を書いて読み直す往復が、HBM の帯域を使う。しかも、attention の中間の行列は一度使えば捨てるので、HBM に置く意味がもともとない。最終的に欲しいのは $S \times d$ の出力 $O$ だけである。

往復の量を比べると、効果の大きさの見当がつく。素朴な実装は、1 つのヘッドで $S^2$ 個の要素を書いて読み直すことを 2 回行う。ブロックに分けた実装で HBM に出るのは、出力の $S \times d$ だけである。往復の比はおおよそ $S / d$ で、$S = 2048$、$d = 128$ なら 16 倍の大きさになる。この 16 倍は転送の量から出したモデルの比で、測った値ではない。転送の量が時間を決めていなければ、時間の比は 16 倍にはならない。

<!-- NEED-CASE: 素朴な 2 パスの attention (S を HBM に書いて読み直す) を同じ形 s2048 で書き、models.attention と時間を比べる。HBM の転送量も neuron-explorer の hbm_read_bytes / hbm_write_bytes で並べる。 -->

# ブロックに分けて計算する

FlashAttention は、$Q$、$K$、$V$ をブロックに分ける。クエリのブロックを 1 つ固定し、キーと値のブロックを順に持ってきて、そのブロック分の部分の attention を SBUF の上で済ませる。すべてのキーと値のブロックを見終わったら、そのクエリのブロックの出力ができあがり、HBM に書く。

![左は S × S のスコアの格子で、クエリのブロック 1 行のうち、処理済みのブロックと処理中のブロックだけが強調され、残りは作られない。右は、クエリのブロックごとに SBUF に持ち続ける 3 つの値、走っている最大値 m、指数の和 l、正規化前の出力 o](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch16-flash-tiles.png)

図の左の格子が、本来の $S \times S$ のスコアの行列である。素朴な実装はこれを全部作るが、FlashAttention が触るのは、強調したブロックだけである。処理中のブロックは SBUF の上で計算され、使ったらすぐ捨てられる。格子の残りの部分が、行列としてまとめて置かれることは一度もない。ある瞬間に SBUF に載っているのは、処理中のクエリ、キー、値のブロックと、部分のスコア、そして図の右の 3 つの値だけである。

このループの順番は、クエリのブロックを外側に置き、正規化を最後に 1 回だけ行う形で、[FlashAttention-2](https://arxiv.org/abs/2307.08691) の書き方である。[最初の FlashAttention の論文](https://arxiv.org/abs/2205.14135)は、キーと値を外側、クエリを内側に置き、毎回正規化し直す書き方だった。考え方は同じである。LLM の decoder のように、先のトークンを見ない因果のマスクがある場合は、対角より右のブロックを計算せずに飛ばせる。

ただし、ブロックに分けると 1 つの難所にぶつかる。softmax は行の全体を見ないと計算できないのに、ブロックごとでは行の一部しか見えない。

# softmax は行の全体を必要とする

長さ $n$ の行 $x$ の softmax は、次のように計算する。

$$
m = \max_i x_i, \qquad \ell = \sum_i e^{x_i - m}, \qquad \operatorname{softmax}(x)_i = \frac{e^{x_i - m}}{\ell}
$$

最大値 $m$ を引くのは、指数関数が大きくなりすぎるのを防ぐためである。問題は、最大値 $m$ も指数の和 $\ell$ も、行のすべての要素を見ないと決まらないことである。1 つのブロックを処理した時点では、まだ見ていないブロックに、もっと大きな値があるかもしれない。行の全体を見てから softmax を取るやり方に戻ると、$S \times S$ を全部持つことになり、ブロックに分けた意味が消える。行の一部だけを見て計算し、後から来るブロックで訂正する仕組みが要る。

# online softmax

online softmax は、これまで見た範囲の最大値 $m$ と指数の和 $\ell$、そして正規化する前の出力 $o$ を持ち歩き、新しいブロックを見るたびに更新する。新しいブロックのスコアを $s_j$、値を $v_j$ とすると、1 つのブロックでの更新は次のとおりである。

$$
m' = \max\left(m,\ \max_j s_j\right), \qquad \alpha = e^{m - m'}
$$

$$
\ell' = \alpha\,\ell + \sum_j e^{s_j - m'}, \qquad o' = \alpha\,o + \sum_j e^{s_j - m'}\, v_j
$$

すべてのブロックを見終わったら、$o / \ell$ が出力になる。

この更新が正しい理由は次のとおりである。softmax は、最大値を引いて指数を取り、和で割るだけの計算である。基準にする最大値が $m$ から $m'$ に変わったとき、それまでに積んだ項はどれも $e^{x - m}$ の形をしているので、$\alpha = e^{m - m'}$ を掛ければ $e^{x - m'}$ にそろう。過去の項をすべて同じ倍率で割り引けば、最初から新しい $m'$ で計算したのと数学的に同じになる。したがって、FlashAttention は近似ではない。丸めの誤差を除けば、素朴な実装と同じ答えを出す。行ごとに追加で持ち歩くのは、$m$ と $\ell$ の 2 つの小さな値だけである。

# models.attention を読む

この本の attention のカーネルを、前半と後半に分けて読む。入力は、クエリとキーを転置した $[d, S]$ の `qt` と `kt`、値の $[S, d]$ の `v` で、どれも bf16 である。$d = 128$ で、$S$ は 512 の倍数とする。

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

[kernels/models.py の attention の前半](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L116-L135) から、行末のコメントを除いて引用した。

1 行目の外側のループは、クエリを 128 個ずつ進める。2 行目と 3 行目で、128 個のクエリを $[d, 128]$ として SBUF に読み込む。レイアウトの章で見たとおり、ヘッドの次元 $d$ が partition に来る。4 行目から 6 行目で、このクエリのブロックで持ち歩く 3 つの値を用意する。`m` は最大値で、最初はとても小さな値 $-3 \times 10^{38}$ にしておく。`l` は指数の和、`o` は正規化前の出力で、どちらも 0 にしておく。3 つとも fp32 で、partition がクエリである。

7 行目の内側のループは、キーを 512 個ずつ進める。8 行目と 9 行目で、512 個のキーを $[d, 512]$ として読み込む。10 行目と 11 行目で、TensorE がクエリを stationary、キーを moving にした行列積を行い、PSUM に $[128, 512]$ のスコアを書く。partition がクエリ、free がキーで、ちょうど PSUM の 1 つのバンクに収まる。まだ $1/\sqrt{d}$ は掛けていない。

12 行目と 13 行目で、VectorE が free の方向、つまりキーの方向に最大値を取る。14 行目と 15 行目の `scalar_tensor_tensor` は、1 つの命令で 2 つの演算をする。ブロックの最大値に $1/\sqrt{d}$ を掛け、それとこれまでの最大値 `m` の大きいほうを取って、新しい最大値 `mn` にする。式の $m'$ である。16 行目と 17 行目で、`mn` の符号を反転した `neg` を作る。次の命令の bias に使うためである。

18 行目から 20 行目が、ScalarE の `activation` 1 命令である。PSUM のスコア `ps` を読み、`scale` を掛けて `bias` の `neg` を足し、指数関数を取る。つまり $e^{s/\sqrt{d} - m'}$ を計算して、bf16 の `p` に書く。同じ命令の中で、free の方向の和を `rs` に書く。1/√d を掛ける、最大値を引く、指数を取る、行の和を取る、の 4 つを 1 命令にまとめているので、ScalarE は PSUM を 1 回読むだけで済む。`p` を bf16 にするのは、次の行列積の入力にするためである。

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

[kernels/models.py の attention の後半](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L136-L155) から、行末のコメントを除いて引用した。

1 行目と 2 行目で、割り引きの倍率 $\alpha = e^{m - m'}$ を ScalarE で計算する。`data=m` に `bias=neg` を足して指数を取れば、ちょうど $e^{m - m'}$ になる。3 行目で、指数の和を $\ell' = \alpha \ell + \sum_j e^{s_j - m'}$ に更新する。ここでも `scalar_tensor_tensor` が、掛け算と足し算を 1 命令で行う。

4 行目から 8 行目は、レイアウトを直す transpose である。次に計算する $p V$ は、キーの方向で縮約する。ところが `p` は partition がクエリ、free がキーなので、縮約したいキーが free に回っている。そこで、`p` を 128 列ずつ 4 回、TensorE で転置し、partition がキーの `pT` を作る。転置の結果は PSUM の `pt` に出るので、VectorE で SBUF に写す。値の `v` は最初から $[S, d]$ の形で受け取っているので、128 行ずつ読めば、partition がキーになる。

9 行目から 13 行目で、$p V$ を計算する。4 つの 128 キーの小片について、`pT` の小片を stationary、値の小片を moving にした行列積を、PSUM の `po` に積み上げる。`accumulate=t > 0` は、タイリングの章で見た、最初だけ上書きして残りを足す指定である。結果は $[128, d]$ で、このブロックの $\sum_j e^{s_j - m'} v_j$ にあたる。

14 行目で、出力を $o' = \alpha o + p V$ に更新する。15 行目で、最大値 `m` を新しい `mn` に置き換え、次のブロックへ進む。すべてのキーのブロックが終わったら、16 行目から 18 行目で、`l` の逆数を取って `o` に掛け、$o / \ell$ を作る。割り算はクエリのブロックごとに 1 回だけで、ブロックごとには行わない。最後に、19 行目でこのクエリのブロックの出力を HBM に書く。$S \times S$ の行列はどこにも書かれていない。

# 測った時間を読む

このカーネルを、$S = 512$ と $S = 2048$ の 2 つで、1 つの物理コアで動かした。どちらも NumPy で計算した素朴な attention の答えと合った。

| 系列の長さ | クエリのブロック × キーのブロック | 実測 | 1 ステップあたり |
|---|---:|---:|---:|
| 512 | 4 × 1 = 4 | 31.4 µs | 約 3.9 µs |
| 2048 | 16 × 4 = 64 | 235.2 µs | 約 3.4 µs |

1 ステップは、128 個のクエリと 512 個のキーの組 1 つである。1 ステップあたりの時間は、固定の 16 µs を引いてステップの数で割った値である。

まず、上限を出す。演算の回数は、$Q K^\top$ と $p V$ を合わせて $2 \times 2 \times S^2 \times d$ で、$S = 2048$ なら約 2.15 GFLOP である。1 つの物理コアで測った BF16 の速さ、約 72 TFLOPS で割ると、約 30 µs になる。HBM の転送の量は、クエリのブロックごとにキーと値を全部読み直すので、それぞれ $16 \times 512$ KiB、合わせて約 16 MiB である。407 GB/s なら約 41 µs になる。どちらも、測った 235.2 µs よりずっと短い。

![models.attention の 1 ステップの命令を、依存の順に縦に並べた図。TensorE の QK、VectorE の最大値、新しい最大値、ScalarE の exp と行の和、alpha、TensorE の 4 回の transpose、VectorE のコピー、TensorE の 4 回の pv、VectorE の出力の更新。右に、S = 512 で 4 ステップ 31.4 µs、S = 2048 で 64 ステップ 235.2 µs、1 ステップ約 3.4 から 3.9 µs と書いてある](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch16-flash-chain.png)

1 ステップの中の仕事を、エンジンごとに見積もる。TensorE は、moving の 512 列の行列積 1 回と、128 列ずつの transpose 4 回と行列積 4 回で、合わせて $512 + 8 \times 128 = 1536$ 列を流す。1 サイクルに 1 列なら約 0.64 µs である。ScalarE の指数関数は 512 要素で約 0.43 µs、DMA はキーと値の 256 KiB で約 0.64 µs になる。どのエンジンの仕事も 1 ステップで 1 µs に満たないのに、1 ステップには約 3.4 µs かかっている。

この差は、図の命令の並びから説明できる。1 ステップの命令は、ほとんどが前の命令の結果を使う。最大値を取るにはスコアが要り、指数を取るには新しい最大値が要り、transpose には `p` が要り、$p V$ には `pT` が要り、出力の更新には `po` と $\alpha$ が要る。命令は別々のエンジンで動くので、1 つの命令が終わってから次のエンジンが動き出すまでの受け渡しが、ステップの中で何度も起きる。さらに、次のキーのブロックの更新は `m` を使うので、同じクエリのブロックの中では、ステップどうしも順番にしか進めない。1 ステップの時間は、各エンジンの仕事の量ではなく、この依存の連なりの長さで決まっていると考えられる。$S = 512$ と $S = 2048$ で 1 ステップあたりの時間がほぼ同じなのも、この見方と合う。

# 次に効く手

プロファイラの章で述べたとおり、改善は 1 つずつ行い、そのたびに測る。このカーネルには、よく知られた改善がすでにいくつか入っている。

1 つ目は、割り算を最後まで遅らせることである。softmax の割り算をブロックごとに行わず、正規化前の出力を積み上げて、最後に 1 回だけ逆数を掛ける。2 つ目は、1/√d を掛ける、最大値を引く、指数を取る、行の和を取る、の 4 つを ScalarE の 1 命令にまとめることである。VectorE に集計を集中させないので、VectorE の負担が減る。3 つ目は、transpose する `p` を bf16 にすることである。転置する前に型を小さくしておくと、PSUM に出る結果も、それを SBUF に写す量も半分になる。

残っている大きな余地は、クエリのブロックの間の重なりである。同じクエリのブロックの中のステップは `m` を通じて順番にしか進めないが、別のクエリのブロックどうしは独立している。2 つのクエリのブロックを交互に進めれば、一方の ScalarE と VectorE の仕事の間に、もう一方の TensorE の仕事を入れられる。そのためには、パイプラインの章で見たとおり、2 つのクエリのブロックのスコア、transpose、出力の PSUM のタイルを別々のバンクに置き、コンパイラが重ねても壊れないと証明できるようにする。1 ステップで使う PSUM は、スコアがバンク 1 つ、transpose と出力の小さなタイルが数個なので、8 つのバンクの中で 2 組を分けて持てる。

<!-- NEED-CASE: models.attention の変種として、2 つのクエリのブロックを交互に進め、m/l/o と PSUM のタイルを 2 組持つ変種を s2048 で測る。1 ステップあたりの時間が約 3.4 µs から下がるかを見る。neuron-explorer の帯で、TensorE と ScalarE の重なりも確かめる。 -->

# メモリの見方でまとめる

FlashAttention が何を減らし、何を減らさないかを表にまとめる。

| 観点 | 素朴な attention | FlashAttention |
|---|---|---|
| 作る中間の行列 | $S \times S$ のスコアと重み | ブロック × ブロックの部分のスコアだけで、使ったら捨てる |
| 追加のメモリ | $S^2$ に比例 | $S$ に比例する、行ごとの $m$ と $\ell$ の分 |
| $S \times S$ の HBM への書き出し | あり | 一度もない |
| softmax | 行の全体を見て一度に | online softmax で走りながら補正する |
| 答え | 定義どおり | 丸めの誤差を除いて同じ |
| 演算の回数 | $S^2 d$ に比例 | $S^2 d$ に比例し、割り引きの分だけわずかに増える |

誤解しやすい点は、FlashAttention が演算の回数を減らしていないことである。$Q K^\top$ も $p V$ も、相変わらず $S^2$ に比例する回数だけ行う。速くなるのは、$S \times S$ を HBM に置かず、その往復を消したからである。

HBM の転送そのものは、ゼロにはならない。クエリのブロックごとにキーと値を読み直すので、転送の量には $S^2$ に比例する項が残る。最初の FlashAttention の論文は、SRAM の容量を $M$ として、HBM の読み書きの量を $\Theta(S^2 d^2 / M)$ と示している。SRAM が大きく、ヘッドの次元が小さいほど、削減の割合は大きくなる。この本のカーネルでも、$S = 2048$ でキーと値の読み直しに約 16 MiB を運んでいる。その論文の GPT-2 の設定の測定では、attention の HBM の読み書きが約 40 GB から約 4.4 GB に減ったと報告されている。Trainium での削減の割合は、実装と形によって変わる。

# まとめ

FlashAttention は、クエリ、キー、値をブロックに分け、online softmax で最大値と指数の和を走りながら補正することで、$S \times S$ の行列を一度も作らずに正確な attention を計算する。この本のカーネルは、$S = 2048$ で 235.2 µs で、TensorE の約 30 µs、DMA の約 41 µs のどちらの上限からも遠く、1 ステップ約 3.4 µs の命令の依存の連なりで決まっていた。次に効くのは、独立なクエリのブロックどうしを重ねて、この連なりの待ちを埋めることである。
