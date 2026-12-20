---
title: "カーネル融合で HBM の往復を消す"
---

# はじめに

ここまでの章では、1 つのカーネルに 1 つの演算がある場合を見てきた。実際のモデルでは、演算は順番につながっている。行列積の結果に活性化関数をかけ、その結果をまた次の行列積に渡す。この章からは、演算を足していく。

演算を 1 つずつ別のカーネルで実行すると、間の結果は毎回 HBM に書き出され、次のカーネルが HBM から読み直す。2 つの演算を 1 つのカーネルにまとめれば、間の結果をチップの上に置いたまま次の演算に渡せる。このように複数の演算を 1 つのカーネルにまとめることを、カーネル融合と呼ぶ。英語では kernel fusion で、まとめたカーネルを fused kernel と呼ぶ。

この章の目的は、融合で何が縮むのかを数えられるようになることである。融合で消えるものは 3 つある。間の結果を運ぶバイト数、その転送を待つ時間、そしてカーネルを分けたときに増える起動の時間である。どれが効くかはカーネルの大きさで変わる。この章では、行列積と relu の 2 つの演算を、融合した場合と HBM を往復させた場合で比べ、この 3 つを測った値で分けてみる。

# 融合で何が変わるか

## バイト数で数える

演算が 3 つ順につながっている場合を考える。

演算を別々のカーネルで実行すると、各カーネルは「HBM から SBUF に読む、計算する、HBM に書き戻す」を繰り返す。演算 1 の結果は HBM に書かれ、演算 2 のカーネルがそれを読む。演算 2 の結果も同じように HBM を往復する。3 つの演算の間には 2 つの中間の結果があり、それぞれが 1 回書かれて 1 回読まれる。演算 3 の結果は最後の出力なので、融合しても書き出す必要がある。

3 つを 1 つのカーネルにまとめると、入力を 1 回読んだあとは、中間の結果を SBUF か PSUM に置いたまま次の演算に渡せる。HBM に書くのは最後の出力だけになる。

入力のバイト数を $B_{\text{in}}$、出力を $B_{\text{out}}$、中間の結果の合計を $B_{\text{mid}}$ とすると、HBM との間で運ぶバイト数は次のように変わる。

$$
B_{\text{分けた場合}} = B_{\text{in}} + 2B_{\text{mid}} + B_{\text{out}}, \qquad B_{\text{融合}} = B_{\text{in}} + B_{\text{out}}
$$

中間の結果は書いて読むので 2 倍になっている。カーネルが帯域で決まる範囲では、時間は運ぶバイト数に比例するので、融合で縮む割合はこの 2 つの比で見積もれる。

例えば、$x$ を読み、2 倍し、1 を足して書くという 2 段の要素ごとの演算では、$B_{\text{in}} = B_{\text{out}} = B_{\text{mid}}$ である。分けると 4 回分、融合すると 2 回分の転送になるので、帯域で決まるなら融合で 2 倍速くなる。

<!-- NEED-CASE: two-step element-wise chain (load x, a = 2x, b = a + 1, store b) on [128, 8192] fp32 tiles over 32 MiB, fused against store a / load a in between, to check the 2x bandwidth prediction on the device. -->

roofline の言葉で言い直すと、融合は演算の回数を変えずにメモリの側のバイト数を減らすので、演算強度が上がる。演算強度が分かれ目より左にある、つまりメモリで決まるカーネルほど、融合の効き目は大きい。逆に、行列積の大きいもののように演算で決まるカーネルでは、バイト数を減らしても時間はあまり縮まない。

この数え方からは、もう 1 つ大事なことが言える。融合で何倍速くなったという話を自分のカーネルに当てはめるときは、その例が何回分の往復を消したのかを確かめる必要がある。往復を 1 回しか消さない場所に、往復を 10 回消した例と同じ倍率は来ない。

## 待つ時間と起動の時間

バイト数のほかに、融合で消えるものが 2 つある。

1 つ目は、転送を待つ時間である。中間の結果を HBM に書いてから読み直すとき、読む DMA は書く DMA が終わるまで始められない。そのあとの演算も、読む DMA が終わるまで始められない。この 2 つの DMA は依存の鎖の上にあるので、ほかの仕事の陰に隠れず、時間がそのまま全体に足される。DMA の章で見たとおり、DMA には転送の量によらない固定の時間がある。往復のバイト数が小さくても、この固定の時間と、DMA が終わったことを次の命令に伝える時間は消えない。

2 つ目は、カーネルの起動の時間である。演算を別々のカーネルにすると、カーネルの数だけ起動の時間がかかる。この本の測定では、起動の時間は 1 回約 16 µs だった。これは nrtpy からカーネルを直接起動したときの値で、フレームワークから起動するときは、さらに別の時間が足される。

# HBM の往復を入れたカーネルと融合したカーネル

融合の効き目を測るため、行列積のあとに relu をかけるカーネルを 2 通りに書いた。2 通りとも 1 つのカーネルの中に入れたので、起動の時間は同じである。違いは、行列積の結果を HBM に往復させるかどうかだけである。

```python
def mm_relu(xt, w, scratch, mode="fused"):
    K, T = xt.shape
    N = w.shape[1]
    s = _load_stationary(xt)
    ps = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(K // P):
        m = nl.ndarray((P, N), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=m, accumulate=k > 0)
    h = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
    if mode == "fused":
        nisa.activation(dst=h, op=nl.relu, data=ps)
    else:
        z = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=z, src=ps, engine=nisa.engine.vector)
        nisa.dma_copy(dst=scratch, src=z)
        z2 = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=z2, src=scratch)
        nisa.activation(dst=h, op=nl.relu, data=z2)
    out = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=h)
    return out
```

[kernels/combine.py の mm_relu](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/combine.py#L17-L44)

計算するのは $h = \mathrm{relu}(x^{\top} w)$ である。`xt` は $[K, T]$ で、$T$ 個のトークンの入力を転置した形、`w` は $[K, N]$ の重みである。`scratch` は HBM の上の $[T, N]$ の置き場で、往復させる場合だけ使う。

`_load_stationary(xt)` は、`xt` を 128 行ずつ SBUF の $[128, K/128, T]$ の配列に読み込む関数である。

```python
def _load_stationary(xt):
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s
```

[kernels/combine.py の _load_stationary](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/combine.py#L8-L14)

2 番目の次元が $K/128$ 枚のタイルの番号で、`s[:, k, :]` が $k$ 枚目の $[128, T]$ のタイルになる。トークンの入力は小さいので、全部を最初に SBUF に置いておける。

`mm_relu` のループは、前の章の行列積と同じ形である。重みを 128 行ずつ運び、トークンを stationary に、重みを moving にして、PSUM の `ps` に足し込む。

違いはループのあとにある。`mode="fused"` では、`nisa.activation` の `data` に PSUM の `ps` を直接渡す。ScalarE は PSUM を読めるので、PSUM から追い出す仕事と relu をかける仕事が 1 つの命令で済む。

`mode="hbm"` では、まず VectorE の `tensor_copy` で PSUM の結果を SBUF の `z` に写し、`z` を DMA で HBM の `scratch` に書く。次に、`scratch` を DMA で SBUF の `z2` に読み戻し、`z2` に relu をかける。行列積と relu を別々のカーネルにしたときに起きることを、1 つのカーネルの中で再現した形である。

![mm_relu の 2 つのデータの通り道。hbm の場合は TensorE、PSUM、VectorE の写し、SBUF、DMA の書き込み、HBM、DMA の読み込み、SBUF、ScalarE の relu の順に進む。融合した場合は TensorE、PSUM、PSUM を読む ScalarE の relu の 3 段で済む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/fusion-paths.png)

## 測った値

$K = 8{,}192$、$T = 128$、$N = 512$ で、入力は BF16 である。1 つの物理コアで、起動の約 16 µs を含むデバイスの時計の値を取った。2 つとも結果は NumPy と一致した。

| 書き方 | 時間 |
|---|---|
| 融合した場合 | 114.8 µs |
| HBM を往復させた場合 | 121.7 µs |

融合で 6.9 µs、約 6% 縮んだ。

同じ比較を、[nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-roofline/README.md) では小さな形で測っている。128 × 512 の結果を 64 回足し込む行列積のあとに relu をかけるカーネルで、neuron-explorer のデバイスの時間は、融合した場合が 24.7 µs、HBM を往復させた場合が 30.6 µs だった。差は 5.9 µs で、往復させた場合の約 19% にあたる。2 つの測定で、往復の時間はどちらも 6〜7 µs である。カーネル全体が短いほど、同じ 6〜7 µs の割合が大きくなる。

![融合と HBM 往復の時間の棒グラフ。mm_relu は融合 114.8 µs、HBM 経由 121.7 µs。rmsnorm_qkv はトークン 1 個で 41.3 と 44.5 µs、トークン 128 個で 42.0 と 57.1 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/fusion-measured.png)

図には、次の章で扱う RMSNorm と QKV 射影の融合の結果も並べた。

## 6.9 µs の内訳

往復させた中間の結果は $[128, 512]$ の FP32 で 256 KiB である。書いて読むので 512 KiB を運ぶ。DMA の章の約 405 GB/s で割ると、約 1.3 µs にしかならない。実測の差は 6.9 µs で、バイト数から出した時間の 5 倍以上ある。

残りは、前の節で見た待つ時間と考えられる。往復の場合、PSUM からの写し、HBM への書き込み、HBM からの読み込み、relu の 4 つが依存の鎖でつながる。それぞれが、前の命令が終わったという知らせを受けてから始まる。DMA 1 回が始まってから終わったと分かるまでの時間は、帯域から出した転送の時間より長い。この測定では、往復の 2 回の DMA の 1 回あたりが、写しも含めて約 3 µs かかった計算になる。

つまり、この大きさの中間の結果では、融合で縮んだのはバイト数ではなく、依存の鎖の上の DMA を待つ時間だった。バイト数で数える見積もりは、中間の結果が大きく、カーネルが帯域で決まるときに当たる。中間の結果が小さいときは、往復の回数かける 1 回あたりの待ち時間で見積もる方が近い。

実際に行列積と relu を 2 つのカーネルに分けると、ここにもう 1 回分の起動の時間が足される。この本の測定の約 16 µs を足すと、分けた場合は融合した場合より約 23 µs 長くなる見積もりで、114.8 µs の約 20% にあたる。

## このカーネルはまだ上限から遠い

融合した 114.8 µs は、このカーネルの上限からはまだ遠い。部品ごとの下限を数えてみる。

TensorE は、moving の 512 列の行列積を 64 回するので、$64 \times 512 \div 2.4\,\text{GHz} \approx 13.7$ µs である。DMA は、入力の 2 MiB と重みの 8 MiB で約 10.5 MB を運ぶので、約 405 GB/s なら約 26 µs である。起動の 16 µs を足しても、上限は約 42 µs になる。

実測が 114.8 µs と長いのは、DMA の回数が多いからである。このカーネルは、stationary のタイルを 64 回、重みを 64 回、合わせて 128 回の DMA を出す。重みの DMA は 1 回 128 KiB で 1 パーティションあたり 1 KiB、stationary は 1 回 32 KiB である。どちらも DMA の章の基準では小さく、1 回あたりの固定の時間で決まる。起動の 16 µs を引いた約 99 µs を 128 回で割ると約 0.77 µs で、DMA の章の固定の時間とほぼ合う。

この場合は、融合よりも先に DMA をまとめる方が大きく効く。例えば重みを 1 回 1 MiB の DMA で運べば、重みの DMA の回数は 8 分の 1 になる。DMA をまとめる書き方と、DMA と行列積を重ねる書き方は、タイリングとパイプラインの章で扱う。融合はカーネルを速くする手段の 1 つで、どの手段がいちばん効くかは、部品ごとの時間を並べてから決める。

# 融合をどこまで広げるか

融合は 2 つの演算だけでなく、もっと多くの演算に広げられる。例えば Transformer の attention の部分では、正規化、QKV 射影、位置の埋め込みの回転、attention そのもの、KV キャッシュの更新、出力の射影が順につながる。これを 1 つのカーネルにまとめると、その間の中間の結果は 1 つも HBM に出ない。このように大きな範囲をまとめたカーネルを、megakernel と呼ぶことがある。

融合の範囲を広げるほど、消える往復は増えるが、書くのは難しくなる。難しさは 3 つある。

1 つ目は、行に沿った和のような集計である。集計は、全要素を見ないと答えが出ない。どの演算器で、どの順に計算し、どこで次の演算を始めるかを決める必要がある。

2 つ目は、データの形である。前の演算の結果の並び方が、次の演算の入力に合うとは限らない。例えば、正規化ではトークンをパーティションに置く方が都合がよく、行列積では縮約する次元をパーティションに置く必要がある。この食い違いを埋めるには、チップの上で行と列を入れ替える命令が要る。次の章でこの例を見る。

3 つ目は、SBUF と PSUM の容量である。中間の結果をチップの上に置いておくには、その分の置き場が要る。置き場が足りなくなれば、結局 HBM に出すことになる。

コンパイラも隣り合う演算をまとめることがあるが、どこまでまとめるかはコンパイラが決める。NKI で手でカーネルを書けば、どの中間の結果をどこに置くかを自分で決められる。これが、手でカーネルを書く理由の 1 つである。

# まとめ

融合で消えるのは、中間の結果を運ぶバイト数、その転送を待つ時間、カーネルの起動の時間の 3 つである。行列積と relu の融合では、往復の 512 KiB を運ぶ時間は約 1.3 µs だったが、実測の差は 6.9 µs で、依存の鎖の上で DMA を待つ時間が大部分を占めた。次の章では、Transformer の入口にある RMSNorm と QKV 射影を 1 つのカーネルにまとめ、集計と形の入れ替えを含む融合を読む。
