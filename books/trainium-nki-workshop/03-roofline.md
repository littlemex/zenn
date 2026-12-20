---
title: "roofline モデルの定義"
---

# はじめに

この章では、この本全体で使う上限の出し方である roofline モデルを、元の論文の定義と前提に沿って厳密に説明する。roofline は「演算の時間と転送の時間の長い方が全体を決める」と一言で紹介されることが多い。しかし、その一言のままでは、いつ成り立ち、いつ成り立たないのかが分からない。上限を議論の土台にするには、何を数え、何を仮定し、どんなときに等号になるのかを先に決めておく必要がある。

この章を読み終えると、カーネルの演算の回数と転送のバイト数から実行時間の下限を出し、その下限がどの前提に依っているかを説明できるようになる。最後に、NKI の行列積のカーネルのコードから演算の回数とバイト数を数え、下限を実測と比べる。

# 上限を先に出す理由

カーネルの実行時間を縮めたいとき、いきなりコードを書き換えると、どこまで縮めれば終わりなのかが分からない。上限が分かっていれば、今の実装があとどれだけ縮む余地を持つかが分かる。上限に十分近ければ、それ以上の工夫は報われない。上限から遠ければ、その差がどこから来るかを調べる価値がある。

上限は、ハードウェアの性能の数字とカーネルの仕事の量だけで決まるので、カーネルを書く前に出せる。この本では、どの章でもまず上限を出し、そのあとでコードと実測を見る。

# 性能の上限としての定義

roofline モデルは、Williams、Waterman、Patterson が 2009 年に [Communications of the ACM の論文](https://doi.org/10.1145/1498765.1498785)で示した、性能の上限の見積もり方である。

カーネルが浮動小数点の演算を $F$ 回し、あるメモリの階層との間で $B$ バイトを運ぶとする。浮動小数点の演算 1 回を 1 FLOP と数える。1 バイトあたりの演算の回数を演算強度と呼び、英語の operational intensity を略して $\mathit{OI}$ と書く。

$$
\mathit{OI} = \frac{F}{B}
$$

演算器の最大の性能を $P$ FLOP/s、そのメモリの最大の帯域を $BW$ バイト/s とする。このとき、カーネルが出せる性能は次の式を超えない。

$$
\text{性能} \le \min\left(P,\ \mathit{OI} \times BW\right)
$$

右辺の 1 つ目の $P$ は、演算器がこれより速く演算できないことから来る。2 つ目の $\mathit{OI} \times BW$ は、1 秒に運べるバイト数が $BW$ までなので、1 秒にできる演算もその $\mathit{OI}$ 倍までになることから来る。演算に必要なデータが届かなければ、演算は始められないからである。

横軸に演算強度、縦軸に性能をとり、どちらも対数の目盛りで描くと、この上限は 2 本の直線をつないだ形になる。帯域で決まる右上がりの直線 $\mathit{OI} \times BW$ と、演算性能で決まる水平な直線 $P$ である。名前の roofline は、この屋根の形から来ている。

![Roofline of one Trainium2 chip for BF16 against HBM, on log-log axes. The attainable TFLOPS rise along OI times BW up to the ridge point P over BW, about 230 FLOP per byte, then stay flat at P = 667 TFLOPS. Three example operations are placed on the line: vector add in fp32, matrix-vector in bf16, and a 2048 cubed matmul in bf16](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roofline-plot.png)

2 本の直線が交わる点 $\mathit{OI} = P/BW$ を、英語では ridge point と呼び、この本では分かれ目と呼ぶ。演算強度が分かれ目より小さいカーネルは、帯域で上限が決まる。これを memory-bound と呼ぶ。分かれ目より大きいカーネルは、演算性能で上限が決まる。これを compute-bound と呼ぶ。

Trainium2 のチップ全体の公開の値で分かれ目を出してみる。[Trainium2 の公開文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)によると、BF16 の演算性能は 667 TFLOPS、HBM の帯域は 2.9 TB/s である。分かれ目は次のとおりである。

$$
\frac{P}{BW} = \frac{667 \times 10^{12}}{2.9 \times 10^{12}} \approx 230\ \text{FLOP/バイト}
$$

HBM から 1 バイトを読むごとに約 230 回の BF16 の演算をしないと、演算器を使い切れないということである。LLM の推論でよく出る計算は、この分かれ目よりずっと左にあることが多い。図の 3 つの点は、その例である。

| 計算 | 1 要素あたりの演算 | 1 要素あたりのバイト | 演算強度 |
|---|---|---|---|
| FP32 のベクトルの足し算 $z = x + y$ | 1 FLOP | 読み 8 バイト、書き 4 バイト | $1/12 \approx 0.08$ |
| BF16 の行列とベクトルの積。トークン 1 個の推論の重み | 重み 1 個あたり 2 FLOP | 重み 1 個あたり 2 バイト | 約 1 |
| BF16 の $N \times N$ の行列積、$N = 2048$ | 全体で $2N^3$ FLOP | 全体で入力 2 枚と出力 1 枚の $3 \times 2N^2$ バイト | $N/3 \approx 683$ |

行列とベクトルの積の演算強度が約 1 なのは、重みを 1 個読むごとに掛け算と足し算を 1 回ずつしかしないからである。トークンが 1 個しかない推論では、重みを読む時間が全体を決める。一方、大きな行列積は、同じ行列の要素を何度も使うので、演算強度が分かれ目を超える。ただし、行列積の 683 という値は、入力と出力をちょうど 1 回ずつしか運ばない理想の場合の値である。実際のカーネルが運ぶバイト数は、この章の最後で数える。

# 時間の下限としての形

性能は $F/T$ なので、同じ上限は実行時間 $T$ の下限としても書ける。この本では、上限を「これより短くならない時間」で表す。

$$
T \ge \max\left(\frac{F}{P},\ \frac{B}{BW}\right)
$$

この不等式が成り立つ理由を確かめておく。演算器は 1 秒に $P$ 回より多くは演算できないので、$F$ 回の演算には少なくとも $F/P$ 秒かかる。メモリは 1 秒に $BW$ バイトより多くは運べないので、$B$ バイトの転送には少なくとも $B/BW$ 秒かかる。カーネルは両方を終えなければならないので、時間は 2 つのどちらよりも短くならない。

この論証には、演算と転送が重なるかどうかは出てこない。だから、$P$ と $BW$ が本当の最大値であれば、この不等式は重なりの有無によらず成り立つ。重なりの有無が効くのは、時間が下限にどれだけ近づくかのほうである。

時間が下限に一致するのは、2 つの条件がそろうときである。1 つ目は、律速する側、つまり $F/P$ と $B/BW$ の大きい方が、最初から最後まで最大の速さで動き続けることである。2 つ目は、もう一方の仕事が、その時間の中にすべて収まることである。

![Time of one operation on one core, in three cases: compute-bound, memory-bound and balanced. The core lane and the memory lane hold tiles 1 to 6; the core works on tile i while the memory brings tile i+1, and the end of the longer lane is the time T](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roof-concept.png)

図の四角は、仕事を小さく分けた 1 個分のタイルで、番号は順番である。置き場が 2 つあるので、コアがタイル $i$ を計算する間に、メモリがタイル $i+1$ を運ぶ。それより先には進めない。この進め方では、最初のタイルを運ぶ間はコアが待ち、最後のタイルを計算する間はメモリが休む。だから時間は下限より少し長くなる。タイルが多いほど、この端の分の割合は小さくなる。図の帯の長さは関係を示すための例で、測った値ではない。

重ならない部分があると、時間は下限より延びる。演算と転送がまったく重ならず、順番に 1 つずつ進むなら、時間は次の値に近づく。

$$
T \approx \frac{F}{P} + \frac{B}{BW}
$$

下限との差は最大で 2 倍である。$F/P$ と $B/BW$ が等しいときに、重ならない場合の時間は下限のちょうど 2 倍になる。律速する側が最大の速さに届かない場合も、その分だけ時間は延びる。たとえば、DMA の 1 回の転送が小さすぎて帯域が出ない場合がそれにあたる。

# B をどの階層で数えるか

$B$ をどのメモリの階層の間の転送量で数えるかは、上限を出す前に決めておく必要がある。元の論文は、キャッシュを通り抜けたあとの、キャッシュと DRAM の間の転送量で $B$ を数える。同じカーネルでも、キャッシュがよく効けば $B$ は小さくなり、演算強度は大きくなる。

Trainium にはハードウェアが管理するキャッシュがない。HBM と SBUF の間の転送は、すべてカーネルが書いた DMA の命令である。だから、この本では、$B$ を HBM と SBUF の間で DMA が運ぶバイト数として数える。カーネルのコードの `nisa.dma_copy` を数えれば、$B$ が正確に出る。これは GPU より有利な点で、キャッシュに当たったかどうかを推測しなくてよい。

ここで、$B$ には 2 つの値があることに注意する。1 つは、入力をすべて 1 回ずつ読み、出力を 1 回ずつ書く場合の最小のバイト数である。もう 1 つは、実際のカーネルが運ぶバイト数である。SBUF に入りきらないデータを何度も読み直すカーネルでは、後者のほうが大きい。上限をどちらで出したのかを、いつも明示する。

# 屋根の下の低い天井

元の論文は、屋根の下にもう 1 段低い線を引いている。英語で ceiling と呼ぶ天井である。演算の側の天井は、たとえば SIMD の命令を使わないと超えられない線である。メモリの側の天井は、たとえばデータの置き方を工夫したり、先読みをしたりしないと超えられない線である。天井は、どの最適化をすればどこまで上がるかを示す目印になる。

Trainium2 にも、同じような天井がある。演算の側では、FP8 の行列積がその例である。公開文書の TensorE の FP8 の 158 TFLOPS は、FP8 のための特別な動作の仕方を使ったときの値で、使わなければ BF16 と同じ 79 TFLOPS の天井に留まる。これは第 19 章で実測する。メモリの側では、DMA の 1 回の転送の大きさがその例である。転送が小さいと、1 回ごとの固定の費用のせいで帯域が出ず、帯域の線より下の天井に留まる。これは第 6 章で実測する。

# 階層ごとの屋根

メモリの階層ごとに転送量と帯域の線を引き、演算性能の線は共通にする拡張は、hierarchical roofline と呼ばれる。深層学習の GPU のカーネルに当てはめた例に [Yang らの論文](https://arxiv.org/abs/2009.05257)がある。L1 のキャッシュ、L2 のキャッシュ、HBM のそれぞれで演算強度を出して同じ図に並べると、どの階層の帯域が効いているかが見える。

Trainium では、階層は HBM、SBUF、PSUM になる。ただし、前の章で見たとおり、SBUF と PSUM は演算器に直接つながっていて、演算器の速さがそのまま SBUF から読む速さの上限になる。そこでこの本では、階層を増やす代わりに、次の章で、演算器と DMA という部品ごとに上限を出す。部品ごとに上限を出すところは、hierarchical roofline にはない、この本の独自の広げ方である。

# コードから F と B を数える

最後に、NKI の行列積のカーネルのコードから $F$ と $B$ を数え、下限を出して実測と比べる。次は、第 13 章で詳しく扱う、大きな行列積のカーネルである。

```python
def matmul_tiled(at, b):
    K, M = at.shape
    N = b.shape[1]
    G = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(M // P):
        s = nl.ndarray((P, K // P, P), dtype=at.dtype, buffer=nl.sbuf)
        for k in range(K // P):
            nisa.dma_copy(dst=s[:, k, :], src=at[k * P:(k + 1) * P, mi * P:(mi + 1) * P])
        for ni in range(p, N // 512, G):
            ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for k in range(K // P):
                m = nl.ndarray((P, 512), dtype=b.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=m, src=b[k * P:(k + 1) * P, ni * 512:(ni + 1) * 512])
                nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=m, accumulate=k > 0)
            c = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)
            nisa.dma_copy(dst=out[mi * P:(mi + 1) * P, ni * 512:(ni + 1) * 512], src=c)
    return out
```

[kernels/shapes.py の matmul_tiled](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L32)

このカーネルは $\mathrm{at}^{\top} \times b$ を計算する。`at` の形は `[K, M]`、`b` の形は `[K, N]` で、どちらも BF16 である。出力 `out` は `[M, N]` の FP32 である。`G` と `p` は、第 20 章で扱う複数の物理コアへの分け方なので、ここでは物理コア 1 個の $G = 1$、$p = 0$ として読む。

外側のループ `mi` は、出力の行を 128 行ずつ進む。各 `mi` の最初に、`at` の 128 列分、つまり `[K, 128]` を SBUF の `s` に読み込む。内側のループ `ni` は、出力の列を 512 列ずつ進む。各 `ni` では、`b` の `[K, 512]` を 128 行ずつ読み、`nc_matmul` で `s` と掛けて PSUM の `ps` に足し込む。終わったら VectorE で SBUF へ退避し、DMA で `out` へ書く。

$M = N = K = 2048$ のとき、$F$ は行列積の演算の回数そのものである。

$$
F = 2MNK = 2 \times 2048^3 \approx 1.72 \times 10^{10}\ \text{FLOP}
$$

$B$ は `dma_copy` を数える。`at` は `mi` ごとに自分の 128 列を 1 回だけ読むので、合計で `at` 全体の $K \times M \times 2$ バイトである。`b` は `mi` のループの中で毎回全体を読み直すので、`at` の 128 列の組の数の $M/128 = 16$ 回読まれる。`out` は 1 回書く。

$$
B = \underbrace{2048^2 \times 2}_{\text{at}} + \underbrace{16 \times 2048^2 \times 2}_{\text{b を 16 回}} + \underbrace{2048^2 \times 4}_{\text{out}} \approx 1.59 \times 10^{8}\ \text{バイト}
$$

このカーネルの実際の演算強度は $F/B \approx 108$ FLOP/バイトになる。入力と出力を 1 回ずつ運ぶ理想の場合の 683 よりずっと小さいのは、`b` を 16 回読み直しているからである。

物理コア 1 個の下限を出す。演算性能は NeuronCore-v3 1 個の BF16 の 79 TFLOPS を使う。帯域は、第 2 章で見た、物理コア 1 個がほかのコアの止まっている間に読んだ実測の約 407 GB/s を使う。

$$
\frac{F}{P} = \frac{1.72 \times 10^{10}}{79 \times 10^{12}} \approx 217\ \mu\text{s}, \qquad
\frac{B}{BW} = \frac{1.59 \times 10^{8}}{407 \times 10^{9}} \approx 392\ \mu\text{s}
$$

長い方の約 392 µs が、このカーネルの下限である。このカーネルは、読み直しのせいで memory-bound になっている。trn2.48xlarge で物理コア 1 個で測ると、`matmul_tiled_2048x2048x2048_grid1` は 616.3 µs だった。下限との差は約 224 µs である。差の一部は、どのカーネルにもかかる約 16 µs の起動の費用である。筆者は、残りの大半を、`b` のタイルを 1 枚運ぶたびに行列積がそれを待ち、転送と演算がほとんど重ならないことから来ると見ている。重ならないときの目安の $217 + 392 = 609$ µs に、起動の費用を足すと実測にかなり近い。

この例から、上限について 2 つのことが分かる。1 つ目は、下限はカーネルの書き方で変わることである。`b` の読み直しを減らせば $B$ が減り、下限は演算の側の 217 µs に近づく。2 つ目は、下限と実測の差は、転送と演算の重なりの有無で説明できることが多いことである。第 13 章ではタイルの切り方を、第 15 章では転送と演算の重ね方を変えて、この差を縮める。

# まとめ

roofline モデルの下限 $T \ge \max(F/P,\ B/BW)$ は、$P$ と $BW$ が本当の最大値なら重なりの有無によらず成り立ち、律速する側が最大の速さで動き他方がその中に収まるときだけ等号になる。Trainium では $B$ を DMA が運ぶバイト数としてコードから正確に数えられ、同じ行列積でもカーネルの書き方で $B$ と下限が変わる。
