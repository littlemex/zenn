---
title: "roofline モデルの定義"
---

# はじめに

第 2 章では、1 個のコアで 1 つの演算をする場合の下限の式を短く見た。この章では、その出し方である roofline モデルを、元の論文の定義と前提に沿って厳密に説明する。roofline は「演算の時間と転送の時間の長い方が全体を決める」と一言で紹介されることが多い。しかし、その一言のままでは、いつ成り立ち、いつ成り立たないのかが分からない。上限を議論の土台にするには、何を数え、何を仮定し、どんなときに等号になるのかを先に決めておく必要がある。

この本で上限と呼ぶものは、性能で言えば「これより高くならない値」、実行時間で言えば「これより短くならない時間」で、同じ限界の 2 つの言い方である。時間の値を指すときは下限と書き、区別しないときは上限と書く。

この章を読み終えると、カーネルの演算の回数と転送のバイト数から実行時間の下限を出し、その下限がどの前提に依っているかを説明できるようになる。最後に、NKI の行列積のカーネルのコードから演算の回数とバイト数を数え、下限を実測と比べる。

# 性能の上限としての定義

roofline モデルは、Williams、Waterman、Patterson が 2009 年に Communications of the ACM で示した、[性能の上限の見積もり方](https://doi.org/10.1145/1498765.1498785)である。

カーネルが浮動小数点の演算を $F$ 回し、メモリとの間で $B$ バイトを運ぶとする。どのメモリとの間の転送を数えるかは、あとの節で決める。浮動小数点の演算 1 回を 1 FLOP と数える。1 バイトあたりの演算の回数を演算強度と呼び、英語の operational intensity を略して $\mathit{OI}$ と書く。

$$
\mathit{OI} = \frac{F}{B}
$$

演算をする回路である演算器の最大の性能を $P$ FLOP/s、メモリの最大の帯域を $BW$ バイト/s とする。性能は、演算の回数 $F$ を実行時間 $T$ で割った、実行の全体での平均の値である。このとき、カーネルが出せる性能は次の式を超えない。$\min$ は、2 つのうち小さい方を表す。

$$
\text{性能} \le \min\left(P,\ \mathit{OI} \times BW\right)
$$

右辺の 1 つ目の $P$ は、演算器が 1 秒に $P$ 回より多く演算できないことから来る。2 つ目の $\mathit{OI} \times BW$ は、$B$ バイトを運び終えるのに少なくとも $B/BW$ 秒かかるので、その間にする $F$ 回の演算の平均の性能が $F \div (B/BW) = \mathit{OI} \times BW$ までになることから来る。すでに届いたデータを計算している間だけを見れば、性能はこの値を超えてよい。

横軸に演算強度、縦軸に性能をとり、どちらも対数の目盛りで描くと、この上限は 2 本の直線をつないだ形になる。帯域で決まる右上がりの直線 $\mathit{OI} \times BW$ と、演算性能で決まる水平な直線 $P$ である。名前の roofline は、この屋根の形から来ている。

![Roofline of one Trainium2 chip for BF16 against HBM, on log-log axes. The attainable TFLOPS rise along OI times BW up to the ridge point P over BW, about 230 FLOP per byte, then stay flat at P = 667 TFLOPS. Three example operations are placed on the line: vector add in fp32, matrix-vector in bf16, and a 2048 cubed matmul in bf16](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roofline-plot.png)

2 本の直線が交わる点 $\mathit{OI} = P/BW$ を、英語では ridge point と呼び、この本では分かれ目と呼ぶ。演算強度が分かれ目より小さいカーネルは、帯域で上限が決まる。これを memory-bound と呼ぶ。分かれ目より大きいカーネルは、演算性能で上限が決まる。これを compute-bound と呼ぶ。

Trainium2 のチップ全体の公開値は、[BF16 の演算性能が 667 TFLOPS、HBM の帯域が 2.9 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)である。HBM は、第 3 章で見た、カーネルの入力と出力を置くメモリである。1 TFLOPS は $10^{12}$ FLOP/s、1 TB/s は $10^{12}$ バイト/s である。この値で分かれ目を出す。

$$
\frac{P}{BW} = \frac{667 \times 10^{12}}{2.9 \times 10^{12}} \approx 230\ \text{FLOP/バイト}
$$

HBM との間で 1 バイトを運ぶごとに約 230 回の BF16 の演算をしないと、チップの演算器の全体を使い切れない。図の 3 つの点のうち、ベクトルの足し算と、行列とベクトルの積は、この分かれ目よりずっと左にある。行列積の点は、入力と出力を 1 回ずつ運ぶ理想の転送量で数えた場合に、分かれ目の右にある。

FP32 は 1 要素が 4 バイト、BF16 は 1 要素が 2 バイトである。3 つの計算の演算強度は、次の表のように出る。

| 計算 | 1 要素あたりの演算 | 1 要素あたりのバイト | 演算強度 |
|---|---|---|---|
| FP32 のベクトルの足し算 $z = x + y$ | 1 FLOP | 読み 8 バイト、書き 4 バイト | $1/12 \approx 0.08$ |
| トークン 1 個の推論で重みに掛ける、BF16 の行列とベクトルの積 | 重み 1 個あたり 2 FLOP | 重み 1 個あたり 2 バイト | 約 1 |
| BF16 の $N \times N$ の行列積、$N = 2048$、出力も BF16 | 全体で $2N^3$ FLOP | 全体で入力 2 枚と出力 1 枚の $3 \times 2N^2$ バイト | $2N^3 \div 6N^2 = N/3 \approx 683$ |

行列積の $2N^3$ は、出力の $N^2$ 個の要素のそれぞれで、掛け算と足し算を $N$ 回ずつすることから来る。

行列とベクトルの積の演算強度が約 1 なのは、重みを 1 個読むごとに掛け算と足し算を 1 回ずつしかしないからである。演算強度が分かれ目の約 230 よりずっと小さいので、この roofline では、トークンが 1 個の推論の上限は重みを読む帯域の側で決まる。一方、大きな行列積は、同じ行列の要素を何度も使うので、演算強度が分かれ目を超える。ただし、行列積の 683 という値は、出力も BF16 とし、入力と出力をちょうど 1 回ずつしか運ばない理想の場合の値である。実際のカーネルが運ぶバイト数は、この章の最後で数える。

# 時間の下限としての形

性能は演算の回数 $F$ を実行時間 $T$ で割った $F/T$ なので、同じ上限は $T$ の下限としても書ける。$F/T \le P$ を $T$ について解くと、$T \ge F/P$ になる。$F/T \le \mathit{OI} \times BW$ は、$\mathit{OI} = F/B$ を入れて解くと、$T \ge B/BW$ になる。$T$ はこの 2 つを両方満たすので、大きい方以上になる。この本では、上限を「これより短くならない時間」で表す。

$$
T \ge \max\left(\frac{F}{P},\ \frac{B}{BW}\right)
$$

$\max$ は、2 つのうち大きい方を表す。演算器は 1 秒に演算性能の $P$ 回より多くは演算できないので、$F$ 回の演算には少なくとも $F/P$ 秒かかる。メモリは 1 秒に帯域の $BW$ バイトより多くは運べないので、$B$ バイトの転送には少なくとも $B/BW$ 秒かかる。カーネルは両方を終えなければならないので、時間は 2 つのどちらよりも短くならない。

演算と転送が同時に進むことを、以降では重なると書く。この論証には、演算と転送が重なるかどうかは出てこない。だから、$P$ と $BW$ が本当の最大値であれば、この不等式は重なりの有無によらず成り立つ。重なりの有無が効くのは、時間が下限にどれだけ近づくかのほうである。

時間が下限に一致するのは、2 つの条件がそろうときである。1 つ目は、律速する側、つまり $F/P$ と $B/BW$ の大きい方が、最初から最後まで最大値の $P$ または $BW$ で動き続けることである。2 つ目は、もう一方の仕事が、その時間の中にすべて収まることである。

![Time of one operation on one core, in three cases: compute-bound, memory-bound and balanced. The core lane and the memory lane hold tiles 1 to 6; the core works on tile i while the memory brings tile i+1, and the end of the longer lane is the time T](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roof-concept.png)

図は、コアの帯 (core lane) とメモリの帯 (memory lane) に、仕事を時間の順に並べている。図の四角は、仕事を小さく分けた 1 個分のタイルで、番号は順番である。長い方の帯の終わりが時間 $T$ である。この図では、運んだタイルを置いておく場所が 2 個分しかない。そのため、コアがタイル $i$ を計算する間にメモリが運べるのは、タイル $i+1$ までである。この進め方では、最初のタイルを運ぶ間はコアが待ち、最後のタイルを計算する間はメモリが休む。だから時間は下限より少し長くなる。タイルが多いほど、この端の分の割合は小さくなる。図の帯の長さは関係を示すための例で、測った値ではない。

重ならない部分があると、時間は下限より延びる。演算が $P$、転送が $BW$ で動き、演算と転送がまったく重ならずに順番に 1 つずつ進むなら、時間は次の値に近づく。

$$
T \approx \frac{F}{P} + \frac{B}{BW}
$$

この時間は下限の 2 倍を超えない。2 つの値の和は、大きい方の 2 倍以下だからである。$F/P$ と $B/BW$ が等しいときに、ちょうど 2 倍になる。律速する側が最大値に届かない場合は、その分だけ時間はさらに延びる。たとえば、DMA の 1 回の転送が小さすぎて帯域が出ない場合がそれにあたる。

# B をどの階層で数えるか

メモリは、演算器に近くて小さいものから、遠くて大きいものまで、いくつかの層に分かれている。この層の重なりを階層と呼ぶ。転送のバイト数 $B$ をどの階層の間の転送量で数えるかは、上限を出す前に決めておく必要がある。roofline モデルの元の定義は、[キャッシュを通り抜けたあとの、キャッシュと DRAM の間の転送量](https://doi.org/10.1145/1498765.1498785)で $B$ を数える。同じカーネルでも、キャッシュがよく効けば $B$ は小さくなり、演算強度は大きくなる。

この本のカーネルでは、HBM と、演算器が直接読み書きするチップ上のメモリである SBUF の間でデータを運ぶのは、カーネルのコードに書いた DMA の命令 `nisa.dma_copy` である。だから、この本では、$B$ を HBM と SBUF の間で DMA が運ぶバイト数として数える。カーネルのコードの `nisa.dma_copy` の転送量を足せば、$B$ が出る。元の定義の場合と違い、キャッシュに当たったかどうかを推測しなくてよい。

$B$ には 2 つの値がある。1 つは、入力をすべて 1 回ずつ読み、出力を 1 回ずつ書く場合の最小のバイト数である。もう 1 つは、実際のカーネルが運ぶバイト数である。SBUF に入りきらないデータを何度も読み直すカーネルでは、後者のほうが大きい。この本では、上限をどちらの $B$ で出したのかを、そのつど書く。

# 屋根の下の低い天井

roofline モデルの元の定義には、屋根の下に引く[もう 1 本低い線](https://doi.org/10.1145/1498765.1498785)がある。英語で ceiling と呼ぶ天井である。演算の側の天井は、たとえば、複数のデータを 1 つの命令でまとめて計算する SIMD の命令を使わないと超えられない線である。メモリの側の天井は、たとえばデータの置き方を工夫したり、先読みをしたりしないと超えられない線である。天井は、どの最適化をすればどこまで上がるかを示す目印になる。

Trainium2 にも、同じような天井がある。演算の側の例は、FP8 の行列積である。trn2.48xlarge の物理コア 1 個で、$128 \times 128$ と $128 \times 512$ のタイルの行列積を 1024 回繰り返して測ると、通常の FP8 の行列積は BF16 と同じ約 240 µs で、約 16 µs の起動の費用を含むこの時間で割ると約 72 TFLOPS だった。FP8 のための double_row モードは、1 個の命令で、通常の 128 要素の 2 倍の 256 要素分をまとめて掛けて足すモードである。このモードを使うと、同じ時間で通常の FP8 の行列積の 2 倍の演算をし、約 143 TFLOPS になった。NeuronCore-v3 の公開値は、BF16 が 79 TFLOPS、公開文書で cFP8 と書かれる FP8 が 158 TFLOPS である。このモードを使わない FP8 は、BF16 と同じ高さの天井に留まる。この実測は第 20 章で扱う。

メモリの側の例は、DMA の 1 回の転送の大きさである。転送が小さいと、1 回ごとの固定の費用のせいで帯域が出ず、帯域の線より下の天井に留まる。これは第 7 章で実測する。

# 階層ごとの屋根

メモリの階層ごとに転送量と帯域の線を引き、演算性能の線は共通にする拡張は、hierarchical roofline と呼ばれ、深層学習の GPU のカーネルに[当てはめた例](https://arxiv.org/abs/2009.05257)がある。L1 のキャッシュ、L2 のキャッシュ、HBM のそれぞれで演算強度を出して同じ図に並べると、どの階層の帯域が効いているかが見える。

Trainium では、階層は HBM、SBUF、PSUM になる。ただし、演算器は SBUF と PSUM を直接読み書きする。そこでこの本では、SBUF と PSUM から演算器が読む帯域を、演算器の性能に含めて扱う。階層を増やす代わりに、次の章で、演算器と DMA という部品ごとに上限を出す。この部品ごとの上限は、この本での拡張である。

# コードから F と B を数える

NKI の行列積のカーネルのコードから演算の回数 $F$ と転送のバイト数 $B$ を数え、下限を出して実測と比べる。次は、第 14 章で詳しく扱う大きな行列積のカーネル [`matmul_tiled`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L32) である。NKI の命令は第 6 章から順に説明するので、ここではコードのすべてを読めなくてよい。$F$ と $B$ を数えるために見るのは、HBM と SBUF の間でデータを運ぶ `nisa.dma_copy` の 3 か所と、行列積をする `nisa.nc_matmul` の 1 か所だけである。

```python
def matmul_tiled(at, b):
    """c[M, N] = at[K, M].T @ b[K, N] for any M, N, K that are multiples of 128, 512 and 128.

    The output is cut into [128, 512] tiles: 128 rows is the most one stationary tile can give TensorE, 512 fp32
    columns fill one PSUM bank. With a grid of G programs, program p takes every G-th column tile.
    """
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

このカーネルは $\mathrm{at}^{\top} \times b$ を計算する。`at` の形は `[K, M]`、`b` の形は `[K, N]` で、どちらも BF16 である。出力 `out` は `[M, N]` の FP32 である。コードの `P` は、演算性能の $P$ とは別のもので、このファイルの先頭で 128 と定義してある。`G` と `p` は、第 21 章で扱う複数の物理コアへの分け方なので、ここでは物理コア 1 個の $G = 1$、$p = 0$ として読む。

外側のループ `mi` は、出力の行を 128 行ずつ進む。各 `mi` の最初に、`at` の 128 列分、つまり `[K, 128]` を SBUF の `s` に読み込む。内側のループ `ni` は、出力の列を 512 列ずつ進む。各 `ni` では、`b` の `[K, 512]` を 128 行ずつ読み、`nc_matmul` で `s` と掛けて PSUM の `ps` に足し込む。終わったら、結果を VectorE で PSUM から SBUF へ写し、DMA で `out` へ書く。

$M = N = K = 2048$ のときの $F$ を出す。出力の $M \times N$ 個の要素のそれぞれで、掛け算と足し算を $K$ 回ずつするので、$F$ は次の値になる。

$$
F = 2MNK = 2 \times 2048^3 \approx 1.72 \times 10^{10}\ \text{FLOP}
$$

$B$ は 3 か所の `dma_copy` が運ぶバイト数を足して出す。`at` を読む `dma_copy` は、`mi` ごとに `at` の別の 128 列を 1 回だけ読む。合計すると `at` の全体を 1 回読むことになり、$K \times M \times 2$ バイトである。`b` を読む `dma_copy` は `mi` のループの内側にあるので、`mi` が 1 つ進むたびに `b` の全体を読み直す。`mi` は $M/128 = 16$ 回まわるので、`b` は 16 回読まれる。`out` を書く `dma_copy` は、出力の全体を 1 回書く。BF16 の `at` と `b` は 1 要素が 2 バイト、FP32 の `out` は 1 要素が 4 バイトである。

$$
B = \underbrace{2048^2 \times 2}_{\text{at}} + \underbrace{16 \times 2048^2 \times 2}_{\text{b を 16 回}} + \underbrace{2048^2 \times 4}_{\text{out}} \approx 1.59 \times 10^{8}\ \text{バイト}
$$

3 つの項は、順に約 $8.4 \times 10^{6}$、約 $1.34 \times 10^{8}$、約 $1.68 \times 10^{7}$ バイトである。`b` の読み直しが、$B$ 全体の約 84% を占める。

このカーネルの実際の演算強度は $F/B \approx 108$ FLOP/バイトになる。出力が FP32 のこのカーネルで、入力と出力を 1 回ずつ運ぶ理想の場合の転送量は $2048^2 \times (2 + 2 + 4) \approx 3.36 \times 10^{7}$ バイトで、演算強度は $2N^3 \div 8N^2 = N/4 = 512$ である。108 がそれよりずっと小さいのは、`b` を 16 回読み直しているからである。

物理コア 1 個の下限を出す。演算性能には、NeuronCore-v3 1 個の BF16 の公開値の 79 TFLOPS を使う。帯域には、第 3 章で見た実測から出した値を、最大の帯域とみなして使う。その実測では、ほかのコアが止まっている間に、物理コア 1 個が 256 MiB を約 660 µs で読んだ。帯域は $256 \times 2^{20} \div (660 \times 10^{-6}) \approx 407 \times 10^{9}$ バイト/s、つまり約 407 GB/s である。この約 660 µs は約 16 µs の起動の費用を含む。同じ読み方で 1 GiB を読んだ `stream_1g_grid1` は 2581.7 µs で、約 416 GB/s になる。407 GB/s は保証された最大値ではなく実測値なので、ここから出す時間は厳密な下限ではなく、下限の見積もりである。この 2 つの値で出す物理コア 1 個の分かれ目は $79 \times 10^{12} \div (407 \times 10^{9}) \approx 194$ FLOP/バイトで、チップ全体の公開値で出した約 230 とは別の値である。

$$
\frac{F}{P} = \frac{1.72 \times 10^{10}}{79 \times 10^{12}} \approx 217\ \mu\text{s}, \qquad
\frac{B}{BW} = \frac{1.59 \times 10^{8}}{407 \times 10^{9}} \approx 392\ \mu\text{s}
$$

長い方の約 392 µs が、407 GB/s を最大の帯域とみなした場合の、このカーネルの下限の見積もりである。帯域を約 416 GB/s とすると、約 383 µs になる。実際の演算強度の約 108 は物理コア 1 個の分かれ目の約 194 より小さく、理想の場合の 512 は約 194 より大きいので、このカーネルは `b` の読み直しのせいで memory-bound になっている。

trn2.48xlarge の物理コア 1 個で、固定したイメージと nrtpy 2.36.47、LNC=2 の設定で、デバイスの時計で 20 回測った平均は、`matmul_tiled_2048x2048x2048_grid1` で 616.3 µs だった。下限の見積もりの約 392 µs との差は約 224 µs である。差の一部は、どのカーネルにもかかる約 16 µs の起動の費用である。残りの原因は、この章では切り分けていない。候補は 3 つあり、互いに両立する。

1 つ目の候補は、`b` のタイルを 1 枚運ぶたびに行列積がそれを待ち、転送と演算が一部でしか重ならないことである。このカーネルの `nc_matmul` は 1024 回である。同じ形の行列積を、SBUF に置いたままのデータで 1024 回繰り返す `matmul_rate_bf16` は、起動の費用を含めて 240.1 µs だった。実測の 616.3 µs からこれを引くと約 376 µs で、407 GB/s での転送の約 392 µs よりも、約 416 GB/s での約 383 µs よりも短い。だから、帯域がこれらの値を超えない場合、転送と演算は少なくとも一部で重なっている。まったく重ならないときの目安の $217 + 392 = 609$ µs に起動の費用を足した約 625 µs は実測に近いが、それだけでは重なりが無いとは言えない。

2 つ目の候補は、`b` を運ぶ DMA が、407 GB/s を測ったときの条件と違うことである。DMA の 1 回は $128 \times 512 \times 2$ バイト $= 128$ KiB と小さい。第 7 章で測る連続読みでは、DMA の 1 回が 512 KiB 以上で帯域が頭打ちになり、128 KiB はそれより小さい。また、407 GB/s を測ったカーネルは 1 回で 1 MiB を運ぶ DMA を 2 つのキューに交互に出すが、このカーネルの `dma_copy` はキューを指定していない。

3 つ目の候補は、$F$ にも $B$ にも数えていない仕事である。PSUM から SBUF へ結果を写す 64 回の `tensor_copy` がそれにあたる。

この例から、下限について 2 つのことが分かる。1 つ目は、下限はカーネルの書き方で変わることである。`b` を 1 回だけ読むように書けば、$B$ は理想の場合の約 $3.36 \times 10^{7}$ バイトに減る。このとき $B/BW$ は $3.36 \times 10^{7} \div (407 \times 10^{9}) \approx 82$ µs になるので、下限は演算の側の約 217 µs になる。`b` の全体を SBUF に 1 回だけ読み込む [`matmul_resident`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py) は、`b` が SBUF に収まるこの大きさで、同じ条件の実測が 249.0 µs だった。2 つ目は、下限と実測の差が、次に調べる所を示すことである。このカーネルでは、転送と演算の重なり、DMA の 1 回の大きさとキューの使い方、$F$ と $B$ に数えていない写しの 3 つが候補になった。第 14 章ではタイルの切り方を、第 16 章では転送と演算の重ね方を変えて、この差を縮める。

