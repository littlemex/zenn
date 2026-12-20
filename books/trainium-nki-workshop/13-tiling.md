---
title: "タイリング: 大きな行列を 128 × 512 に刻む"
---

# はじめに

SBUF は速いが小さい。モデルの重みの行列は、1 枚だけでも SBUF に載らないことが多い。この章の目的は、載らない大きさのデータを、SBUF に載る決まった形の小片に刻んで順に処理する方法を、行列積のカーネルを例に身につけることである。この小片をタイルと呼び、タイルに刻んで処理することをタイリングと呼ぶ。

この章を読み終えると、読者は次のことができるようになる。行列積の出力のタイルが 128 × 512 になる理由を、ハードウェアの 2 つの制約から説明すること。縮約の次元 $K$ を 128 ずつに分け、PSUM の同じ場所に積み上げるコードを書くこと。タイルの数から、TensorE と DMA の上限を出し、実測と比べること。そして、上限との差が、タイルを読む順番から来ることを見つけることである。

# なぜタイルに刻むのか

[Trainium2 のアーキテクチャの文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)によると、NeuronCore-v3 の SBUF は 28 MiB で、128 個の partition がそれぞれ 224 KiB を持つ。一方、LLM の重みの行列は、1 枚で数十 MiB から GiB になる。attention のスコアの行列も、系列が長くなれば GiB の大きさになる。どちらも SBUF に丸ごとは載らない。

載らないなら、載る大きさに切り分けて少しずつ処理すればよい。タイリングの基本の形は、タイルごとに次の 3 つを繰り返すことである。

1. load: HBM から、そのタイルの分だけを SBUF に読み込む。
2. compute: SBUF の上で、そのタイルを計算する。
3. store: 結果を HBM に書き戻すか、次のタイルの計算に渡す。

ある瞬間に SBUF に載っているのは、処理中のタイルだけである。したがって、元のデータがどれだけ大きくても、原理の上では処理できる。これは、最初のカーネルの章で書いた「読む、計算する、書く」の型を、大きなデータに対して繰り返しているだけである。

# タイルの形はハードウェアから決まる

行列積の出力のタイルは 128 × 512 にする。この 2 つの数字は、それぞれ別のハードウェアの制約から来ている。

128 は partition の数である。SBUF と PSUM は 128 個の partition を持つ 2 次元のメモリで、計算のエンジンは 128 個の partition に並列につながっている。したがって、タイルの partition の方向の大きさは 128 が単位になる。128 より少ない partition しか使わないと、残りの partition が遊ぶ。

512 は、PSUM の 1 つのバンクに入る fp32 の数である。PSUM は 2 MiB で、partition あたり 16 KiB を 8 つのバンクに分けて持つ。1 つのバンクは partition あたり 2 KiB なので、fp32 なら 512 個が入る。[nc_matmul の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)は、行列積の 2 つの入力の大きさを次のように制限している。

| 入力 | partition の方向 | free の方向 |
|---|---|---|
| stationary | 128 まで、moving と同じ | 128 まで |
| moving | 128 まで、stationary と同じ | NeuronCore-v3 では 512 まで |

出力は PSUM に書かれ、その形は stationary の free の大きさ × moving の free の大きさになる。したがって、1 回の行列積で作れる出力は最大で 128 × 512 であり、これがちょうど PSUM の 1 つのバンクに入る。

これらの数字は、資料から写さなくても NKI に聞ける。[nki.language.tile_size](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/nki.language.tile_size.html) が定数として持っている。

| 定数 | 意味 |
|---|---|
| `pmax` | タイルの partition の方向の最大 |
| `psum_bank_fmax` | PSUM の 1 つのバンクに入る free の方向の最大で、fp32 の個数 |
| `psum_num_banks` | 使える PSUM のバンクの数 |
| `gemm_stationary_fmax` | 行列積の stationary の free の方向の最大 |
| `gemm_moving_fmax` | 行列積の moving の free の方向の最大 |
| `sbuf_fmax_bytes` | SBUF のタイルの free の方向の最大のバイト数 |

512 という制約は、行列積の出力が PSUM を通ることに固有のものである。DMA で運ぶタイルや、要素ごとの演算のタイルは、free の方向を partition あたり 224 KiB の範囲で自由に取れる。128 × 512 は行列積の基本のタイルであって、タイル全般の唯一の形ではない。

## タイルの数

$M \times N$ の出力を 128 × 512 のタイルに分けると、タイルの数は次の式になる。

$$
\text{出力のタイルの数} = \left\lceil \frac{M}{128} \right\rceil \times \left\lceil \frac{N}{512} \right\rceil
$$

$M$ や $N$ がタイルの大きさで割り切れないときは、切り上げた分が端の小さなタイルになる。この章のカーネルは、話を簡単にするため、$M$ と $K$ を 128 の倍数、$N$ を 512 の倍数に限っている。

# 縮約の次元は PSUM に積み上げる

行列積 $C = A B$ で、$A$ が $M \times K$、$B$ が $K \times N$ のとき、内側の $K$ が縮約の次元である。$K$ は TensorE の partition の方向にあたるので、1 回の行列積で扱えるのは 128 までである。$K$ が 128 より大きければ、$K$ も 128 ずつのブロックに分ける。

ブロックごとの行列積の結果は、ブロックごとに別の場所に置くのではなく、PSUM の同じ 1 つのタイルに足し込む。nc_matmul の `accumulate` が、この動きを決める。文書によると、`accumulate=False` は PSUM の中身を上書きし、ある場所に最初に書く行列積は必ずこのモードでなければならない。`accumulate=True` は、PSUM の中身に結果を足す。$K$ のブロックを $k = 0, 1, 2, \dots$ の順に流すなら、$k = 0$ だけ上書きし、それ以降は足せばよい。

$K$ も分けると、計算に関わるタイルの数は次のように増える。ただし、$K$ の方向のブロックは同じ出力のタイルに畳まれるので、HBM に書き戻すタイルの数は前の式のままである。

$$
\text{行列積の回数} = \left\lceil \frac{M}{128} \right\rceil \times \left\lceil \frac{N}{512} \right\rceil \times \left\lceil \frac{K}{128} \right\rceil
$$

やってはいけない書き方は、$K$ のブロックごとに別の PSUM のタイルを確保し、あとで VectorE で全部を足し合わせることである。ループのたびに PSUM の中身を SBUF に写して戻すのも同じである。どちらも TensorE が PSUM に直接足し込む経路を使わず、PSUM を余分に使い、VectorE のコピーを挟むので遅くなる。

# matmul_tiled のコード

この章のカーネルを読む。入力の `at` は $A$ を転置して $[K, M]$ の形にしたもの、`b` は $[K, N]$ である。$A$ を転置して渡すのは、縮約の次元 $K$ を partition の方向に置くためで、理由はレイアウトの章で詳しく見る。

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

[kernels/shapes.py の matmul_tiled](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L32) から docstring を除いて引用した。

1 行目から 3 行目で、入力の形から $K$、$M$、$N$ を取り出す。4 行目と 5 行目の `G` と `p` は、カーネルを複数のプログラムで動かすときの、プログラムの数と自分の番号である。1 つの物理コアで動かすときは `G = 1`、`p = 0` になる。複数のコアで分けて動かす話は、コアを増やす章で扱う。6 行目は、出力を HBM の上に確保する。`nl.shared_hbm` は、すべてのプログラムから見える HBM の領域である。

7 行目からの外側のループは、出力の行を 128 ずつ進める。8 行目から 10 行目で、この 128 行に必要な $A^\top$ の列の帯を、$K / 128$ 個のブロックに分けて SBUF に読み込む。`s` の形は `[128, K/128, 128]` で、最初の次元が partition である。$K = 2048$ の bf16 なら、`s` は partition あたり 4 KiB を使う。この帯は、内側のループのすべての列のタイルで使い回す stationary である。

11 行目のループは、出力の列を 512 ずつ進める。12 行目で、出力のタイル 1 枚分の PSUM を確保する。形は `[128, 512]` の fp32 で、PSUM のバンク 1 つ分である。13 行目から 16 行目が $K$ のブロックのループで、$B$ の 128 × 512 の小片を SBUF に読み込み、`s` の $k$ 番目のブロックと掛けて、PSUM に足し込む。`accumulate=k > 0` が、最初のブロックだけ上書きし、残りは足す指定である。

17 行目と 18 行目で、積み上がった PSUM の結果を VectorE で SBUF に写す。PSUM から HBM へ直接書く経路は使わず、いったん SBUF を通す。19 行目で、出力のタイルを HBM の正しい位置に書き戻す。

![左は M × N の出力を 128 × 512 のタイルに分けた格子で、1 枚のタイルを強調している。右は、そのタイルを作るために、K のブロック k = 0 から 3 の stationary と moving の組を順に PSUM の同じバンクに積み上げる流れ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch13-tiling.png)

図の左は、出力を 128 × 512 のタイルに分けた格子である。斜線のタイル 1 枚を作るのに、右のように、$K$ のブロックごとの stationary と moving の組を順に流し、PSUM の同じバンクに積み上げる。$k = 0$ だけが上書きで、残りは足し込みである。

# 上限を出して実測と比べる

このカーネルを 3 つの大きさで、1 つの物理コアで動かした。入力は bf16 で、出力は fp32 である。どのケースも NumPy の答えと合った。

| ケース $M \times N \times K$ | 行列積の回数 | HBM の転送量 | 実測 |
|---|---:|---:|---:|
| 128 × 512 × 1024 | 8 | 1.5 MiB | 27.9 µs |
| 1024 × 1024 × 1024 | 128 | 22 MiB | 96.5 µs |
| 2048 × 2048 × 2048 | 1024 | 152 MiB | 616.3 µs |

上限は、TensorE の側と DMA の側の 2 つを出す。

TensorE の側は、行列積の回数 × 1 回の時間である。1 回の行列積は moving の 512 列を流すので、1 サイクルに 1 列なら $512 / (2.4 \times 10^9) \approx 0.213$ µs である。プロファイラの章で、同じ形の行列積を 1024 回繰り返して測った傾きも 0.219 µs で、この見積もりと合っている。

DMA の側は、HBM の転送量 ÷ 帯域である。転送量は、コードから数えられる。2048 の場合で数えると、`at` は外側のループの 1 回ごとに 512 KiB を読み、16 回で 8 MiB になる。`b` の小片は 128 KiB で、外側、列、$K$ の 3 重のループの全部で読むので、$16 \times 4 \times 16 = 1024$ 回、合わせて 128 MiB になる。出力は fp32 で 16 MiB である。合計は 152 MiB になる。帯域には、DMA の章で測った、1 つの物理コアが 256 MiB を流したときの約 407 GB/s を使う。

![matmul_tiled の 4 つのケースについて、TensorE の上限、DMA の上限、実測を棒で並べた。どれも上限に固定の 16 µs を足してある](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch13-tiled-bounds.png)

図は、それぞれの上限に、1 回の実行に必ず乗る固定の 16 µs を足して、実測と並べたものである。右端の grid 2 は、同じ 2048 の行列積を、論理コアの 2 つの物理コアで列を分け合って動かした場合で、DMA の帯域には 2 つの物理コアで測った約 666 GB/s を使った。

どの大きさでも、DMA の上限が TensorE の上限より長い。このカーネルは、DMA の側で律速されるように書かれていることになる。理由は演算強度で説明できる。`b` の小片 1 枚 128 KiB は、1 回の行列積 $2 \times 128 \times 128 \times 512 \approx 16.8$ MFLOP にしか使われない。小片あたりの演算強度は $16.8 \times 10^6 / 131072 = 128$ FLOP/バイトである。1 つの物理コアの分かれ目は、測った速さで出すと $72 \times 10^{12} / (407 \times 10^9) \approx 177$ FLOP/バイトなので、128 はその左側、帯域で決まる側にある。

# 差はタイルを読む順番から来る

上限の梯子を 1 段足すと、改善の方向が見える。2048 の場合、答えに必要なデータは、$A$ と $B$ をそれぞれ 1 回ずつ読み、$C$ を 1 回書く分だけである。合わせて $8 + 8 + 16 = 32$ MiB で、407 GB/s なら約 82 µs である。実際のカーネルは 152 MiB を運んでいる。差の 120 MiB は、`b` の同じ小片を、外側のループの 16 回の行ブロックごとに読み直している分である。

この読み直しは、ループの順番の選び方から来ている。このカーネルは、出力の行ブロックを外側に置き、`at` の帯を SBUF に置いたまま使い回す。その代わりに、`b` は毎回読み直す。逆に、`b` の列の帯を SBUF に置いたまま、行ブロックを内側で回せば、読み直すのは `at` の側になる。どちらを使い回すかは、どちらの行列が大きいか、SBUF にどれだけ置けるかで決める。両方を大きな塊で SBUF に置ければ、読み直しはさらに減る。

もう 1 つの差は、DMA の上限 408 µs と実測 616 µs の間にある。このカーネルの DMA は、1 命令で 128 KiB を運ぶ。DMA の章で測ったとおり、1 命令あたり 512 KiB に届かないと帯域は飽和せず、命令ごとの固定の時間も残る。このカーネルは DMA を出すキューも指定していない。1 命令を大きくすることと、キューを分けることが、次に試す 2 つの手である。ただし、この差が本当にこの 2 つで説明できるかは、まだ測っていない。

<!-- NEED-CASE: matmul_tiled の変種 2 つ。(1) b の列の帯を SBUF に置いて行ブロックを内側で回すループ順、(2) b の小片を [128, 4 * 512] の 512 KiB で読み、2 つのキューに交互に出す変種。2048^3 grid1 で、転送量 32 MiB 相当の約 98 µs (82 + 16) と TensorE の 234 µs のどちらに近づくかを測る。 -->

# SBUF にどれだけ置けるか

タイルを大きくするとタイルの数は減るが、1 枚が SBUF を占める量は増える。1 枚のタイルの占有は次の式で出せる。

$$
\text{1 枚の占有} = 128 \times F \times \text{要素のバイト数}
$$

$F$ は free の方向の大きさである。bf16 で $F = 512$ なら、1 枚は 128 KiB で、partition あたりでは 1 KiB である。partition あたり 224 KiB の SBUF には、この形のタイルが理屈の上では 224 枚載る。実際には、入力、出力、重み、次の章以降で扱う二重のバッファなどで分け合うので、そこまでは使えない。

この綱引きは、前の節の読み直しの話とつながっている。大きな塊を SBUF に置けば読み直しは減るが、そのぶん SBUF を使う。どの軸をどれだけ置くかは、SBUF の容量と、読み直しで増える転送量の両方を見て決める。

# タイリングと融合

タイリングは、1 つの処理を複数のタイルに分けて順に行うことだった。複数の処理を続けて行うときは、タイルごとに処理 1、処理 2、処理 3 を SBUF の上で続けて済ませ、中間の結果を HBM に降ろさずに次のタイルへ進める。融合の章で見た、演算を SBUF の上でつなぐ考え方が、タイルの単位でも同じように効く。

最も効果の大きい例が、FlashAttention である。素朴な attention は、系列の長さ $S$ に対して $S \times S$ のスコアの行列を丸ごと作り、HBM に書いて読み直す。softmax は行ごとに独立に計算できるので、クエリのタイルを固定し、キーと値のタイルを順に処理すれば、部分のスコアだけを SBUF の上に作って、使ったらすぐ捨てられる。タイリングと融合を組み合わせると、中間の結果がそもそも HBM に書かれなくなる。この仕組みは FlashAttention の章で詳しく見る。

# まとめ

行列積の出力のタイルが 128 × 512 になるのは、partition が 128 個あることと、PSUM の 1 つのバンクに fp32 が 512 個入ることの 2 つから決まる。縮約の次元は 128 ずつに分けて PSUM の同じ場所に積み上げ、上限はタイルの数から TensorE と DMA の両方で出す。この章のカーネルでは、DMA の側が律速し、その大部分はタイルを読む順番による読み直しから来ていた。
