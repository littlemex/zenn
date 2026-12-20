---
title: "大きな行列を 128 × 512 のタイルに刻むタイリング"
---

# はじめに

SBUF は速いが小さい。モデルの重みの行列は、1 枚だけでも SBUF に載らないことが多い。この章の目的は、載らない大きさのデータを、SBUF に載る決まった形の小片に刻んで順に処理する方法を、行列積のカーネルを例に身につけることである。この小片をタイルと呼び、タイルに刻んで処理することをタイリングと呼ぶ。

この章を読み終えると、読者は次の 4 つができるようになる。1 つ目に、行列積の出力のタイルが 128 × 512 になる理由を、ハードウェアの 2 つの制約から説明できる。2 つ目に、行列積で掛けて足し合わせる内側の次元 $K$ (縮約の次元) を 128 ずつに分け、PSUM の同じ場所に積み上げるコードを書ける。3 つ目に、タイルの数から TensorE と DMA の上限を出し、実測と比べられる。4 つ目に、答えに必要な最小の転送量との差が、タイルを読む順番から来ることを見つけられる。

# なぜタイルに刻むのか

NeuronCore-v3 の SBUF は [28 MiB で、128 個の partition がそれぞれ 224 KiB を持つ](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)。一方、たとえば 4096 × 4096 の bf16 の重みの行列は、1 枚で 32 MiB になる。attention のスコアの行列も、系列の長さが 16384 なら fp32 で 1 GiB になる。どちらも SBUF に丸ごとは載らない。

載らないなら、載る大きさに切り分けて少しずつ処理すればよい。タイリングの基本の形は、タイルごとに load、compute、store の 3 つを繰り返すことである。load では、HBM からそのタイルの分だけを SBUF に読み込む。compute では、SBUF の上でそのタイルを計算する。store では、結果を HBM に書き戻すか、次のタイルの計算に渡す。

この基本の形では、ある瞬間に SBUF に載っているのは、処理中のタイルだけである。したがって、タイルが SBUF に収まるかぎり、元のデータの大きさは SBUF の容量に縛られない。これは、最初のカーネルの章で書いた「読む、計算する、書く」の型を、大きなデータに対して繰り返しているだけである。

# タイルの形はハードウェアから決まる

行列積の出力のタイルは 128 × 512 にする。この 2 つの数字は、それぞれ別のハードウェアの制約から来ている。

128 は partition の数である。SBUF と PSUM は 128 個の partition を持つ 2 次元のメモリで、計算のエンジンは 128 個の partition に並列につながっている。したがって、タイルの partition の方向の大きさは 128 が単位になる。128 より少ない partition しか使わないと、残りの partition は使われないままになる。

512 は、PSUM の 1 つのバンクに入る fp32 の数である。PSUM は 2 MiB で、partition あたり 16 KiB を 8 つのバンクに分けて持つ。1 つのバンクは partition あたり 2 KiB なので、fp32 なら 512 個が入る。[nc_matmul](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html) は、行列積の 2 つの入力の大きさを次のように制限している。

| 入力 | partition の方向 | free の方向 |
|---|---|---|
| stationary | 128 まで、moving と同じ | 128 まで |
| moving | 128 まで、stationary と同じ | NeuronCore-v3 では 512 まで |

出力は PSUM に書かれ、その形は、partition の方向が stationary の free の大きさ、free の方向が moving の free の大きさになる。したがって、1 回の行列積で作れる出力は最大で 128 × 512 であり、これがちょうど PSUM の 1 つのバンクに入る。

これらの数字は [nki.language.tile_size](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/nki.language.tile_size.html) が定数として持っているので、資料から写さなくてよい。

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

$M \times N$ の出力を 128 × 512 のタイルに分けると、タイルの数は次の式になる。$\lceil x \rceil$ は、$x$ の小数点以下を切り上げた整数である。

$$
\text{出力のタイルの数} = \left\lceil \frac{M}{128} \right\rceil \times \left\lceil \frac{N}{512} \right\rceil
$$

$M$ や $N$ がタイルの大きさで割り切れないときは、切り上げた分が端の小さなタイルになる。この章のカーネルは、話を簡単にするため、$M$ と $K$ を 128 の倍数、$N$ を 512 の倍数に限っている。

# 縮約の次元は PSUM に積み上げる

行列積 $C = A B$ で、$A$ が $M \times K$、$B$ が $K \times N$ のとき、内側の $K$ が縮約の次元である。$C$ の 1 つの要素は、$A$ の行と $B$ の列を $K$ 個の要素どうしで掛けて足し合わせたもので、$K$ は出力の形に残らない。$K$ は TensorE の partition の方向にあたるので、この章で使う通常のモードでは、1 回の行列積で扱えるのは 128 までである。$K$ が 128 より大きければ、$K$ も 128 ずつのブロックに分ける。1 命令で 256 を縮約する FP8 の double_row モードは、低精度の章で扱う。

ブロックごとの行列積の結果は、ブロックごとに別の場所に置くのではなく、PSUM の同じ 1 つのタイルに足し込む。`nc_matmul` の `accumulate` が、この動きを決める。`accumulate=False` は PSUM の中身を上書きし、ある場所に最初に書く行列積は[必ずこのモードでなければならない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。`accumulate=True` は、PSUM の中身に結果を足す。$K$ のブロックを $k = 0, 1, 2, \dots$ の順に流すなら、$k = 0$ だけ上書きし、それ以降は足せばよい。

$K$ も分けると、行列積の回数は、出力のタイルの数に $K$ のブロックの数を掛けた次の式になる。$K$ の方向のブロックは同じ出力のタイルに足し込まれるので、HBM に書き戻すタイルの数は、前の節の出力のタイルの数の式のままである。

$$
\text{行列積の回数} = \left\lceil \frac{M}{128} \right\rceil \times \left\lceil \frac{N}{512} \right\rceil \times \left\lceil \frac{K}{128} \right\rceil
$$

やってはいけない書き方は、$K$ のブロックごとに別の PSUM のタイルを確保し、あとで VectorE で全部を足し合わせることである。ループのたびに PSUM の中身を SBUF に写して戻すのも同じである。どちらも TensorE が PSUM に直接足し込む経路を使わず、PSUM を余分に使い、$K$ のブロックの数だけ VectorE の命令が増える。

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

[matmul_tiled](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L32) から docstring を除いて引用した。

コードの中の `P` は、ファイルの先頭で 128 と定義した partition の数である。2 行目と 3 行目で、入力の形から $K$、$M$、$N$ を取り出す。4 行目と 5 行目の `G` と `p` は、カーネルを複数のプログラムで動かすときの、プログラムの数と自分の番号である。1 つの物理コアで動かすときは `G = 1`、`p = 0` になる。複数のコアで分けて動かす話は、コアを増やす章で扱う。6 行目は、出力を HBM の上に確保する。`nl.shared_hbm` は、すべてのプログラムから見える HBM の領域である。

7 行目からの外側のループは、出力の行を 128 ずつ進める。8 行目から 10 行目で、この 128 行に必要な $A^\top$ の列の帯を、$K / 128$ 個のブロックに分けて SBUF に読み込む。`s` の形は `[128, K/128, 128]` で、最初の次元が partition である。$K = 2048$ の bf16 なら、`s` は partition あたり 4 KiB を使う。`s` は $K$ に比例して大きくなるので、このカーネルが扱える $K$ は、`s` が partition あたり 224 KiB の SBUF に収まる範囲に限られる。この帯は、内側のループのすべての列のタイルで使い回す stationary である。

11 行目のループは、出力の列を 512 ずつ進める。12 行目で、出力のタイル 1 枚分の PSUM を確保する。形は `[128, 512]` の fp32 で、PSUM のバンク 1 つ分である。13 行目から 16 行目が $K$ のブロックのループで、$B$ の 128 × 512 の小片を SBUF に読み込み、`s` の $k$ 番目のブロックと掛けて、PSUM に足し込む。`accumulate=k > 0` が、最初のブロックだけ上書きし、残りは足す指定である。

17 行目と 18 行目で、積み上がった PSUM の結果を VectorE で SBUF に写す。PSUM から HBM へ直接書く経路は使わず、いったん SBUF を通す。19 行目で、出力のタイルを HBM の正しい位置に書き戻す。

![左は M × N の出力を 128 × 512 のタイルに分けた格子で、1 枚のタイルを強調している。右は、そのタイルを作るために、K のブロック k = 0 から 3 の stationary と moving の組を順に PSUM の同じバンクに積み上げる流れ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch13-tiling.png)

図の左は、出力を 128 × 512 のタイルに分けた格子である。斜線のタイル 1 枚を作るのに、右のように、$K$ のブロックごとの stationary と moving の組を順に流し、PSUM の同じバンクに積み上げる。$k = 0$ だけが上書きで、残りは足し込みである。

# 上限を出して実測と比べる

`matmul_tiled` を 3 つの大きさで、1 つの物理コアで動かした。入力は bf16 で、出力は fp32 である。測定は trn2.48xlarge の上で行い、時間はデバイスの時計で測った 20 回の実行の平均である。ケースの 3 つの数は、出力の行の数 $M$、列の数 $N$、縮約の次元 $K$ の順である。どのケースも NumPy の答えと合った。

| ケース $M \times N \times K$ | 行列積の回数 | HBM の転送量 | 実測 |
|---|---:|---:|---:|
| 128 × 512 × 1024 | 8 | 1.5 MiB | 27.9 µs |
| 1024 × 1024 × 1024 | 128 | 22 MiB | 96.5 µs |
| 2048 × 2048 × 2048 | 1024 | 152 MiB | 616.3 µs |

上限は、TensorE の側と DMA の側の 2 つを出す。上限は、スループットや帯域という性能の上限である。性能に上限があると、実行時間はある値より短くならない。この章では、その最短の時間を µs で書き、時間の下限と呼ぶ。「TensorE の上限 234 µs」のように上限を µs で書くときも、この時間の下限を指す。

TensorE の側は、行列積の回数に 1 回の時間を掛けたものである。1 回の行列積は moving の 512 列を流すので、TensorE が 2.4 GHz で 1 サイクルに 1 列を流すと置くと $512 / (2.4 \times 10^9) \approx 0.213$ µs である。1 回の行列積の演算の量は $2 \times 128 \times 128 \times 512 \approx 16.8$ MFLOP なので、0.213 µs は約 79 TFLOPS で処理する時間にあたり、NeuronCore-v3 の公開値である BF16 の 79 TFLOPS と合う。実測でも近い値になる。同じ形の行列積を、入力を SBUF に置いたまま 1024 回繰り返す `matmul_rate_bf16` は 240.1 µs だった。カーネルを 1 回実行するたびに、起動のための固定の時間が約 16 µs かかる。タイル 1 枚をコピーするだけの `copy_f512` の実測 15.9 µs をこの固定の時間として引くと、1 回の行列積は $(240.1 - 15.9) / 1024 \approx 0.219$ µs になり、見積もりの 0.213 µs より約 3% 長い。

DMA の側は、HBM の転送量を帯域で割ったものである。転送量は、コードから数えられる。2048 の場合で数えると、`at` は外側のループの 1 回ごとに 512 KiB を読み、16 回で 8 MiB になる。`b` の小片は 128 KiB で、外側、列、$K$ の 3 重のループの全部で読むので、$16 \times 4 \times 16 = 1024$ 回、合わせて 128 MiB になる。出力は fp32 で 16 MiB である。合計は 152 MiB になる。

帯域には、1 つの物理コアが 256 MiB を 659.7 µs で流した `stream_256m_grid1` の実測から出した約 407 GB/s を使う。この値はハードウェアの仕様の値ではなく、1 命令で 1 MiB を運ぶ読み方で測った帯域なので、DMA の側の上限は、この帯域を天井と置いたときの値である。659.7 µs は固定の約 16 µs を含むので、帯域としては少し控えめで、DMA の側の時間は 2% ほど長めに出る。

![matmul_tiled の 4 つのケースと、b を SBUF に置いたままにする matmul_resident について、TensorE の上限、DMA の上限、実測を棒で並べた。どれも上限に固定の 16 µs を足してある](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch13-tiled-bounds.png)

図は、それぞれの上限に、1 回の実行に乗る固定の約 16 µs を足して、実測と並べたものである。固定の値は、タイル 1 枚をコピーするだけの `copy_f512` の実測 15.9 µs から取った。grid 2 は、カーネルを 2 つのプログラムとして起動し、1 つの論理コアを作る 2 つの物理コアに 1 つずつ割り当てる指定で、コアを増やす章で扱う。grid 2 の棒は、同じ 2048 の行列積の列のタイルを、2 つのプログラムが 1 つおきに分け合った場合で、実測は 335.8 µs である。この棒の DMA の帯域には、2 つの物理コアが 256 MiB を 403.2 µs で流した実測の約 666 GB/s を使った。grid 2 で分け合うのは列のタイルだけで、`at` の帯は 2 つのプログラムがそれぞれ読むので、コードから数えた転送量は 152 MiB に 8 MiB を足した 160 MiB になる。

1 つの物理コアの 3 つのケースについて、2 つの上限を計算すると次の表になる。TensorE の上限は行列積の回数に 0.213 µs を掛け、DMA の上限は HBM の転送量を 407 GB/s で割り、どちらにも固定の 16 µs を足した。

| ケース $M \times N \times K$ | TensorE の上限 | DMA の上限 | 実測 |
|---|---:|---:|---:|
| 128 × 512 × 1024 | 約 18 µs | 約 20 µs | 27.9 µs |
| 1024 × 1024 × 1024 | 約 43 µs | 約 73 µs | 96.5 µs |
| 2048 × 2048 × 2048 | 約 234 µs | 約 408 µs | 616.3 µs |

どの大きさでも、DMA の側の時間の下限が、TensorE の側の時間の下限より長い。上限の計算の上では、`matmul_tiled` は DMA の側が先に効く形に書かれていることになる。理由は演算強度で説明できる。`b` の小片 1 枚 128 KiB は、1 回の行列積 $2 \times 128 \times 128 \times 512 \approx 16.8$ MFLOP にしか使われない。小片あたりの演算強度は $16.8 \times 10^6 / 131072 = 128$ FLOP/バイトである。ルーフラインの分かれ目は、演算のスループットを帯域で割った演算強度である。1 つの物理コアでは、`matmul_rate_bf16` の実測から出した約 72 TFLOPS と、帯域の約 407 GB/s から、$72 \times 10^{12} / (407 \times 10^9) \approx 177$ FLOP/バイトになる。どちらの実測も固定の約 16 µs を含む。128 は 177 より小さいので、小片あたりの計算は、帯域で決まる側にある。

# 転送量の差はタイルを読む順番から来る

TensorE と DMA の 2 つの上限に、答えに必要な最小の転送量から出す上限を 1 つ足すと、改善の方向が見える。2048 の場合、答えに必要なデータは、入力の $A$ と $B$ をそれぞれ 1 回ずつ読み、出力の $C$ を 1 回書く分だけである。合わせて $8 + 8 + 16 = 32$ MiB で、407 GB/s なら約 82 µs である。`matmul_tiled` は 152 MiB を運んでいる。差の 120 MiB は、`b` の同じ小片を読み直している分である。外側のループは、出力の 128 行のまとまりを 16 個進める。以下では、このまとまりを行ブロックと呼ぶ。`matmul_tiled` は、行ブロックが変わるたびに `b` の全体を読むので、`b` の 8 MiB を 16 回、合わせて 128 MiB 読む。1 回で足りる 8 MiB との差が 120 MiB である。

この読み直しは、ループの順番の選び方から来ている。`matmul_tiled` は、出力の行ブロックを外側に置き、`at` の帯を SBUF に置いたまま使い回す。その代わりに、`b` は毎回読み直す。逆に、`b` の列の帯を SBUF に置いたまま、行ブロックを内側で回せば、読み直すのは `at` の側になる。

読み直しの回数は、2 つの順番で同じではない。`at` の帯を置く今の順番では、`b` を行ブロックの数の $M / 128 = 16$ 回読む。`b` の列の帯を置く順番では、`at` を列のタイルの数の $N / 512 = 4$ 回読む。2048 の場合、`b` の列の帯を置く順番の転送量は、測ってはいないが同じ数え方で、`b` の 8 MiB、`at` を 4 回読む 32 MiB、出力の 16 MiB を合わせた 56 MiB になる。どちらを使い回すかは、読み直しで増える転送量と、SBUF にどれだけ置けるかで決める。両方を大きな塊で SBUF に置ければ、読み直しはさらに減る。

読み直しを無くすと、実行時間がどこまで短くなるかを測った。使うのは、`b` の全体を最初に 1 回だけ SBUF に読み込み、あとは SBUF から使うカーネル `matmul_resident` である。

```python
    q = (nisa.engine.sync, nisa.engine.scalar)
    bs = nl.ndarray((P, K // P, N), dtype=b.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=bs[:, k, :], src=b[k * P:(k + 1) * P, :], dge_mode=nisa.dge_mode.hwdge, engine=q[k % 2])
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(M // P):
        s = nl.ndarray((P, K // P, P), dtype=at.dtype, buffer=nl.sbuf)
        for k in range(K // P):
            nisa.dma_copy(dst=s[:, k, :], src=at[k * P:(k + 1) * P, mi * P:(mi + 1) * P],
                          dge_mode=nisa.dge_mode.hwdge, engine=q[(k + 1) % 2])
        for ni in range(N // 512):
            ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for k in range(K // P):
                nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=bs[:, k, ni * 512:(ni + 1) * 512], accumulate=k > 0)
```

[matmul_resident](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/kernels/extras.py#L39-L98) の前半である。$K$、$M$、$N$ を入力の形から取り出す最初の 2 行と、後半の PSUM から SBUF へのコピーと書き戻しは、`matmul_tiled` と同じなので省いた。

2 行目から 4 行目で、`b` の全体を `[128, K/128, N]` の形で SBUF に読み込む。$K$ の 128 行ずつが 1 回の DMA で、1 命令で $128 \times 2048 \times 2$ バイト、つまり 512 KiB を運ぶ。`engine=q[k % 2]` で、2 つのキューに交互に出す。2048 の bf16 なら `b` は 8 MiB で、partition あたり 64 KiB を使う。partition あたり 224 KiB の SBUF に収まる。13 行目と 14 行目の行列積の moving は、HBM から読んだ小片ではなく、SBUF に置いた `bs` の一部である。

`matmul_resident` の転送量は、`at` が 8 MiB、`b` が 8 MiB、出力が 16 MiB で、合わせて 32 MiB である。この節の最初に出した、答えに必要な最小の量そのものである。407 GB/s で読むと約 82 µs で、固定の 16 µs を足しても約 98 µs になる。行列積の回数は `matmul_tiled` と同じ 1024 回なので、TensorE の上限は、$1024 \times 0.213 \approx 218$ µs に固定の 16 µs を足した約 234 µs のままである。したがって、`matmul_resident` は TensorE の側で律速されるはずである。

1 つの物理コアで測ると 249.0 µs だった。`matmul_tiled` の 616.3 µs の約 2.5 分の 1 で、TensorE の上限の約 234 µs との差は 6% ほどである。読み直しの 120 MiB を消し、DMA の出し方も変えた結果、実測は TensorE の側の時間の下限の近くまで下がった。上限の計算の上では、律速する部品が DMA から TensorE に移ったと読める。前の図の matmul_resident の棒が、この結果である。

残る疑問は、`matmul_tiled` の実測 616 µs が、固定の 16 µs を含む DMA の上限 408 µs より約 208 µs 長い理由である。手がかりは 2 つある。1 つ目は、`matmul_resident` との DMA の出し方の違いである。`matmul_tiled` は、`b` を 1 命令 128 KiB、`at` を 1 命令 32 KiB で読み、`dge_mode` もキューも指定していない。`matmul_resident` は、`b` を 512 KiB の命令にまとめ、`b` と `at` の読み込みに `dge_mode.hwdge` を指定して、2 つのキューに交互に出す。

2 つ目の手がかりは、DMA の章の測定である。上限に使った約 407 GB/s は、1 命令で 1 MiB を運ぶ読み方の帯域である。`b` の小片と同じ 1 命令 128 KiB で読む `stream_b1024_q2` は、32 MiB に 155.3 µs かかった。固定の 15.9 µs を引いて 128 MiB に比例で伸ばすと $(155.3 - 15.9) \times 4 \approx 558$ µs で、`b` の読み込みだけで 408 µs を超える。408 µs と 616 µs の差は、命令の小ささで説明できる大きさである。

ただし、`stream_b1024_q2` は `dge_mode.hwdge` と 2 つのキューを使い、行列積を挟まないので、同じ条件の比較ではない。読み直しを残したまま DMA の出し方だけを変えた測定は無いので、命令の大きさ、`dge_mode`、キュー、DMA と行列積の重なり方のどれがどれだけ効いたかは、この比較からは分けられない。

# SBUF にどれだけ置けるか

タイルを大きくするとタイルの数は減るが、1 枚が SBUF を占める量は増える。1 枚のタイルの占有は次の式で出せる。

$$
\text{1 枚の占有} = 128 \times F \times \text{要素のバイト数}
$$

$F$ は free の方向の大きさである。bf16 で $F = 512$ なら、1 枚は 128 KiB で、partition あたりでは 1 KiB である。partition あたり 224 KiB の SBUF には、この形のタイルが理屈の上では 224 枚載る。実際には、入力、出力、重みのタイルと、パイプライン化の章で扱う、読み込みと計算を重ねるための予備のタイルで SBUF を分け合うので、そこまでは使えない。

タイルの数と SBUF の占有のこの兼ね合いは、前の節の読み直しの話とつながっている。大きな塊を SBUF に置けば読み直しは減るが、そのぶん SBUF を使う。どの軸をどれだけ置くかは、SBUF の容量と、読み直しで増える転送量の両方を見て決める。

# タイリングと融合

複数の処理を続けて行うときは、タイルごとに処理 1、処理 2、処理 3 を SBUF の上で続けて済ませ、中間の結果を HBM に降ろさずに次のタイルへ進める。融合の章で見た、演算を SBUF の上でつなぐ考え方が、タイルの単位でも同じように効く。

代表的な例が、FlashAttention である。素朴な attention は、系列の長さ $S$ に対して $S \times S$ のスコアの行列を丸ごと作り、HBM に書いて読み直す。softmax は、クエリの行ごとに独立に計算できる。クエリの行ごとに、それまでの最大のスコアと指数の和を SBUF に持ち、キーのブロックを 1 つ処理するたびに更新すれば、スコアの行列を丸ごと持たなくても結果は厳密である。したがって、クエリのタイルを固定し、キーと値のタイルを順に処理すれば、部分のスコアだけをチップの上の PSUM と SBUF に作って、使ったらすぐ捨てられる。タイリングと融合を組み合わせると、中間の結果がそもそも HBM に書かれなくなる。この仕組みは FlashAttention の章で詳しく見る。

# まとめ

行列積の出力のタイルが 128 × 512 になるのは、partition が 128 個あることと、PSUM の 1 つのバンクに fp32 が 512 個入ることの 2 つから決まる。縮約の次元は 128 ずつに分けて PSUM の同じ場所に積み上げ、上限はタイルの数から TensorE と DMA の両方で出す。1 つの物理コアで動かした `matmul_tiled` は、測った 3 つの大きさのどれでも、上限を時間に直した下限が、TensorE の側より DMA の側で長い。2048 × 2048 × 2048 の場合は、転送量 152 MiB のうち 120 MiB がタイルを読む順番による読み直しである。読み直しを無くし、DMA の出し方も変えた `matmul_resident` の実測 249.0 µs は、TensorE の側の時間の下限の約 234 µs の近くまで下がった。
