---
title: "NeuronCore のハードウェア階層"
---

# はじめに

NKI で速いカーネルを書くには、先にハードウェアの地図が要る。どのメモリにどれだけ入り、どれだけ速く読めるのか。データはどの部品を通ってどこへ動くのか。この地図が頭に入っていれば、以降の章の最適化は、すべて「この地図の上でデータをどう動かすか」の話として読める。

この章では、AWS Trainium2 を外側から内側へ順にたどる。インスタンス、チップ、コアの数え方から始め、コアの中の演算器と 3 種類のメモリ、その間を運ぶ DMA を説明する。最後に、GPU と比べたときの設計の違いを整理する。数字は AWS の公開文書の値を基本にし、帯域だけは trn2.48xlarge での実測の値を並べる。

# インスタンス、チップ、コアの数え方

Trainium2 は、外側から順に 4 つの単位で数える。

いちばん外側はインスタンスである。この本で使う trn2.48xlarge は、Trainium2 のチップを 16 個持つ。

その内側がチップである。[Trainium2 の公開文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)によると、1 個のチップは 8 個の NeuronCore-v3 と、96 GiB の HBM を持つ。HBM の帯域はチップ全体で 2.9 TB/s である。HBM は High Bandwidth Memory を略した名前で、チップの横に積まれた大容量のメモリである。同じ文書によると、チップの演算性能は FP8 で 1,299 TFLOPS、BF16 で 667 TFLOPS である。TFLOPS は 1 秒あたり $10^{12}$ 回の浮動小数点の演算を表す単位で、FP8 と BF16 はそれぞれ 8 ビットと 16 ビットの数値の型である。

さらに内側が NeuronCore-v3 で、これが演算をする物理的なコアである。以下では物理コアとも書く。[NKI の Trainium2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)によると、NeuronCore-v3 1 個の行列の演算器は、FP8 で 158 TFLOPS、BF16 で 79 TFLOPS の性能を持つ。8 個分にすると FP8 で $158 \times 8 = 1{,}264$ TFLOPS、BF16 で $79 \times 8 = 632$ TFLOPS で、チップの公称値とおおむね合う。チップの FP8 と BF16 の値の違いは、数値の型の違いから来ている。

最後が論理コアである。Trainium2 からは、複数の物理コアを 1 つのコアとして扱う設定が入った。この設定を Logical NeuronCore Configuration と呼び、LNC と略す。trn2.48xlarge の既定は、2 個の物理コアを 1 つにまとめる LNC=2 である。このとき、1 チップには $8 \div 2 = 4$ 個の論理コアがあり、`neuron-ls` というコマンドも 1 チップあたり 4 個のコアを表示する。インスタンス全体では $16 \times 4 = 64$ 個の論理コアになる。

![Trainium2 hierarchy. trn2.48xlarge has 16 Trainium2 chips. One chip has 8 NeuronCore-v3, grouped into 4 logical cores under LNC=2, and 96 GiB of HBM at 2.9 TB/s. Each NeuronCore-v3 holds TensorE, VectorE, ScalarE, GpSimd, a 28 MiB SBUF and a 2 MiB PSUM; DMA engines move data between HBM and SBUF](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-hierarchy.png)

この本で「1 コア」と書くとき、どちらのコアを指すかは文ごとに明示する。カーネルを書くときの考え方の出発点は、まず物理コア 1 個を使い切ることである。メモリも演算器も物理コアに属しているからである。論理コアの中の 2 個の物理コアにどう仕事を分けるかは、第 20 章で扱う。

# NeuronCore の中の部品

NeuronCore は、何でもこなす 1 つのプロセッサではない。役割の違う専用の演算器の集まりである。行列積、要素ごとの関数、要素どうしの演算、自由なプログラムを、それぞれ別の演算器が受け持つ。NKI では、演算器のことを engine と呼び、TensorE のように E を付けて書く。

| 部品 | 役割 | 公開文書の数字 |
|---|---|---|
| TensorE | 行列積と転置を受け持つ行列の演算器 | $128 \times 128$ の systolic array、2.4 GHz、FP8 で 158 TFLOPS、BF16 で 79 TFLOPS |
| VectorE | 出力の 1 要素が入力の複数の要素で決まる演算。合計、最大、正規化、要素どうしの演算 | 0.96 GHz、FP32 で 1.0 TFLOPS |
| ScalarE | 出力の 1 要素が入力の 1 要素で決まる演算。活性化関数など | 1.2 GHz、FP32 で 1.2 TFLOPS |
| GpSimd | C のコードを実行できる 8 個の汎用のプロセッサ | 1.2 GHz |
| DMA | メモリの間でデータを運ぶ | NeuronCore-v3 1 個あたり 16 個、チップあたり 128 個 |

表の数字は [NKI の Trainium2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)と [NeuronCore-v3 の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)のものである。GHz は 1 秒あたりのサイクルの数で、2.4 GHz なら 1 秒に $2.4 \times 10^{9}$ サイクルである。

TensorE の systolic array は、掛け算と足し算をする小さなセルを $128 \times 128$ の格子に並べた回路である。片方の行列を格子に置いたまま、もう片方の行列の列を 1 サイクルに 1 本ずつ流し込むと、各セルが掛け算の結果を隣のセルへ受け渡しながら足し込んでいく。格子に置く側を stationary、流す側を moving と呼ぶ。NKI からは、この行列積を `nisa.nc_matmul` という 1 つの命令で使える。行列積の時間が何で決まるかは第 7 章で詳しく測る。

これらの部品は、それぞれ別々に命令を受け取り、同時に動ける。TensorE が行列積をしている裏で VectorE が合計を計算し、さらにその裏で DMA が次のデータを運ぶ、という動かし方ができる。速いカーネルを書く鍵は、1 つの部品だけを速くすることではなく、すべての部品を同時に働かせることにある。第 11 章では、実際に 2 つの演算器を同時に動かして時間を測る。

# データが通る道

行列積 1 回分のデータが、どの部品を通るかを図にする。

![Data path of one matmul tile. 1: DMA loads weights and activations from HBM to SBUF. 2: TensorE reads both inputs from SBUF. 3: TensorE accumulates the result into PSUM. 4: ScalarE or VectorE evicts the PSUM result, applying an activation if needed. 5: they write it to SBUF. 6: DMA stores it from SBUF to HBM](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-dataflow.png)

図の番号の順に進む。最初に、DMA が重みのタイルと活性値のタイルを HBM から SBUF へ運ぶ。タイルは、計算のために小さく切ったデータの 1 枚である。次に、TensorE が SBUF にある 2 つの入力を読んで行列積を計算する。TensorE は、結果を PSUM に書いて足し込む。続いて、ScalarE か VectorE が PSUM の結果を読み、必要なら活性化関数をかけながら SBUF へ書く。最後に、DMA が結果を SBUF から HBM へ書き戻す。

この道で大事なのは、演算器が HBM を直接読めないことである。[NKI の Trainium と Inferentia2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)のとおり、HBM と SBUF の間の転送は DMA だけが行う。だから、どんな計算も、先に DMA で SBUF にデータを運ぶところから始まる。

# 3 つのメモリ

Trainium2 のデータの置き場は 3 つある。チップの外側の大きな HBM、コアの中の SBUF、TensorE の結果を受ける PSUM である。上の層ほど小さく、コアに近い。

| メモリ | 容量 | 形 | 読み書きできる部品 |
|---|---|---|---|
| HBM | チップあたり 96 GiB | 1 次元の平らな番地 | DMA だけ |
| SBUF | NeuronCore-v3 あたり 28 MiB | 128 個のパーティション × 224 KiB | すべての演算器と DMA |
| PSUM | NeuronCore-v3 あたり 2 MiB | 128 個のパーティション × 8 個の bank × 2 KiB | TensorE が書いて足し込み、VectorE と ScalarE が読み書き |

![Capacity of the three memories on a log scale: HBM 96 GiB per chip, SBUF 28 MiB per NeuronCore-v3 as 128 partitions of 224 KiB, PSUM 2 MiB per NeuronCore-v3 as 128 partitions of 8 banks of 2 KiB](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-memory-ladder.png)

容量の差は大きい。HBM の 96 GiB は、SBUF の 28 MiB の約 3,500 倍である。チップ全体の SBUF は $28 \times 8 = 224$ MiB なので、それと比べても約 440 倍になる。大きなモデルの重みは SBUF に収まらないので、必要なデータだけを SBUF に運び、計算し、書き戻すやりくりが必要になる。この容量の差が、以降の章のタイリング、パイプライン、融合のすべての動機になる。

## HBM

HBM は、モデルの重み、活性値、入力と出力など、大きなデータをすべて置く場所である。PyTorch でテンソルを Neuron のデバイスへ送ると、データはここに載る。

HBM には 2 つの性質がある。1 つ目は、番地が 1 次元に並んだ平らなメモリであることである。2 つ目は、上で見たとおり、DMA からしか読み書きできないことである。NKI のカーネルでは、HBM にある入力は関数の引数として渡され、HBM に置く出力は `buffer=nl.shared_hbm` を付けて作る。

## SBUF

SBUF は State Buffer を略した名前で、コアの中の SRAM である。SRAM は、電源が入っている間は書き直さなくても値を保つ、速いメモリである。演算器が実際に読み書きする作業台は SBUF で、Trainium の性能を考えるうえで最も癖のあるメモリでもある。

SBUF は 2 次元の形をしている。縦の軸がパーティションで、数は 128 個に決まっている。横の軸は free 軸と呼ばれ、1 つのパーティションに 224 KiB が連続して並ぶ。$128 \times 224$ KiB $= 28$ MiB が NeuronCore-v3 1 個の SBUF である。この本で `[128, 512]` と書く配列は、128 個のパーティションに 512 個ずつ要素が並んだ形を指す。

パーティションの数の 128 は、Trainium のあらゆる所に効く。演算器は 128 個のパーティションに並列につながっていて、1 つの命令で全部のパーティションを同時に処理する。この構造では、パーティションを 64 個しか使わない命令も、128 個を使う命令も、パーティションの方向には同じ時間で処理が進む。128 個より少ないパーティションしか使わないと、その分の演算器を遊ばせることになる。DMA も同じで、使うパーティションが少ないと帯域を取りこぼす。これは後の節で実測する。

1 つのパーティションの容量は世代ごとに増えてきたが、パーティションの数の 128 は変わっていない。

| 世代 | コア | 1 パーティションの容量 | SBUF の合計 |
|---|---|---|---|
| Trainium、Inferentia2 | NeuronCore-v2 | 192 KiB | 24 MiB |
| Trainium2 | NeuronCore-v3 | 224 KiB | 28 MiB |
| Trainium3 | NeuronCore-v4 | 256 KiB | 32 MiB |

値は [NeuronCore-v2 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)、[Trainium2 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)、[Trainium3 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html)のものである。Trainium3 の 256 KiB は、32 MiB を 128 で割った値である。

SBUF に収まりきらないデータをカーネルの中で一度に置こうとすると、コンパイラがその一部を HBM へ逃がす。これを spill と呼ぶ。spill が起きると HBM との往復が増え、時間が大きく延びる。

## PSUM

PSUM は Partial Sum Buffer を略した名前で、TensorE の行列積の結果を受け止めるための小さなメモリである。128 個のパーティションのそれぞれが 16 KiB を持ち、それが 8 個の bank に分かれる。1 個の bank は 2 KiB で、FP32 の値を 512 個持つ。合計は $128 \times 16$ KiB $= 2$ MiB である。

TensorE は、行列積の結果を PSUM にしか書けない。そして、[NKI の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)によると、PSUM には書き込むときに既存の値へ足し込む仕組みがあり、この足し込みを制御できるのは TensorE だけである。大きな行列積を 128 行ずつに切って何回かに分けて計算し、その結果を同じ PSUM の場所に足し込めば、HBM を通さずに部分和を合計できる。

PSUM の結果を使うには、VectorE か ScalarE で SBUF へ移す。この移す作業を evict と呼び、この本では退避と書く。退避は、融合の機会でもある。ScalarE で PSUM から SBUF へ移すとき、ついでに活性化関数をかけられるからである。行列積のあとに別の命令で活性化関数をかけるより、往復が 1 つ減る。第 9 章では、この差を実測する。

PSUM の 1 個の bank が FP32 で 512 個という大きさは、行列積の出力のタイルの形も決める。TensorE が 1 回に出せる出力は、パーティション 128 個 × 512 列までになる。この形が第 13 章のタイリングの出発点になる。

# DMA の基本

DMA は Direct Memory Access を略した名前で、演算器を使わずにメモリの間でデータを運ぶ仕組みである。HBM と SBUF の間の転送も、SBUF の中での並べ替えも DMA が受け持つ。公開文書によると、NeuronCore-v3 1 個は 16 個の DMA の engine を持ち、チップ全体では 128 個になる。

DMA の転送には、1 回ごとに固定の費用がかかる。転送の命令を出し、どこからどこへ何バイト運ぶかを記した descriptor を作り、キューに積む費用である。[Trainium2 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)は、descriptor をハードウェアで作る場合の 1 命令あたりの遅れを約 600 ns としている。trn2.48xlarge で転送の大きさを変えて測ると、DMA の命令 1 回あたりの固定の費用は約 0.9 µs だった。小さな転送をたくさん出すと、この固定の費用ばかりがかかって帯域が出ない。

そのため、DMA を速くする基本は 2 つになる。1 つ目は、パーティションの数を 128 まで使うことである。2 つ目は、1 回の転送を大きくすることである。[NeuronCore-v2 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)も、SBUF と HBM の間でテンソルを運ぶときは、パーティションの数を 128 に近づけ、free 軸の大きさを 4 KiB 以上にするよう勧めている。

パーティションの数の効き方を、trn2.48xlarge で確かめた。16 MiB の FP32 の配列を、1 回の転送でパーティションあたり 8 KiB ずつ HBM から SBUF へ読む。変えたのは、1 回の転送で使うパーティションの数だけである。時間は物理コア 1 個で測り、起動の費用を含む。

| 使うパーティション | 4 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| ケース | `stream_p4_c2048` | `stream_p16_c2048` | `stream_p32_c2048` | `stream_p64_c2048` | `stream_p128_c2048` |
| 時間 | 639.3 µs | 169.7 µs | 98.3 µs | 101.8 µs | 59.1 µs |

4 個から 128 個へ広げると、時間は 639.3 µs から 59.1 µs になり、約 11 分の 1 に縮んだ。ただし、この測り方では、パーティションの数を減らすと 1 回の転送のバイト数も減る。4 個なら 1 回 32 KiB、128 個なら 1 回 1 MiB である。パーティションの数の効き目と、1 回の転送の大きさの効き目は、ここではまだ分けていない。第 6 章では、この 2 つを分けて測る。

# 帯域の地図

容量の次は速さである。HBM の帯域について、公開文書の値と、trn2.48xlarge での実測の値を並べる。

| 範囲 | 帯域 | 出どころ |
|---|---|---|
| チップ全体 | 2.9 TB/s | [Trainium2 の公開文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) |
| 物理コア 1 個が、ほかのコアが止まっている間に読む | 約 407 GB/s | `stream_256m_grid1` で 256 MiB を 659.7 µs |
| 論理コア 1 個の 2 個の物理コアが分けて読む | 約 666 GB/s | `stream_256m_grid2` で 256 MiB を 403.2 µs |
| 64 個の論理コアが同時に読む | チップあたり約 2.6 TB/s | 論理コアごとに 1 GiB を読み、1 個だけのときの 1.61 ms が 1.66 ms になった |

TB/s は 1 秒あたり $10^{12}$ バイトで、GB/s は 1 秒あたり $10^{9}$ バイトである。表の実測の帯域は、運んだバイト数を起動の費用を含む時間で割った値である。

表から 3 つのことが読める。1 つ目に、物理コア 1 個でも、チップの 2.9 TB/s を 8 等分した約 362 GB/s より多く読める。ほかのコアが止まっていれば、その分の帯域も使えるからである。2 つ目に、2 個の物理コアで分けて読むと、帯域は 1 個のときの約 1.6 倍になる。2 倍には届かない。3 つ目に、64 個の論理コアが同時に読んでも、1 個あたりの時間は約 3% しか延びない。このとき、1 チップの 4 個の論理コアが合わせて約 2.6 TB/s を読んでいて、これは公開文書の 2.9 TB/s の約 9 割である。帯域の測り方の詳細は第 6 章と第 20 章で扱う。

SBUF と PSUM の帯域は、公開文書に HBM と並べて比べられる形の値がない。この本では、SBUF と PSUM の速さを、演算器の速さとして扱う。演算器は SBUF と PSUM に直接つながっていて、演算器の性能がそのまま SBUF から読む速さの上限になるからである。

# コードで見る 3 つのメモリ

ここまでの地図が、NKI のコードでどう見えるかを確かめる。次は、第 7 章で測る行列積のカーネルである。

```python
def matmul(at, b):
    K, M = at.shape
    N = b.shape[1]
    ps = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(K // P):
        s = nl.ndarray((P, M), dtype=at.dtype, buffer=nl.sbuf)
        m = nl.ndarray((P, N), dtype=b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=s, src=at[k * P:(k + 1) * P, :])
        nisa.dma_copy(dst=m, src=b[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=k > 0)
    c = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)  # PSUM -> SBUF
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=c)
    return out
```

[kernels/basics.py の matmul](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/basics.py#L76-L95)

引数の `at` と `b` は HBM にある入力である。`at` は形が `[K, M]` の行列で、計算したいのは $\mathrm{at}^{\top} \times b$ である。

`nl.ndarray` は、どのメモリに置くかを `buffer=` で指定して配列を作る関数である。1 行目の `ps` は `buffer=nl.psum` なので PSUM に置かれ、行列積の結果を足し込む場所になる。ループの中の `s` と `m` は `buffer=nl.sbuf` なので SBUF に置かれる。`P` はファイルの先頭で 128 と決めてあり、パーティションの数である。

ループは、縮める軸の $K$ を 128 行ずつに切って進む。`nisa.dma_copy` は DMA の命令で、HBM の 128 行分を SBUF の `s` と `m` に運ぶ。`nisa.nc_matmul` は TensorE の命令で、`s` を格子に置き、`m` を流し込み、結果を `ps` に書く。`accumulate=k > 0` は、1 回目は上書きし、2 回目からは足し込むという指定である。これが PSUM の足し込みを TensorE が制御するということの、コードでの姿である。

ループが終わったら、`nisa.tensor_copy` で PSUM の `ps` を SBUF の `c` へ移す。`engine=nisa.engine.vector` は、この退避を VectorE にさせる指定である。最後に `buffer=nl.shared_hbm` で HBM に出力の `out` を作り、DMA で `c` を書き戻す。

このように、NKI のコードでは、どのデータをどのメモリに置き、どの部品で運び、どの部品で計算するかを、1 行ずつ自分で書く。

# GPU との違い

GPU のカーネルを書いてきた人は、ここで考え方を切り替える必要がある。GPU の内部には深く立ち入らず、設計の考え方の違いだけを押さえる。

最大の違いは、チップの上の SRAM がキャッシュなのか、スクラッチパッドなのかである。キャッシュは、ハードウェアが中身を自動で出し入れするメモリである。どのデータが載っているかはハードウェアが管理し、プログラムからは見えない。スクラッチパッドは、番地を持つ普通のメモリで、何をいつ載せていつ降ろすかを、すべてソフトウェアが命令する。

SBUF はスクラッチパッドである。[NKI の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)も、SBUF と PSUM を、データの置き場と移動をプログラマが明示的に管理する 2 次元のメモリとしている。つまり Trainium は、ハードウェアが管理するキャッシュを持たない代わりに、ソフトウェアが管理するチップの上のメモリを持つ。PSUM も SRAM だが、TensorE の結果の受け皿という用途に強く縛られていて、自由に使える作業台は主に SBUF である。

GPU にも、プログラムが管理する shared memory というスクラッチパッドがある。違いは、GPU では L1 や L2 のキャッシュとハードウェアによる先読みが同時に働くのに対し、Trainium ではすべてのメモリの移動が DMA の命令として明示され、ハードウェアが管理するキャッシュそのものがないことである。

| 観点 | GPU の一般的な設計 | Trainium |
|---|---|---|
| チップの上のメモリ | ハードウェアが管理するキャッシュと、プログラムが管理する shared memory | ソフトウェアが管理するスクラッチパッドの SBUF と PSUM |
| データの移動 | キャッシュが自動で再利用し、先読みもする | どのデータをいつ運ぶかを DMA の命令で書く |
| 最適化の焦点 | キャッシュに当たる割合を上げる | データの置き場と移動の順番を設計する |

この設計は、自動でうまくやってくれる仕組みがない代わりに、データの所在を完全に把握して制御できることを意味する。だから、SBUF の上で処理をつないで HBM の往復を消す融合や、どの段でどの精度を使うかの選択を、自分で設計できる。

# まとめ

Trainium2 は、96 GiB で 2.9 TB/s の HBM と、NeuronCore-v3 ごとに 28 MiB の SBUF と 2 MiB の PSUM を持ち、その間を DMA が運ぶ。演算器は HBM を直接読めず、SBUF のパーティション 128 個を使い切り、大きな転送で DMA の帯域を稼ぎ、SBUF の上で処理をつないで HBM の往復を減らすことが、以降のすべての最適化の土台になる。
