---
title: "NeuronCore のハードウェア階層"
---

# はじめに

NKI を書くには、先にハードウェアの作りを知っておく必要がある。前の章の下限の式に出てくる演算性能 $P$ と帯域 $BW$ が、実際のコアのどの部品とどのメモリの値なのかを決めるためである。知っておくのは、どのメモリにどれだけ入り、どれだけの帯域で読めるか、データがどの部品を通ってどこへ動くかである。これが頭に入っていれば、以降の章の最適化は、すべて「この作りの上でデータをどう動かすか」の話として読める。

この章では、AWS Trainium2 を外側から内側へ順にたどる。インスタンス、チップ、コアの数え方から始め、コアの中の演算器と 3 種類のメモリを説明する。メモリの間でデータを運ぶ仕組みは、Direct Memory Access を略して DMA と呼び、これも説明する。最後に、GPU と比べたときの設計の違いを整理する。数字は AWS の公開文書の値を基本にし、行列積の性能、DMA の転送、メモリの帯域には trn2.48xlarge での実測の値を並べる。

# インスタンス、チップ、コアの数え方

Trainium2 は、外側から順に 4 つの単位で数える。

いちばん外側はインスタンスである。この本で使う trn2.48xlarge は、Trainium2 のチップを 16 個持つ。

その内側がチップである。1 個のチップは、8 個の NeuronCore-v3 と、High Bandwidth Memory を略した HBM を持つ。HBM はチップごとに付く大容量のメモリで、[容量は 96 GiB、帯域はチップ全体で 2.9 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。チップの演算性能は、[FP8 で 1,299 TFLOPS、BF16 で 667 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。TFLOPS は 1 秒あたり $10^{12}$ 回の浮動小数点の演算を表す単位で、FP8 と BF16 はそれぞれ 8 ビットと 16 ビットの数値の型である。この後の表に出てくる FP32 は 32 ビットの数値の型である。

さらに内側が NeuronCore-v3 で、これが演算をする物理的なコアである。以下では物理コアとも書く。NeuronCore-v3 1 個の行列の演算器の性能は、[FP8 で 158 TFLOPS、BF16 で 79 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html) である。8 個分にすると FP8 で $158 \times 8 = 1{,}264$ TFLOPS、BF16 で $79 \times 8 = 632$ TFLOPS で、チップの公称値より FP8 で約 3%、BF16 で約 5% 小さい。公開文書の FP8 の値は、cFP8 と表記された型の値である。この公開文書の値と実測の値の比較は、この節の最後に置く。

最後が論理コアである。Trainium2 には、複数の物理コアを 1 つのコアとして扱う設定がある。この設定を Logical NeuronCore Configuration と呼び、LNC と略す。この本の測定は、2 個の物理コアを 1 つにまとめる LNC=2 で行う。このとき、1 チップには $8 \div 2 = 4$ 個の論理コアがある。インスタンス全体では $16 \times 4 = 64$ 個の論理コアになる。

![Trainium2 hierarchy. trn2.48xlarge has 16 Trainium2 chips. One chip has 8 NeuronCore-v3, grouped into 4 logical cores under LNC=2, and 96 GiB of HBM at 2.9 TB/s. Each NeuronCore-v3 holds TensorE, VectorE, ScalarE, GpSimd, a 28 MiB SBUF and a 2 MiB PSUM; DMA engines move data between HBM and SBUF](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-hierarchy.png)

この本で「1 コア」と書くとき、どちらのコアを指すかは文ごとに明示する。カーネルを書くときの考え方の出発点は、まず物理コア 1 個を使い切ることである。コアの中のメモリも演算器も物理コアに属しているからである。HBM だけはチップの単位で付く。論理コアの中の 2 個の物理コアにどう仕事を分けるかは、第 21 章で扱う。

ここで、この章の実測の値の測り方をまとめておく。この本では、リポジトリの `workshop.py` に登録した測定の 1 つずつをケースと呼ぶ。ケースの時間は、trn2.48xlarge の LNC=2 で nrtpy 2.36.47 を使い、デバイスの側の時計で 20 回実行した平均である。以下ではこの時計をデバイスの時計と書く。時間は、名前に `grid2` が付くケースを除いて物理コア 1 個で測った。`grid2` が付くケースは、論理コアの 2 個の物理コアに仕事を分けて実行する。どの時間も、カーネルを 1 回実行するたびにかかる約 16 µs の固定の時間を含む。この本ではこれを起動の費用と呼ぶ。64 個の論理コアが同時に読む測定だけは、ホストの時計でコアごとに 100 回実行して測り、いちばん遅いコアの値を使った。

この測り方で、物理コア 1 個の行列積の性能を公開文書の値と比べた。ケース `matmul_rate_bf16` は、$128 \times 128$ の行列と $128 \times 512$ の行列の積を 1,024 回繰り返す。演算の量は合わせて 17.2 GFLOP、つまり $17.2 \times 10^{9}$ 回の浮動小数点の演算である。BF16 では 240.1 µs かかった。$17.2 \times 10^{9} \div (240.1 \times 10^{-6}) \approx 72 \times 10^{12}$ なので、約 72 TFLOPS である。FP8 には、1 つの命令で通常の 2 倍の 256 個の要素を掛けて足し合わせる double_row というモードがある。このモードを使うと、同じ 240.1 µs で 2 倍の演算ができ、約 143 TFLOPS だった。

どちらの時間も起動の費用を含むので、この 2 つの値は行列の演算器だけの性能を低めに見積もった値である。公開文書の 79 TFLOPS と 158 TFLOPS は、上限の側の値として読む。double_row を指定しない FP8 の時間は 239.9 µs で、BF16 とほぼ同じである。公開文書の FP8 の値に近づくのは double_row を指定した場合である。この測定は第 20 章で扱う。

# NeuronCore の中の部品

NeuronCore は、何でもこなす 1 つのプロセッサではない。役割の違う専用の演算器の集まりである。行列積、要素ごとの関数、要素どうしの演算、自由なプログラムを、それぞれ別の演算器が受け持つ。NKI では、演算器のことを engine と呼び、TensorE のように E を付けて書く。

| 部品 | 役割 | 公開文書の数字 |
|---|---|---|
| TensorE | 行列積と転置を受け持つ行列の演算器 | $128 \times 128$ の systolic array、2.4 GHz、FP8 で 158 TFLOPS、BF16 で 79 TFLOPS |
| VectorE | 出力の 1 要素が入力の複数の要素で決まる演算。合計、最大、正規化、要素どうしの演算 | 0.96 GHz、FP32 で 1.0 TFLOPS |
| ScalarE | 出力の 1 要素が入力の 1 要素で決まる演算。活性化関数など | 1.2 GHz、FP32 で 1.2 TFLOPS |
| GpSimd | C のコードを実行できる 8 個の汎用のプロセッサ | 1.2 GHz |
| DMA | メモリの間でデータを運ぶ | NeuronCore-v3 1 個あたり 16 個、チップあたり $16 \times 8 = 128$ 個 |

表の数字は [NKI の Trainium2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)と [NeuronCore-v3 の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)のものである。GHz は 1 秒あたりのサイクルの数で、2.4 GHz なら 1 秒に $2.4 \times 10^{9}$ サイクルである。

TensorE の systolic array は、掛け算と足し算をする小さなセルを $128 \times 128$ の格子に並べた回路である。片方の行列を格子に置いたまま、もう片方の行列を流し込んで行列積を計算する。格子に置く側を stationary、流す側を moving と呼ぶ。NKI からは、この行列積を `nisa.nc_matmul` という 1 つの命令で使える。行列積の時間が何で決まるかは第 8 章で詳しく測る。

これらの部品は、それぞれ別々に命令を受け取り、同時に動ける。TensorE が行列積をしている間に VectorE が合計を計算し、同じ間に DMA が次のデータを運ぶ、という動かし方ができる。カーネルの時間を下限に近づけるには、いちばん時間のかかる部品を止めずに動かし、ほかの部品の仕事をその間に重ねる。1 つの部品の仕事だけを縮めても、ほかの部品の仕事が残れば時間は縮まない。第 12 章では、実際に 2 つの演算器を同時に動かして時間を測る。

# データが通る道

行列積 1 回分のデータが、どの部品を通るかを図にする。図には、チップの HBM のほかに、コアの中の 2 つのメモリが出てくる。State Buffer を略した SBUF は演算器の作業用のメモリで、Partial Sum Buffer を略した PSUM は TensorE の結果を受けるメモリである。

![Data path of one matmul tile. 1: DMA loads weights and activations from HBM to SBUF. 2: TensorE reads both inputs from SBUF. 3: TensorE accumulates the result into PSUM. 4: ScalarE or VectorE evicts the PSUM result, applying an activation if needed. 5: they write it to SBUF. 6: DMA stores it from SBUF to HBM](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-dataflow.png)

図の番号の順に進む。最初に、DMA が重みのタイルと活性値のタイルを HBM から SBUF へ運ぶ。タイルは、計算のために小さく切ったデータの 1 枚である。活性値は、モデルの層に入る入力や、層が出した途中の計算結果である。次に、TensorE が SBUF にある 2 つの入力を読んで行列積を計算する。TensorE は、結果を PSUM に書いて足し込む。続いて、ScalarE か VectorE が PSUM の結果を読み、必要なら活性化関数をかけながら SBUF へ書く。最後に、DMA が結果を SBUF から HBM へ書き戻す。

この道で大事なのは、演算器が HBM を直接読めないことである。[HBM と SBUF の間の転送は DMA だけが行う](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)。そのため、どんな計算も、先に DMA で SBUF にデータを運ぶところから始まる。

# 3 つのメモリ

Trainium2 のデータの置き場は 3 つある。チップの外側の大きな HBM、コアの中の SBUF、TensorE の結果を受ける PSUM である。HBM、SBUF、PSUM の順に容量が小さくなり、演算器に近くなる。次の表に出てくるパーティションは、SBUF と PSUM を 128 個に区切った行である。bank は、PSUM のパーティションをさらに 8 個に分けた区画である。どちらも、この節の「SBUF」と「PSUM」で説明する。

| メモリ | 容量 | 形 | 読み書きできる部品 |
|---|---|---|---|
| HBM | チップあたり 96 GiB | 1 次元の平らな番地 | DMA だけ |
| SBUF | NeuronCore-v3 あたり 28 MiB | 128 個のパーティション × 224 KiB | すべての演算器と DMA が読み、TensorE を除く演算器と DMA が書く |
| PSUM | NeuronCore-v3 あたり 2 MiB | 128 個のパーティション × 8 個の bank × 2 KiB | TensorE が書いて足し込み、VectorE と ScalarE が読み書き |

![Capacity of the three memories on a log scale: HBM 96 GiB per chip, SBUF 28 MiB per NeuronCore-v3 as 128 partitions of 224 KiB, PSUM 2 MiB per NeuronCore-v3 as 128 partitions of 8 banks of 2 KiB](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-memory-ladder.png)

容量の差は大きい。HBM の 96 GiB は、SBUF の 28 MiB の約 3,500 倍である。チップ全体の SBUF は $28 \times 8 = 224$ MiB なので、それと比べても約 440 倍になる。大きなモデルの重みは SBUF に収まらないので、必要なデータだけを SBUF に運び、計算し、書き戻すやりくりが必要になる。この容量の差が、以降の章で扱う 3 つの工夫の動機になる。データを小さく切って順に運ぶタイリング、転送と計算を同時に進めるパイプライン、処理を SBUF の上でつないで HBM の往復を減らす融合である。

## HBM

HBM は、モデルの重み、活性値、入力と出力など、大きなデータをすべて置く場所である。この本のカーネルの入力と出力も HBM に置く。

HBM は番地が 1 次元に並んだ平らなメモリで、DMA からしか読み書きできない。NKI のカーネルでは、HBM にある入力は関数の引数として渡され、HBM に置く出力は `buffer=nl.shared_hbm` を付けて作る。

## SBUF

SBUF は、コアの中の SRAM である。SRAM は、電源が入っている間は書き直さなくても値を保つ、速いメモリである。演算器が実際に読み書きする作業台は SBUF で、形が性能に直接効くメモリでもある。

SBUF は 2 次元の形をしている。縦の軸がパーティションで、数は 128 個に決まっている。横の軸は free 軸と呼ばれ、1 つのパーティションに 224 KiB が連続して並ぶ。$128 \times 224$ KiB $= 28$ MiB が NeuronCore-v3 1 個の SBUF である。この本で `[128, 512]` と書く配列は、128 個のパーティションに 512 個ずつ要素が並んだ形を指す。

パーティションの数の 128 は、Trainium のあらゆる所に効く。演算器は 128 個のパーティションに並列につながっていて、1 つの命令で全部のパーティションを同時に処理する。そのため、128 個より少ないパーティションしか使わない命令は、その分の演算器を遊ばせることになる。第 15 章では、同じ 8,192 個の要素を `[1, 8192]` と `[128, 64]` に並べて時間を比べる。DMA も、データを受けるパーティションが少ないと帯域を取りこぼす。「DMA の基本」の節でパーティションの数を変えた測定を示し、パーティションの数だけの効き目は第 7 章で分けて測る。

1 つのパーティションの容量は世代ごとに増えてきたが、パーティションの数の 128 は変わっていない。

| 世代 | コア | 1 パーティションの容量 | SBUF の合計 |
|---|---|---|---|
| Trainium | NeuronCore-v2 | 192 KiB | 24 MiB |
| Trainium2 | NeuronCore-v3 | 224 KiB | 28 MiB |
| Trainium3 | NeuronCore-v4 | 256 KiB | 32 MiB |

値は [NeuronCore-v2 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)、[Trainium2 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)、[Trainium3 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html)のものである。Trainium3 の 256 KiB は、32 MiB を 128 で割った値である。

SBUF に同時に置く配列の大きさは、カーネルを書く人が決める。そのとき、合計の 28 MiB だけでなく、パーティションごとの 224 KiB にも収まるようにする必要がある。1 個のパーティションしか使わない配列は、224 KiB までしか置けない。

## PSUM

PSUM は、TensorE の行列積の結果を受け止めるための小さなメモリである。128 個のパーティションのそれぞれが 16 KiB を持ち、それが 8 個の bank に分かれる。1 個の bank は 2 KiB で、FP32 の値を 512 個持つ。合計は $128 \times 16$ KiB $= 2$ MiB である。

TensorE は、行列積の結果を PSUM にしか書けない。PSUM には書き込むときに既存の値へ足し込む仕組みがあり、[この足し込みを制御できるのは TensorE だけ](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)である。大きな行列積を 128 行ずつに切って何回かに分けて計算し、その結果を同じ PSUM の場所に足し込めば、HBM を通さずに部分和を合計できる。

PSUM の結果を使うには、VectorE か ScalarE で SBUF へ移す。この移す作業を evict と呼び、この本では退避と書く。退避は、融合の機会でもある。ScalarE で PSUM から SBUF へ移すとき、ついでに活性化関数をかけられるからである。第 10 章では、結果をいったん HBM に書いて読み直してから活性化関数をかける場合と、PSUM から直接かける場合の時間を比べる。

PSUM の 1 個の bank が FP32 で 512 個という大きさは、行列積の出力のタイルの形も決める。FP32 の出力を 1 個の bank に受ける場合、TensorE が 1 回に出せる出力は、128 個のパーティションに 512 列を並べた $128 \times 512$ までになる。この形が第 14 章のタイリングの出発点になる。

# DMA の基本

DMA は、演算器を使わずにメモリの間でデータを運ぶ仕組みである。HBM と SBUF の間の転送も、SBUF の中での並べ替えも DMA が受け持つ。「NeuronCore の中の部品」の表のとおり、NeuronCore-v3 1 個は 16 個の DMA の engine を持つ。

DMA の転送には、1 回ごとに固定の費用がかかる。転送の命令を出し、どこからどこへ何バイト運ぶかを記した descriptor を作り、キューに積む費用である。descriptor をハードウェアで作る場合、公開の値では [1 命令あたり約 600 ns](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html) 、つまり約 0.6 µs かかる。trn2.48xlarge で、同じく descriptor をハードウェアで作る設定で転送の大きさを変えて測ると、DMA の命令 1 回あたりの固定の費用は約 0.9 µs だった。小さな転送をたくさん出すと、この固定の費用ばかりがかかって帯域が出ない。

そのため、DMA の帯域を出す基本の 1 つ目は、1 回の転送を大きくすることである。2 つ目は、パーティションの数を 128 まで使うことである。NeuronCore-v2 向けの公開文書でも、SBUF と HBM の間でテンソルを運ぶときは、[パーティションの数を 128 に近づけ、free 軸の大きさを 4 KiB 以上にする](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)ことが勧められている。

パーティションの数を変えると時間がどう変わるかを、trn2.48xlarge で測った。16 MiB の FP32 の配列を、1 回の転送でパーティションあたり 8 KiB ずつ HBM から SBUF へ読む。変えた設定は、1 回の転送で使うパーティションの数である。測り方は「インスタンス、チップ、コアの数え方」の節の最後に書いたとおりである。この表の時間は物理コア 1 個で測り、約 16 µs の起動の費用を含む。

| 使うパーティション | 4 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| ケース | `stream_p4_c2048` | `stream_p16_c2048` | `stream_p32_c2048` | `stream_p64_c2048` | `stream_p128_c2048` |
| 時間 | 639.3 µs | 169.7 µs | 98.3 µs | 101.8 µs | 59.1 µs |
| 1 回の転送のバイト数 | 32 KiB | 128 KiB | 256 KiB | 512 KiB | 1 MiB |
| 転送の回数 | 512 | 128 | 64 | 32 | 16 |
| 起動の費用を引いた 1 回あたりの時間 | 約 1.22 µs | 約 1.20 µs | 約 1.29 µs | 約 2.68 µs | 約 2.69 µs |

4 個から 128 個へ広げると、時間は 639.3 µs から 59.1 µs になり、4 個のときの約 11 分の 1 に縮んだ。ただし、この測り方では、パーティションの数を減らすと 1 回の転送のバイト数が減り、同じ 16 MiB を運ぶ転送の回数が増える。表の「1 回の転送のバイト数」と「転送の回数」の行のとおり、4 個なら 1 回 32 KiB を 512 回、128 個なら 1 回 1 MiB を 16 回である。

表の最後の行は、時間から約 16 µs の起動の費用を引いて、転送の回数で割った値である。たとえば 4 個のときは $(639.3 - 16) \div 512 \approx 1.22$ µs になる。4 個、16 個、32 個のときは 1 回あたり約 1.2〜1.3 µs でそろい、64 個と 128 個のときは約 2.7 µs になる。つまり、4 個から 32 個までの時間の差は、転送の回数、すなわち命令ごとの固定の費用だけでも説明できる。32 個と 64 個の時間が 98.3 µs と 101.8 µs でほぼ変わらない理由も、この表からは決められない。

この表から言えるのは、少ないパーティションに小さな転送を何度も出すと時間がかかることまでで、パーティションの数だけの効き目は読めない。第 7 章では、パーティションの数と 1 回の転送の大きさを分けて測る。

# メモリごとの帯域

容量の次は帯域である。HBM の帯域の公開文書の値と、trn2.48xlarge で HBM から SBUF へ DMA で読んだときの実測のスループットを並べる。公開文書の 2.9 TB/s が上限の側の値で、実測の行は特定の設定で届いた値である。

| 範囲 | 帯域 | 出どころ |
|---|---|---|
| チップ全体 | 2.9 TB/s | [Trainium2 の公開文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) |
| 物理コア 1 個が、ほかのコアが止まっている間に読む | 約 407 GB/s | `stream_256m_grid1` で、1 回 1 MiB の転送を 2 本のキューに交互に出し、256 MiB を 659.7 µs |
| 論理コア 1 個の 2 個の物理コアが分けて読む | 約 666 GB/s | `stream_256m_grid2` で 256 MiB を 403.2 µs |
| 64 個の論理コアが同時に読む | チップあたり約 2.5〜2.6 TB/s | 論理コアごとに 1 GiB を読み、ホストの時計で、1 個だけのときの 1.61 ms が 1.66 ms になった。別の実行では 1.618 ms が 1.710 ms になった。$4 \times 1$ GiB $\div 1.66$ ms と $4 \times 1$ GiB $\div 1.710$ ms |

TB/s は 1 秒あたり $10^{12}$ バイトで、GB/s は 1 秒あたり $10^{9}$ バイトである。一方、GiB、MiB、KiB はそれぞれ $2^{30}$、$2^{20}$、$2^{10}$ バイトである。表の実測の帯域は、運んだバイト数を起動の費用を含む時間で割った値である。たとえば物理コア 1 個の行は、$256 \times 2^{20}$ バイト $\div 659.7$ µs $\approx 407$ GB/s である。時間が起動の費用を含むので、実測の値は DMA が運んだ帯域を低めに見積もった値である。この帯域を HBM と DMA のどちらが決めているかは、この表では分けていない。

表から 3 つのことが読める。1 つ目に、物理コア 1 個でも、チップの 2.9 TB/s を 8 等分した 362.5 GB/s より多く読める。この約 407 GB/s は、ほかのコアが止まっている間に測った値である。そのため、物理コア 1 個の帯域の上限を 2.9 TB/s の 8 等分で置くと、上限を低く見積もることになる。

2 つ目に、2 個の物理コアで分けて読むと、帯域は 1 個のときの約 1.6 倍になる。

3 つ目に、64 個の論理コアが同時に読んでも、論理コア 1 個あたりの時間の延びは、1 個だけで読むときと比べて約 3〜6% に収まる。このとき、1 チップの 4 個の論理コアが合わせて約 2.5〜2.6 TB/s を読んでいて、これは公開文書の 2.9 TB/s の約 87〜89% である。ホストの時計の時間は実行ごとの起動の費用を含むので、この値もチップが出した帯域を低めに見積もった値である。帯域の測り方の詳細は第 7 章と第 21 章で扱う。

SBUF と PSUM の帯域は、公開文書に HBM と並べて比べられる形の値がない。この本では、SBUF と PSUM を読み書きする帯域を別の上限としては置かず、演算器の性能に含めて扱う。演算器は SBUF と PSUM に直接つながっていて、演算器が SBUF と PSUM のデータを処理する量は、演算器の性能を超えないからである。これはこの本のモデルの置き方で、SBUF と PSUM そのものの帯域を測った値ではない。

# コードで見る 3 つのメモリ

ここまでのハードウェアの作りが、NKI のコードでどう見えるかを確かめる。次は、第 8 章で測る行列積のカーネルである。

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

[kernels/basics.py の matmul](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L76-L95)

引数の `at` と `b` は HBM にある入力である。`at` は形が `[K, M]` の行列で、計算したいのは $\mathrm{at}^{\top} \times b$ である。`at` を転置した形で渡すのは、TensorE が、足し合わせる軸の $K$ をパーティションの側に並べた入力を必要とするからである。`b` は形が `[K, N]` で、$K$ は 128 の倍数、$M$ は 128 以下、$N$ は 512 以下、入力は BF16 で出力は FP32 という前提である。抜き出しでは、この前提を書いた docstring を省いた。

`nl.ndarray` は、どのメモリに置くかを `buffer=` で指定して配列を作る関数である。ループの前の `ps` は `buffer=nl.psum` なので PSUM に置かれ、行列積の結果を足し込む場所になる。ループの中の `s` と `m` は `buffer=nl.sbuf` なので SBUF に置かれる。`P` はファイルの先頭で 128 と決めてあり、パーティションの数である。

ループは、行列積で足し合わせる軸の $K$ を 128 行ずつに切って進む。`nisa.dma_copy` は DMA の命令で、HBM の 128 行分を SBUF の `s` と `m` に運ぶ。`nisa.nc_matmul` は TensorE の命令で、`s` を格子に置き、`m` を流し込み、結果を `ps` に書く。`accumulate=k > 0` は、1 回目は上書きし、2 回目からは足し込むという指定である。これが PSUM の足し込みを TensorE が制御するということの、コードでの姿である。

ループが終わったら、`nisa.tensor_copy` で PSUM の `ps` を SBUF の `c` へ移す。`engine=nisa.engine.vector` は、この退避を VectorE にさせる指定である。最後に `buffer=nl.shared_hbm` で HBM に出力の `out` を作り、DMA で `c` を書き戻す。

このように、NKI のコードでは、どのデータをどのメモリに置き、どの部品で運び、どの部品で計算するかを、1 行ずつ自分で書く。

# GPU との違い

GPU のカーネルを書いてきた人は、ここで考え方を切り替える必要がある。GPU の内部には深く立ち入らず、設計の考え方の違いだけを押さえる。

最大の違いは、チップの上の SRAM がキャッシュなのか、スクラッチパッドなのかである。キャッシュは、ハードウェアが中身を自動で出し入れするメモリである。どのデータが載っているかはハードウェアが管理し、プログラムからは見えない。スクラッチパッドは、番地を持つ普通のメモリで、何をいつ載せていつ降ろすかを、すべてソフトウェアが命令する。

SBUF はスクラッチパッドである。SBUF と PSUM は、[データの置き場と移動をプログラマが明示的に管理する 2 次元のメモリ](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)である。つまり、NeuronCore の演算器が読み書きするチップの上のメモリは、ハードウェアが管理するキャッシュではなく、ソフトウェアが管理するメモリである。PSUM も SRAM だが、TensorE の結果の受け皿という用途に強く縛られていて、自由に使える作業台は主に SBUF である。

GPU にも、プログラムが管理する shared memory というスクラッチパッドがある。違いは、GPU の一般的な設計ではハードウェアが管理するキャッシュも同時に働くのに対し、Trainium ではメモリの間の移動がすべて DMA か演算器の命令として明示されることである。

| 観点 | GPU の一般的な設計 | Trainium |
|---|---|---|
| チップの上のメモリ | ハードウェアが管理するキャッシュと、プログラムが管理する shared memory | ソフトウェアが管理するスクラッチパッドの SBUF と PSUM |
| データの移動 | キャッシュに載ったデータの出し入れはハードウェアが決める | どのデータをいつ運ぶかを DMA と演算器の命令で書く |
| 最適化の焦点 | キャッシュの働きも考えに入れる | データの置き場と移動の順番を設計する |

この設計には、SBUF と PSUM の中身を自動で出し入れする仕組みがない。その代わりに、カーネルを書く人が、データをどのメモリに置くかを命令で決められる。そのため、SBUF の上で処理をつないで HBM の往復を減らす融合を、自分で設計できる。

# まとめ

Trainium2 は、チップごとに 96 GiB で 2.9 TB/s の HBM と、NeuronCore-v3 ごとに 28 MiB の SBUF と 2 MiB の PSUM を持ち、その間を DMA が運ぶ。演算器は HBM を直接読めないので、SBUF のパーティション 128 個を使い切ること、大きな転送で DMA の帯域を稼ぐこと、SBUF の上で処理をつないで HBM の往復を減らすことが、以降のすべての最適化の土台になる。
