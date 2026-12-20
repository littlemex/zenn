---
title: "DMA で HBM から SBUF へ運ぶ"
---

# はじめに

演算器は HBM を直接読めない。TensorE も ScalarE も VectorE も、読むのはチップの上の SBUF と PSUM だけである。そのため、どのカーネルも最初に HBM から SBUF へデータを運び、最後に SBUF から HBM へ結果を書き戻す。この運び役が DMA である。DMA を略さずに書くと Direct Memory Access で、演算器の手を借りずにメモリの間でデータを写す仕組みを指す。

この章の目的は、DMA の時間を自分で見積もれるようになることである。roofline の式でいえば、メモリの側の項 $B/BW$ の $BW$ に何を入れればよいかを決める章になる。結論を先に書くと、DMA の時間は 2 つの量のどちらか大きい方で決まる。1 つは命令 1 回ごとにかかる固定の時間で、もう 1 つは運ぶバイト数を帯域で割った時間である。小さな転送をたくさん出すと前者で決まり、大きな転送をまとめて出すと後者で決まる。

この章では、まず NKI で DMA を書くときの命令 `nisa.dma_copy` と、その命令がどこで組み立てられるかを説明する。次に、HBM から SBUF へ読み続けるだけのカーネルを、1 回の転送の大きさ、命令を積むキューの数、使うパーティションの数、HBM 側の並び方の 4 つを変えて測る。最後に、測った値から DMA の時間の簡単なモデルを作り、どこまで当たるかを確かめる。

# DMA の命令と、その命令を組み立てる部品

NKI では、HBM と SBUF の間の転送も、SBUF と SBUF の間の転送も、`nisa.dma_copy(dst=..., src=...)` という 1 つの命令で書く。`dst` が書き込み先で、`src` が読み出し元である。

DMA が実際に動くには、どこからどこへ何バイトを運ぶかを書いた記述子が要る。記述子は英語で descriptor と呼ばれ、DMA の部品はこの記述子を読んで転送する。[dma_copy の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.dma_copy.html)によると、記述子を誰が作るかで 3 つの方式があり、引数 `dge_mode` で選べる。DGE は Descriptor Generation Engine を略した名前で、記述子を作る部品を指す。

| `dge_mode` | 記述子を作るもの | 作る時 |
|---|---|---|
| `none` | Neuron Runtime | カーネルを実行する前に作って HBM に置く |
| `swdge` | GpSimd という汎用の演算器 | `dma_copy` の命令を実行するとき |
| `hwdge` | Sync か ScalarE の命令の列から呼ばれる DGE の回路 | `dma_copy` の命令を実行するとき |

`hwdge` を選ぶときは、引数 `engine` で、どちらの命令の列から DMA を起動するかを決める。`nisa.engine.sync` は Sync という起動専用の命令の列で、`nisa.engine.scalar` は ScalarE の命令の列である。以下では、この命令の列を起動のキューと呼ぶ。

[Trainium2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)には、DMA について次の数字が載っている。Trainium2 のチップには DMA の部品が 128 個あり、NeuronCore-v3 1 個にはふつう 16 個が組になる。NeuronCore-v3 1 個は DGE を 2 個持ち、DGE が記述子を作るのに約 600 ns かかる。この 2 個と 600 ns という数字が、あとの測定の読み方の鍵になる。

同じ解説の [Trainium と Inferentia2 の章](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)は、SBUF と HBM の間で運ぶときに、パーティションの次元を理想的には 128 に、自由な次元を 4 KiB 以上にするよう勧めている。自由な次元は、パーティションの中で並ぶ要素の次元である。転送には転送ごとの固定の負担があり、十分な量をまとめて運べば薄められる、というのがその理由である。この章の測定は、この勧めがどの程度効くかを数字で確かめるものでもある。

# 読み続けるだけのカーネル

測定に使うのは、HBM の配列をブロックに分けて SBUF へ読み続けるだけのカーネルである。

```python
def stream(a, block_bytes=8192, queues=2):
    n, F = a.shape[0], block_bytes // 4
    qs = (nisa.engine.sync, nisa.engine.scalar)[:queues]
    ring = nl.ndarray((P, 8, F), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for i in range(n):
        nisa.dma_copy(dst=ring[:, i % 8, :], src=a[i].reshape((P, F)),
                      dge_mode=nisa.dge_mode.hwdge, engine=qs[i % len(qs)])
        nisa.tensor_tensor(dst=acc, data1=acc, data2=ring[:, i % 8, 0:1], op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc)
    return out
```

[kernels/basics.py の stream](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/basics.py#L34-L52)

1 行ずつ読む。引数 `a` は HBM にある FP32 の配列で、形は $[n, 128 \times F]$ である。`block_bytes` は、1 回の DMA で 1 つのパーティションに運ぶバイト数で、FP32 は 1 要素 4 バイトなので、1 パーティションあたりの要素数は $F = \text{block\_bytes} / 4$ になる。

`qs` は起動のキューの組である。`queues=1` なら Sync だけ、`queues=2` なら Sync と ScalarE の 2 本になる。

`ring` は SBUF の上に置く $[128, 8, F]$ の配列で、DMA の書き込み先を 8 個の区画に分けたものである。`i % 8` 番目の区画に書くので、9 回目の DMA は 1 回目と同じ区画を使い回す。このような使い回しの置き場を、以下ではリングと呼ぶ。SBUF は 28 MiB しかないので、大きな配列をそのまま全部は置けない。リングにすると、少ない SBUF で長い配列を読み続けられる。

`acc` は $[128, 1]$ の足し込み先で、`nisa.memset` で 0 にしておく。ループの中では、ブロック `i` を `ring` の区画へ運び、その区画の 0 列目を VectorE の `tensor_tensor` で `acc` に足す。この足し算は、運んだデータを本当に使うために置いている。データを使わないカーネルは測定として意味が薄く、また結果を NumPy と比べることで、全部のブロックが届いたことを確かめられる。

`a[i].reshape((P, F))` は、ブロック `i` を $[128, F]$ と見なす書き方である。HBM の上では、このブロックは $128 \times F \times 4$ バイトの続いた領域で、DMA はそれを 128 個のパーティションに $F \times 4$ バイトずつ配る。

`dma_copy` には `dge_mode=nisa.dge_mode.hwdge` と `engine=qs[i % len(qs)]` を渡している。DMA を偶数番目と奇数番目で別のキューから起動するので、`queues=2` のときは 2 本のキューが交互に使われる。`engine` は `hwdge` のときにしか指定できない。

区画を使い回すので、VectorE が区画 `i % 8` を読み終わるまで、同じ区画への 8 回あとの DMA は始められない。この待ちはコンパイラが自動で入れる。8 区画あれば、DMA は VectorE より最大 8 ブロック先まで進める。この先読みの深さが性能にどう効くかは、パイプラインの章で改めて扱う。

最後の `dma_copy` は、`acc` を HBM の `out` に書き戻す。`nl.shared_hbm` は、カーネルの外から見える HBM の置き場である。

## 測り方

測定は trn2.48xlarge の上で、[workshop.py](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L57-L71) の各ケースを 1 つの物理コアで動かした。カーネルは NKI 0.7 で書いてコンパイルし、Neuron Runtime の Python の窓口である nrtpy で読み込んで、デバイスの時計で 20 回測った平均を取った。この時間には、カーネル 1 回の起動にかかる約 16 µs が含まれる。128 × 512 の FP32 を 1 枚写すだけのカーネルが 15.9 µs かかったので、それを起動の時間の目安とする。

再現の手順は次のとおりである。trn2 のインスタンスの上で、リポジトリを取ってきて `run.sh` を流す。

```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/micro-benchmarks/nki-workshop
SKIP_COLLECTIVES=1 ./run.sh
```

結果は `~/awsome-aws-neuron-results/nki-workshop/cases.jsonl` に 1 ケース 1 行で書かれる。この章のケースは `chapter` が `dma` の行である。

# 1 回の転送の大きさと起動のキュー

最初の測定では、32 MiB つまり 33.55 MB の FP32 を読む。1 回の DMA で 1 パーティションに運ぶバイト数を 512 B、2,048 B、8,192 B の 3 通りにし、起動のキューを 1 本と 2 本にした。1 回の DMA が運ぶ量は、パーティション 128 個分なので、それぞれ 64 KiB、256 KiB、1 MiB になる。DMA の回数は、33.55 MB をこの量で割った 512 回、128 回、32 回である。

| 1 パーティションあたり | 1 回の DMA | 回数 | キュー 1 本 | キュー 2 本 |
|---|---|---|---|---|
| 512 B | 64 KiB | 512 | 496.9 µs | 261.8 µs |
| 2,048 B | 256 KiB | 128 | 139.2 µs | 108.9 µs |
| 8,192 B | 1 MiB | 32 | 99.3 µs | 99.3 µs |

![DMA の大きさと起動のキューの数ごとの、HBM から SBUF への帯域の棒グラフ。512 B のブロックでは 1 本で 68 GB/s、2 本で 128 GB/s、8,192 B では 1 本でも 2 本でも 338 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dma-block-queue.png)

図の帯域は 33.55 MB を時間で割った値で、起動の約 16 µs を含んだままである。

## 小さな転送は回数で決まる

512 B のブロックでキューが 1 本のとき、時間は 496.9 µs だった。起動の 16 µs を引いた約 481 µs を 512 回で割ると、DMA 1 回あたり約 0.94 µs になる。1 回の DMA が運ぶ 64 KiB は、後で求める約 405 GB/s の帯域なら約 0.16 µs で運べる量なので、0.94 µs のほとんどは、転送の量ではなく 1 回ごとの固定の時間である。文書にある DGE の約 600 ns は、この固定の時間の一部と考えられる。

キューを 2 本にすると、時間は 261.8 µs になり、約半分に縮んだ。起動を引いて 512 回で割ると約 0.48 µs で、1 本のときのちょうど半分である。NeuronCore-v3 には DGE が 2 個あるので、2 本のキューから交互に起動すると、記述子を作る仕事が 2 つの DGE に分かれて並んで進む、と読める。

## 大きな転送は帯域で決まる

8,192 B のブロックでは、キューの数によらず 99.3 µs だった。起動を引いた約 83 µs を 32 回で割ると、DMA 1 回あたり約 2.6 µs である。1 回が 1 MiB なので、帯域は $1{,}048{,}576 \div 2.6\,\mu\text{s} \approx 403$ GB/s になる。固定の時間の 0.94 µs より転送の時間の方がずっと長いので、固定の時間はその陰に隠れ、キューを増やしても縮まない。

この約 405 GB/s が、1 つの物理コアから見た HBM から SBUF への帯域の上限の目安である。もっと長く読む測定でも同じ値になる。256 MiB を 1 つの物理コアで読むと 659.7 µs で、起動を含めて $268.4\,\text{MB} \div 659.7\,\mu\text{s} \approx 407$ GB/s だった。論理コアの 2 つの物理コアで半分ずつ読むと 403.2 µs で、約 666 GB/s になる。コアを増やしたときの帯域は、コアを増やす章で扱う。

## 2 つの時間のどちらが長いか

ここまでの 2 つの読み方をまとめると、DMA の時間は次の簡単なモデルで書ける。$n$ は DMA の回数、$S$ は 1 回の DMA のバイト数、$c$ は 1 回ごとの固定の時間、$q$ は起動のキューの数、$BW$ は帯域、$L$ はカーネルの起動の時間である。

$$
T \approx L + n \times \max\left(\frac{c}{q},\ \frac{S}{BW}\right)
$$

固定の時間は、キューの本数だけ並んで進むので $c/q$ になる。転送そのものは帯域を分け合うので、キューを増やしても $S/BW$ は縮まない。1 回ごとに長い方が律速し、それが $n$ 回続く、という形である。roofline の $T \ge \max(F/P, B/BW)$ と同じ形で、演算の項の代わりに固定の時間の項が入っている。

$L = 16$ µs、$c = 0.95$ µs、$BW = 405$ GB/s を入れて、6 つのケースと比べる。

| ケース | $c/q$ | $S/BW$ | モデル | 実測 |
|---|---|---|---|---|
| 512 B、キュー 1 本 | 0.95 µs | 0.16 µs | 502 µs | 496.9 µs |
| 512 B、キュー 2 本 | 0.48 µs | 0.16 µs | 259 µs | 261.8 µs |
| 2,048 B、キュー 1 本 | 0.95 µs | 0.65 µs | 138 µs | 139.2 µs |
| 2,048 B、キュー 2 本 | 0.48 µs | 0.65 µs | 99 µs | 108.9 µs |
| 8,192 B、キュー 1 本 | 0.95 µs | 2.59 µs | 99 µs | 99.3 µs |
| 8,192 B、キュー 2 本 | 0.48 µs | 2.59 µs | 99 µs | 99.3 µs |

6 つのうち 5 つは 2% 以内で当たる。外れたのは 2,048 B でキューが 2 本のときで、モデルの 99 µs に対して実測は 108.9 µs だった。このケースでは、固定の時間の 0.48 µs と転送の 0.65 µs が近い。2 つが近いと、片方がもう片方の陰にきれいに隠れず、少しずつはみ出す。roofline の等号は、律速する側が休まず動き、もう一方がその陰に収まるときにしか成り立たない、という第 3 章の注意がそのまま現れている。

このモデルから、DMA を書くときの決まりが 2 つ出てくる。1 つ目は、1 回の DMA を大きくすることである。$S/BW$ が $c/q$ より十分に大きくなれば、固定の時間は見えなくなる。帯域 405 GB/s と固定の時間 0.95 µs なら、境目は $0.95\,\mu\text{s} \times 405\,\text{GB/s} \approx 385$ KB で、128 パーティションに分けると 1 パーティションあたり約 3 KB である。文書の勧める 4 KiB 以上と合う。2 つ目は、小さな DMA を避けられないときは、起動のキューを 2 本に分けることである。固定の時間が半分になる。

# 使うパーティションの数

次の測定では、1 回の DMA で何個のパーティションに書くかを変えた。読む量は 16 MiB つまり 16.78 MB で、1 パーティションあたりは 1 回 8 KiB に固定し、パーティションの数を 4、16、32、64、128 にした。起動のキューは 2 本である。

```python
def stream_shape(a, parts=128, cols=2048, strided=False):
    n = a.shape[0] if not strided else a.shape[1] // cols
    ring = nl.ndarray((parts, 8, cols), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((parts, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for i in range(n):
        src = a[:, i * cols:(i + 1) * cols] if strided else a[i]
        nisa.dma_copy(dst=ring[:, i % 8, :], src=src, dge_mode=nisa.dge_mode.hwdge, engine=nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=ring[:, i % 8, 0:1], op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((parts, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc)
    return out
```

[kernels/basics.py の stream_shape](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/basics.py#L110-L128)

`stream` との違いは、リングと足し込み先の最初の次元が 128 ではなく `parts` になっていることである。SBUF の配列の最初の次元はパーティションの次元なので、`parts=4` なら DMA は 128 個のうち 4 個のパーティションにしか書かない。`strided` の引数は次の節で使う。

| パーティション | 1 回の DMA | 回数 | 時間 | 帯域 |
|---|---|---|---|---|
| 4 | 32 KiB | 512 | 639.3 µs | 26 GB/s |
| 16 | 128 KiB | 128 | 169.7 µs | 99 GB/s |
| 32 | 256 KiB | 64 | 98.3 µs | 171 GB/s |
| 64 | 512 KiB | 32 | 101.8 µs | 165 GB/s |
| 128 | 1 MiB | 16 | 59.1 µs | 284 GB/s |

![1 回の DMA で書くパーティションの数ごとの帯域。4 個で 26 GB/s、128 個で 284 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dma-partitions.png)

同じ 16.78 MB を運ぶのに、128 個のパーティションを使うと 59.1 µs、4 個だけだと 639.3 µs で、約 11 倍の差になった。

起動を引いて回数で割ると、DMA 1 回あたりの時間が見えてくる。4 個、16 個、32 個のパーティションでは、1 回あたり約 1.2 µs、1.2 µs、1.3 µs で、運ぶ量が 32 KiB から 256 KiB へ 8 倍になってもほとんど変わらない。この範囲では、時間はほぼ DMA の回数で決まる。1 回あたりの 1.2 µs は、前の節のキュー 2 本の 0.48 µs より長く、パーティションが少ない DMA には別の制約がかかっていることを示す。

64 個と 128 個のパーティションでは、1 回あたりがどちらも約 2.7 µs で、1 回に運ぶ量は 512 KiB と 1 MiB で 2 倍違う。1 回の時間が同じで運ぶ量が倍になるので、帯域も約 2 倍になった。DMA の部品は、パーティションをいくつかずつ受け持って並んで動くので、書くパーティションが多いほど多くの部品が働く、と考えるとこの結果と合う。

ただし、32 個と 64 個の間では帯域が伸びなかった。この理由は、この測り方では確かめられていない。DMA の部品とパーティションの対応は公開の文書に詳しく書かれていないので、この本では「128 個のパーティションを全部使うと最も速く、少なくすると大きく遅くなる」という測定の事実だけを使う。文書の勧める「パーティションの次元は理想的には 128」と同じ結論である。

この結果は、データの形を決めるときに効いてくる。例えば、トークン 1 個の行列をトークンの次元をパーティションに置いて読むと、パーティションは 1 個しか使われない。同じデータでも、隠れ次元をパーティションに置けば 128 個を使える。どの次元をパーティションに置くかは、レイアウトの章で詳しく扱う。

# HBM の側の並び方

最後の測定では、HBM の側でデータが続いて並んでいるかどうかを変えた。読む量は同じ 16 MiB で、パーティション 128 個に、1 パーティションあたり 512 列、つまり 2 KiB ずつを 1 回の DMA で運ぶ。

`strided=False` のとき、`a` は $[n, 128, 512]$ の形で、1 回の DMA が読む $[128, 512]$ は HBM の上で 256 KiB の続いた領域になる。`strided=True` のとき、`a` は $[128, n \times 512]$ の形で、1 回の DMA は各行から 512 列ずつを切り出す。HBM の上では、2 KiB の続いた領域が 128 個、行の長さだけ離れて並ぶ。このように間をあけて並ぶ読み方を、ストライドのある読み方と呼ぶ。

| 並び方 | 時間 |
|---|---|
| 256 KiB が続いて並ぶ | 65.0 µs |
| 2 KiB が 128 個、離れて並ぶ | 65.9 µs |

差は 0.9 µs で、約 1.4% だった。1 つ 1 つの続いた領域が 2 KiB あれば、離れて並んでいても DMA はほぼ同じ速さで読める。DMA は 1 パーティション分ずつ別々の領域を読むので、パーティションごとの領域が HBM の上で隣り合っているかどうかは、2 KiB の大きさでは効かなかった。

<!-- NEED-CASE: stream_shape with strided=True at cols=256 (1 KiB runs) and cols=64 (256 B runs), same 16 MiB, to find where strided reads start to cost more than contiguous ones. -->

続いた領域がもっと小さいときにどうなるかは、この本ではまだ測っていない。1 回の DMA の中の小さな領域が増えるほど、記述子の数が増えて遅くなると予想されるが、これは予想である。

# 記述子を作る方式による違い

ここまでの測定は、すべて `hwdge` で起動した。同じ DMA を `swdge` で起動した場合や、行の番号の表を使って飛び飛びの行を集める間接の DMA の場合も、別のカーネルで測った。この測定は、論理コア 1 個つまり物理コア 2 個で、命令 1 回あたりの大きさを変えて行った。

| 方式 | 命令 1 回あたりの固定の時間 |
|---|---|
| `hwdge` | 約 0.9 µs |
| `swdge` | 約 0.8 µs |
| 間接の DMA | 約 1.6 µs |

固定の時間は、`hwdge` と `swdge` でほぼ同じだった。`swdge` は GpSimd が記述子を作る方式で、`hwdge` が使えない複雑な転送、例えば行の番号を実行時に決める間接の DMA で必要になる。間接の DMA は、1 回ごとの固定の時間が約 2 倍になる。

命令 1 回で運ぶ量を増やしていくと、論理コア 1 個の帯域は、1 回 512 KiB 以上で 585〜633 GB/s に達して頭打ちになった。前の節の 1 つの物理コアの約 405 GB/s と、論理コアの約 666 GB/s の間の値で、測り方の違いを考えると矛盾しない。

飛び飛びの行を集める DMA は、Mixture of Experts の疎な重みを読むときに重要になる。64 KiB のページを集める読み方では帯域が 80.6 GB/s まで落ち、512 B の行を 16 行ずつ 1 回の命令にまとめると 460 GB/s まで戻った。この話は、疎な行の読み出しの章で改めて扱う。

# DMA を書くときの決まり

この章の測定から、DMA を書くときの決まりを 4 つにまとめる。

1 つ目は、1 回の DMA を大きくすることである。1 パーティションあたり 4 KiB 以上、128 パーティションで 512 KiB 以上を目安にすると、1 回ごとの約 0.9 µs の固定の時間が転送の時間に隠れる。

2 つ目は、128 個のパーティションを使い切ることである。4 個しか使わないと、同じ量を運ぶのに約 11 倍の時間がかかった。

3 つ目は、小さな DMA を避けられないときに、起動のキューを Sync と ScalarE の 2 本に分けることである。固定の時間が約半分になる。ただし ScalarE のキューから起動すると、DMA の起動が ScalarE の計算の命令と同じ列に並ぶので、ScalarE が忙しいカーネルでは起動が遅れることがある。この待ちは、Expert の章で実際に見る。

4 つ目は、DMA の時間を $L + n \times \max(c/q, S/BW)$ で見積もってから書くことである。このモデルは 6 つのケースのうち 5 つで 2% 以内に当たった。外れたのは、固定の時間と転送の時間が近いときだった。

# まとめ

DMA の時間は、命令 1 回ごとの約 0.9 µs の固定の時間と、運ぶバイト数を約 405 GB/s で割った時間の、長い方で決まる。1 回の DMA を大きくし、128 個のパーティションを使い切れば、1 つの物理コアから HBM をほぼ帯域いっぱいに読める。次の章では、運んだデータを TensorE で掛け合わせる。
