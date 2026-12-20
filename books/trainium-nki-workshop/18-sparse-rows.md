---
title: "使う行だけを読む indirect DMA と DGE の使い分け"
---

# はじめに

前の章の expert は、重みを全部読む時間で決まっていた。重みのうち実際に使う行が一部だけと分かっているなら、残りの行を読まなければ時間は縮む。たとえば ReLU² の expert では、ReLU が負の値をすべて 0 にするので、中間の値 $h$ の多くの列が 0 になる。$h$ の列 $i$ が 0 なら、down の重み $W_\text{down}$ の行 $i$ は出力に何も足さないので、読まなくてよい。

ただし、読む行がどれかは入力を見るまで分からない。行の番号が実行時のデータになるので、DMA のアドレスをコンパイルのときに決められない。この章では、実行時の行の番号で HBM の任意の行を読む indirect DMA を NKI のコードで見る。そのうえで、DMA の記述子を作る仕組みである DGE の種類、1 命令の大きさ、使う行をまとめて読むか分けて読むかで時間がどう変わるかを、trn2 の測定で確かめる。読み終えると、疎な行を読むカーネルで何を 1 命令にまとめ、何をまとめずに残すかを決められるようになる。

# 行の番号をデータとして受け取る

最も小さい例として、$[4096, 1024]$ の表から、128 個の行の番号で指定した 128 行を読み出すカーネルを見る。行の番号は int32 の $[128, 1]$ の入力で、partition $p$ に $p$ 番目に読む行の番号が入っている。

```python
def gather_rows(table, idx):
    """out[128, D] = table[idx[p], :] for every partition p: one indirect DMA reads 128 rows from anywhere.

    The row numbers are data (idx is an int32 [128, 1] input), so the addresses are known only at run time;
    the software DGE builds the descriptors on the device.
    """
    R, D = table.shape
    ix = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=idx)
    t = nl.ndarray((P, D), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=table.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=ix, indirect_dim=0),
                  dge_mode=nisa.dge_mode.swdge)
    out = nl.ndarray((P, D), dtype=table.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=t)
    return out
```

[行を集めるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L68-L82)は 3 回の DMA でできている。1 回目は行の番号を SBUF の `ix` に読む。2 回目が本題で、表を `table.ap(...)` という access pattern で読む。

access pattern は、HBM のどの番地をどの順に読むかを書く記法である。`pattern=[[D, P], [1, D]]` は 2 段の繰り返しで、外側は「$D$ 要素ずつ進みながら $P = 128$ 回」、内側は「1 要素ずつ進みながら $D$ 回」を意味する。これだけなら表の先頭から 128 行を順に読むことになる。`vector_offset=ix` と `indirect_dim=0` を足すと、外側の 0 番目の繰り返しの位置が、決まった間隔ではなく `ix` の値で置き換わる。partition $p$ は表の `ix[p]` 行目を読むことになり、1 回の DMA で表のばらばらな 128 行が SBUF の 128 個の partition にそろう。

`dge_mode=nisa.dge_mode.swdge` は、この DMA の記述子をデバイスの上でソフトウェアが作るという指定である。番号が実行時のデータなので、記述子もデータを見てから作るしかない。3 回目の DMA は結果を HBM に書き戻すだけである。

trn2.48xlarge の物理コア 1 個で測ると、このケースは 19.1 µs で、出力は NumPy の `table[idx[:, 0]]` と一致した。1 回の起動の固定の費用が約 16 µs なので、128 行 × 1024 列の BF16、つまり 256 KiB を集める仕事そのものは数 µs である。

# DGE は記述子を作る仕組み

DMA の命令は、データを運ぶ前に、どの番地からどの番地へ何バイトを運ぶかという記述子を作る。この記述子を作る仕組みを Descriptor Generation Engine を略して DGE と呼ぶ。NKI の `dma_copy` では、`dge_mode` で次の 2 つを選べる。

| `dge_mode` | 記述子を作るもの | 向いている場面 |
|---|---|---|
| `hwdge` | ハードウェアの DGE。`engine=` で、どのエンジンの命令の列から DMA を起動するかを選べる | アドレスがコンパイルのときに決まる、大きな連続の転送 |
| `swdge` | デバイスの上のソフトウェア | indirect DMA のように、アドレスが実行時のデータで決まる転送 |

NKI 0.7 では、`engine=` で起動するエンジンを選ぶには `dge_mode=hwdge` を一緒に指定する必要があり、`vector_offset` を使う indirect DMA は `swdge` で動く。どちらにするかは性能だけでなく、書けるかどうかで決まる。

# 1 命令の大きさで帯域が決まる

DGE の違いより大きく効くのは、1 回の DMA の命令が運ぶバイト数である。論理コア 1 個で、64 MiB を HBM から SBUF へ読む時間を、1 命令の大きさと DGE を変えて測った。

![DMA の 1 命令の大きさごとの帯域。8 KiB では 10〜35 GB/s、128 KiB で 160〜433 GB/s、512 KiB 以上では 4 つの方式がどれも 585〜633 GB/s にそろう](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch18-dge-size.png)

<!-- NEED-CASE: DGE size sweep (hwdge with 1 and 2 trigger queues, swdge, indirect gather; 8 KiB to 1 MiB per instruction; 64 MiB total; one logical core) is not in workshop.py yet. The numbers here come from the earlier primitives.py run (agg14.json). -->

図から読み取れることは 3 つある。

1 つ目に、512 KiB 以上の命令では、どの方式でも論理コア 1 個あたり 585〜633 GB/s にそろう。命令が大きければ、記述子を作る仕組みの違いは帯域に出ない。

2 つ目に、命令が小さくなると帯域は命令の数に比例して落ちる。8 KiB から 64 KiB の範囲では、どの方式も命令の大きさを半分にすると時間がほぼ 2 倍になる。この範囲では時間は運ぶバイト数ではなく命令の数で決まり、1 命令あたりの固定の費用は、ハードウェアの DGE で約 0.9 µs、ソフトウェアの DGE で約 0.8 µs、indirect の gather で約 1.6 µs だった。

3 つ目に、indirect の gather は同じ大きさの命令でいつも最も遅い。64 KiB の命令で 80.6 GB/s で、HBM から 1 チップに 4 個ある論理コアで均等に分けた帯域の約 725 GB/s に対して 11% しか出ない。アドレスを 1 行ずつデータから引くぶん、命令あたりの固定の費用が倍近くになるからである。

この測定から言える設計の原則は単純である。indirect DMA を使うときも、1 命令で運ぶバイト数をできるだけ大きくする。行を 1 本ずつ読むと、1 行が 1 KiB や 2 KiB の命令になり、命令ごとの固定の費用だけで時間が埋まる。

# 小さな行をまとめて 1 命令にする

1 命令を大きくするには、ばらばらな行を 1 回の indirect DMA でまとめて集めればよい。`gather_rows` はまさにその形で、128 行を 1 命令で集めている。1 つの partition に 2 行以上を集めたいときは、`vector_offset` を 2 次元にして、1 命令で $128 \times M$ 行を読ませることもできる。NKI 0.7 で試した範囲では、この 2 次元の `vector_offset` は、読み元の access pattern が `[[S, P*M], [1, S]]` の形で、読み元と書き先がどちらも連続しているときだけ動いた。

まとめる効果は大きい。512 B の行を 1 行ずつ読むと命令の固定の費用だけで帯域が出ないが、16 行をまとめて 1 命令にすると、論理コア 1 個で 460 GB/s まで出た。

<!-- NEED-CASE: batched 2D vector_offset gather (16 rows of 512 B per partition per instruction) vs one row per instruction, one logical core. Numbers above come from try_batch.py. -->

# どの行が生きているかを数える

使う行だけを読むには、まずどの行を使うかを数える必要がある。ReLU² の expert なら、$h$ の列のうち 0 でない列の番号の一覧を作ればよい。NKI には、0 でない要素の位置と個数を返す `nonzero_with_count` がある。この命令は GpSimd という汎用のエンジンで動き、NKI 0.7 で試した範囲では partition 0、16、32、…、112 の 8 個だけを処理した。2048 要素の 1 行に対して 1 回 13.9 µs かかった。

13.9 µs は、前の章の expert 全体の 240 µs に比べると小さくない。読む行を減らして節約できる時間より、数える時間の方が大きければ意味がない。使う行の一覧は、できれば前の層の計算のついでに作るか、モデルの側で決まった形にしておく方がよい。

<!-- NEED-CASE: nonzero_with_count on F = 512 / 2048 / 8192 elements (per-call cost 3.6 / 13.9 / 55.2 µs) is not in workshop.py yet; numbers come from primitives.py PRIM=nzc (agg17.json). -->

# down の重みの使う行だけを読む

ここまでの部品を、expert の down の射影に当てはめる。down の重み $W_\text{down}$ は $[I, H] = [2048, 4096]$ で、128 行ずつの塊に分けると 16 個の塊になる。そのうち使う塊の数を 1 から 16 まで変え、3 通りの読み方を論理コア 1 個、1 トークンで比べた。

| 読み方 | NKI の書き方 | 塊 1 個あたりの増え方 |
|---|---|---|
| 連続した塊を読む | 使う塊を先頭から並べ直してある前提で、塊ごとに普通の DMA | 約 5.0 µs |
| 塊ごとに indirect gather | 塊ごとに 128 行の番号を `iota` で作り、塊ごとに 1 回の indirect DMA | 約 7.1 µs |
| 塊をまとめて 1 回の gather | 1 つの出力の範囲について、使う行を全部 1 回の indirect DMA で読む | 約 8.9 µs |

![down の重みのうち読む塊の数と時間。連続した塊は 74.7 µs から 149.9 µs、塊ごとの indirect gather は 80.5 µs から 186.6 µs、まとめて 1 回の gather は 89.3 µs から 222.1 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch18-live-blocks.png)

<!-- NEED-CASE: expert down-row sweep (live 128-row blocks 1..16 of w_down; contiguous / one indirect gather per block / one batched gather per output slice; T=1 and 128) is not in workshop.py yet. Numbers come from the earlier expert_variants.py run (agg11 / agg13 / agg16, neuron-explorer, one logical core). -->

連続した塊を読む形は、塊 1 個あたり約 5.0 µs で時間が増える。16 個全部を読むと 149.9 µs、1 個だけなら 74.7 µs で、読む行を減らした分がそのまま時間に出る。これは重みの行を、よく使われる順に並べ直してから保存しておける場合の上限である。

塊ごとに indirect gather で読む形は、塊 1 個あたり約 7.1 µs と固定の約 6 µs かかる。行が HBM のどこに散らばっていても読めるかわりに、連続した塊より塊あたり約 4 割高い。前の節の測定どおり、indirect の命令は同じ大きさでも固定の費用が大きいからである。

意外なのは 3 つ目で、使う行を全部 1 回の gather にまとめると、塊ごとの gather より遅くなった。16 個の塊で 222.1 µs と、塊ごとの 186.6 µs より 35 µs 長い。1 命令を大きくすれば速くなるという前の節の原則と、逆の結果である。

理由は、読み込みと行列積の重なりにある。塊ごとに gather する形では、塊 $k$ を読む DMA が終わるとすぐに塊 $k$ の行列積を始められ、そのあいだに塊 $k+1$ の DMA が進む。全部を 1 回の gather にまとめると、最後の行が届くまでどの行列積も始められない。DMA の命令を減らして節約した時間より、TensorE が DMA を待って止まっている時間の方が長くなった。

この結果は、ここまでの章の 2 つの原則がぶつかる例になっている。1 命令は大きい方がよい、という DMA の原則と、次の計算が始められる単位で読み込みを区切る、というパイプラインの原則である。疎な行の読み出しでは、1 命令を帯域が飽和する 512 KiB 程度まで大きくしつつ、次の行列積が始められる単位より粗くは区切らない、という中間を探すことになる。

# まとめ

実行時に決まる行を読むには、`vector_offset` を付けた access pattern と `swdge` の indirect DMA を使う。1 命令が 512 KiB 以上なら DGE の違いは帯域に出ず、それより小さいと命令の数で時間が決まる。down の重みの使う行だけを読む例では、塊ごとの gather が連続した塊の約 1.4 倍で、使う行を 1 回の gather にまとめると読み込みと行列積の重なりを失って、かえって遅くなった。
