---
title: "使う行だけを読む indirect DMA と DMA の命令の大きさ"
---

# はじめに

前の章の expert の時間は、重みを全部読む時間で決まっていた。重みのうち実際に使う行が一部だけと分かっているなら、残りの行を読まなければ時間は縮む。たとえば ReLU² の expert では、ReLU が負の値をすべて 0 にするので、中間の値 $h$ に 0 の要素ができる。$h$ は行がトークン、列が中間の次元の $[T, I]$ で、出力は $h\,W_\text{down}$ である。この積で $h$ の列 $i$ に掛かるのは、down の重み $W_\text{down}$ の行 $i$ だけである。$h$ の列 $i$ がすべてのトークンで 0 なら、$W_\text{down}$ の行 $i$ は出力に何も足さないので、読まなくてよい。

ただし、どの行を読むかは入力を見るまで分からないことが多い。行の番号が実行時のデータになると、DMA のアドレスをコンパイルのときに決められない。この章では、実行時の行の番号で HBM の任意の行を読む indirect DMA を NKI のコードで見る。そのうえで、trn2 の測定で 4 つのことを確かめる。1 つ目は、1 回の DMA の命令が運ぶバイト数で帯域がどう変わるかである。2 つ目は、使う行の塊だけを読むと時間がどれだけ減るかである。3 つ目は、小さな行をまとめて 1 命令で集めるとどうなるかである。4 つ目は、0 でない要素を数える命令にどれだけかかるかである。読み終えると、使う行だけを読むカーネルで、何を 1 命令にまとめ、どこに費用がかかるかを見積もれるようになる。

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

[行を集めるカーネル](https://github.com/https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-workshop/kernels/models.py#L68-L82)は 3 回の DMA でできている。1 回目は行の番号を SBUF の `ix` に読む。2 回目が本題で、表を `table.ap(...)` という access pattern で読む。

access pattern は、HBM のどの番地をどの順に読むかを書く記法である。表の列の数を $D$ とすると、`pattern=[[D, P], [1, D]]` は 2 段の繰り返しで、外側は「$D$ 要素ずつ進みながら $P = 128$ 回」、内側は「1 要素ずつ進みながら $D$ 回」を意味する。これだけなら表の先頭から 128 行を順に読むことになる。`vector_offset=ix` と `indirect_dim=0` を足すと、0 番目の次元である外側の繰り返しの位置が、決まった間隔ではなく `ix` の値で決まる。partition $p$ は表の `ix[p]` 行目を読むことになり、1 回の DMA で表のばらばらな 128 行が SBUF の 128 個の partition にそろう。3 回目の DMA は結果を HBM に書き戻すだけである。

この章の時間は、特に断らない限り、us-east-2 の trn2.48xlarge の物理コア 1 個で、この book が固定したイメージと nrtpy 2.36.47 を使い、デバイスの時計で測った 20 回の平均である。この章では、$[128, 512]$ の FP32 のタイル 1 個、つまり 256 KiB を HBM から SBUF に読んで HBM に書き戻すだけのカーネルの 15.9 µs を、1 回の起動の固定の費用として約 16 µs と置く。この値は 256 KiB の読み込みと書き戻しを 1 回ずつ含むので、起動の費用そのものの上限である。そのため、16 µs を引いて出す帯域は実際よりやや高めに、1 命令あたりの時間はやや短めに出る。このケースは 19.1 µs で、出力は NumPy の `table[idx[:, 0]]` と一致した。同じ 256 KiB を indirect ではない DMA で読んで書き戻すコピーのカーネルの 15.9 µs と比べると、$19.1 - 15.9 = 3.2$ µs 長い。この差は、行の番号の読み込みと、$128 \times 1024 \times 2$ バイトつまり 256 KiB の BF16 の収集を indirect DMA にしたことを合わせたもので、内訳は測っていない。

# 記述子を作る仕組みを選ぶ

`gather_rows` の 2 回目の DMA には `dge_mode=nisa.dge_mode.swdge` が付いていた。これは、DMA の記述子を作る仕組みの指定である。DMA の命令は、データを運ぶ前に、どの番地からどの番地へ何バイトを運ぶかという記述子を作る。この記述子を作る仕組みを Descriptor Generation Engine を略して DGE と呼ぶ。この book のカーネルが `dma_copy` の `dge_mode` に指定するのは、次の 2 つである。`gather_rows` の 1 回目と 3 回目のように `dge_mode` を書かない DMA もあり、その場合の記述子の作られ方はこの章では確かめていない。

| `dge_mode` | 記述子を作るもの | この book のカーネルでの使いどころ |
|---|---|---|
| `hwdge` | ハードウェアの DGE。`engine=` で、どのエンジンの命令の列から DMA を起動するかを選べる | アドレスがコンパイルのときに決まる転送 |
| `swdge` | デバイスの上のソフトウェア | indirect DMA のように、アドレスが実行時のデータで決まる転送 |

indirect DMA は、読む番地が実行時にしか分からない。そのため `gather_rows` は、デバイスの上のソフトウェアが記述子を作る `swdge` を指定している。この book のカーネルは、`engine=` で起動するエンジンを選ぶ DMA に `dge_mode=hwdge` を指定し、`vector_offset` を使う indirect DMA に `swdge` を指定している。

`hwdge` の DMA は、`engine=` で選んだエンジンの命令の列から起動される。この章では、DMA を起動する命令の列を起動の列と呼ぶ。

# 1 命令の大きさで帯域が決まる

使う行だけを読むときにまず効くのは、1 回の DMA の命令が運ぶバイト数である。1 行ずつ別の命令で読むと、1 命令が数 KiB になるからである。DMA の章の `stream` のカーネルで、32 MiB を HBM から SBUF へ読む時間を、1 命令の大きさだけを変えて測った。1 命令は 128 個の partition のそれぞれに `block_bytes` バイトを運ぶので、1 命令のバイト数は $128 \times$ `block_bytes` である。`block_bytes` が 512 なら $128 \times 512$ バイトで 64 KiB になる。起動の列は 2 本を交互に使う。

```python
    for blk in (1024, 4096, 16384):  # bytes per partition per DMA: 128 KiB, 512 KiB and 2 MiB per instruction
        n = (32 << 20) // (128 * blk)
        add(f"stream_b{blk}_q2", "dma", b.stream, lambda n=n, blk=blk: dict(a=f32(n, 128 * blk // 4)),
            lambda a, blk=blk: a.reshape(a.shape[0], 128, blk // 4)[:, :, 0:1].sum(0), tol=1e-4, block_bytes=blk, queues=2)
```

[命令の大きさを変えるケース](https://github.com/https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-workshop/workshop.py#L171-L174)は、DMA の章のケースに 128 KiB、512 KiB、2 MiB の 3 点を足したものである。ケースの名前は、`stream_b` の後ろが `block_bytes`、`q` の後ろが起動の列の本数である。物理コア 1 個で、起動の列を 2 本にした結果を並べると次のとおりである。帯域は、32 MiB つまり約 33.6 MB を、起動の固定の費用の約 16 µs を除いた時間で割って出した。たとえば 64 KiB の行は、33.6 MB を $261.8 - 16 = 245.8$ µs で割って約 137 GB/s である。GB は $10^9$ バイトである。

| `block_bytes` | 1 命令のバイト数 | 命令の数 | 時間 | 帯域 |
|---|---|---|---|---|
| 512 | 64 KiB | 512 | 261.8 µs | 約 137 GB/s |
| 1024 | 128 KiB | 256 | 155.3 µs | 約 241 GB/s |
| 2048 | 256 KiB | 128 | 108.9 µs | 約 361 GB/s |
| 4096 | 512 KiB | 64 | 102.9 µs | 約 386 GB/s |
| 8192 | 1 MiB | 32 | 99.3 µs | 約 403 GB/s |
| 16384 | 2 MiB | 16 | 98.2 µs | 約 408 GB/s |

![DMA の 1 命令の大きさごとの帯域。起動の列 2 本では 64 KiB で約 137 GB/s、256 KiB で約 361 GB/s、1 MiB 以上で約 403〜408 GB/s にそろう。起動の列 1 本では 64 KiB で約 70 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch18-dge-size.png)

表から読み取れることは 2 つある。1 つ目に、1 命令が 512 KiB 以上になると、帯域は約 386〜408 GB/s になり、この book の測定で物理コア 1 個が HBM から読んだ帯域の約 400 GB/s に近づく。この約 400 GB/s は、256 MiB を 659.7 µs で読んだ測定の値で、16 µs を引かずに割ると約 407 GB/s、表と同じく 16 µs を引いて割ると約 417 GB/s である。どちらも測定で出た値であり、ハードウェアの上限そのものではない。1 命令が 512 KiB から 2 MiB のこの範囲では、命令の数を 64 個から 16 個に減らしても、時間は 102.9 µs から 98.2 µs までしか変わらない。

2 つ目に、命令が小さくなると時間は命令の数で決まる。64 KiB の 512 命令では、起動の固定の費用を除いた約 246 µs を 512 で割ると、1 命令あたり約 0.48 µs になる。起動の列を 1 本にした `stream_b512_q1` は 496.9 µs だった。同じ計算で、帯域は約 70 GB/s、1 命令あたりは約 0.94 µs になり、起動の列 2 本のときの約 0.48 µs のほぼ 2 倍である。この 1 命令あたりの時間は、固定の費用だけではない。64 KiB を約 400 GB/s で運ぶ約 0.16 µs と、`stream` が DMA のたびに出す VectorE の加算 1 命令の時間を含む。運ぶ時間を引いた約 0.8 µs が、起動の列 1 本のときに運ぶバイト数によらずかかる命令ごとの時間で、DMA の固定の費用と VectorE の加算を合わせた値である。起動の列を 2 本にすると、1 命令あたりの時間は約半分になった。2 本の列が命令ごとの費用を並行して払っていると読めるが、VectorE の加算の時間を分けて測っていないので、約 0.48 µs のうち DMA の分がどれだけかは、この測定からは分からない。

この測定は `hwdge` の連続した転送だけのものである。この範囲では、1 命令で運ぶバイト数を 512 KiB 程度まで大きくすると時間が縮み、それ以上に大きくしても帯域は約 400 GB/s から増えなかった。このカーネルは DMA と VectorE の加算だけなので、matmul と重ねたときにどの大きさがよいかは、この測定からは言えない。次の節からは、1 命令を大きくする形を indirect DMA で測る。

# 使う塊だけを読む

ここまでの部品を、重みのうち使う行だけを読む形に当てはめる。$[2048, 4096]$ の BF16 の重みを、down の重みに見立てる。128 行ずつに分けると 16 個の塊になり、1 個の塊は $128 \times 4096 \times 2$ バイト、つまり 1 MiB である。このうち 1 つおきの塊だけを使うとして、使う塊の数を 2、4、8 個に変え、2 通りの読み方を比べる。

```python
    for j in range(L):
        if mode == "contiguous":
            blk = 2 * j
            nisa.dma_copy(dst=ring[:, j % 4, :], src=w[blk * P:(blk + 1) * P, :], dge_mode=nisa.dge_mode.hwdge,
                          engine=nisa.engine.sync if j % 2 == 0 else nisa.engine.scalar)
        else:
            nisa.dma_copy(dst=ring[:, j % 4, :], src=w.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=ix[:, j:j + 1],
                                                          indirect_dim=0), dge_mode=nisa.dge_mode.swdge)
        nisa.tensor_copy(dst=c, src=ring[:, j % 4, 0:1], engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=c, op=nl.add, engine=nisa.engine.vector)
```

[使う塊だけを読むカーネル](https://github.com/https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-workshop/kernels/extras.py#L162-L171)の `contiguous` は、$j$ 番目に読む塊の番号 $2j$ がコンパイルのときに決まっている場合である。塊ごとに、indirect ではない普通の DMA 1 回で連続した 128 行を読み、2 本の起動の列に交互に載せる。`indirect` は、塊の 128 行の番号を入力の `idx` の $j$ 列目から実行時に受け取る場合で、使う行が実行時に決まるときの形にあたる。`gather_rows` と同じ access pattern に、`vector_offset=ix[:, j:j + 1]` で $j$ 番目の塊の 128 行の番号を渡す。`workshop.py` は `idx` に `contiguous` と同じ 1 つおきの塊の行の番号を入れるので、2 通りは同じ行を読む。どちらも、読んだ塊の最初の列を VectorE で `acc` に足し、塊が本当に届いたことを NumPy の答えと比べて確かめる。読んだ塊を置く SBUF の場所 `ring` は 4 個を順に使い回す。

| 使う塊 | 読むバイト数 | `contiguous` | `indirect` |
|---|---|---|---|
| 2 | 2 MiB | 24.5 µs | 28.8 µs |
| 4 | 4 MiB | 29.4 µs | 33.7 µs |
| 8 | 8 MiB | 39.4 µs | 43.6 µs |

![重みの使う塊の数と時間。contiguous は 24.5、29.4、39.4 µs、indirect は 28.8、33.7、43.6 µs で、どちらも塊 1 個あたり約 2.5 µs ずつ増え、indirect はいつも約 4.3 µs 長い](https://raw.githubusercontent.com/littlemex/figures/refs/heads/https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch18-live-blocks.png)

`contiguous` は、塊を 2 個から 8 個に増やすと $39.4 - 24.5 = 14.9$ µs 増える。増えた塊は 6 個なので、塊 1 個あたり $14.9 \div 6 \approx 2.5$ µs である。1 MiB を 2.5 µs で読むので約 420 GB/s になる。増え方から出したこの値は起動の費用の置き方によらず、前の節の 1 MiB の命令の約 403 GB/s や、256 MiB の測定の約 407〜417 GB/s と同じ水準である。塊が 2〜8 個のこの範囲では、読む塊を 1 個減らすごとに時間が約 2.5 µs 減る。

`indirect` も、塊 1 個あたりの増え方は約 2.5 µs で同じだった。1 行が 8 KiB の連続した 128 行を 1 命令で読むこの測定では、行の番号を実行時に受け取っても帯域は落ちなかった。違いは、塊の数によらない約 4.3 µs の上乗せである。行の番号を SBUF に読む DMA は `contiguous` にもあるので、この上乗せは行の番号の読み込みではない。ただし 2 通りは、番地が実行時に決まること、`hwdge` と `swdge`、起動の列を 2 本交互に使うかどうかの 3 点が同時に違うので、4.3 µs がどの違いの費用かは分けられていない。塊の数によらないので、命令ごとではなくカーネルの実行 1 回ごとの費用である。`gather_rows` とコピーのカーネルの差は行の番号の読み込みを含めて 3.2 µs だったので、4.3 µs を indirect DMA の固定の費用としてほかのカーネルにそのまま当てはめることはできない。

つまり、1 行が 8 KiB で 1 命令が 1 MiB のこの測定では、使う行を 128 行ずつの塊にまとめれば、行の番号を実行時に決める費用は行の数に比例せず、約 4.3 µs の固定の上乗せだけだった。

# 小さな行をまとめて 1 命令にする

使う行が塊にまとまらず、ばらばらな 1 行ずつのときはどうなるか。`gather_rows` は 1 命令で partition ごとに 1 行、合わせて 128 行を集めた。1 つの partition に $M$ 行を集めるように広げると、1 命令で $128\,M$ 行を集められる。

```python
    R, S = table.shape
    M = idx.shape[1]
    ix = nl.ndarray((P, M), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=idx)
    t = nl.ndarray((P, M * S), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=table.ap(pattern=[[S, P * M], [1, S]], offset=0, vector_offset=ix, indirect_dim=0),
                  dge_mode=nisa.dge_mode.swdge)
```

[まとめて集めるカーネル](https://github.com/https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-workshop/kernels/extras.py#L185-L191)は、行の番号を $[128, M]$ で受け取り、access pattern の外側の繰り返しを $128\,M$ 回にする。

集めた行の並び方には決まりがあり、出力の partition $p$ に `idx[p, 0]` から `idx[p, M - 1]` の行が並ぶのではない。1 行の要素の数を $S$、集める行の通し番号を $r = 0, 1, \ldots, 128\,M - 1$ とする。$r$ 番目の行は、行の番号を `idx[r % 128, r // 128]` から取り、`out[r // M, (r % M) * S : (r % M + 1) * S]` に入る。たとえば $M = 4$ のとき、$r = 0, 1, 2, 3$ の行は `idx[0, 0]`、`idx[1, 0]`、`idx[2, 0]`、`idx[3, 0]` が指す行で、この 4 行が出力の partition 0 に左から並ぶ。$r = 4, 5, 6, 7$ の行は `idx[4, 0]` から `idx[7, 0]` が指す行で、出力の partition 1 に並ぶ。行の番号は `idx` の partition の向きに先に進み、書き先は 1 つの partition を左から順に埋めてから次の partition に進む。この 2 つの順番が違うので、`workshop.py` の答えは `table[idx.T.reshape(-1)].reshape(128, -1)` と、行の番号を転置してから並べている。この book が固定したイメージでは、`vector_offset` を 2 次元にしたこの形のケースは、$M = 1, 4, 16$ のどれも NumPy の答えと一致した。

$[8192, 512]$ の FP32 の表、つまり 1 行 2 KiB の行で、$M$ を変えて測った。

| $M$ | 1 命令で集める行 | 1 命令のバイト数 | 時間 |
|---|---|---|---|
| 1 | 128 | 256 KiB | 19.1 µs |
| 4 | 512 | 1 MiB | 23.9 µs |
| 16 | 2048 | 4 MiB | 41.2 µs |

時間は、起動の固定の費用、行の番号の読み込み、集める DMA、集めた結果を HBM に書き戻す DMA を合わせたものである。$M$ を 4 から 16 に増やすと、集めるバイト数は 3 MiB つまり約 3.15 MB 増え、時間は $41.2 - 23.9 = 17.3$ µs 増える。増えた時間は 3 MiB を集めて書き戻す時間なので、集める分と書き戻す分を合わせた帯域は、3.15 MB を 17.3 µs で割って約 182 GB/s になる。書き戻しを含む値なので、読むだけの「使う塊だけを読む」の節の約 420 GB/s とそのままは比べられない。集める DMA だけの時間は分けて測っていないので、行ごとに別の番地を読む費用がどれだけあるかは、この測定からは分からない。

一方、命令の数を減らす効果は見積もれる。1 行ずつ別の命令にすると 2 KiB の命令が $128\,M$ 個になり、`hwdge` の測定で見た 1 命令あたり約 0.5〜0.9 µs のような固定の費用を、行ごとに払うことになると見込まれる。1 行ずつ別の命令で集める形は測っていないが、$M = 16$ なら 2048 命令で、1 命令あたり 0.5 µs を当てはめた見積もりでも固定の費用だけで約 1 ms になり、1 命令にまとめたときの 41.2 µs より 1 桁以上長い。行をまとめて 1 命令にすると、命令ごとの固定の費用を $128\,M$ 行で分け合える。

# 使う行を数える

使う行だけを読むには、まずどの行を使うかを調べて、行の番号の一覧を作る必要がある。ReLU² の expert なら、$h$ の列のうち 0 でない列の番号の一覧を作ればよい。NKI には、0 でない要素の位置と個数を書き出す `nonzero_with_count` がある。

```python
    for i in range(reps):
        nisa.nonzero_with_count(dst=d[:, i % 2, :], src=s, index_offset=0, padding_val=-1)
    c = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c, src=d[:, (reps - 1) % 2, F:F + 1], engine=nisa.engine.vector)
```

[数えるカーネル](https://github.com/https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-workshop/kernels/extras.py#L208-L211)は、SBUF に置いた $[128, F]$ の FP32 に `nonzero_with_count` を 16 回当てる。入力は、要素の約 75% を 0 にした乱数である。命令は 0 でない要素の番号を並べ、その後ろの位置 $F$ に個数を書く。最後の 1 回の個数を取り出して NumPy の答えと比べる。この命令は GpSimd という汎用のエンジンで動き、NeuronCore-v3 では partition 0、16、32、…、112 の 8 個だけを処理する。ほかの partition の出力は最初に入れた $-1$ のまま残るので、`workshop.py` の答えも 16 の倍数の partition だけに個数を入れている。

`count_nonzero_f512`、`count_nonzero_f2048`、`count_nonzero_f8192` の 16 回の時間と、そこから起動の固定の費用の約 16 µs を引いて 16 で割った 1 回あたりの時間は次のとおりである。たとえば $F = 512$ では $(45.4 - 16) \div 16 \approx 1.8$ µs である。ここでの 1 回は、$[128, F]$ の入力に命令を 1 回当てることで、処理されるのは 8 個の partition である。

| $F$ | 16 回の時間 | 1 回あたり |
|---|---|---|
| 512 | 45.4 µs | 約 1.8 µs |
| 2048 | 116.0 µs | 約 6.3 µs |
| 8192 | 399.6 µs | 約 24 µs |

1 回の時間は $F$ にほぼ比例し、$F$ で割ると 2.9〜3.6 ns である。$F = 2048$ の約 6.3 µs は、「使う塊だけを読む」の節で 1 MiB の塊 1 個を読む約 2.5 µs で割ると $6.3 \div 2.5 \approx 2.5$ で、塊を約 2.5 個読む時間にあたる。数える時間より、読まずに済む塊の時間の方が大きいときにだけ、数えてから読む意味がある。使う行がコンパイルのときに決まっていれば、数える命令も indirect DMA の上乗せも要らない。

# まとめ

実行時に決まる行を読むには、`vector_offset` を付けた access pattern と `swdge` の indirect DMA を使う。`hwdge` の連続した転送では、1 命令が 512 KiB 以上になると帯域は物理コア 1 個の約 400 GB/s にそろった。64 KiB の命令では 1 命令ごとの固定の費用で時間が決まり、その費用は起動の列 2 本で約 0.5 µs、1 本で約 0.9 µs だった。1 行が 8 KiB の重みを 1 MiB の塊で読む測定では、使う塊だけを読む時間は塊の数に比例して減り、行の番号を実行時に受け取っても約 4.3 µs の固定の上乗せで済んだ。1 行が 2 KiB のばらばらな行は、partition ごとに $M$ 行をまとめると 1 命令で $128\,M$ 行を集められる。`nonzero_with_count` は 2048 列で 1 回約 6.3 µs かかるので、読まずに済む塊の時間と比べて使うかどうかを決める。
