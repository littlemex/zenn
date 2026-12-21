---
title: "実行時に決まる行を読む indirect DMA"
---

# はじめに

第 47 章 で見たとおり、DMA の出し方を直しても重みのバイト数で決まる下限そのものは動かない。下限を下げるには、読む重みを減らすしかない。ReLU² の expert では、ReLU が負の値をすべて 0 にするので、中間の値 $h$ に 0 の要素ができる。$h$ は行がトークン、列が中間の次元の $[T, I]$ で、出力は $h\,W_\text{down}$ である。この積で $h$ の列 $i$ に掛かるのは、down の重み $W_\text{down}$ の行 $i$ だけなので、列 $i$ がすべてのトークンで 0 なら、行 $i$ は出力に何も足さず読まなくてよい。

ただし、どの行を使うかは入力を見るまで分からないことが多い。行の番号が実行時のデータになると、DMA のアドレスをコンパイルのときに決められない。この章では、実行時の行の番号で HBM の任意の行を読む indirect DMA を NKI のコードで見て、1 回の DMA 命令が運ぶバイト数で帯域がどう変わるかを trn2 の実機で確かめる。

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

[行を集めるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L68-L82) は 3 回の DMA でできている。1 回目は行の番号を SBUF の `ix` に読む。2 回目が本題で、表を `table.ap(...)` という access pattern で読む。access pattern は、HBM のどの番地をどの順に読むかを書く記法である。表の列の数を $D$ とすると、`pattern=[[D, P], [1, D]]` は 2 重の繰り返しで、外側は「$D$ 要素ずつ進みながら $P = 128$ 回」、内側は「1 要素ずつ進みながら $D$ 回」を意味する。これだけなら表の先頭から 128 行を順に読むことになるが、`vector_offset=ix` と `indirect_dim=0` を足すと、0 番目の次元である外側の繰り返しの位置が決まった間隔ではなく `ix` の値で決まる。partition $p$ は表の `ix[p]` 行目を読むことになり、1 回の DMA で表のばらばらな 128 行が SBUF の 128 個の partition にそろう。3 回目の DMA は結果を HBM に書き戻すだけである。

この章の時間は、特に断らない限り trn2.48xlarge の物理コア 1 個で、デバイスの時計で測った 20 回の平均である。第 11 章 の `copy_f512` の 15.9 µs を、1 回の起動の固定の費用として約 16 µs と置く。`gather_rows` のケースは 19.1 µs で、出力は NumPy の `table[idx[:, 0]]` と一致した。同じ 256 KiB を indirect ではない DMA で読んで書き戻すだけのコピーのカーネルの 15.9 µs と比べると、$19.1 - 15.9 = 3.2$ µs 長い。この差は、行の番号の読み込みと、256 KiB の BF16 の収集を indirect DMA にしたことを合わせたもので、内訳は測っていない。

# 記述子を作る仕組みを選ぶ

`gather_rows` の 2 回目の DMA には `dge_mode=nisa.dge_mode.swdge` が付いていた。DMA の命令はデータを運ぶ前に、どの番地からどの番地へ何バイトを運ぶかという記述子を作る。この記述子を作る仕組みを Descriptor Generation Engine を略して DGE と呼ぶ。この本のカーネルが `dma_copy` の `dge_mode` に指定するのは次の 2 つである。

| `dge_mode` | 記述子を作るもの | 使いどころ |
|---|---|---|
| `hwdge` | ハードウェアの DGE。`engine=` でどのエンジンの命令の列から DMA を起動するかを選べる | アドレスがコンパイルのときに決まる転送 |
| `swdge` | デバイスの上のソフトウェア | indirect DMA のように、アドレスが実行時のデータで決まる転送 |

indirect DMA は読む番地が実行時にしか分からないので、`gather_rows` はデバイスの上のソフトウェアが記述子を作る `swdge` を指定している。`hwdge` の DMA は `engine=` で選んだエンジンの命令の列から起動され、この章ではこの命令の列を起動の列と呼ぶ。`gather_rows` の 1 回目と 3 回目のように `dge_mode` を書かない DMA もあり、その場合の記述子の作られ方はこの章では確かめていない。

# 1 命令の大きさで帯域が決まる

使う行だけを読むときにまず効くのは、1 回の DMA の命令が運ぶバイト数である。1 行ずつ別の命令で読むと、1 命令が数 KiB になるからである。第 13 章 の `stream` のカーネルで、32 MiB を HBM から SBUF へ読む時間を、1 命令の大きさだけを変えて測った。1 命令は 128 個の partition のそれぞれに `block_bytes` バイトを運ぶので、1 命令のバイト数は $128 \times$ `block_bytes` である。

物理コア 1 個で、起動の列を 2 本にした結果を並べると次のとおりである。帯域は 32 MiB を、起動の固定の費用の約 16 µs を除いた時間で割って出した。

| `block_bytes` | 1 命令のバイト数 | 命令の数 | 時間 | 帯域 |
|---|---|---|---|---|
| 512 | 64 KiB | 512 | 261.8 µs | 約 137 GB/s |
| 1024 | 128 KiB | 256 | 155.3 µs | 約 241 GB/s |
| 2048 | 256 KiB | 128 | 108.9 µs | 約 361 GB/s |
| 4096 | 512 KiB | 64 | 102.9 µs | 約 386 GB/s |
| 8192 | 1 MiB | 32 | 99.3 µs | 約 403 GB/s |
| 16384 | 2 MiB | 16 | 98.2 µs | 約 408 GB/s |

![DMA の 1 命令の大きさごとの帯域。起動の列 2 本では 64 KiB で約 137 GB/s、256 KiB で約 361 GB/s、1 MiB 以上で約 403〜408 GB/s にそろう。起動の列 1 本では 64 KiB で約 70 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dge-size-ja.png)
*図 48-1: DMA の 1 命令の大きさごとの帯域*

# ワークショップ: 1 命令の大きさを変えて測る

:::message alert
**目標**: 1 命令が運ぶバイト数を増やすと帯域が 第 3 章 で測った物理コア 1 個の実測に届くこと、そして起動の列を 1 本から 2 本に増やすと命令ごとの固定の費用がほぼ半分になることを実機で確かめる。
:::

:::message
**問い**: `block_bytes` ごとの `device_us_mean` から、1 命令あたりの時間と帯域を数字で出すには何を計算すればよいだろうか。
:::

:::details 答えの一例
32 MiB を 128 個の partition に `block_bytes` バイトずつ運ぶので、1 命令のバイト数は $128 \times$ `block_bytes`、命令の数は $32\,\text{MiB} / (128 \times \text{block\_bytes})$ になる。`device_us_mean` から起動の固定の費用約 16 µs を引いた時間を命令の数で割れば 1 命令あたりの時間、32 MiB をその時間で割れば帯域になる。`gather_rows_4096x1024` は、同じ 256 KiB を読んで書き戻すだけのコピーの時間との差を取れば、indirect DMA に足のかかる分が見える。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-19a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-19a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r stream_b512_q1 stream_b512_q2 stream_b1024_q2 stream_b2048_q2 stream_b4096_q2 stream_b8192_q2 stream_b16384_q2 gather_rows_4096x1024 2>/dev/null" | tee /tmp/nkiw-19a.jsonl
```

```bash
python3 - <<'EOF'
import json
rows = {}
for line in open("/tmp/nkiw-19a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r
total_bytes = 32 * 2 ** 20
plain_copy_us = 15.9
print(f"{'case':20} {'correct':>7} {'block_bytes':>11} {'n_instr':>8} {'GB/s':>8} {'us/instr':>9}")
for case in ["stream_b512_q1", "stream_b512_q2", "stream_b1024_q2", "stream_b2048_q2", "stream_b4096_q2", "stream_b8192_q2", "stream_b16384_q2"]:
    r = rows[case]
    block_bytes = int(case.split("_b")[1].split("_")[0])
    n_instr = total_bytes // (128 * block_bytes)
    t = r["device_us_mean"]
    gbps = total_bytes / ((t - 16) * 1e-6) / 1e9
    per_instr = (t - 16) / n_instr
    print(f"{case:20} {str(r['correct']):>7} {block_bytes:11} {n_instr:8} {gbps:8.0f} {per_instr:9.3f}")
r = rows["gather_rows_4096x1024"]
print(f"gather_rows_4096x1024 correct={r['correct']} time={r['device_us_mean']:.1f}us diff_vs_plain_copy={r['device_us_mean'] - plain_copy_us:.1f}us")
EOF
```
:::

コマンドの結果の一例を示す。`block_bytes` が 1 命令の partition あたりのバイト数、`n_instr` が命令の数、`GB/s` が起動の固定の費用を除いた帯域、`us/instr` が 1 命令あたりの時間である。最後の行は `gather_rows_4096x1024` の時間と、同じ 256 KiB を読んで書き戻すだけのコピーの時間との差を示す。

```text
case                 correct block_bytes  n_instr     GB/s  us/instr
stream_b512_q1          True         512      512       70     0.939
stream_b512_q2          True         512      512      137     0.480
stream_b1024_q2         True        1024      256      241     0.544
stream_b2048_q2         True        2048      128      361     0.726
stream_b4096_q2         True        4096       64      386     1.358
stream_b8192_q2         True        8192       32      403     2.603
stream_b16384_q2        True       16384       16      408     5.138
gather_rows_4096x1024 correct=True time=19.1us diff_vs_plain_copy=3.2us
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`block_bytes` が 4096 以上になると帯域は約［ア］〜［イ］GB/s にそろい、これは 第 3 章 で見た物理コア 1 個の実測と一致する。`block_bytes` が 512 のとき、起動の列を 1 本から 2 本にすると 1 命令あたりの時間は約［ウ］µs から約［エ］µs に縮み、ほぼ半分になる。`gather_rows_4096x1024` は同じ 256 KiB のコピーより約［オ］µs 長い。
:::

:::details 答えと解説
［ア］と［イ］は 386 と 408、［ウ］は 0.939、［エ］は 0.480、［オ］は 3.2 である。

`block_bytes` が小さいうちは、HBM から運ぶ時間そのものより、命令を出すたびにかかる固定の時間が全体を支配する。起動の列を増やすと、この固定の時間の一部が重なって進むので、1 命令あたりの時間がほぼ半分になる。一方で `block_bytes` が 512 KiB を超えると、運ぶ時間が固定の時間を上回り、帯域は物理コア 1 個が HBM から読める実測の上限に張り付く。`gather_rows_4096x1024` の差の約 3.2 µs は、図 48-1 で見た 256 KiB の帯域の違いだけでは説明できない大きさで、行の番号の読み込みと indirect DMA 自体の固定の費用を合わせたものである。
:::

# 結果の考察

1 命令が運ぶバイト数を増やしていくと、帯域は 第 3 章 で見た物理コア 1 個が HBM から読める実測の上限に近づく。運ぶバイト数が少ないうちは、転送そのものにかかる時間より、命令を出すたびにかかる固定の時間のほうが全体を支配し、起動の列を増やすとこの固定の時間が重なって進む分だけ 1 命令あたりの時間が縮む。行の番号を実行時に受け取って読む indirect DMA も、転送そのものの時間が命令ごとの固定の費用を上回るところまで 1 命令を広げれば、普通の DMA と変わらない帯域で読める。1 命令が小さいままだと、実行時に行を決める費用より前に、命令の数そのものが時間を決めてしまう。

次の章では、この 1 命令の大きさが、実際に使う行だけを読むカーネルの時間にどう効くかを見る。
