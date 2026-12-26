---
title: "実行時に決まる行を読む indirect DMA"
---

# はじめに

書庫から本を出してもらう場面を考える。欲しい本が「1 番の棚から 128 番の棚まで順に」と決まっていれば注文書は前日に書いておけるが、当日に渡されるメモで決まるなら係の人はメモの番号を見てから棚へ向かうしかなく、1 冊ずつ 128 回頼むより 128 冊を 1 回でまとめて頼むほうが手間は少ない。書庫が HBM、本が重みの行、メモが行の番号、1 回の注文が 1 つの DMA の命令にあたり、メモを見て取りに行く読み方がこの章の indirect DMA である。

これが必要になるのは、第 51 章 で見たとおり、expert の時間の下限が読む重みのバイト数で決まるからである。ReLU² の expert では中間の値 $h$ の多くの要素が 0 になりうる。出力は $h\,W_\text{down}$ なので、$h$ の列 $i$ がすべてのトークンで 0 なら $W_\text{down}$ の行 $i$ は読まなくてよいが、どの行が要るかは入力を計算するまで分からない。

この章では、実行時に決まる行の番号で HBM の行を集めるカーネルを読み、1 つの命令が運ぶバイト数で帯域がどう変わるかを trn2 の実機で確かめる。

# 行の番号をデータとして受け取る

最も小さい例として、$[4096, 1024]$ の表から、128 個の行の番号で指定した 128 行を読み出すカーネルを見る。行の番号は int32 の $[128, 1]$ の入力で、partition $p$ に $p$ 番目に読む行の番号が入っている。

```python
def gather_rows(table, idx):
    """out[128, D] = table[idx[p], :] for every partition p."""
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

[行を集めるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L68-L82) は 3 回の DMA でできている。1 回目は行の番号を SBUF の `ix` に読む。2 回目が本題で、表を `table.ap(...)` という access pattern で読む。列数を $D$ とすると `pattern=[[D, P], [1, D]]` だけでは partition $p$ の $j$ 番目の要素が表の先頭から $p \times D + j$ 番目になり、先頭の 128 行を順に読む。`vector_offset=ix` と `indirect_dim=0` を足すと外側の位置 $p$ が `ix[p]` に置き換わる。

$$\text{読む位置}(p, j) = \text{ix}[p] \times D + j$$

たとえば `ix[0] = 7` なら partition 0 は表の 7 行目を読み、$D = 1024$ なので読み始めるのは $7 \times 1024 = 7168$ 番目の要素である。行の順番がばらばらでも同じ行が重なってもよい。3 回目の DMA は結果を HBM に書き戻すだけである。

この章の時間は、特に断らない限り trn2.48xlarge の物理コア 1 個で、デバイスの時計で測った 20 回の平均である。第 12 章 で見た `copy_f512` の 15.9 µs を起動の固定の費用として約 16 µs と置く。`gather_rows` のケースは 17.5 µs で、出力は NumPy の `table[idx[:, 0]]` と一致する。同じ 256 KiB を indirect ではない DMA で読んで書き戻すだけのコピーは 15.9 µs なので、`gather_rows` はそれより $17.5 - 15.9 = 1.6$ µs 長い。この差には行の番号を読む DMA、完了を待つ時間、`swdge` で記述子を作って行を集める時間の違いが含まれ、1 つの大きさしか測っていないので内訳は分からない。

# 記述子を作る仕組みを選ぶ

DMA は、どの番地からどの番地へ何バイトを運ぶかを書いた記述子に従ってデータを運ぶ。この記述子を実行時に作る仕組みを Descriptor Generation Engine、略して DGE と呼ぶ。`swdge` はデバイスの上のソフトウェアが、`hwdge` は専用のハードウェアが記述子を作る指定である。`gather_rows` は partition ごとにばらばらな行の番号から番地を作るので `swdge` を使い、`stream` のように番地が規則的に進む転送では `hwdge` を使う。`hwdge` の命令は `engine=` で選んだエンジンの命令の列から出され、この章ではこれを起動の列と呼ぶ。

# 1 命令の大きさで帯域が決まる

`gather_rows` は 1 行が 2 KiB の行を 128 本、1 回の命令でまとめて読むので 1 命令で 256 KiB を運ぶ。1 行ごとに命令を分ければ 1 命令が運ぶのは 2 KiB だけになり、命令の数は 128 倍になる。行の番号を読む費用と混ざらないように、ここでは indirect ではない 第 14 章 の `stream` を使い、1 命令の大きさだけを変えて測る。1 命令は 128 個の partition のそれぞれに `block_bytes` バイトを運ぶので、1 命令のバイト数は $128 \times$ `block_bytes` である。

1 命令の時間は、命令を出す間隔の約 0.48 µs とデータを運ぶ時間の長いほうでおおよそ決まる。413 GB/s で 0.48 µs の間に運べるのは約 193 KiB なので、128 KiB までは命令を出す間隔が、256 KiB からは運ぶ時間が主に効く。512 KiB 以上では命令を出す間隔の影響がほとんど見えなくなり、帯域は実測の上限の近くにそろう。この固定の時間には、命令を出す手間と 128 個の小さな転送を準備する手間の両方が含まれ、分けられない。

# ワークショップ: 1 命令の大きさを変えて測る

:::message alert
**目標**: 1 命令が運ぶバイト数を増やすと帯域が 第 6 章 で測った物理コア 1 個の実測に近づくこと、また 1 命令が 64 KiB と小さいときに起動の列を 2 本にすると 1 命令あたりの平均の時間がほぼ半分になることを確かめる。
:::

:::message
**問い**: `block_bytes` ごとの `device_us_mean` から、1 命令あたりの時間と帯域を数字で出すには何を計算すればよいだろうか。
:::

:::details 答えの一例
まず `device_us_mean` から起動の固定の費用の約 16 µs を引き、これを転送の時間 $t$ とする。帯域は $32\,\text{MiB} / t$ である。命令の数は $N = 32\,\text{MiB} / (128 \times \text{block\_bytes})$ なので、1 命令あたりの時間は $t / N$ である。`gather_rows_4096x1024` は 256 KiB のコピーとの時間差を取れば、indirect DMA にかかる分が見える。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r stream_b512_q1 stream_b512_q2 stream_b1024_q2 stream_b2048_q2 stream_b4096_q2 stream_b8192_q2 stream_b16384_q2 gather_rows_4096x1024 2>/dev/null" | tee /tmp/nkiw-19a.jsonl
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

コマンドの結果の一例を示す。`block_bytes` は 1 命令の partition あたりのバイト数、`n_instr` は命令の数、`GB/s` は起動の固定の費用を除いた帯域、`us/instr` は 1 命令あたりの時間で、最後の行は `gather_rows_4096x1024` の時間と同じ 256 KiB のコピーの時間との差である。

```text
case                 correct block_bytes  n_instr     GB/s  us/instr
stream_b512_q1          True         512      512       71     0.925
stream_b512_q2          True         512      512      137     0.479
stream_b1024_q2         True        1024      256      239     0.549
stream_b2048_q2         True        2048      128      361     0.726
stream_b4096_q2         True        4096       64      393     1.335
stream_b8192_q2         True        8192       32      409     2.563
stream_b16384_q2        True       16384       16      413     5.076
gather_rows_4096x1024 correct=True time=17.5us diff_vs_plain_copy=1.6us
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`block_bytes` を 512 から 1024 に広げると、運ぶ量は 2 倍になるのに 1 命令あたりの時間は約［ア］倍にしかならない。8192 から 16384 に広げると約［イ］倍になる。413 GB/s で 64 KiB を運ぶ時間は約［ウ］µs で、`stream_b512_q2` の 1 命令あたりの時間の約 3 分の 1 である。したがって、小さい命令の時間を決めているのは［エ］である。`block_bytes` が 512 のとき、起動の列を 2 本にすると 1 命令あたりの時間は 1 本のときの約［オ］倍になる。
:::

:::details 答えと解説
［ア］は 1.15、［イ］は 1.98、［ウ］は 0.16、［エ］は命令を出すたびにかかる固定の時間、［オ］は 0.52 である。

`block_bytes` が小さいうちは運ぶ時間よりも命令を出すたびにかかる固定の時間が全体を支配するので、運ぶ量を 2 倍にしても時間はほとんど増えない。運ぶ量が固定の時間を上回ると、時間は運ぶ量にほぼ比例して増える。起動の列を 2 本にすると次の命令の準備を並行して進められ、1 命令あたりの平均の時間がほぼ半分になる。`gather_rows_4096x1024` の差の約 1.6 µs の内訳は、前の節で述べたとおり分からない。

![DMA の 1 命令の大きさごとの帯域。起動の列 2 本では 64 KiB で約 137 GB/s、256 KiB で約 361 GB/s、1 MiB 以上で約 409〜413 GB/s にそろう。起動の列 1 本では 64 KiB で約 71 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dge-size-ja.png)
*図 52-1: DMA の 1 命令の大きさごとの帯域*
:::

# 結果の考察

DMA の帯域は、運ぶ総量だけでなく命令の数によっても変わる。命令には運ぶ量が少なくても減らない手間があり、1 命令が小さいと HBM の帯域が余っていてもこの手間が時間を決める。1 命令が運ぶバイト数を、命令を出す間隔で運べる量より大きくすると手間は運ぶ時間に隠れ、帯域は物理コア 1 個の実測の上限に近づく。

indirect DMA を使えば、実行時に決まるばらばらな行を 1 つの命令でまとめて集められ、必要な行だけを読むことと 1 命令で多くのバイト数をまとめて運ぶことは両立できる。ただし行の番号を読んで番地を作る分だけ普通のコピーより時間は延び、この章で測ったのは普通の DMA だけなので、indirect DMA が同じ上限まで届くかはまだ分からない。

読む行を減らして得をするのは、減らせた転送の時間が行を選んで集める手間を上回るときである。次の章では、実際に使う行だけを読むカーネルでこの損得を確かめる。
