---
title: "使う塊とまとめて読む命令"
---

# はじめに

第 52 章 で、1 回の DMA 命令が運ぶバイト数が帯域を決め、行の番号を実行時に受け取る indirect DMA でも 1 命令が大きければ帯域は落ちないことを見た。この章では、この仕組みを、使う行が塊にまとまっている場合と、まとまらずばらばらな場合の 2 つに当てはめ、trn2 の実機で確かめる。

# 使う塊だけを読む

$[2048, 4096]$ の BF16 の重みを、down の重みに見立てる。128 行ずつに分けると 16 個の塊になり、1 個の塊は $128 \times 4096 \times 2$ バイト、つまり 1 MiB である。このうち 1 つおきの塊だけを使うとして、使う塊の数を 2、4、8 個に変え、2 通りの読み方を比べる。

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

[使う塊だけを読むカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L162-L171) の `contiguous` は、$j$ 番目に読む塊の番号 $2j$ がコンパイルのときに決まっている場合で、塊ごとに普通の DMA 1 回で連続した 128 行を読み、2 本の起動の列に交互に載せる。`indirect` は、塊の 128 行の番号を入力の `idx` の $j$ 列目から実行時に受け取る場合で、`gather_rows` と同じ access pattern に `vector_offset=ix[:, j:j + 1]` で $j$ 番目の塊の行の番号を渡す。`idx` には `contiguous` と同じ 1 つおきの塊の行の番号が入るので、2 通りは同じ行を読む。どちらも、読んだ塊の最初の列を VectorE で `acc` に足し、塊が本当に届いたことを NumPy の答えと比べて確かめる。

![重みの使う塊の数と時間。contiguous は 24.5、29.4、39.4 µs、indirect は 28.8、33.7、43.6 µs で、どちらも塊 1 個あたり約 2.5 µs ずつ増え、indirect はいつも約 4.3 µs 長い](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/live-blocks-ja.png)
*図 53-1: 重みの使う塊の数と時間*

図のとおり、`contiguous` も `indirect` も、塊が増えるほど時間は増えるが、増え方はほぼ同じ傾きで、`indirect` はいつも一定の分だけ長い。行の番号を SBUF に読む DMA は `contiguous` にもあるので、この上乗せは行の番号の読み込みそのものではない。ただし 2 通りは、番地が実行時に決まること、`hwdge` と `swdge`、起動の列を 2 本交互に使うかどうかの 3 点が同時に違うので、上乗せがどの違いの費用かは分けられていない。

# 小さな行をまとめて 1 命令にする

使う行が塊にまとまらず、ばらばらな 1 行ずつのときはどうなるか。第 52 章 の `gather_rows` は 1 命令で partition ごとに 1 行、合わせて 128 行を集めた。1 つの partition に $M$ 行を集めるように広げると、1 命令で $128\,M$ 行を集められる。

```python
    R, S = table.shape
    M = idx.shape[1]
    ix = nl.ndarray((P, M), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=idx)
    t = nl.ndarray((P, M * S), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=table.ap(pattern=[[S, P * M], [1, S]], offset=0, vector_offset=ix, indirect_dim=0),
                  dge_mode=nisa.dge_mode.swdge)
```

[まとめて集めるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L185-L191) は、行の番号を $[128, M]$ で受け取り、access pattern の外側の繰り返しを $128\,M$ 回にする。集めた行の並び方には決まりがあり、1 行の要素の数を $S$、集める行の通し番号を $r = 0, 1, \ldots, 128\,M - 1$ とすると、$r$ 番目の行は `idx[r % 128, r // 128]` が指す行で、`out[r // M, (r % M) * S : (r % M + 1) * S]` に入る。行の番号は `idx` の partition の向きに先に進み、書き先は 1 つの partition を左から順に埋めてから次の partition に進むので、この 2 つの順番が違う。

$[8192, 512]$ の FP32 の表、つまり 1 行 2 KiB の行で、$M$ を変えて測る。時間は、起動の固定の費用、行の番号の読み込み、集める DMA、結果を HBM に書き戻す DMA を合わせたものである。1 行ずつ別の命令にすると、2 KiB の命令が $128\,M$ 個になり、第 52 章 で見た 1 命令あたり約 0.5〜0.9 µs の固定の費用を行ごとに払うことになる。行をまとめて 1 命令にすると、この命令ごとの固定の費用を $128\,M$ 行で分け合える。

# ワークショップ: 塊とまとめの効果を測る

:::message alert
**目標**: 使う塊だけを読む時間が塊の数に比例して増えること、そして小さな行を 1 つの命令にまとめると、集める行の数を増やしても時間がそれに比例するほどは増えないことを実機で確かめる。
:::

:::message
**問い**: `live_blocks_{2,4,8}_{contiguous,indirect}` の 6 ケースと `gather_rows_batched_m{1,4,16}` の 3 ケース、合わせて 9 ケースの `device_us_mean` から、塊 1 個あたりの時間、`indirect` の上乗せ、まとめて読む効果を取り出すには、何を計算すればよいだろうか。
:::

:::details 答えの一例
`live_blocks` は、塊の数が 2 違う 2 点の時間の差を塊の数の差で割れば塊 1 個あたりの時間になり、同じ塊の数の `contiguous` と `indirect` の差を取れば `indirect` の上乗せになる。`gather_rows_batched` は $M$ ごとの時間をそのまま並べ、$M = 16$ と $M = 1$ の時間の比を、集める行の数の比である 16 と比べれば、まとめる効果がどれだけあるかが分かる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-19b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-19b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r live_blocks_2_contiguous live_blocks_2_indirect live_blocks_4_contiguous live_blocks_4_indirect live_blocks_8_contiguous live_blocks_8_indirect gather_rows_batched_m1 gather_rows_batched_m4 gather_rows_batched_m16 2>/dev/null" | tee /tmp/nkiw-19b.jsonl
```

```bash
python3 - <<'EOF'
import json
rows = {}
for line in open("/tmp/nkiw-19b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r

print("live_blocks: 使う塊の数と contiguous/indirect の時間")
print(f"{'n_blocks':>8} {'MiB':>5} {'contiguous[us]':>15} {'indirect[us]':>13} {'gap[us]':>8}")
for n in [2, 4, 8]:
    c = rows[f"live_blocks_{n}_contiguous"]["device_us_mean"]
    ind = rows[f"live_blocks_{n}_indirect"]["device_us_mean"]
    print(f"{n:8} {n:5} {c:15.1f} {ind:13.1f} {ind - c:8.1f}")
per_block_us = (rows["live_blocks_8_contiguous"]["device_us_mean"] - rows["live_blocks_2_contiguous"]["device_us_mean"]) / (8 - 2)
print(f"per_block[us] = {per_block_us:.2f}")

print()
print("gather_rows_batched: 1 partition にまとめる行数 M と時間")
print(f"{'M':>4} {'rows':>6} {'time[us]':>9}")
for m in [1, 4, 16]:
    t = rows[f"gather_rows_batched_m{m}"]["device_us_mean"]
    print(f"{m:4} {128 * m:6} {t:9.1f}")
ratio = rows["gather_rows_batched_m16"]["device_us_mean"] / rows["gather_rows_batched_m1"]["device_us_mean"]
print(f"m16 time / m1 time = {ratio:.2f} (rows ratio = 16)")
EOF
```
:::

コマンドの結果の一例を示す。1 番目の表の `gap[us]` が `indirect` と `contiguous` の時間の差、`per_block[us]` が塊 1 個あたりの時間である。2 番目の表は $M$ と 1 命令で集める行の数、時間をそのまま並べ、最後の行で $M = 16$ と $M = 1$ の時間の比を集める行の数の比と比べる。

```text
live_blocks: 使う塊の数と contiguous/indirect の時間
n_blocks   MiB  contiguous[us]  indirect[us]  gap[us]
       2     2            24.5          28.8      4.3
       4     4            29.4          33.7      4.3
       8     8            39.4          43.6      4.2
per_block[us] = 2.48

gather_rows_batched: 1 partition にまとめる行数 M と時間
   M   rows  time[us]
   1    128      19.1
   4    512      23.9
  16   2048      41.2
m16 time / m1 time = 2.16 (rows ratio = 16)
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`indirect` の時間は塊の数によらず `contiguous` より約［ア］µs 長く、塊 1 個あたりの時間は約［イ］µs である。`gather_rows_batched_m16` は `m1` の 16 倍の行を集めるが、時間は 16 倍ではなく約［ウ］倍にとどまる。
:::

:::details 答えと解説
［ア］は 4.3、［イ］は 2.5、［ウ］は 2.16 である。

`indirect` の上乗せが塊の数によらないのは、図 53-1 の傾きが 2 本ともほぼ同じで、違いは切片だけだからである。`gather_rows_batched` で行の数を 16 倍にしても時間が 16 倍にならないのは、1 命令あたりの固定の費用を $128\,M$ 行で分け合えるからで、$M$ が大きいほど 1 行あたりの固定の費用は小さくなる。
:::

# 結果の考察

この章の本質は、使う行だけを読むカーネルが、使う塊がまとまっている場合もばらばらな場合も、実行時に決まる行の番号を indirect DMA で受け取っても、読む量に応じた時間で済むことである。固定の上乗せはあるが、塊の数や行の数が増えてもその上乗せ自体は増えない。小さな行をまとめて 1 つの命令にすると、命令ごとにかかる固定の費用を多くの行で分け合えるので、ばらばらな行を 1 行ずつ別の命令で読むより時間が縮む。

次の章では、どの行を使うかが実行時にしか分からないとき、まずその行の番号をどう数えるかを見る。
