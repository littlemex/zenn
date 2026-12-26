---
title: "使う塊とまとめて読む命令"
---

# はじめに

倉庫から荷物を取り寄せる場面を考える。注文票 1 枚ごとに荷物の量によらない受付の手間がかかる。欲しい荷物が 1 つの棚にまとまっていれば 1 枚で済み、散らばっていても棚の番号を 1 枚にまとめれば 1 回で済むが、運ぶ手間は量の分だけかかる。注文票が DMA 命令、棚の番号が行の番号にあたり、第 52 章 の indirect DMA は番号を実行時に受け取る注文票である。この章では、使う行が塊にまとまっている場合とばらばらな場合のそれぞれで、時間のうち何が固定で何が読む量とともに増えるのかを trn2 の実機で確かめる。

# 使う塊だけを読む

MLP の最後の行列積では中間の値の 1 要素が down の重みの 1 行に対応し、値が 0 の要素に対応する行は結果に影響しないので読まなくてよい。ここでは $[2048, 4096]$ の BF16 の行列を down の重みに見立て、使う行が 128 行ずつの塊にまとまっているとする。128 行ずつに分けると 16 個の塊になり、1 個の塊は $128 \times 4096 \times 2$ バイト、つまり 1 MiB である。1 つおきの塊だけを使うとして使う塊の数を 2、4、8 個に変え、2 通りの読み方を比べる。

コードの `P` は 128、`D` は 1 行の要素の数 4096、`L` は使う塊の数である。`ring` は塊 4 個分の SBUF の置き場で、`j % 4` で 4 つの場所を使い回し、前の塊を VectorE が使う間に次を読み込める。行の番号を `ix` に読む DMA はこの抜粋より前にある。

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

[使う塊だけを読むカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L162-L171) の `contiguous` は、読む塊の番号 $2j$ がコンパイルのときに決まる場合で、塊ごとに普通の DMA 1 回で連続した 128 行を読む。`engine` に `sync` と `scalar` を交互に指定し、DMA を起動する命令を 2 つのエンジンの列に振り分ける。`indirect` は、塊の 128 行の番号を `idx` の $j$ 列目から実行時に受け取る場合で、`gather_rows` と同じ access pattern に `vector_offset=ix[:, j:j + 1]` で渡し、同じ行の番号が入るので 2 通りは同じ行を読む。どちらも読んだ塊の先頭の要素を VectorE で `acc` に足し、正しい行を読んだことを NumPy の答えと比べて確かめる。残りの列の値までは調べていない。

![重みの使う塊の数と時間。contiguous は 23.7、28.5、38.5 µs、indirect は 27.8、32.9、42.7 µs で、どちらも約 2.47 µs ずつ増え、indirect は約 4.2 µs 長い](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/live-blocks-ja.png)
*図 53-1: 重みの使う塊の数と時間*

図のとおり、`contiguous` も `indirect` も塊が増えるほど時間は増え、増え方はほぼ同じ傾きで `indirect` はいつも一定の分だけ長い。行の番号を SBUF に読む DMA は `contiguous` にもあるので、この上乗せは番号の読み込みそのものではないが、番地・DGE・起動の列の違いが同時にあるため、上乗せの由来は分けられていない。

使う塊の数を $L$ とすると、`contiguous` の時間は $T(L) \approx 18.7 + 2.47\,L$ µs で表せる。18.7 µs は塊の数によらない費用、2.47 µs は 1 MiB の塊を 1 個足す費用である。同じ式で 16 個をすべて読む時間を予想すると約 58 µs になり、8 個だけ読む 38.5 µs との差の約 19.8 µs が読まずに済んだ分である。

# 小さな行をまとめて 1 命令にする

使う行が塊にまとまらずばらばらな 1 行ずつのときはどうなるか。第 52 章 の `gather_rows` は 1 命令で partition ごとに 1 行、合わせて 128 行を集めた。1 partition に $M$ 行を集めるよう広げると、1 命令で $128\,M$ 行を集められる。

```python
    R, S = table.shape
    M = idx.shape[1]
    ix = nl.ndarray((P, M), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=idx)
    t = nl.ndarray((P, M * S), dtype=table.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=table.ap(pattern=[[S, P * M], [1, S]], offset=0, vector_offset=ix, indirect_dim=0),
                  dge_mode=nisa.dge_mode.swdge)
```

[まとめて集めるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L185-L191) は行の番号を $[128, M]$ で受け取り、access pattern の外側の繰り返しを $128\,M$ 回にする。1 行の要素の数を $S$、通し番号を $r = 0, \ldots, 128\,M - 1$ とすると、$r$ 番目の行は `idx[r % 128, r // 128]` が指す行で `out[r // M, (r % M) * S : (r % M + 1) * S]` に入る。`idx` は partition の向きに先に進むが、書き先は partition を左から埋めてから次へ進むので順番は違う。$M = 4$ なら $r = 1$ は `idx[1, 0]` の行を読むが partition 1 ではなく partition 0 の 2 番目に書く。欲しい partition にこの対応で `idx` を並べる。

$[8192, 512]$ の FP32 の表、1 行 2 KiB で $M$ を変えて測る。時間は起動の固定の費用、番号の読み込み、集める DMA、HBM への書き戻しの和である。1 行ずつ別の命令にすると $M = 16$ で命令は 2048 個になり、第 52 章 の固定の費用約 0.5〜0.9 µs を順に払うと約 1.0〜1.8 ms になる。実際は命令が重なるので上限に近い見積もりで、1 命令にまとめればこの費用は 1 回分で済む。この章で測るのは、まとめた側の時間だけである。

# ワークショップ: 塊とまとめの効果を測る

:::message alert
**目標**: 使う塊だけを読む時間が固定の費用と塊の数に比例する費用の和になることを実機で確かめ、小さな行を 1 命令で集める時間も同じ形の式で表して、1 行を足すのにかかる時間を求める。
:::

:::message
**問い**: `live_blocks_{2,4,8}_{contiguous,indirect}` と `gather_rows_batched_m{1,4,16}` の 9 ケースの `device_us_mean` から、塊 1 個あたりの時間、`indirect` の上乗せ、1 行を足すのにかかる時間を取り出すには何を計算すればよいか。
:::

:::details 答えの一例
`live_blocks` は塊の数が 2 違う 2 点の時間の差を塊の数の差で割れば塊 1 個あたりの時間になり、同じ塊の数の `contiguous` と `indirect` の差を取れば上乗せになる。`gather_rows_batched` も同じ考え方で、$M = 16$ と $M = 4$ の時間の差を行の数の差 1536 で割れば 1 行を足すのにかかる時間になり、起動のように行の数によらない費用は差を取ると消える。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r live_blocks_2_contiguous live_blocks_2_indirect live_blocks_4_contiguous live_blocks_4_indirect live_blocks_8_contiguous live_blocks_8_indirect gather_rows_batched_m1 gather_rows_batched_m4 gather_rows_batched_m16 2>/dev/null" | tee /tmp/nkiw-19b.jsonl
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

コマンドの結果の一例を示す。1 番目の表の `gap[us]` が `indirect` と `contiguous` の時間の差、`per_block[us]` が塊 1 個あたりの時間である。2 番目の表は $M$ と行数、時間を並べ、最後に $M = 16$ と $M = 1$ の時間の比を示す。

```text
live_blocks: 使う塊の数と contiguous/indirect の時間
n_blocks   MiB  contiguous[us]  indirect[us]  gap[us]
       2     2            23.7          27.8      4.2
       4     4            28.5          32.9      4.3
       8     8            38.5          42.7      4.2
per_block[us] = 2.47

gather_rows_batched: 1 partition にまとめる行数 M と時間
   M   rows  time[us]
   1    128      17.5
   4    512      22.6
  16   2048      39.9
m16 time / m1 time = 2.28 (rows ratio = 16)
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`indirect` の上乗せは塊 1 個あたりの時間で割ると約［ア］個分にあたる。`contiguous` で塊を 6 個読む時間を一次式で予想すると約［イ］µs である。`gather_rows_batched` で $M$ を 4 から 16 に増やすと、1 行あたり約［ウ］ns ずつ時間が増える。
:::

:::details 答えと解説
［ア］は $4.2 / 2.47 \approx 1.7$、［イ］は $18.7 + 2.47 \times 6 \approx 33.5$、［ウ］は $(39.9 - 22.6) / 1536 \approx 0.0113$ µs なので約 11 である。

`indirect` の上乗せは塊が 2 個でも 8 個でもほぼ同じで、1 個読むたびに余分な時間がかかるなら 4 倍に増えるはずなので、塊ごとでなくカーネル全体でほぼ 1 回だけ現れる費用だと分かる。何の費用かはこの測定だけでは決められない。`gather_rows_batched` の比が約 2.3 倍にとどまるのも同じ理由で、`m1` の 17.5 µs のほとんどは起動の固定の費用である。行を増やして増えるのは読んで書き戻す時間だけで、$M$ を変えても DMA は常に 1 命令なので、この比は命令を分けた場合との比較ではない。
:::

# 結果の考察

この章の本質は、必要な所だけを読む時間が固定の費用と読む量とともに増える費用の和になることである。使わない塊を飛ばして減らせるのは後者だけで、実行時に決めた塊を読む固定の上乗せは測った範囲では増えなかった。飛ばせる量が多いほど得で、わずかなら全部読むほうが単純で済む。行がばらばらなときも、番号を並べて 1 つの命令に渡せば費用を行ごとに払わずに済むが、運ぶ時間は行の数だけかかる。

ここまでは使う行の番号が用意されているものとしてきた。次の章では、どの行を使うかが実行時にしか分からないとき、まずその行をどう数えるかを見る。
