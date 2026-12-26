---
title: "DMA の転送の大きさと起動のキューを変えて測る"
---

# はじめに

ベルトコンベアで荷物を作業場へ送る場面を考えよう。荷物を 1 つ流すたびに、窓口で伝票を 1 枚書く。小さな荷物に分けると伝票の枚数が増え、窓口が書き終わる前にコンベアが空いてしまうが、窓口を 2 つにすれば、2 人が同時に書けてコンベアが埋まる。大きな荷物なら伝票は少なくて済み、窓口が 1 つでもコンベアは荷物で埋まる。この場合、窓口を増やしても、流れる荷物の量は変わらない。

倉庫が HBM、作業場が SBUF、荷物が 1 回の DMA で運ぶデータ、伝票が 第 13 章 で見た記述子、窓口が起動のキューに当たる。この章では、HBM から SBUF へ読み続けるだけのカーネルを使い、1 回の転送を 512 B から 16,384 B まで変えたときと、起動のキューを 1 本から 2 本に増やしたときに、時間がどう変わるかを測る。

# 読み続けるだけのカーネル

測定に使うのは、HBM の配列をブロックに分けて SBUF へ読み続けるカーネルである。コードは、リポジトリの関数から docstring だけを省いて載せている。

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

[`stream`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L34-L52)

引数 `a` は HBM にある FP32 の配列で、形は $[n, 128 \times F]$ である。`block_bytes` は、1 回の DMA で 1 つのパーティションに運ぶバイト数で、FP32 は 1 要素 4 バイトなので、1 パーティションあたりの要素数は $F = \text{block\_bytes} / 4$ になる。`P` はパーティションの数で、128 である。`qs` は、DMA の起動の命令をどのエンジンのキューに入れるかを並べた組である。ここでの Sync と ScalarE は計算をするのではなく、DMA を起動する窓口として使われる。`queues=1` なら Sync だけを使い、`queues=2` なら偶数番目のブロックを Sync、奇数番目を ScalarE から起動する。

`ring` は SBUF の上に置く $[128, 8, F]$ の配列で、DMA の書き込み先を 8 個の区画に分けたものである。`i % 8` 番目の区画に書くので、9 回目の DMA は 1 回目と同じ区画を使い回し、配列全体より小さい SBUF で長い配列を読み続けられる。`acc` は $[128, 1]$ の足し込み先で、`nisa.memset` で 0 にしておく。ループの中では、ブロック `i` を `ring` の区画へ運び、その区画の 0 列目を VectorE の `tensor_tensor` で `acc` に足す。この足し算は、運んだデータを実際に使うために置いている。足すのは各ブロックの 0 列目だけなので、NumPy との一致は 0 列目が届いたことの確認であり、残りの列までは調べていない。

`a[i].reshape((P, F))` は、ブロック `i` を `[128, F]` と見なす書き方である。HBM の上では、このブロックは $128 \times F \times 4$ バイトの続いた領域で、DMA はそれを 128 個のパーティションに $F \times 4$ バイトずつ配る。`dma_copy` には `dge_mode=nisa.dge_mode.hwdge` と `engine=qs[i % len(qs)]` を渡しているので、`queues=2` のときは 2 本のキューが交互に使われる。最後の `dma_copy` は、`acc` を HBM の `out` に書き戻す。

測定は 第 4 章 の測り方のとおり、trn2.48xlarge の物理コア 1 個で行った。この時間には、第 12 章 で見積もったカーネル 1 回の起動にかかる約 16 µs が含まれる。

# ワークショップ: 1 回の転送の大きさと起動のキュー

:::message alert
**目標**: キューを 2 本に増やすと時間が縮むのは 1 回の転送がどのくらいの大きさのときかを実機で確かめ、時間を決めているのが DMA の回数か、運ぶバイト数かを見分ける。
:::

:::message
**問い**: 残りの時間は、運ぶバイト数に比例するだろうか、それとも 1 回ごとにかかる固定の時間だろうか。1 回の量が小さいときと大きいときとで、キューを 2 本にする効果はどう変わるだろうか。
:::

:::details 答えの一例
1 回の量が小さいと回数が多く、固定の時間が積み重なる。2 本のキューで分担できれば、キュー 1 本とキュー 2 本の時間の比は 2 に近づく。1 回の量が大きいと回数が減り、データを運ぶ時間が大半を占める。データの通り道はキューを増やしても太くならないので、比は 1 に近づくと予想できる。512 B、2,048 B、8,192 B でキュー 1 本と 2 本を揃えて流し、この比を確かめる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。`stream_b<ブロックの大きさ>_q<キューの数>` という名前のケースをまとめて渡す。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r stream_b512_q1 stream_b512_q2 stream_b1024_q2 stream_b2048_q1 stream_b2048_q2 stream_b4096_q2 stream_b8192_q1 stream_b8192_q2 stream_b16384_q2 2>/dev/null" | tee /tmp/nkiw-ch07a.jsonl
```

```bash
python3 - <<'EOF'
import json, re
rows = {}
for line in open("/tmp/nkiw-ch07a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    m = re.match(r"stream_b(\d+)_q(\d)", r["case"])
    blk, q = int(m.group(1)), int(m.group(2))
    n = 33554432 // (128 * blk)
    rows[(blk, q)] = (r["correct"], n, r["device_us_mean"])
print(f"{'block_B':>7} {'queues':>6} {'n':>4} {'correct':>7} {'measured[us]':>13} {'per_dma[us]':>11}")
for (blk, q), (ok, n, t) in sorted(rows.items()):
    print(f"{blk:7d} {q:6d} {n:4d} {str(ok):>7} {t:13.1f} {t / n:11.3f}")
print(f"\n{'block_B':>7} {'q1[us]':>8} {'q2[us]':>8} {'q1/q2':>6}")
for blk in (512, 2048, 8192):
    t1, t2 = rows[(blk, 1)][2], rows[(blk, 2)][2]
    print(f"{blk:7d} {t1:8.1f} {t2:8.1f} {t1 / t2:6.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`block_B` は、DMA 1 回で 1 つのパーティションに運ぶバイト数である。DMA 1 回では 128 個のパーティションにまとめて運ぶので、合計はその 128 倍になる。`n` は DMA の回数で、$n = 33{,}554{,}432 / (128 \times \text{block\_B})$ で求まる。512 B なら 1 回の合計は 65,536 B で、$n = 512$ 回になる。`measured` はカーネル全体の時間、`per_dma` はそれを `n` で割った値である。下の表は、ブロックが同じでキューの数だけ違う 3 組の、キュー 1 本とキュー 2 本の時間の比である。

```text
block_B queues    n correct  measured[us]  per_dma[us]
    512      1  512    True         490.3        0.958
    512      2  512    True         261.1        0.510
   1024      2  256    True         156.3        0.611
   2048      1  128    True         136.7        1.068
   2048      2  128    True         109.0        0.852
   4096      2   64    True         101.4        1.584
   8192      1   32    True          98.0        3.062
   8192      2   32    True          97.9        3.061
  16384      2   16    True          97.1        6.068

block_B   q1[us]   q2[us]  q1/q2
    512    490.3    261.1    1.88
   2048    136.7    109.0    1.25
   8192     98.0     97.9    1.00
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

512 B では、キューを 2 本にすると時間は約［ア］分の 1 になる。キュー 1 本のまま 1 回の量を 512 B から 2,048 B へ 4 倍にすると、`per_dma` は約［イ］倍になる。一方、キュー 2 本で 8,192 B から 16,384 B へ 2 倍にすると、`per_dma` は約［ウ］倍になる。ここから、全体の時間をおもに決めているのは、小さい転送では［エ］、大きい転送では［オ］だと分かる。
:::

:::details 答えと解説
［ア］は 1.88、［イ］は 1.12、［ウ］は 1.98、［エ］は DMA の回数、［オ］は運ぶバイト数の合計である。

![DMA 1 回の大きさと起動のキューの数ごとの、起動の時間を含む実効の帯域の棒グラフ。キュー 2 本では 512 B で 128 GB/s、4,096 B で 331 GB/s、16,384 B で 346 GB/s。キュー 1 本は 512 B で 68 GB/s、8,192 B で 342 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dma-block-queue-ja.png)
*図 14-1: DMA 1 回の大きさとキューの数ごとの、起動の時間を含む実効の帯域*

図の縦軸は、運んだ 33.55 MB を `measured` で割った実効の帯域である。`measured` にはカーネルの起動の時間も含まれるので、この値は転送だけの帯域より低く出る。16,384 B の 346 GB/s も、起動の約 16 µs を引いて計算し直すと約 414 GB/s になる。

まず、キュー 1 本の 512 B と 2,048 B を比べる。1 回に運ぶ量は 4 倍なのに、`per_dma` は約 1.12 倍にしかならない。小さい転送では、運ぶ量によらず 1 回ごとにかかる固定の時間が大半を占めているからである。そのため全体の時間は DMA の回数で決まり、キューを 2 本にして固定の時間を並べて進めると、490.3 µs が 261.1 µs へ約半分に縮む。

次に、キュー 2 本の 8,192 B と 16,384 B を比べる。運ぶ量が 2 倍になると、`per_dma` も約 1.98 倍になる。ここでは運ぶバイト数が時間を決めており、合計の運ぶ量は同じなので全体の時間は 97.9 µs と 97.1 µs でほぼ変わらない。データの通り道がすでに埋まっているので、キューを増やしても変わらない。2,048 B の比は 1.25 で、2 つの振る舞いの中間にあり、切り替わりは急ではなく少しずつ進む。

キューを増やすと固定の時間が並んで進む理由は、記述子を作る DGE が複数あり、2 本のキューの仕事が分かれることだと考えられるが、DGE の中の動きを直接見たわけではない。
:::

# 結果の考察

この章の本質は、同じ量のデータを運んでも、何が時間を決めるかは 1 回の転送の大きさで入れ替わることである。1 回の量が小さいと、転送のたびにかかる固定の時間が積み重なり、全体の時間は DMA の回数で決まる。起動のキューを増やすと、この固定の時間を並べて進められるので時間が縮む。1 回の量が大きいと、データの通り道が埋まり、全体の時間は運ぶバイト数で決まる。このときはキューを増やしても時間は変わらない。2 つの間は急に切り替わるのではなく、両方が効く中間の大きさがある。

この見方は、時間のかかるカーネルを直す手がかりになる。小さい転送が多いなら、まとめて運ぶか、キューを増やす。通り道がすでに埋まっているなら、運ぶ量そのものを減らすしかない。転送の帯域を測りたいときは、1 回の転送をこの境目よりはっきり大きくし、起動の時間を分けて考える必要がある。第 15 章 では、この 2 つの振る舞いを 1 つの式にまとめ、測る前に DMA の時間を見積もれるようにする。
