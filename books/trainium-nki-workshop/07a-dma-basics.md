---
title: "DMA の命令と、起動の仕方による違い"
---

# はじめに

演算器は HBM を直接読めない。TensorE も ScalarE も VectorE も、読むのはチップの上の SBUF と PSUM だけである。そのため、どのカーネルも最初に HBM から SBUF へデータを運び、最後に SBUF から HBM へ結果を書き戻す。厨房の例えでは、運び手は倉庫から材料を取ってくるだけで、自分では調理をしない。チップでも同じで、HBM と SBUF の間を運ぶのは DMA という専用の係であり、計算をする演算器とは別の存在である。DMA は Direct Memory Access を略した名前で、演算器の手を借りずにメモリの間でデータを写す仕組みを指す。

第 11 章 で見た起動の費用には、カーネルの起動そのものと、DMA の命令ごとにかかる固定の時間が混ざっていた。この章では、DMA が HBM から SBUF へ読み続けるだけのカーネルを使い、1 回の転送を 512 B から 16,384 B まで変えたときと、起動のキューを 1 本から 2 本に増やしたときに、時間がどう変わるかを測る。

# DMA の命令と、それを組み立てる部品

NKI では、HBM と SBUF の間の転送も、SBUF と SBUF の間の転送も、`nisa.dma_copy(dst=..., src=...)` という 1 つの命令で書く。`dst` が書き込み先で、`src` が読み出し元である。

実際にデータを運ぶ回路を、この章では DMA エンジンと呼ぶ。DMA エンジンは、どこからどこへ何バイトを運ぶかを書いた、英語で descriptor と呼ぶ記述子を読んで転送する。記述子を誰が作るかで [3 つの方式](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.dma_copy.html)があり、引数 `dge_mode` で選べる。DGE は Descriptor Generation Engine を略した名前で、記述子を作る部品を指す。

| `dge_mode` | 記述子を作るもの | 作る時 |
|---|---|---|
| `none` | Neuron Runtime | カーネルを実行する前に作って HBM に置く |
| `swdge` | GpSimd という汎用の演算器 | `dma_copy` の命令を実行するとき |
| `hwdge` | Sync か ScalarE の命令の列から呼ばれる DGE の回路 | `dma_copy` の命令を実行するとき |

`hwdge` を選ぶときは、引数 `engine` で、どちらの命令の列から DMA を起動するかを決める。`nisa.engine.sync` は Sync という起動専用の命令の列で、`nisa.engine.scalar` は ScalarE の命令の列である。以下では、この命令の列を起動のキューと呼ぶ。

DMA エンジンは Trainium2 のチップに [128 個あり、NeuronCore-v3 1 個にはふつう 16 個が割り当てられる](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)。NeuronCore-v3 は Trainium2 の物理コアの名前である。NeuronCore-v3 1 個は [DGE を 2 個持ち、DGE が記述子を作るのに約 600 ns かかる](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)。この 2 個と 600 ns という数字が、あとの測定の読み方の鍵になる。

![記述子を作る 3 つの方式と DMA エンジン。none・swdge・hwdge のそれぞれが記述子をどこで作り DMA エンジンへ渡すかを示し、DMA エンジンが HBM と SBUF の間を読み書きする](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dma-engines-ja.png)
*図 12-1: 記述子を作る 3 つの方式と DMA エンジン*

SBUF と HBM の間で運ぶときは、[パーティションの次元を理想的には 128 に、自由な次元を 4 KiB 以上にする](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)ことが勧められている。自由な次元は、パーティションの中で並ぶ要素の次元である。転送には転送ごとの固定の負担があり、1 回あたり 4 KiB 以上をまとめて運べば、その負担が時間に占める割合を下げられる、というのがその理由である。この章と第 14 章の測定は、この指針がどの程度効くかを数字で確かめるものでもある。

# 読み続けるだけのカーネル

測定に使うのは、HBM の配列をブロックに分けて SBUF へ読み続けるだけのカーネルである。この章のコードは、リポジトリの関数から docstring だけを省いて載せている。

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

引数 `a` は HBM にある FP32 の配列で、形は $[n, 128 \times F]$ である。`block_bytes` は、1 回の DMA で 1 つのパーティションに運ぶバイト数で、FP32 は 1 要素 4 バイトなので、1 パーティションあたりの要素数は $F = \text{block\_bytes} / 4$ になる。`qs` は起動のキューの組で、`queues=1` なら Sync だけ、`queues=2` なら Sync と ScalarE の 2 本になる。

`ring` は SBUF の上に置く $[128, 8, F]$ の配列で、DMA の書き込み先を 8 個の区画に分けたものである。`i % 8` 番目の区画に書くので、9 回目の DMA は 1 回目と同じ区画を使い回す。SBUF の容量は限られているので、大きな配列をそのまま全部は置けない。リングと呼ぶこの使い回しの置き場にすると、少ない SBUF で長い配列を読み続けられる。`acc` は $[128, 1]$ の足し込み先で、`nisa.memset` で 0 にしておく。ループの中では、ブロック `i` を `ring` の区画へ運び、その区画の 0 列目を VectorE の `tensor_tensor` で `acc` に足す。この足し算は、運んだデータを本当に使うために置いていて、結果を NumPy と比べることで全部のブロックが届いたことを確かめられる。

`a[i].reshape((P, F))` は、ブロック `i` を `[128, F]` と見なす書き方である。HBM の上では、このブロックは $128 \times F \times 4$ バイトの続いた領域で、DMA はそれを 128 個のパーティションに $F \times 4$ バイトずつ配る。`dma_copy` には `dge_mode=nisa.dge_mode.hwdge` と `engine=qs[i % len(qs)]` を渡しているので、`queues=2` のときは 2 本のキューが交互に使われる。最後の `dma_copy` は、`acc` を HBM の `out` に書き戻す。

測定は us-east-2 の trn2.48xlarge 1 台の上で、[測定の各ケース](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L57-L71)を 1 つの物理コアで動かした。`NEURON_LOGICAL_NC_CONFIG=2` で論理コア 1 個を物理コア 2 個からなる設定にし、そのうちの 1 個だけを使っている。nrtpy 2.36.47 で読み込み、デバイスの時計で 20 回測った平均を取った。この時間には、第 11 章 で見積もったカーネル 1 回の起動にかかる約 16 µs が含まれる。

# ワークショップ: 1 回の転送の大きさと起動のキュー

:::message alert
**目標**: DMA 1 回のバイト数を 512 B から 16,384 B まで増やしたときと、起動のキューを 1 本から 2 本に増やしたときで、全体の時間がどちらの効果に強く引っ張られるかを実機で確かめる。
:::

:::message
**問い**: キューを増やす効果の大きさが、1 回の転送のバイト数によってどう変わるかを確かめるには、どんなケースを揃えて何を比べればよいだろうか。
:::

:::details 答えの一例
32 MiB つまり 33.55 MB の FP32 を読む `stream` のケースを、1 回の DMA で 1 パーティションに運ぶバイト数を 512 B から 16,384 B まで変え、キューが 1 本のものと 2 本のものを揃えて流す。ブロックが同じでキューの数だけ違う組については、キュー 1 本の時間をキュー 2 本の時間で割った比を見る。この比は、512 B のような小さなブロックでは 2 倍に近く、ブロックが増えるにつれて 1 に近づくと予想できる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。`stream_b<ブロックの大きさ>_q<キューの数>` という名前のケースをまとめて渡す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch07a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch07a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r stream_b512_q1 stream_b512_q2 stream_b1024_q2 stream_b2048_q1 stream_b2048_q2 stream_b4096_q2 stream_b8192_q1 stream_b8192_q2 stream_b16384_q2 2>/dev/null" | tee /tmp/nkiw-ch07a.jsonl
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

コマンドの結果の一例を示す。`n` は 33.55 MB をブロックの大きさで割った DMA の回数、`per_dma` は `measured` を `n` で割った DMA 1 回あたりの時間である。下の表は、ブロックが同じでキューの数だけ違う 3 組について、キュー 1 本とキュー 2 本の時間の比を出したものである。

```text
block_B queues    n correct  measured[us]  per_dma[us]
    512      1  512    True         496.9        0.970
    512      2  512    True         261.8        0.511
   1024      2  256    True         155.3        0.606
   2048      1  128    True         139.2        1.088
   2048      2  128    True         108.9        0.851
   4096      2   64    True         102.9        1.608
   8192      1   32    True          99.3        3.103
   8192      2   32    True          99.3        3.103
  16384      2   16    True          98.2        6.138

block_B   q1[us]   q2[us]  q1/q2
    512    496.9    261.8    1.90
   2048    139.2    108.9    1.28
   8192     99.3     99.3    1.00
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

512 B ではキューを 2 本にすると時間が約［ア］分の 1 になるが、8,192 B では約［イ］分の 1、つまりほとんど変わらない。`per_dma` は 512 B のキュー 2 本で約［ウ］µs、16,384 B のキュー 2 本で約［エ］µs と、ブロックが大きいほど長くなる。
:::

:::details 答えと解説
［ア］は 1.90、［イ］は 1.00、［ウ］は 0.511、［エ］は 6.138 である。

![DMA 1 回の大きさと起動のキューの数ごとの帯域の棒グラフ。キュー 2 本では 512 B で 128 GB/s、4,096 B で 326 GB/s、16,384 B で 342 GB/s。キュー 1 本は 512 B で 68 GB/s、8,192 B で 338 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dma-block-queue-ja.png)
*図 12-2: DMA 1 回の大きさと起動のキューの数ごとの帯域*

512 B のブロックでは、キューを 2 本にすると時間が 496.9 µs から 261.8 µs へと約半分に縮んだ。NeuronCore-v3 には DGE が 2 個あるので、2 本のキューから交互に起動すると、記述子を作る仕事が 2 つの DGE に分かれて並んで進む、と読める。8,192 B のブロックでは、キューの数によらず 99.3 µs で変わらなかった。`per_dma` が 512 B の 0.511 µs から 16,384 B の 6.138 µs まで、ブロックが大きいほど素直に伸びているのに対し、キューの効果だけがブロックの大きさが増すにつれて消えていく。これは、小さいブロックでは DMA 1 回ごとの固定の時間が時間を決め、キューを増やすとその固定の時間を分担できるが、大きいブロックでは運ぶバイト数そのものが時間を決め、キューを増やしても分担する余地がないことを示している。
:::

# 結果の考察

この章の本質は、データを運ぶ命令の時間が、1 回あたりの転送量によって 2 通りの決まり方をすることである。1 回に運ぶ量が小さいうちは、時間は転送そのもののスループットではなく、命令を出す回数で決まる。このとき、命令を送り出す列を複数に分けると、列ごとに別々に進められる分だけ時間は縮む。運ぶ量を増やしていくと、ある量を境に、今度は実際に運ぶバイト数で時間が決まるようになり、命令を出す列を増やしても時間は縮まなくなる。あとの振る舞いが現れて初めて、ハードウェアが本来持っている転送の帯域が実測に表れてくる。つまり、転送の帯域そのものを測りたいなら、1 回の転送をこの境目よりはっきり上回る量にしておく必要がある。第 13 章 では、この 2 つの振る舞いを 1 つの式にまとめ、データを運ぶ時間を見積もるモデルを作る。
