---
title: "パーティションの使い方と HBM の並び方"
---

# はじめに

スーパーのレジを思い浮かべるとよい。同じ客の数をさばくのに、レジを 1 台しか開けなければ長い行列ができ、128 台すべてを開ければすぐに終わる。DMA がデータを配る 128 本の SBUF のパーティションも同じで、何本を使うかで時間は最大で約 11 倍変わる。この章では、1 回の DMA が書くパーティションの数を変えた測定と、HBM の側でデータが続いて並んでいるかどうかを変えた測定の 2 つを行い、第 14 章 のモデルがどこまで当てはまるかを確かめる。

# 使うパーティションの数と、HBM の並び方を変えるカーネル

パーティションの数と、HBM 側の並び方を変えられるカーネルは次のとおりである。第 13 章 の `stream` と違い、リングと足し込み先の最初の次元が 128 ではなく `parts` になっている。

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

[`stream_shape`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L110-L128)

SBUF の配列の最初の次元はパーティションの次元なので、`parts=4` なら DMA は 128 個のうち 4 個のパーティションにしか書かない。`strided=False` のとき、`a` は $[n, 128, \text{cols}]$ の形で、1 回の DMA が読む $[128, \text{cols}]$ は HBM の上で 1 つの続いた領域になる。`strided=True` のとき、`a` は $[128, n \times \text{cols}]$ の形で、1 回の DMA は各行から `cols` 列ずつを切り出す。HBM の上では、1 パーティション分の小さな続いた領域が 128 個、行の長さだけ離れて並ぶ。このように間をあけて並ぶ読み方を、ストライドのある読み方と呼ぶ。

# ワークショップ: パーティションの数と並び方を変えて測る

:::message alert
**目標**: 1 回の DMA が書くパーティションの数と、HBM 側の並び方を変えたとき、帯域がどう変わるかを実機で確かめる。
:::

:::message
**問い**: 同じ 16 MiB を、使うパーティションの数を 4 個から 128 個まで変えて運んだ場合と、1 パーティションあたりの量を変えながら HBM 上で続けて並べた場合と離して並べた場合とで運んだ場合とで、帯域と 1 回あたりの時間はどう変わるだろうか。
:::

:::details 答えの一例
パーティションを増やすほど、同じ量を運ぶのに多くの DMA エンジンが同時に動くので、帯域は上がると予想できる。HBM 側の並び方については、第 13 章 で見た DMA の固定の時間が 1 パーティション分の読み出しごとに掛かるのなら、続けて並んでいるかどうかは時間にほとんど効かないと予想できる。
:::

:::details テストコマンド
パーティションの数を 4、16、32、64、128 に変えたケースと、1 パーティションあたりの列数を 512、256、64 に変えて続いた並びと離れた並びの両方で測ったケースをまとめて流す。読む量はどのケースも 16 MiB つまり 16,777,216 B である。付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch07c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch07c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r stream_p4_c2048 stream_p16_c2048 stream_p32_c2048 stream_p64_c2048 stream_p128_c2048 stream_p128_c512_contiguous stream_p128_c512_strided stream_p128_c256_contiguous stream_p128_c256_strided stream_p128_c64_contiguous stream_p128_c64_strided 2>/dev/null" | tee /tmp/nkiw-ch07c.jsonl
```

```bash
python3 - <<'EOF'
import json, re
total, L = 16777216, 16.0
rows = []
for line in open("/tmp/nkiw-ch07c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    m = re.match(r"stream_p(\d+)_c(\d+)(_contiguous|_strided)?", r["case"])
    parts, cols = int(m.group(1)), int(m.group(2))
    layout = (m.group(3) or "").lstrip("_") or "-"
    dma_B = parts * cols * 4
    n = total // dma_B
    t = r["device_us_mean"]
    bw = total / (t * 1e-6) / 1e9
    per_dma = (t - L) / n
    rows.append((parts, cols, layout, dma_B, n, t, bw, per_dma))
print(f"{'parts':>5} {'cols':>5} {'layout':>11} {'dma_B':>8} {'n':>4} {'t[us]':>8} {'BW[GB/s]':>9} {'per_dma[us]':>11}")
for parts, cols, layout, dma_B, n, t, bw, per_dma in sorted(rows, key=lambda x: (-x[0], -x[1], x[2])):
    print(f"{parts:5d} {cols:5d} {layout:>11} {dma_B:8d} {n:4d} {t:8.1f} {bw:9.1f} {per_dma:11.3f}")
EOF
```
:::

コマンドの結果の一例を示す。`dma_B` が 1 回の DMA のバイト数、`n` が回数、`BW` が総バイト数を時間で割った帯域、`per_dma` が起動時間 16 µs を引いて回数で割った 1 回あたりの時間である。

```text
parts  cols      layout    dma_B    n    t[us]  BW[GB/s] per_dma[us]
  128  2048           -  1048576   16     59.1     283.9       2.694
  128   512 contiguous   262144   64     65.0     258.1       0.766
  128   512    strided   262144   64     65.9     254.6       0.780
  128   256 contiguous   131072  128     87.2     192.4       0.556
  128   256    strided   131072  128     87.4     192.0       0.558
  128    64 contiguous    32768  512    261.9      64.1       0.480
  128    64    strided    32768  512    261.9      64.1       0.480
   64  2048           -   524288   32    101.8     164.8       2.681
   32  2048           -   262144   64     98.3     170.7       1.286
   16  2048           -   131072  128    169.7      98.9       1.201
    4  2048           -    32768  512    639.3      26.2       1.217
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

パーティションを 4 個から 128 個に増やすと、帯域は 26.2 GB/s から ［ア］ GB/s へ、約 ［イ］ 倍になった。1 パーティションあたり 2 KiB を続けて並べた場合と離して並べた場合の時間の差は、約 ［ウ］ µs だった。64 個と 128 個のパーティションでは、`per_dma` がどちらも約 ［エ］ µs で同じだが、1 回に運ぶ量は ［オ］ 倍違うので、帯域もほぼ ［オ］ 倍違う。
:::

:::details 答えと解説
［ア］283.9（約 284）、［イ］約 11、［ウ］約 0.9、［エ］2.7、［オ］2 である。

![1 回の DMA で書くパーティションの数ごとの帯域。4 個で 26 GB/s、128 個で 284 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dma-partitions-ja.png)
*図 15-1: 1 回の DMA で書くパーティションの数ごとの帯域*

4 個、16 個、32 個のパーティションでは `per_dma` が約 1.2 µs、1.2 µs、1.3 µs とほぼ変わらず、運ぶ量が 32 KiB から 256 KiB へ 8 倍になっても 1 回あたりの時間は変わらなかった。この範囲では、時間は 1 回の DMA の量ではなく DMA の回数に比例した。この約 1.2 µs は、第 14 章 のモデルのキュー 2 本の固定の時間 $c/q$ の 0.48 µs より長く、このモデルでは説明できない。第 13 章 の 128 個のパーティションに 256 B ずつ書くケースは、1 回の DMA が同じ 32 KiB で回数も同じ 512 回だが、261.9 µs で、4 個のパーティションに 8 KiB ずつ書く 639.3 µs の約 0.41 倍だった。1 回の DMA のバイト数が同じでも、パーティションへの配り方で時間は変わるので、このモデルは 128 個のパーティションに書く場合に限って使う。

64 個と 128 個のパーティションでは `per_dma` がどちらも約 2.7 µs で、1 回に運ぶ量は 512 KiB と 1 MiB で 2 倍違う。1 回の時間が同じで運ぶ量が 2 倍なので、帯域は 64 個の 164.8 GB/s から 128 個の 283.9 GB/s へ約 1.7 倍になった。DMA エンジンがパーティションをいくつかずつ受け持って並んで動き、書くパーティションが多いほど多くの DMA エンジンが働く、と考えると、4 個から 32 個までの変化と 64 個から 128 個への変化とは合うが、32 個と 64 個の帯域はそれぞれ 170.7 GB/s と 164.8 GB/s でほぼ同じ値であり、この考え方とは合わない。この理由も、DMA エンジンとパーティションの対応も確かめていないので、この本では「1 パーティションあたり 8 KiB で測った範囲では、128 個のパーティションを全部使うと帯域が最も高く、4 個では 128 個の約 11 分の 1 になる」という測定の事実だけを使う。

HBM 側の並び方については、`per_dma` の続けて並ぶ場合と離れて並ぶ場合の差は、2 KiB で 0.014 µs、1 KiB で 0.002 µs、64 B で 0 µs だった。1 パーティションあたり 256 B まで小さくしても、離れて並ぶことによる時間の差は見えなかった。DMA が 1 パーティション分ずつを別々の領域として読んでいる、と考えるとこの結果と合う。一方で、1 パーティションあたりの量を小さくすると、並び方によらず時間は延びた。同じ 16 MiB を、8 KiB ずつなら 59.1 µs、256 B ずつなら 261.9 µs で読んだ。延びた理由は 第 14 章 のモデルで説明できる。1 回の量を小さくすると、同じ量を運ぶのに DMA の回数が増え、1 回ごとの固定の時間がかかる回数も増える。256 B のケースの `per_dma` は約 0.48 µs で、キュー 2 本の固定の時間 $c/q$ と同じである。つまり、1 パーティションあたり 256 B から 2 KiB を、パーティションごとに 128 KiB ずつ離れた一定の間隔で読んだ範囲では、HBM の上の並び方は時間にほとんど効かず、気にするべきは 1 回の DMA で運ぶ量である。

この結果は、データの形を決めるときにも効いてくる。たとえば、トークン 1 個の行列を、トークンの次元をパーティションに置いて読むと、パーティションは 1 個しか使われない。同じデータでも、隠れ次元をパーティションに置けば 128 個を使える。どの次元をパーティションに置くかは、第 35 章 で詳しく扱う。
:::

# 結果の考察

この章の本質は、DMA が運ぶ性能は、何本のキューから起動するかだけでなく、SBUF の何本の行き先に同時に書くかと、1 回あたりどれだけまとまった量を運ぶかで決まることである。行き先を 1 本か 2 本しか使わないと、残りの行き先を受け持てる仕組みがまるごと遊び、全部を使い切った場合よりずっと時間がかかる。一方で、HBM の側でデータが連続して並んでいるか、少し離れて並んでいるかは、この章で確かめた範囲ではほとんど時間に効かなかった。つまり、短い時間で運びたいなら気にするべきは「データがどこに散らばっているか」ではなく「同時にいくつの行き先へ、まとめてどれだけ運ぶか」である。

行き先を指定する記述子の作り方にも種類があり、あらかじめ決まった行き先に書く場合と、実行時に決まる飛び飛びの行き先に書く場合とでは、記述子 1 つあたりにかかる固定の時間が違う。後者は Mixture of Experts の疎な重みを読むときに重要になり、第 48 章 で改めて扱う。

第 11 章 から 第 14 章 までで、カーネル 1 回あたりの固定の費用、DMA 命令 1 回あたりの固定の時間、運ぶバイト数で決まる時間、そしてこの章で見た行き先の本数の効果がそろい、DMA にかかる時間をおおまかに見積もる材料が揃った。次の章では、運んだデータを使って掛け算を進める演算器を見ていく。
