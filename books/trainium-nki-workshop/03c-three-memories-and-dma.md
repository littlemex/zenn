---
title: "3 つのメモリと DMA の基本"
---

# はじめに

第 4 章 で見た演算器は、材料が置き場に届いていなければ動けない。置き場は 1 つではなく、大きいが遠い置き場、小さいが目の前の置き場、その中間の置き場という、容量も近さも違う 3 種類がある。この章では、この 3 つの置き場の容量を比べ、置き場どうしをつなぐ DMA という運び役の基本を説明する。

# 3 つのメモリ

Trainium2 のデータの置き場は 3 つある。チップの外側の大きな HBM、コアの中の SBUF、TensorE の結果を受ける PSUM である。HBM、SBUF、PSUM の順に容量が小さくなり、演算器に近くなる。表のパーティションは SBUF と PSUM を 128 個に区切った行、bank は PSUM のパーティションをさらに 8 個に分けた区画である。

| メモリ | 容量 | 形 | 読み書きできる部品 |
|---|---|---|---|
| HBM | チップあたり 96 GiB | 1 次元の平らな番地 | DMA だけ |
| SBUF | NeuronCore-v3 あたり 28 MiB | 128 個のパーティション × 224 KiB | すべての演算器と DMA が読み、TensorE を除く演算器と DMA が書く |
| PSUM | NeuronCore-v3 あたり 2 MiB | 128 個のパーティション × 8 個の bank × 2 KiB | TensorE が書いて足し込み、VectorE と ScalarE が読み書き |

![3 つのメモリの容量を対数の目盛りで並べた図。チップあたり HBM 96 GiB、NeuronCore-v3 あたり SBUF 28 MiB が 128 パーティション × 224 KiB、PSUM 2 MiB が 128 パーティション × 8 bank × 2 KiB](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-memory-ladder-ja.png)
*図 5-1: 3 つのメモリの容量*

容量の差は大きく、HBM の 96 GiB は SBUF の 28 MiB の約 3,500 倍、チップ全体の SBUF と比べても約 440 倍になる。大きなモデルの重みは SBUF に収まらないので、必要なデータだけを運び、計算し、書き戻すやりくりが要る。この差が、以降の章で扱うタイリング、パイプライン、融合という工夫の動機になる。

## HBM

HBM は、モデルの重み、活性値、入力と出力など大きなデータをすべて置く場所である。番地が 1 次元に並んだ平らなメモリで、DMA からしか読み書きできない。NKI のカーネルでは、HBM の入力は関数の引数として渡され、HBM に置く出力は `buffer=nl.shared_hbm` を付けて作る。

## SBUF

SBUF は、コアの中の SRAM である。SRAM は、電源が入っている間は書き直さなくても値を保つ、スループットの高いメモリである。演算器が実際に読み書きする作業台であり、形が性能に直接効く。

SBUF は 2 次元の形をしている。縦の軸がパーティションで数は 128 個に決まり、横の軸は free 軸と呼ばれ 1 つのパーティションに 224 KiB が連続して並ぶ。$128 \times 224$ KiB $= 28$ MiB が NeuronCore-v3 1 個の SBUF である。この本の `[128, 512]` は、128 個のパーティションに 512 個ずつ要素が並ぶ形を指す。

パーティションの数の 128 は Trainium のあらゆる所に効く。演算器は 128 個のパーティションに並列につながり、1 つの命令で全部を同時に処理するため、少ないパーティションしか使わない命令はその分の演算器を遊ばせる。第 37 章 では、同じ 8,192 個の要素を `[1, 8192]` と `[128, 64]` に並べて時間を比べる。DMA も受けるパーティションが少ないと帯域を取りこぼし、次の節で測る。

SBUF に同時に置く配列の大きさは、合計の 28 MiB だけでなく、パーティションごとの 224 KiB にも収まる必要がある。1 個のパーティションしか使わない配列は、224 KiB までしか置けない。

## PSUM

PSUM は、TensorE の行列積の結果を受け止める小さなメモリである。128 個のパーティションのそれぞれが 16 KiB を持ち、8 個の bank に分かれ、1 個の bank は 2 KiB で FP32 の値を 512 個持つ。合計は $128 \times 16$ KiB $= 2$ MiB である。TensorE は行列積の結果を PSUM にしか書けず、書き込むときに既存の値へ足し込む仕組みがあり、[この足し込みを制御できるのは TensorE だけ](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)である。大きな行列積を 128 行ずつに切って計算し、同じ場所に足し込めば、HBM を通さずに部分和を合計できる。

PSUM の結果を使うには、VectorE か ScalarE で SBUF へ移す。この移す作業を evict と呼び、この本では退避と書く。退避は融合の機会でもあり、ScalarE で移すときについでに活性化関数をかけられる。第 24 章 では、HBM に書いて読み直してからかける場合と、PSUM から直接かける場合の時間を比べる。

PSUM の 1 個の bank が FP32 で 512 個という大きさは、行列積の出力のタイルの形も決める。FP32 の出力を 1 個の bank に受けると、TensorE が 1 回に出せる出力は 128 個のパーティションに 512 列を並べた $128 \times 512$ までになり、この形が 第 34 章 のタイリングの出発点になる。

# DMA の基本

DMA は演算器を使わずにメモリの間でデータを運ぶ仕組みで、HBM と SBUF の間の転送も SBUF の中での並べ替えも受け持つ。

DMA の転送には 1 回ごとに固定の費用がかかる。転送の命令を出し、どこからどこへ何バイト運ぶかを記した descriptor を作り、キューに積む費用で、ハードウェアで作る場合は公開の値で [1 命令あたり約 600 ns](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)である。小さな転送をたくさん出すと、この費用ばかりがかかって帯域が出ない。実測は 第 13 章 で測る。

そのため、DMA の帯域を出す基本は、1 回の転送のバイト数を増やすことと、パーティションの数を 128 まで使うことの 2 つである。NeuronCore-v2 向けの公開文書でも、SBUF と HBM の間でテンソルを運ぶときは、[パーティションの数を 128 に近づけ、free 軸の大きさを 4 KiB 以上にする](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)ことが勧められている。

# ワークショップ: 使うパーティションの数を変える

:::message alert
**目標**: 使うパーティションの数を減らすと、同じバイト数を運ぶ DMA の時間が延びることを確かめる。
:::

:::message
**問い**: パーティションの数だけを変えて時間がどう動くかを見るには、何を固定して何を変えればよいだろうか。
:::

:::details 答えの一例
運ぶデータの合計のバイト数を固定し、使うパーティションの数だけを変えたケースを並べて測る。パーティションが少ないほど 1 回の転送のバイト数は減り、転送の回数は増えるので、回数ごとの固定の費用がどれだけ効くかも見る。この章では、16 MiB の FP32 の配列を、1 回の転送でパーティションあたり 8 KiB ずつ HBM から SBUF へ読み、使うパーティションの数を 4、16、32、64、128 と変えた 5 つのケースを使う。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-03b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-03b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r stream_p4_c2048 stream_p16_c2048 stream_p32_c2048 stream_p64_c2048 stream_p128_c2048 2>/dev/null" | tee /tmp/nkiw-03b.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH_US = 16
TOTAL = 16 * 2 ** 20
PARTS = {"stream_p4_c2048": 4, "stream_p16_c2048": 16, "stream_p32_c2048": 32, "stream_p64_c2048": 64, "stream_p128_c2048": 128}
print(f"total = {TOTAL / 2 ** 20:.0f} MiB, launch cost = {LAUNCH_US} us")
print(f"{'case':20} {'correct':>7} {'parts':>5} {'measured[us]':>13} {'bytes/xfer':>10} {'n xfers':>7} {'us/xfer -launch':>15}")
for line in open("/tmp/nkiw-03b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    p = PARTS[r["case"]]
    t = r["device_us_mean"]
    bytes_per_xfer = p * 8192
    n_xfers = TOTAL // bytes_per_xfer
    per_xfer = (t - LAUNCH_US) / n_xfers
    print(f"{r['case']:20} {str(r['correct']):>7} {p:5} {t:13.1f} {bytes_per_xfer:10} {n_xfers:7} {per_xfer:15.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`parts` は使ったパーティションの数、`bytes/xfer` は 1 回の転送のバイト数、`n xfers` は転送の回数、`us/xfer -launch` は起動の約 16 µs を引いた時間を回数で割った 1 回あたりの時間である。

```text
total = 16 MiB, launch cost = 16 us
case                 correct  parts  measured[us]  bytes/xfer  n xfers  us/xfer -launch
stream_p4_c2048         True      4         639.3       32768      512             1.22
stream_p16_c2048        True     16         169.7      131072      128             1.20
stream_p32_c2048        True     32          98.3      262144       64             1.29
stream_p64_c2048        True     64         101.8      524288       32             2.68
stream_p128_c2048       True    128          59.1     1048576       16             2.69
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

パーティションを 4 個から 128 個に増やすと、時間は約［ア］分の 1 に縮んだ。しかし `us/xfer -launch` を見ると、4 個から 32 個までは約 1.2 から 1.3 µs でそろっており、64 個と 128 個だけが約［イ］µs に増える。つまり、4 個から 32 個までの時間の差は、［ウ］の回数だけでも説明できるが、32 個と 64 個の間で `us/xfer -launch` が変わる理由は、この測定だけでは［エ］。
:::

:::details 答えと解説
［ア］は約 11、［イ］は 2.7、［ウ］は転送、［エ］は決められない、である。

4 個から 32 個までは、1 回の転送の大きさが 32 KiB から 256 KiB に増えても、1 回あたりの固定の費用はほぼ変わらず、時間の差はほぼ転送の回数に比例する。ところが 64 個と 128 個では、1 回あたりの時間そのものが約 2.7 µs に増え、別の振る舞いになる。使うパーティションの数だけの効き目を切り分けるには、1 回の転送の大きさを変えずにパーティションの数だけを動かす、別の測定が要る。
:::

# 結果の考察

この章の本質は、SBUF のパーティションのうち少ない数だけを使うと DMA の転送に時間がかかることである。合計で運ぶ量が同じでも、少ないパーティションに運ぶと 1 回あたりの転送が小さくなり回数が増え、転送 1 回ごとの決まった費用が積み重なって時間を押し上げる。ただし、この章のやり方ではパーティションを減らすことと転送回数を増やすことが同時に起きるので、パーティションの数そのものの効き目だけを切り出すことはできなかった。切り分けるには HBM の帯域を別に押さえておく必要があり、次の章ではその帯域をいくつかの条件で測り、コードの中で 3 つのメモリがどう現れるかを見る。
