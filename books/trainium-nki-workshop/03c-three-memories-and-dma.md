---
title: "3 つのメモリと DMA の基本"
---

# はじめに

大きな食堂の厨房を思い浮かべよう。食材は離れた倉庫にあり、料理人は作業台に運ばれた分だけ切れる。出来た料理は受け皿に少しずつ足していく。Trainium2 では、倉庫が HBM、作業台が SBUF、受け皿が PSUM、両者を往復する台車が DMA にあたる。台車は運ぶたびに伝票を書くので、少しずつ何度も運ぶと伝票を書く時間ばかりが増える。

第 4 章 で見た演算器も、材料が作業台になければ動けない。この章では、3 つの置き場の役割を知り、台車の積み方で運ぶ時間がどう変わるかを測る。

# 3 つのメモリ

Trainium2 のデータの置き場は 3 つある。チップの外側の大きな HBM、コアの中の SBUF、TensorE の結果を受ける PSUM である。容量は HBM、SBUF、PSUM の順に小さくなる。SBUF と PSUM はどちらもコアの中にあり、違いは近さよりも役割にある。行列積では、データは HBM から SBUF に入り、TensorE が SBUF から読んで PSUM に書く。表のパーティションは SBUF と PSUM を 128 個に区切った行、bank は PSUM のパーティションをさらに 8 個に分けた区画である。

| メモリ | 容量 | 形 | 読み書きできる部品 |
|---|---|---|---|
| HBM | チップあたり 96 GiB | 1 次元の平らな番地 | DMA だけ |
| SBUF | NeuronCore-v3 あたり 28 MiB | 128 個のパーティション × 224 KiB | すべての演算器と DMA が読み、TensorE を除く演算器と DMA が書く |
| PSUM | NeuronCore-v3 あたり 2 MiB | 128 個のパーティション × 8 個の bank × 2 KiB | TensorE が書いて足し込み、VectorE と ScalarE が読み書き |

![3 つのメモリの容量を対数の目盛りで並べた図。チップあたり HBM 96 GiB、NeuronCore-v3 あたり SBUF 28 MiB が 128 パーティション × 224 KiB、PSUM 2 MiB が 128 パーティション × 8 bank × 2 KiB](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-memory-ladder-ja.png)
*図 5-1: 3 つのメモリの容量*

図の HBM はチップ 1 個あたり、SBUF と PSUM はコア 1 個あたりの容量である。HBM の 96 GiB は、コア 1 個の SBUF の約 3,500 倍になる。チップには 8 個のコアがあり、SBUF を全部合わせると $8 \times 28 = 224$ MiB だが、それでも HBM はその約 440 倍ある。大きなモデルの重みは SBUF に収まらないので、必要なデータだけを運び、計算し、書き戻すやりくりが要る。この差が、以降の章の工夫の動機になる。

## HBM

HBM は、モデルの重み、活性値、入力と出力など大きなデータを置く場所である。番地が 1 次元に並ぶ平らなメモリで、DMA からしか読み書きできない。NKI のカーネルでは、HBM の入力は関数の引数として渡され、出力は `buffer=nl.shared_hbm` を付けて作る。

## SBUF

SBUF は、コアの中にある高スループットな SRAM である。演算器が実際に読み書きする作業台であり、形が性能に直接効く。

SBUF は 2 次元の形をしている。縦の軸がパーティションで数は 128 個に決まり、横の軸は free 軸と呼ばれ 1 つのパーティションに 224 KiB が連続して並ぶ。$128 \times 224$ KiB $= 28$ MiB が NeuronCore-v3 1 個の SBUF である。この本の `[128, 512]` は、128 個のパーティションに 512 個ずつ要素が並ぶ形を指す。

パーティションの数の 128 は Trainium のあらゆる所に効く。演算器は 128 個のパーティションに並列につながり、少ないパーティションしか使わない命令はその分の演算器を遊ばせる。第 37 章 では形の違いが時間に与える影響を比べる。DMA も受けるパーティションが少ないと帯域を取りこぼし、次の節で測る。

SBUF に同時に置く配列の大きさは、合計の 28 MiB だけでなく、パーティションごとの 224 KiB にも収まる必要がある。

## PSUM

PSUM は、TensorE の行列積の結果を受け止める小さなメモリである。128 個のパーティションのそれぞれが 16 KiB を持ち、8 個の bank に分かれ、1 個の bank は 2 KiB で FP32 の値を 512 個持つ。合計は $128 \times 16$ KiB $= 2$ MiB である。TensorE は行列積の結果を PSUM にしか書けず、書き込むときに既存の値へ足し込む仕組みがあり、[これを制御できるのは TensorE だけ](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)である。行列積 $C = AB$ の $C_{ij} = \sum_k A_{ik} B_{kj}$ で和をとる $k$ を 128 個ずつに切ると部分和になり、PSUM に足し込めば HBM に書き出さず $C$ を完成できる。

PSUM は小さいので、結果はふつう VectorE か ScalarE で SBUF へ移し、次の計算のために場所を空ける。この移す作業を evict と呼び、この本では退避と書く。退避は融合の機会でもあり、ScalarE で移すときについでに活性化関数をかけられる。第 24 章 では、書いて読み直す場合と直接かける場合の時間を比べる。

PSUM の 1 個の bank が FP32 で 512 個という大きさが、TensorE の出力の形を $128 \times 512$ に決め、第 34 章 の出発点になる。

# DMA の基本

DMA は演算器を使わずにメモリの間でデータを運ぶ仕組みで、HBM と SBUF の間の転送も SBUF の中での並べ替えも受け持つ。

DMA の転送には 1 回ごとに固定の費用がかかる。転送内容を記した descriptor を作りキューに積む費用で、ハードウェアで作る場合は公開の値で [1 命令あたり約 600 ns](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)である。小さな転送をたくさん出すと、この費用ばかりがかかって帯域が出ない。実測は 第 13 章 で測る。

そのため、DMA の帯域を出す基本は、1 回の転送のバイト数を増やすことと、パーティションの数を 128 まで使うことの 2 つである。

# ワークショップ: 使うパーティションの数を変える

:::message alert
**目標**: 同じ 16 MiB を運ぶ DMA の時間が、使うパーティションの数でどう変わるかを測る。時間を転送の回数と 1 回あたりの時間の積に分け、縮む区間と縮まない区間の理由を表から説明する。
:::

:::message
**問い**: 合計 16 MiB をパーティションあたり 8 KiB ずつ運ぶ。パーティションの数を 4 個から 128 個に増やすと、1 回の転送のバイト数と転送の回数はそれぞれ何倍になるだろうか。
:::

:::details 答えの一例
1 回の転送のバイト数はパーティションの数 × 8 KiB なので 32 倍になり、合計は同じなので回数は 32 分の 1 になる。時間は固定費 + 回数 × 1 回あたりの時間なので、1 回あたりの時間が変わらなければ、固定費を除いた時間も 32 分の 1 になるはずである。これを 5 つのケースで確かめ、予想から外れた所を探す。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに貼って流す。2 行目は起動の固定費 `copy_f512` を測り `/tmp/nkiw-launch.jsonl` に書き、表のスクリプトがそこから読む。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r stream_p4_c2048 stream_p16_c2048 stream_p32_c2048 stream_p64_c2048 stream_p128_c2048 2>/dev/null" | tee /tmp/nkiw-03b.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH_US = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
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

コマンドの結果の一例を示す。`parts` は使ったパーティションの数、`bytes/xfer` は 1 回の転送のバイト数、`n xfers` は転送の回数、`us/xfer -launch` は起動の固定費を引いた時間を回数で割った平均である。命令の費用とデータが流れる時間の両方を含み、先ほどの約 600 ns とは単純に比べられない。

```text
total = 16 MiB, launch cost = 14.4463 us
case                 correct  parts  measured[us]  bytes/xfer  n xfers  us/xfer -launch
stream_p4_c2048         True      4         637.6       32768      512             1.22
stream_p16_c2048        True     16         168.5      131072      128             1.20
stream_p32_c2048        True     32          97.2      262144       64             1.29
stream_p64_c2048        True     64         100.3      524288       32             2.68
stream_p128_c2048       True    128          58.1     1048576       16             2.73
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

パーティションを 4 個から 128 個に増やすと、`measured[us]` は約［ア］分の 1 に縮んだ。回数は 32 分の 1 なので、予想ほどは縮んでいない。4 個から 32 個では `us/xfer -launch` がほぼ同じなので、時間は［イ］にほぼ比例して縮む。32 個から 64 個では、回数が半分になる一方で `us/xfer -launch` が約［ウ］倍になり、時間は［エ］。64 個から 128 個では `us/xfer -launch` が同じまま回数が半分になり、固定費を引いた時間は約［オ］分の 1 になる。
:::

:::details 答えと解説
［ア］は 11、［イ］は転送の回数、［ウ］は 2、［エ］はほとんど変わらない、［オ］は 2 である。

予想の 32 分の 1 に届かなかったのは、32 個と 64 個の間で 1 回あたりの時間が約 2 倍になり、回数が減った分を打ち消したからである。この増え方の理由は、この表だけでは決められない。切り分けるには、転送のバイト数をそろえてパーティションの数だけを変える測定を足す必要がある。
:::

# 結果の考察

この章の本質は、DMA の時間が、運ぶ量だけでなく運び方でも決まることである。同じ量のデータでも、少ないパーティションに少しずつ運ぶと転送の回数が増え、全体の時間は大きく延びた。SBUF の 128 個のパーティションを広く使い、1 回にまとめて運ぶことが、DMA を速く使う出発点になる。

ただし、パーティションを増やせば必ず同じ割合で速くなるわけではない。途中で 1 回あたりの時間が増え、回数を減らした得が消える所があった。時間を回数と 1 回あたりの時間に分けて読むやり方は、この本を通して使う。

では、まとめて運べば DMA はどこまで速くなるのだろうか。次の章では HBM の帯域をいくつかの条件で測り、3 つのメモリがコードの中でどう現れるかを見る。
