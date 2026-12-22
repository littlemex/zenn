---
title: "エンジンの帯と上限の梯子で差の原因を読む"
---

# はじめに

2 人の運び手と 1 人の職人が同じ厨房で働いていて、料理が出てくるまでに思ったより時間がかかったとする。誰が遅れの原因かを決めるには、各人の手が止まっていた時間を見るだけでは足りない。ある人の手が止まっている間、ほかの誰が何をしていたかまで見て、初めて誰を待っていたかが分かる。

第 32 章 で、nki-roofline の Expert のケースを 1 回記録し、TensorE と DMA の割合がどちらも高く、その 1 枚の記録だけでは、どちらが全体の時間を決めているかを決めきれないことを確かめた。この章の目的は、仕事の一部を取り除いたケースを追加で記録して比べることで、どのエンジンが律速しているかを見分けることと、複数の上限を緩いものから厳しいものへ並べる上限の梯子という読み方で、実測との差を原因ごとに切り分けられるようになることである。律速しているとは、そのエンジンの仕事が終わるのを全体が待っていて、そのエンジンが実行時間を決めていることを指す。

# 仕事の一部を取り除いて比べる

第 32 章 で見た Expert のケースは、隠れ次元 $H = 8192$、中間の次元 $I = 4096$、128 トークンで動かす。活性化関数は ReLU の 2 乗である。重みは FP8 の 2 つの行列で、合わせて $2 \times 8192 \times 4096$ B $= 64$ MiB を HBM から読み込む。カーネルとしての組み立ては 第 49 章 で扱うので、ここでは記録の読み方だけを見る。

TensorE と DMA のどちらが律速しているかを決めるには、仕事の一部を取り除いた 2 つのケースを同じように記録して並べる。重みの DMA を取り除いたケースは `noload`、行列積を細くして DMA の側だけを残したケースは `thin` と呼ぶ。それぞれの実測が、もとの `full` よりどれだけ短くなるかを見れば、どちらの仕事が全体の時間に効いているかが分かる。

# ワークショップ: noload と thin を full と比べる

:::message alert
**目標**: `full` の記録 1 枚だけでは TensorE と DMA のどちらが律速しているか決めきれないことを、仕事の一部を取り除いた `noload` と `thin` を測って確かめる。
:::

:::message
**問い**: TensorE と DMA のどちらか片方だけが律速しているのではないことを確かめるには、どんなケースを測り、何と比べればよいだろうか。
:::

:::details 答えの一例
重みの DMA を取り除いた `noload` と、行列積を細くして DMA の側だけを残した `thin` を、`full` と同じ物理コアで記録する。測る前に、簡単なモデルで 2 つの上限を予想しておく。TensorE の上限は、Expert の行列積が 1 つの物理コアで流す 262,144 列を 1 サイクル 1 列で流すと置いて $262144 / (2.4 \times 10^9) \approx 109$ µs、DMA の上限は 64 MiB の重みを 725 GB/s で読むと置いて $64 \times 2^{20} / (725 \times 10^9) \approx 93$ µs である。`noload` と `thin` の実測が、それぞれどちらの上限に近いかを見る。別の確かめ方として、重みのサイズだけを変えた複数の `full` を測り、DMA の上限が動いた分だけ実測も動くかを見る方法もある。
:::

:::details テストコマンド
付録の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドは、同じリポジトリの nki-roofline の `bench.py` で Expert の 3 つのケースをビルドし、neuron-explorer の `capture` で記録して、`view` で要約の JSON の `s.json` を作る。3 つのケースは、重みを読まない `expert_relu2_i4096_tb128_noload`、薄く読む `expert_relu2_i4096_tb128_thin`、全部読む `expert_relu2_i4096_tb128` で、表ではそれぞれ `noload`、`thin`、`full` と呼ぶ。続く 2 行で、3 つの `s.json` を手元の `/tmp/nkiw-ch13/` に取り出す。最後のコマンドで、その JSON から `full`、`noload`、`thin` の行を抜き出し、2 つの上限と並べて表にする。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=2; mkdir -p /r/roofline; for n in expert_relu2_i4096_tb128_noload expert_relu2_i4096_tb128_thin expert_relu2_i4096_tb128; do python3 /w/micro-benchmarks/nki-roofline/bench.py build /r/roofline \$n > /r/roofline/\$n.build.log 2>&1 && cd /r/roofline/\$n && neuron-explorer capture -n kernel.neff -s p.ntff > capture.log 2>&1 && neuron-explorer view -n kernel.neff -s p.ntff --output-format summary-json 2> view.log > s.json && echo \"[OK] \$n\"; done" 2>/dev/null
mkdir -p /tmp/nkiw-ch13
kubectl exec nkiw-bench -- tar -C /r/roofline -cf - expert_relu2_i4096_tb128_noload/s.json expert_relu2_i4096_tb128_thin/s.json expert_relu2_i4096_tb128/s.json 2>/dev/null | tar -C /tmp/nkiw-ch13 -xf -
```

```bash
python3 - <<'EOF'
import json
TE_BOUND = 262144 / 2.4e9 * 1e6
DMA_BOUND = 64 * 2**20 / 725e9 * 1e6
print(f"TensorE_bound[us] = {TE_BOUND:.1f}, DMA_bound[us] = {DMA_BOUND:.1f}")
print(f"{'case':8} {'measured[us]':>12} {'TensorE[%]':>10} {'DMA[%]':>7} {'measured/TE_bound':>18} {'measured/DMA_bound':>19}")
CASES = {"noload": "expert_relu2_i4096_tb128_noload", "thin": "expert_relu2_i4096_tb128_thin", "full": "expert_relu2_i4096_tb128"}
d = {}
for label, case in CASES.items():
    s = json.load(open(f"/tmp/nkiw-ch13/{case}/s.json"))
    d[label] = next(v for k, v in s.items() if k.startswith("device_profile"))
for case in ("noload", "thin", "full"):
    r = d[case]
    t = r["total_exec_time"] * 1e6
    te_pct = r["tensor_engine_active_time_percent"] * 100
    dma_pct = r["dma_active_time_percent"] * 100
    print(f"{case:8} {t:12.1f} {te_pct:10.0f} {dma_pct:7.0f} {t / TE_BOUND:18.2f} {t / DMA_BOUND:19.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`TensorE[%]` と `DMA[%]` はそれぞれの割合、`measured/TE_bound` と `measured/DMA_bound` は実測がそれぞれの上限の何倍かを表す。

```text
TensorE_bound[us] = 109.2, DMA_bound[us] = 92.6
case     measured[us] TensorE[%]  DMA[%]  measured/TE_bound  measured/DMA_bound
noload          145.8         82      26               1.33                1.58
thin            156.8         39      92               1.44                1.69
full            180.5         80      85               1.65                1.95
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`noload` は TensorE の割合が［ア］% と高く、DMA の割合は［イ］% しかない。`thin` はその逆で、DMA の割合が［ウ］% と高い。`noload` の実測は TensorE の上限の約［エ］倍、`thin` の実測は DMA の上限の約［オ］倍で、どちらも自分の上限から同じくらい離れている。このことから、`full` で TensorE と DMA の割合がどちらも高いのは、［カ］ことを表している。
:::

:::details 答えと解説
［ア］は 82、［イ］は 26、［ウ］は 92、［エ］は約 1.33、［オ］は約 1.69、［カ］は TensorE と DMA の片方だけが律速しているのではなく両方の仕事がほぼ同じ長さで重なっている、である。

`noload` は重みの DMA を取り除いたので DMA の割合が低く、TensorE の仕事がほぼそのまま残って TensorE の上限の 1.33 倍で終わる。`thin` は行列積を細くしたので TensorE の割合が低く、DMA の仕事がほぼそのまま残って DMA の上限の 1.69 倍で終わる。この 2 つの比がどちらも 1 よりはっきり大きいまま同じくらいの大きさなので、`full` で両方の割合が高いのは、どちらか一方だけが全体を律速しているのではなく、TensorE の仕事と DMA の仕事がほぼ同じ長さで、重なりきらずに並んでいるからだと読める。次の節で、この 2 つの上限と `noload`、`thin`、`full` の実測を 1 本の梯子に並べ、差の内訳をさらに細かく見る。
:::

# 上限を梯子のように並べる

上限は 1 本だけで終わらせなくてよい。いくつかの上限を、緩いものから厳しいものへ順に並べると、実測との差を原因ごとに切り分けられる。これを、この本では上限の梯子と呼ぶ。

![同じ Expert の上限と実測を横棒で並べたもの。簡単なモデルで出した DMA の上限 93 µs と TensorE の上限 109 µs、実測の重みの DMA なし 145.8 µs、DMA の側だけ 156.8 µs、全部 180.5 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/bound-ladder-ja.png)
*図 33-1: 同じ Expert の上限と実測の梯子*

図の DMA の上限と TensorE の上限の 2 本は、簡単なモデルで出した値である。TensorE の上限は、1 つの物理コアが流す重みの列の数から出す。この Expert の行列積は、1 つの物理コアで合わせて 262,144 列を流すので、1 サイクルに 1 列なら $262144 / (2.4 \times 10^9) \approx 109$ µs である。DMA の上限は、64 MiB の重みを 725 GB/s で読むと置いて、$64 \times 2^{20} / (725 \times 10^9) \approx 93$ µs である。725 GB/s は、チップの HBM の帯域の公開値 2.9 TB/s を、1 つのチップにある 4 つの論理コアで均等に分けた値である。均等に分けるのはこのモデルの仮定である。

梯子の上限どうしの差には、それぞれ別の原因が対応する。TensorE の上限 109 µs と noload の 145.8 µs の差の約 37 µs は、DMA が無くても残る TensorE の待ちと、ScalarE と VectorE の仕事の分である。noload と full の 180.5 µs の差の約 35 µs は、重みの読み込みを足して増えた分である。このうち約 11 µs は、DMA の側だけでも noload より長い 156.8 µs かかる分で、残りの約 24 µs が、前の節で見た、重みの読み込みと計算が重なりきらない分である。この重なりを良くするために DMA の出し方を変えた tuned という変種では、nki-roofline の README の中央値で、full の 175.2 µs が 158.2 µs になった。1 組の上限の差だけを狙って直すと、どの変更が何に効いたかが分かる。

梯子の上限は、メモリの側にも計算の側にも足せる。メモリの側では、まず運ぶ必要のあるバイト数を帯域で割った値を上限にし、次に同じデータを読み直さなかった場合のバイト数を帯域で割った値を、より厳しい上限として置く。2 つの差は、読み直しによる余計な転送である。計算の側では、まず命令が実際にした演算の回数を演算のスループットで割った値を上限にし、次に答えに必要な演算だけの回数を演算のスループットで割った値を置く。2 つの差は、transpose のような答えに直接寄与しない演算の分である。第 34 章 では、メモリの側のこの 2 つの上限を、行列積で実際に出す。

# 結果の考察

この章の本質は、エンジンが忙しかった時間の割合という手がかりを、実測と見積もりの差を部品ごとの待ち時間に割り当てる具体的な読み方に変えたことである。1 枚の記録で複数のエンジンの割合がどちらも高いとき、それだけではどちらが全体の時間を決めているかは分からない。仕事の一部を取り除いたケースを測り、それぞれの実測が自分の上限からどれだけ離れているかを並べて初めて、両方の仕事がほぼ同じ長さで重なりきらずに並んでいるのか、それとも片方だけが待たせているのかが区別できる。

プロファイラは、測って、1 つ直して、もう一度測るという繰り返しで使う。1 回の記録で改善できそうな点が複数見つかっても、一度に複数は直さない。同時に変えると、どれがどれだけ効いたのかが分からなくなるからである。

この章で、実測と見積もりの差を部品ごとの待ち時間に割り当てる読み方が揃った。次の章では、この読み方を使う前提になる、行列積のカーネルをタイルに刻む書き方そのものを見る。タイルの形がどこから決まり、縮約の次元をどう積み上げるかを押さえたうえで、同じ読み方を自分のカーネルに当てる。第 34 章
