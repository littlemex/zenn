---
title: "仕事を取り除く実験と上限の梯子で差の原因を読む"
---

# はじめに

材料を運ぶ人と、料理を作る職人が同時に働いている厨房を考える。どちらも忙しそうに見えるのに、料理は思ったより遅い。どちらのせいかは眺めているだけでは分からない。そこで、材料を最初から手元に置いて運ぶ仕事をなくす実験と、材料はいつもどおり運ばせて作る料理だけを減らす実験を行う。運ぶ仕事をなくしても時間が変わらなければ待たせていたのは運ぶ人ではなく、どちらでも時間が縮むなら両方が効いている。

第 32 章 では、Expert のケースで TensorE と DMA の割合がどちらも高く、1 枚の記録だけではどちらが全体の時間を決めているかを決めきれなかった。運ぶ人が DMA、職人が TensorE である。この章では、この 2 つの実験を実機で行い、どのエンジンが律速しているかを見分ける。律速とは、その仕事が終わるのを全体が待ち、実行時間を決めていることを指す。続いて、計算で出した下限と実測を順に並べる上限の梯子で、実測との差を原因の候補ごとに分ける。

# 仕事の一部を取り除いて比べる

第 32 章 で見た Expert のケースは、隠れ次元 $H = 8192$、中間の次元 $I = 4096$、128 トークン、活性化関数は ReLU の 2 乗である。重みは FP8 の 2 つの行列で、合わせて $2 \times 8192 \times 4096$ B $= 64$ MiB を HBM から読み込む。カーネルの組み立ては 第 49 章 で扱うので、ここでは記録の読み方だけを見る。

TensorE と DMA のどちらが律速しているかを決めるには、仕事の一部を取り除いた 2 つのケースを同じように記録して並べる。重みの DMA を取り除いたケースを `noload`、重みは `full` と同じ 64 MiB を読み行列積で流す列だけを減らしたケースを `thin` と呼ぶ。どちらも片方の仕事を完全に消したものではなく、`noload` には重み以外の DMA が、`thin` には細くした行列積が残る。実測がもとの `full` よりどれだけ短くなるかで、どちらの仕事が効いているかが分かる。

# ワークショップ: noload と thin を full と比べる

:::message alert
**目標**: `full` の時間を決めているのが TensorE か、DMA か、その両方かを、仕事の一部を取り除いた `noload` と `thin` を測って見分ける。
:::

:::message
**問い**: TensorE だけが律速しているとき、DMA だけが律速しているとき、両方が効いているときのそれぞれで、`noload` と `thin` の時間は `full` と比べてどうなるだろうか。測る前に 3 通りを予想しよう。
:::

:::details 答えの一例
TensorE だけが律速しているなら `noload` は `full` とほぼ同じで `thin` は大きく短くなり、DMA だけならその逆になる。両方が効いているなら、どちらも `full` より短くなる。`noload` と `thin` を `full` と同じ論理コアで記録する。簡単なモデルで TensorE の下限は約 109 µs、DMA の下限は 64 MiB の重みを 725 GB/s で読むと置いて約 93 µs と予想できる。式は次の節で見る。`noload`/`thin` の実測がどちらの下限に近いかを見る。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドは nki-roofline の `bench.py` で Expert の 3 つのケース `_noload`/`_thin`/無印を、表ではそれぞれ `noload`/`thin`/`full` と呼び、ビルドして `capture` と `view` で `s.json` を作る。続く 2 行で `s.json` を `/tmp/nkiw-ch13/` に取り出し、最後のコマンドで 3 つの行を抜き出して 2 つの下限と並べる。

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

コマンドの結果の一例を示す。`TensorE[%]` と `DMA[%]` はそれぞれの割合、`measured/TE_bound` と `measured/DMA_bound` は実測がそれぞれの下限の何倍かを表す。この比が 1 を下回ることはない。下限を時間で表すと、実測は必ずその値以上になるからである。

```text
TensorE_bound[us] = 109.2, DMA_bound[us] = 92.6
case     measured[us] TensorE[%]  DMA[%]  measured/TE_bound  measured/DMA_bound
noload          146.7         82      15               1.34                1.58
thin            157.8         42      93               1.44                1.70
full            180.2         81      89               1.65                1.95
```

`full` の DMA の割合は 89% と高いが、64 MiB を 180.2 µs で運んだので平均の帯域は約 372 GB/s で、下限に使った 725 GB/s の約半分である。割合が表すのはそのエンジンが動いていた時間の長さで、最高の帯域で進んでいたかどうかではなく、高いだけでは下限に達しているとは言えない。

:::message
**穴埋め問題**: 結果の表から計算して、空欄を埋めよう。

`full` から重みの DMA を取り除くと、実測は［ア］ µs 短くなる。行列積を細くすると、［イ］ µs 短くなる。もし TensorE だけが律速しているなら、`full` とほぼ同じ時間になるはずのケースは［ウ］である。実際には［ウ］は `full` よりはっきり短いので、TensorE だけが律速しているとは言えない。2 つの仕事が完全に重なるなら、`full` は約［エ］ µs で終わるはずだが、実測はそれより［オ］ µs 長い。このことから、2 つの仕事は［カ］と読める。
:::

:::details 答えと解説
［ア］は 33.5、［イ］は 22.4、［ウ］は `noload`、［エ］は 157.8、［オ］は 22.4、［カ］は「どちらも全体の時間に効いていて、大部分は重なるが重なりきっていない」である。

判定の決め手は、片方の仕事を取り除いたときに `full` からどれだけ短くなるかである。実測はどちらの予想どおりにもならず `noload` で 33.5 µs、`thin` で 22.4 µs 短くなった。測定のばらつきの目安は約 2.5 µs で、この差は説明できないので両方の仕事が効いている。完全に重なるなら `full` は長い方の `thin` と同じ 157.8 µs 程度で終わるはずだが実際は 22.4 µs 長く、順番に行ったときの目安 304.5 µs よりはずっと短いので、大部分は重なるが重なりきっていない。次の節で、この 2 つの下限と実測を 1 本の梯子に並べる。
:::

# 上限を梯子のように並べる

上限は 1 本だけで終わらせなくてよい。いくつかの上限を、値の小さい緩いものから、実測に近い厳しいものへ順に並べると、実測との差を原因ごとに切り分けられる。これを、この本では上限の梯子と呼ぶ。

![同じ Expert の上限と実測を横棒で並べたもの。簡単なモデルで出した DMA の上限 93 µs と TensorE の上限 109 µs、実測の重みの DMA なし 146.7 µs、DMA の側だけ 157.8 µs、全部 180.2 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/bound-ladder-ja.png)
*図 33-1: 同じ Expert の上限と実測の梯子*

図の DMA の上限と TensorE の上限の 2 本は、簡単なモデルで出した値である。TensorE は縮約の次元を 128 ずつ処理し、2 回の行列積はそれぞれ 262,144 列で合計 524,288 列になる。論理コアの中の 2 つの物理コアで半分ずつ受け持つので 1 つの物理コアは 262,144 列を流し、1 サイクルに 1 列なら約 109 µs である。64 MiB と 725 GB/s は論理コア 1 つ分の値で、725 GB/s はチップの HBM の帯域の公開値 2.9 TB/s を 4 つの論理コアで均等に分けた値である。

梯子で上下に並んだ値どうしの差には、それぞれ別の原因の候補が対応する。下の 2 本は計算で出した上限、上の 3 本は実測である。TensorE の上限 109 µs と noload の 146.7 µs の差の約 37.5 µs のうち、約 26 µs は TensorE が動いていなかった時間、残りの約 11 µs は動いてはいたが 1 サイクルに 1 列という割合では進まなかった分で、止まっていた理由はこの表だけでは決まらない。noload と full の差の約 33.5 µs は重みの読み込みを足して増えた分で、約 11 µs は DMA の側だけでも noload より長い 157.8 µs かかる分、残りの約 22 µs が重なりきらない分である。1 組の差だけを狙って直すと、どの変更が何に効いたかが分かる。

梯子の上限はメモリの側にも計算の側にも足せる。メモリの側では、読み直さないとしたときのバイト数を帯域で割った緩い上限と、実際に運ぶバイト数を帯域で割った厳しい上限との差が読み直しにかかる時間になる。計算の側も同じで、答えに必要な演算だけの回数と命令が実際にした演算の回数をそれぞれスループットで割った差が、答えに直接は要らない演算の時間である。第 34 章 では、メモリの側のこの 2 つの上限を行列積で実際に出す。

# 結果の考察

この章の本質は、どのエンジンが時間を決めているかは忙しさを眺めても分からず、仕事を取り除いて初めて分かるということである。エンジンの割合は動いていた時間の長さを示すだけで、全体がそのエンジンを待っていたかどうかは示さない。仕事を取り除いても時間が変わらなければ律速しておらず、縮むなら時間に効いている。

Expert のカーネルでは、重みを読む仕事を取り除いても行列積を細くしても時間が縮んだ。計算と読み込みは同じくらい長く、大部分は重なって進むが重なりきっていない。このようなカーネルでは片方のエンジンだけを速くしてもすぐにもう片方が時間を決めるので、2 つの重なりを良くすることも有力な直し方になる。

上限の梯子は、次にどこを直すかを選ぶ道具である。差が大きいところほど縮められる時間が多く残っている。直すときは 1 か所だけを変えて、もう一度測る。

ここまでは、出来上がったカーネルの時間を外から読んできた。第 34 章 では、行列積をタイルに刻むカーネルを自分で書き、読み直しの分がどこから生まれるかを、同じ梯子で確かめる。
