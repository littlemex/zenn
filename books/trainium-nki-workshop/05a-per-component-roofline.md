---
title: "部品ごとの roofline"
---

# はじめに

食堂の厨房で、定食を 100 食作るとしよう。野菜を切る係は全部で 10 分、焼く係は 25 分、盛り付ける係は 5 分かかる。3 人がどれほどうまく同時に働いても、100 食は 25 分より早くそろわない。焼く係の仕事だけで 25 分かかるからで、前の係を待つ時間があればさらに長くなる。

物理コアも、この厨房に似ている。第 4 章 で見たとおり、中では TensorE、VectorE、ScalarE、GpSimd、DMA が別々に動く。第 2 章 の roofline は、係が計算と運搬の 2 人だけの厨房にあたる。この章では係の数を増やし、部品ごとの時間のうちいちばん長いものをカーネル全体の下限とし、各部品の最大のスループットを公開文書と実測から決めて、行列積のカーネルで予想と実測を比べる。

# 部品が複数あるときの下限

コアの部品を $c = 1, 2, \ldots$ と呼ぶ。カーネルが部品 $c$ にさせる仕事の量を $W_c$、単位時間に進められる仕事の量の最大、つまり最大のスループットを $R_c$ とする。仕事の量の単位は部品ごとに違ってよく、TensorE ならサイクルの数、DMA ならバイト数、ScalarE なら要素の数である。

それぞれの部品は、最大のスループットを超えて仕事を進められない。だから、部品 $c$ は少なくとも $W_c / R_c$ の時間だけ働く。カーネルはすべての部品の仕事を終えなければならないので、時間は次の式を下回らない。

$$
T \ge \max_c \frac{W_c}{R_c}
$$

第 2 章 の式 $T \ge \max(F/P,\ B/BW)$ は、上の式で部品を演算器と DMA の 2 つにした特別な場合にあたる。部品が同時に働いても順番に働いても、この不等式は成り立つ。

等号になる条件も同じ形で、時間がいちばん長い部品が最初から最後まで最大のスループットで働き続け、ほかの部品の仕事がその時間に収まるときに限り一致する。部品が増えるほどそろいにくく、ある部品の出力を別の部品が待つ依存があれば、待つ部品に働けない時間が生じる。

# 部品の最大のスループット

下限には部品ごとの最大のスループット $R_c$ が要る。NeuronCore-v3 1 個について、公開されている [Trainium2 のアーキテクチャの値](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)と [NeuronCore-v3 の値](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)を、trn2.48xlarge での実測の値と並べる。GpSimd は扱わない。

| 部品 | 公開文書の値 | 仕事の数え方 | trn2.48xlarge での実測 |
|---|---|---|---|
| TensorE | 2.4 GHz、BF16 で 79 TFLOPS、double row の FP8 で 158 TFLOPS | 流す列の数をサイクルとして数える | BF16 の行列積 1,024 回、起動費用込みで約 72 TFLOPS |
| ScalarE | 1.2 GHz、FP32 で 1.2 TFLOPS | 処理する要素の数 | `[128, 512]` の ReLU 1 命令、ループ外の転送込みで約 0.34 µs |
| VectorE | 0.96 GHz、FP32 で 1.0 TFLOPS | 処理する要素の数 | 第 21 章 で測る |
| DMA | チップ全体の HBM が 2.9 TB/s、8 個の物理コアで共有 | 運ぶバイト数 | 物理コア 1 個、ほかのコア停止中に起動費用込みで約 407 GB/s |

$W_c$ と $R_c$ は同じ単位で数える。TensorE の仕事をサイクルで数えるなら $R_c$ は 2.4 GHz、FLOP で数えるなら 79 TFLOPS である。`[128, 128]` の行列を置いて 512 列流す行列積では、サイクルで約 0.213 µs、FLOP で約 0.212 µs とどちらでもほぼ同じ時間になる。この章では図の縦軸に合わせて FLOP で数え、2 つの数え方が食い違う場合は次の章で調べる。

double row は、FP8 の行列積で 1 サイクルに 2 行分のデータを流し、BF16 の 2 倍の演算性能を出す動かし方である。この章の測定は BF16 なので、比べる相手は 79 TFLOPS の線である。

この表を横軸に演算強度、縦軸に性能をとって両対数の目盛りで描くと、部品ごとの roofline が並ぶ。演算強度が低いカーネルでは HBM の帯域が、高いカーネルでは部品の演算性能が上限を決める。複数の部品を使うカーネルでは点も部品ごとに打ち、TensorE の点の横軸は TensorE の演算の回数を運ぶバイト数で割った値、ScalarE の点は分子を ScalarE の演算の回数に替えた値である。違う部品の演算の回数を足すと、比べる線が決まらなくなる。

![NeuronCore-v3 1 個の部品ごとの roofline。HBM の帯域 407 GB/s の線に対して、TensorE の FP8 double row は分かれ目 388 FLOP/バイトで 158 TFLOPS、TensorE の BF16 は分かれ目 194 で 79 TFLOPS、ScalarE の FP32 は分かれ目 2.9 で 1.2 TFLOPS、VectorE の FP32 は分かれ目 2.5 で 1 TFLOPS に達する](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roofline-components-ja.png)
*図 8-1: 部品ごとの roofline*

図から 2 つのことが読める。1 つ目は、TensorE の分かれ目が BF16 で約 194 FLOP/バイトと高いことである。重みの行列とベクトルの積は演算強度が約 1 FLOP/バイトで、分かれ目の約 194 分の 1 になる。図の上では HBM の帯域が上限を決めるが、これは TensorE が 79 TFLOPS を出せるという仮定に基づき、1 本だけ流すときにこの仮定が成り立つかは次の章で調べる。2 つ目は、分かれ目が ScalarE で約 2.9、VectorE で約 2.5 FLOP/バイトと低いことで、HBM から読んで行う要素ごとの演算は HBM の帯域が上限を決める。第 10 章 で測る ReLU が一例で、ScalarE の処理能力の約 770 GB/s に対し HBM からは約 407 GB/s しか届かず、HBM の帯域が上限になる。

ScalarE と VectorE は、1 要素あたり何 FLOP と数えるかが関数によって違うため、公開の TFLOPS から時間を出すのは難しい。そこでこの本では、要素の数あたりの時間を実測して部品のスループットとして使う。表の 0.34 µs は、後で 第 10 章 で見る `two_engines_act` のケースから出した値である。

DMA の 407 GB/s は、物理コア 1 個が 256 MiB を起動費用込みの 659.7 µs で読んだ `stream_256m_grid1` の値である。チップの 2.9 TB/s を 8 個で等しく分けると $2.9\ \text{TB/s} \div 8 \approx 363$ GB/s で、8 個が同時に読むときの平均帯域はこの値を超えない。この本では、どちらの値を使ったかを下限を出すたびに書く。

実測から決めたこれらのスループットは、起動の費用などを含む分だけ本当の最大より小さくなりやすく、小さい $R_c$ で割った時間は実測をわずかに下回ることもある。こうして出した時間を下限の見積もりと呼ぶ。

# ワークショップ: TensorE と DMA、どちらが時間を決めるか

:::message alert
**目標**: `matmul_rate_bf16` について、TensorE と DMA が少なくとも必要とする時間を別々に計算し、長い方が実測の時間をどこまで説明するかを確かめる。
:::

:::message
**問い**: このカーネルの時間の下限を決めるのは TensorE と DMA のどちらだろうか。流す前に、2 つの時間を紙の上で計算して予想しよう。
:::

:::details 答えの一例
部品ごとの時間は仕事の量を最大のスループットで割って計算し、TensorE は演算の回数 $F$、DMA は HBM と SBUF の間で運ぶバイト数 $B$ を使う。

`matmul_rate_bf16` は、最初に入力の `[128, 128]` と `[128, 512]` を HBM から読み、`nc_matmul` を 1,024 回繰り返した後、最後に `[128, 512]` を FP32 で HBM へ書き戻す。$F$ は 第 4 章 で数えたとおり $1.72 \times 10^{10}$ FLOP である。$B$ はこの 3 回の転送の合計で、$32{,}768 + 131{,}072 + 262{,}144 = 425{,}984$ バイトである。

$F \div 79\ \text{TFLOPS}$ と $B \div 407\ \text{GB/s}$ を計算し、長い方をこのカーネルの時間の下限とする。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_rate_bf16 2>/dev/null" | tee /tmp/nkiw-05a.jsonl
```

```bash
python3 - <<'EOF'
import json
P_TENSORE, BW = 79e12, 407e9
F = 1024 * 2 * 128 * 128 * 512
B = 128 * 128 * 2 + 128 * 512 * 2 + 128 * 512 * 4
t_tensor = F / P_TENSORE * 1e6
t_dma = B / BW * 1e6
bound = max(t_tensor, t_dma)
print(f"OI = {F / B:.0f} FLOP/byte, ridge = {P_TENSORE / BW:.0f} FLOP/byte")
print(f"{'case':16} {'correct':>7} {'TensorE[us]':>11} {'DMA[us]':>8} {'bound[us]':>9} {'measured[us]':>12} {'TFLOPS':>7} {'bound/meas':>10}")
for line in open("/tmp/nkiw-05a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    print(f"{r['case']:16} {str(r['correct']):>7} {t_tensor:11.1f} {t_dma:8.2f} {bound:9.1f} {t:12.1f} {F / t / 1e6:7.1f} {bound / t:10.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`TensorE[us]` と `DMA[us]` はそれぞれの部品が少なくとも必要とする時間、`bound[us]` はその長い方である。`measured[us]` は実測の時間、`TFLOPS` は実測の時間から出した性能、`bound/meas` は下限を実測で割った比である。

```text
OI = 40330 FLOP/byte, ridge = 194 FLOP/byte
case             correct TensorE[us]  DMA[us] bound[us] measured[us]  TFLOPS bound/meas
matmul_rate_bf16    True       217.5     1.05     217.5        238.5    72.0       0.91
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

2 つの部品のうち、下限を決めるのは［ア］である。実測の時間は下限より約［イ］µs 長い。HBM の帯域が 2 倍になったとすると、DMA の時間は約［ウ］µs 短くなるが、下限は［エ］。
:::

:::details 答えと解説
［ア］は TensorE、［イ］は 21.0、［ウ］は 0.52、［エ］は変わらない、である。

下限は長い方の時間で決まるので、短い方の DMA の帯域をいくら上げても動かない。実測と下限の差の 21.0 µs は、半分以上が起動の費用で、残りに周辺の転送や命令の準備が含まれる。`bound/meas` の 0.91 は、72.0 TFLOPS を 79 TFLOPS で割った値と同じである。時間で比べても性能で比べても、同じことを見ている。
:::

# 結果の考察

この章の本質は、カーネルの時間の下限は、いちばん長く働かなければならない部品が決める、ということである。部品ごとに仕事の量を最大のスループットで割り、出てきた時間を比べれば、どの部品を軽くすれば下限が下がるかが分かる。ほかの部品をいくら速くしても、下限は動かない。

ワークショップの行列積では、データを一度 SBUF に運んだ後、同じデータで計算を何度も繰り返した。そのため下限を決めたのは TensorE で、実測もその近くに来た。ただし、下限が教えるのは、これより速くはならないという線だけである。実測が下限から大きく離れているときは、部品どうしの待ちや起動の費用など、別の原因を探す必要がある。

今回の予想が当たったのは、TensorE に行列をいっぱいに置いて使ったからでもある。置く行列が小さくなり、演算の回数が減ったら、時間も同じだけ減るのだろうか。次の章では、stationary の形を変えて測り、TensorE の時間を本当に決めている量を突き止める。
