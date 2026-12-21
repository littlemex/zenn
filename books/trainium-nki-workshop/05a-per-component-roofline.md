---
title: "部品ごとの roofline"
---

# はじめに

第 2 章 の roofline は、演算器が 1 つ、帯域が 1 つの機械を考えて出せる性能の上限を見積もるモデルで、この本ではそれを時間の下限として読んだ。チップの仕様書の数字で概算するなら、その形で足りる。しかし、第 4 章 で見たとおり、物理コアは TensorE、VectorE、ScalarE、GpSimd、DMA という、別々に動く部品でできている。下限と実測の差がどこから来るかを細かく議論するには、コアの中身を部品に分けて整理する必要がある。この章では、部品ごとに下限を出し、それを組み合わせてカーネル全体の下限を出す方法を説明する。そのうえで、部品の最大のスループットを公開文書と実測で決める。

# 部品が複数あるときの下限

コアの部品を $c = 1, 2, \ldots$ と番号で呼ぶ。カーネルが部品 $c$ にさせる仕事の量を $W_c$ とする。部品 $c$ が単位時間に進められる仕事の量の最大、つまり最大のスループットを $R_c$ とする。仕事の量の単位は部品ごとに違ってよい。TensorE ならサイクルの数、DMA ならバイト数、ScalarE なら要素の数である。

それぞれの部品は、最大のスループットを超えて仕事を進められない。だから、部品 $c$ は少なくとも $W_c / R_c$ の時間だけ働く。カーネルはすべての部品の仕事を終えなければならないので、時間は次の式を下回らない。

$$
T \ge \max_c \frac{W_c}{R_c}
$$

第 2 章 の式は $T \ge \max(F/P,\ B/BW)$ だった。演算の回数 $F$ を演算性能 $P$ で割った時間と、運ぶバイト数 $B$ を帯域 $BW$ で割った時間の、長い方である。これは、上の式で部品を演算器と DMA の 2 つにした特別な場合にあたる。同じ論証なので、部品が同時に働いても順番に働いても、この不等式は成り立つ。

等号になる条件も同じ形である。時間がいちばん長い部品が最初から最後まで最大のスループットで働き、ほかのすべての部品の仕事がその時間の中に収まるときに限り、時間は下限に一致する。部品が増えると、この条件はそろいにくくなる。ある部品の出力を別の部品が待つ依存があると、待つ部品は働けない時間を持つからである。

# 部品の最大のスループット

下限を出すには、部品ごとの最大のスループット $R_c$ が要る。NeuronCore-v3 1 個について、公開されている [Trainium2 のアーキテクチャの値](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)と [NeuronCore-v3 の値](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)を、trn2.48xlarge での実測の値と並べる。GpSimd はこの章では扱わないので、表には入れていない。

| 部品 | 公開文書の値 | 仕事の数え方 | trn2.48xlarge での実測 |
|---|---|---|---|
| TensorE | 2.4 GHz、BF16 で 79 TFLOPS、double row の FP8 で 158 TFLOPS | 流す列の数をサイクルとして数える | BF16 の行列積 1,024 回で、起動の費用を含めて約 72 TFLOPS |
| ScalarE | 1.2 GHz、FP32 で 1.2 TFLOPS | 処理する要素の数 | `[128, 512]` の ReLU 1 命令が、ループの外の転送を含む見積もりで約 0.34 µs |
| VectorE | 0.96 GHz、FP32 で 1.0 TFLOPS | 処理する要素の数 | 第 20 章 で測る |
| DMA | チップの HBM が 2.9 TB/s | 運ぶバイト数 | 物理コア 1 個で、ほかのコアが止まっている間に、起動の費用を含めて約 407 GB/s |

この表を横軸に演算強度、縦軸に性能をとって両対数の目盛りで描くと、部品ごとの roofline が並ぶ。横軸は HBM から読む 1 バイトあたりの演算の回数で、演算強度が低いカーネルでは HBM の帯域が、高いカーネルでは部品の演算性能が上限を決める。

![NeuronCore-v3 1 個の部品ごとの roofline。HBM の帯域 407 GB/s の線に対して、TensorE の FP8 double row は分かれ目 388 FLOP/バイトで 158 TFLOPS、TensorE の BF16 は分かれ目 194 で 79 TFLOPS、ScalarE の FP32 は分かれ目 2.9 で 1.2 TFLOPS、VectorE の FP32 は分かれ目 2.5 で 1 TFLOPS に達する](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roofline-components-ja.png)
*図 8-1: 部品ごとの roofline*

図から 2 つのことが読める。1 つ目は、TensorE の分かれ目が BF16 で約 194 FLOP/バイトと高いことである。トークン 1 個の推論は、重みの行列とベクトルの積である。BF16 の重みは 1 要素が 2 バイトで、1 要素につき乗算と加算の 2 FLOP を使うので、演算強度は約 1 FLOP/バイトになる。この値は分かれ目の約 194 分の 1 であるため、重みを stationary に置く場合は HBM から重みを読む時間が下限を決める。2 つ目は、分かれ目が ScalarE で約 2.9 FLOP/バイト、VectorE で約 2.5 FLOP/バイトと低いことである。1 要素あたり数 FLOP の要素ごとの演算は、データを HBM から読んでくるなら HBM の帯域が上限を決める。この章で実測する ReLU は FP32 の 65,536 要素、つまり 262,144 バイトを約 0.34 µs で処理し、バイトに直すと約 770 GB/s で、407 GB/s の約 1.9 倍にとどまる。データがすでに SBUF にあるなら HBM は関係なく、ScalarE や VectorE のスループットそのものが上限になる。

ScalarE と VectorE の公開の TFLOPS から時間を出すのは難しい。1 要素あたり何 FLOP と数えるかが、関数によって違うからである。そこでこの本では、ScalarE と VectorE については、要素の数あたりの時間を実測して、部品のスループットとして使う。実測の値で割った時間は、厳密な下限ではなく下限の見積もりである。表の 0.34 µs は、後で 第 10 章 で見る `two_engines_act` のケースから出した値である。

DMA の 407 GB/s は、物理コア 1 個が 256 MiB を、起動の費用を含む 659.7 µs で読んだ `stream_256m_grid1` から出した値である。チップの 2.9 TB/s を、チップ 1 個に載る 8 個の物理コアで等しく分けると $2.9\ \text{TB/s} \div 8 \approx 363$ GB/s である。8 個の物理コアがすべて同時に読むときは、1 個あたりの平均の帯域はこの値を超えない。この本では、どちらの値を使ったかを、下限を出すたびに書く。

# ワークショップ: TensorE の実測を部品の roofline の上に置く

:::message alert
**目標**: `matmul_rate_bf16` の演算強度が部品ごとの roofline の分かれ目よりずっと右にあり、TensorE の天井に沿った点になっていることを確かめる。
:::

:::message
**問い**: あるケースが部品ごとの roofline のどこに乗るかを確かめるには、何を数えて、図のどの軸と比べればよいだろうか。
:::

:::details 答えの一例
そのケースの演算の回数 $F$ と、HBM と SBUF の間で運ぶバイト数 $B$ をコードから数え、$F/B$ を演算強度として横軸に置く。縦軸には、実測の時間から出した性能 $F/T$ を置き、図 8-1 の TensorE BF16 の線と比べる。

`matmul_rate_bf16` は、最初と最後に `[128, 128]` と `[128, 512]` を 1 回ずつ転送し、その後は SBUF に置いたまま `nc_matmul` を 1,024 回繰り返す。$F$ は 第 4 章 で数えたとおり $1.72 \times 10^{10}$ FLOP、$B$ は転送した 2 枚の分だけである。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-05a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-05a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_rate_bf16 2>/dev/null" | tee /tmp/nkiw-05a.jsonl
```

```bash
python3 - <<'EOF'
import json
P_TENSORE, BW = 79e12, 407e9
RIDGE = P_TENSORE / BW
F = 1024 * 2 * 128 * 128 * 512
B = 128 * 128 * 2 + 128 * 512 * 2
OI = F / B
print(f"ridge = {RIDGE:.0f} FLOP/byte, OI = {OI:.0f} FLOP/byte, OI/ridge = {OI / RIDGE:.0f}")
print(f"{'case':16} {'correct':>7} {'measured[us]':>13} {'TFLOPS':>7} {'TFLOPS/peak':>11}")
for line in open("/tmp/nkiw-05a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    tflops = F / (t * 1e-6) / 1e12
    print(f"{r['case']:16} {str(r['correct']):>7} {t:13.1f} {tflops:7.1f} {tflops / (P_TENSORE / 1e12):11.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`ridge` は TensorE BF16 の分かれ目、`OI` はこのケースの演算強度、`OI/ridge` はその比である。`TFLOPS` は性能、`TFLOPS/peak` はそれを公開値の 79 TFLOPS で割った比である。

```text
ridge = 194 FLOP/byte, OI = 104858 FLOP/byte, OI/ridge = 541
case             correct  measured[us]  TFLOPS  TFLOPS/peak
matmul_rate_bf16    True         240.1    71.6         0.91
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`matmul_rate_bf16` の演算強度は分かれ目の約［ア］倍で、図 8-1 の横軸では分かれ目よりずっと右に位置する。この位置では、roofline の上限は HBM の帯域ではなく［イ］の 79 TFLOPS で決まる。実測の性能は公開値の約［ウ］倍だった。
:::

:::details 答えと解説
［ア］は 541、［イ］は TensorE、［ウ］は 0.91、である。

演算強度が分かれ目よりはるかに右にあるケースでは、roofline の上限は演算性能 $P$ の水平な線で決まり、HBM の帯域をいくら上げても性能は変わらない。図 8-1 で `matmul_rate_bf16` の点を置くと、TensorE BF16 の水平な線の上、分かれ目よりずっと右になる。実測の性能はその上限の 91% で、起動の費用と周辺の転送を含めたままの値であることを思い出せば、第 4 章 で見た差と同じ説明になる。
:::

# 結果の考察

この章の本質は、部品ごとに roofline を引くと、あるケースがどの部品の性能で頭打ちになっているかが見える、ということである。ワークショップで確かめたケースは、運ぶバイト数に対して演算の回数が多く、部品ごとの roofline の上では TensorE の天井に乗る点になった。そこでは、HBM の帯域をいくら上げても性能は変わらない。部品ごとに性能の上限を見積もる式は立ったが、TensorE の仕事の量を演算の回数で数えてよいのかは、まだ確かめていない。次の章では、TensorE が実際には演算の回数ではなく別の量で時間を決めていることを、stationary の形を変えた測定で確かめる。
