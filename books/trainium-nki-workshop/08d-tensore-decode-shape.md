---
title: "decode の形と TensorE の時間の下限"
---

# はじめに

宅配便の仕分け場で、同じ台車に大きな荷物を 1 個積むのと小さな荷物を 1 個積むのとで、台車を押して運ぶ時間がほとんど変わらないことがある。時間を決めるのは荷物の重さではなく、台車の移動そのものにかかる時間だからである。第 15 章 で見た TensorE の命令も同じで、1 命令の時間は moving の列数だけで決まり、どちらの行列を stationary に置くかで、同じ時間に計算される FLOP の数が大きく変わる。LLM のデコード、つまりトークンを 1 個ずつ作る段階では、この選び方が性能に直結する。この章では、トークンを stationary に置く場合と重みを stationary に置く場合を数え比べ、TensorE の時間の下限をまとめる式を作る。

# 同じ FLOP の数でも時間は形で決まる

$\max(N, 64)$ サイクルという式は moving の列の数 $N$ だけで決まり、縮約の次元 $K$ も stationary の列の数 $M$ も出てこない。この式に従えば、stationary が $[128, 128]$ でも $[128, 1]$ でも、moving の列が 512 本なら命令 1 回は 512 サイクルかかる。

トークン 1 個の入力ベクトル $x$ に重み $W$ を掛けるとき、$x$ を stationary に置けば $M = 1$ で、重みの列を moving として流すことになる。このとき命令 1 回の FLOP の数は $2 \times 128 \times 1 \times 512$ で、最大のときの 128 分の 1 である。それでも 512 サイクルかかるので、FLOP で数えた演算性能は約 0.6 TFLOPS になる。この命令の FLOP の数 $2 \times 128 \times 1 \times 512 \approx 1.31 \times 10^{5}$ を公開値の 79 TFLOPS で割ると約 1.7 ns になる。この値も時間の下限としては正しい。しかし、トークンを stationary に置くこの並べ方では、$\max(N, 64)$ の目安から出る 1 命令あたりの約 213 ns の約 128 分の 1 しかなく、見積もりに使うには小さすぎる。実際の時間に近い下限は、流す列の本数をサイクルとして数え、クロックの周波数で割って出す。

$$
t_{\text{TensorE}} \ge \sum_{\text{命令}} \frac{\max(N, 64)}{2.4\,\text{GHz}}
$$

$t_{\text{TensorE}}$ は TensorE の時間で、和は命令の列の全体でとる。この式は、$\max(N, 64)$ の目安に従った場合の、どちらを moving にして何命令に分けるかを決めたあとの、その命令の列に対する時間の下限である。等号に近づくのは、命令が隙間なく続く場合である。命令の並べ方を変えれば、下限そのものが変わる。

# 2 つの置き方を数える

トークンが $T \le 128$ 個のデコードを考える。トークンを stationary に置き、重みを moving として流すと、時間は重みの列の数で決まり、この数え方ではトークンの数で変わらない。重みを stationary に置き、トークンを moving にすると、命令 1 回は $\max(T, 64)$ サイクルで済む。その代わりに、命令 1 回で作れる出力がトークン 1 個あたり 512 個から 128 個に減るので、同じ 512 個の出力を作る命令の数は、トークンを stationary に置く場合の 4 倍になる。縮約の次元の 128 行分について、2 つの置き方のサイクルを並べると次の表になる。

| 置き方 | 命令 1 回のサイクル | トークン 1 個あたりの出力 | 出力 512 個あたりのサイクル |
|---|---|---|---|
| トークンを stationary、重みを moving | $512$ | 512 個 | $512$ |
| 重みを stationary、トークンを moving | $\max(T, 64)$ | 128 個 | $4 \times \max(T, 64)$ |

サイクルの合計は、トークンを stationary に置く場合の $4 \times \max(T, 64) \div 512 = \max(T, 64) \div 128$ 倍である。$T \le 64$ なら $64 \div 128$ で半分になる。ただし eviction の回数も同じく 4 倍になる。出力の向きも、トークンを stationary に置く場合の $[T, N]$ から $[N, T]$ に変わる。この 2 つの置き方の実測は 第 33 章 で扱う。

# ワークショップ: M=1 の行列積を測る

:::message alert
**目標**: stationary が $[128, 1]$ の行列積でも、1 命令あたりの時間が $M = 128$ の場合とほぼ変わらないことを実機で確かめる。
:::

:::message
**問い**: $M = 1$ のケースをどう用意し、第 17 章 で測った $M = 128$ の `matmul_rate_bf16` と何を比べれば、命令 1 回の時間が $M$ によらないことを確かめられるだろうか。
:::

:::details 答えの一例
第 26 章 の[カーネル `two_engines`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py) の行列積だけのモードを使う。このモードは、stationary が $[128, 1]$、moving が $[128, 512]$ の BF16 の行列積を 256 回続ける。起動の約 16 µs を引いた時間を 256 で割った 1 命令あたりの時間を、第 17 章 で `matmul_rate_bf16` から出した $M = 128$ の 1 命令あたりの時間と比べる。$\max(N, 64)$ サイクルの式が正しければ、$N = 512$ がそろっている以上、この 2 つはほぼ同じになると予想できる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで `two_engines_mm` を実行し、結果の JSON を `/tmp/nkiw-08c.jsonl` に書く。2 つ目のコマンドで、その JSON から 1 命令あたりの時間を計算し、$M = 128$ の基準値と比べる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-08c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-08c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r two_engines_mm 2>/dev/null" | tee /tmp/nkiw-08c.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH = 16.0
REPS = 256
M128_BF16_US = 240.1
M128_REPS = 1024
ref_ns = (M128_BF16_US - LAUNCH) / M128_REPS * 1e3
flop_per_instr = 2 * 128 * 1 * 512
print(f"{'case':16} {'correct':>7} {'measured[us]':>13} {'per_instr[ns]':>14} {'ref_m128[ns]':>13} {'ratio':>6} {'TFLOPS':>7}")
for line in open("/tmp/nkiw-08c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    per_instr_ns = (t - LAUNCH) / REPS * 1e3
    tflops = flop_per_instr / (per_instr_ns * 1e-9) / 1e12
    print(f"{r['case']:16} {str(r['correct']):>7} {t:13.1f} {per_instr_ns:14.1f} {ref_ns:13.1f} {per_instr_ns / ref_ns:6.2f} {tflops:7.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`correct` が `true` なら、デバイスの結果が NumPy の答えと決めた誤差の範囲で一致している。`measured` がデバイスの時計で 20 回測った平均。`per_instr` が起動を引いた時間を 256 で割った 1 命令あたりの時間、`ref_m128` が 第 17 章 の $M = 128$ から出した基準値、`ratio` が両者の比、`TFLOPS` は `per_instr` を命令 1 回の FLOP の数で割った、FLOP で数えた演算性能である。

```text
case             correct  measured[us]  per_instr[ns]  ref_m128[ns]  ratio  TFLOPS
two_engines_mm      true          74.3          227.7         218.8   1.04    0.58
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$M = 1$ の 1 命令あたりの時間は、$M = 128$ の基準値より約［ア］倍長い。これは命令 1 回の時間が［イ］だけで決まり、stationary の列数 $M$ には［ウ］という式と、小さな差の範囲で合っている。一方、FLOP で数えた演算性能は約 0.58 TFLOPS で、「同じ FLOP の数でも時間は形で決まる」の節で $\max(N, 64)$ の式から計算した約［エ］TFLOPS に近い。
:::

:::details 答えと解説
［ア］は 1.04、［イ］は moving の列数 $N$、［ウ］はほとんどよらない、［エ］は 0.6 である。

`two_engines_mm` はこの行列積のほかに DMA 5 回、memset 2 回、eviction 1 回を出しており、その時間も `per_instr` の 227.7 ns に入っている。回数をそろえて比べると、`matmul_rate` を 256 回にした $M = 128$ の測定は起動を含めて 1 命令あたり 290 ns で、`two_engines_mm` の $74.3 \div 256 \approx 290$ ns と同じだった。約 4% の差は、この付随する命令の分と、$\max(N, 64)$ があくまで目安であることの両方を含んでいて、この測定では分けていない。
:::

# 結果の考察

この章の本質は、置きっぱなしにする側の行列をトークン 1 個分まで小さくするという、もっとも極端な置き方でも、これまでの章で確かめた結論が崩れないことを確かめた点にある。流し込む側の列の本数さえそろえれば、1 命令の時間はほとんど変わらない。これは、トークンを 1 個ずつ作る decode の段階でも、どちらの行列を置きっぱなしにするかを自由に選べて、その選び方自体は計算にかかる時間を大きく変えないことを意味する。

この章までの 3 つの章を通して分かったのは、TensorE の時間の下限は演算の回数ではなく命令のサイクル数で数えるべきだということ、そしてその下限に実際に近づけるのは、データをメモリから運びっぱなしにせず、計算器の中に置いたままにしたときだけだということである。置き方そのものが性能にどう効くかの実測による比較は 第 33 章 で、下限に近づけるための転送の工夫は 第 31 章 で扱う。次の章では、行列積の結果に関数をかける ScalarE と、要素どうしの演算をする VectorE を見ていく。
