---
title: "TensorE だけのスループットを測る"
---

# はじめに

コピー機で 1 枚だけ刷ると、かかる時間のほとんどは機械が刷り始められる状態になるのを待つ時間で、紙を刷るスループットは分からない。原稿を置いたまま 1,024 枚続けて刷れば、待ち時間は 1,024 枚で分け合うことになり、1 枚あたりの時間は機械が本来刷るスループットに近づく。待ち時間を別に測って引けば、さらに近づく。

第 17 章 と 第 18 章 で測った小さな行列積は、1 枚だけ刷ったコピーにあたる。起動と DMA の時間が TensorE の時間よりずっと長く、TensorE 自身のスループットは見えなかった。この章では、入力を SBUF に置いたまま同じ行列積を 1,024 回続け、TensorE そのもののスループットを測る。

# matmul_rate: 行列積だけを繰り返す

TensorE そのもののスループットを測るには、起動の時間が全体に占める割合を小さくする必要がある。そこで、入力を 1 回だけ SBUF に運び、同じ行列積を 1,024 回続けるカーネルを書く。docstring は省いて示す。

```python
def matmul_rate(st, mv, reps=1024, double_fp8=False):
    s = nl.ndarray(st.shape, dtype=st.dtype, buffer=nl.sbuf)
    m = nl.ndarray(mv.shape, dtype=mv.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=st)
    nisa.dma_copy(dst=m, src=mv)
    ps = nl.ndarray((st.shape[-1], mv.shape[-1]), dtype=nl.float32, buffer=nl.psum)
    mode = nisa.matmul_perf_mode.double_row if double_fp8 else nisa.matmul_perf_mode.none
    for i in range(reps):
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0, perf_mode=mode)
    c = nl.ndarray(ps.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray(ps.shape, dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=c)
    return out
```

[kernels/shapes.py の matmul_rate](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L94-L113)

`st` は $[128, 128]$、`mv` は $[128, 512]$ で、どちらも最大の大きさである。ループの中では DMA を出さず、SBUF に置いたままの `s` と `m` で `nc_matmul` を 1,024 回出す。結果は同じ PSUM の `ps` に足し込み続けるので、最後の `ps` は $1{,}024 \times s^{\top} m$ になる。足し込みにすれば、1,024 回すべてが結果に効くので、NumPy で計算した $1{,}024 \times s^{\top} m$ と比べることで、1,024 回実行されたことを確かめられる。入力には $-2$ から $2$ の整数を使う。この範囲の整数は BF16 でも FP8 でも誤差なく表せるので、相対誤差 $10^{-6}$ という厳しい許容誤差で比べられる。`perf_mode` の引数は、FP8 の `double_row` モードを使うためのもので、第 55 章 で扱う。この章では `none` である。

# ワークショップ: BF16 と FP8 で 1,024 回測る

:::message alert
**目標**: SBUF に置いたままの BF16 の行列積を詰め込めば、公開値の 79 TFLOPS に近づくこと、そして `perf_mode=none` では FP8 が BF16 と同じ時間になることを確かめる。
:::

:::message
**問い**: 公開値の 79 TFLOPS は、TensorE が休まず動いたときの値である。これと比べるには、起動込みと起動抜きのどちらの時間を使うのがよいだろうか。もう一方の時間からは何が分かるだろうか。また、FP8 にすると行列積の時間は半分になるだろうか。予想を立て、何を比べれば確かめられるかも考えてみよう。
:::

:::details 答えの一例
公開値と比べるのは、起動抜きの時間で出した TFLOPS である。公開値には起動の時間が含まれていないからである。起動込みの TFLOPS からは、カーネル全体として実際に得られる性能が分かり、2 つの差が起動の影響の大きさになる。FP8 については、2 つのケースの命令の数と行列の大きさが同じなので、`measured` をそのまま比べればよい。FP8 で 1 サイクルの演算量が 2 倍になるなら行列積の時間は約半分になり、変わらないなら同じ時間になる。

測る前に、時間を式で予想しておく。moving の列数を $N = 512$ とすると、TensorE はおよそ $\max(N, 64)$ サイクルおきに次の行列積を始められる。2.4 GHz の時計で 1 命令あたり $512 \div 2.4 \approx 213.3$ ns である。第 11 章 で測った起動の目安 14.4 µs を使うと、全体の時間は次のようになる。

$$
T \approx 14.4 + 1{,}024 \times 0.2133 \approx 232.8\ \text{µs}
$$

行列積が 1 回だけなら起動が時間の約 99 % を占めるが、1,024 回なら約 6 % まで下がる。これが 1,024 回繰り返す理由である。また、1 命令の演算量 $2 \times 128 \times 128 \times 512$ FLOP を 213.3 ns で割ると 78.6 TFLOPS になり、公開値の 79 TFLOPS とほぼ一致する。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目の枠の 1 行目は BF16 と FP8 の 2 つのケースを実行し、結果を `/tmp/nkiw-08b.jsonl` に書く。2 行目は、小さなデータをコピーするだけの `copy_f512` を実行し、結果を `/tmp/nkiw-launch.jsonl` に書く。`copy_f512` の時間はほとんどが起動の時間なので、これを起動の目安として使うが、わずかなコピーの時間も含むため、起動だけの正確な値ではない。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_rate_bf16 matmul_rate_fp8 2>/dev/null" | tee /tmp/nkiw-08b.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
PEAK = 79.0
LAUNCH = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
REPS = 1024
FLOP = REPS * 2 * 128 * 128 * 512
print(f"{'case':20} {'correct':>7} {'measured[us]':>13} {'incl[TFLOPS]':>13} {'excl[TFLOPS]':>13} {'incl[% of P]':>13} {'excl[% of P]':>13}")
for line in open("/tmp/nkiw-08b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    incl = FLOP / (t * 1e-6) / 1e12
    excl = FLOP / ((t - LAUNCH) * 1e-6) / 1e12
    print(f"{r['case']:20} {str(r['correct']):>7} {t:13.1f} {incl:13.1f} {excl:13.1f} {incl / PEAK * 100:13.1f} {excl / PEAK * 100:13.1f}")
EOF
```
:::

コマンドの結果の一例を示す。`measured` はデバイスの時計で 20 回測った時間の平均である。`incl` は起動込みの時間で、`excl` は `measured` から `copy_f512` の実測時間を引いた時間で計算した TFLOPS である。`% of P` の P は公開値の 79 TFLOPS を表し、その何 % が出たかを示す。

```text
case                 correct  measured[us]  incl[TFLOPS]  excl[TFLOPS]  incl[% of P]  excl[% of P]
matmul_rate_bf16        True         238.3          72.1          76.7          91.3          97.1
matmul_rate_fp8         True         238.1          72.2          76.8          91.3          97.2
```

:::message
**穴埋め問題**: 結果の表を読み、必要なら計算して空欄を埋めよう。

BF16 の TFLOPS は、起動込みでは公開値の［ア］%、起動抜きでは［イ］% である。BF16 の `measured` から起動の時間を引いて 1,024 で割ると、1 命令あたり約［ウ］ns になり、予想の 213.3 ns より約［エ］% 長い。BF16 と FP8 の `measured` の差は［オ］µs で、全体に対してはわずか［カ］% にすぎない。
:::

:::details 答えと解説
［ア］は 91.3、［イ］は 97.1、［ウ］は 219、［エ］は 3、［オ］は 0.2、［カ］は 0.1 である。この程度の差では、BF16 と FP8 の時間に意味のある違いがあるとは言えない。

![TensorE だけを測ったBF16とFP8のスループット。起動込みで約72 TFLOPS、起動を引いて約77 TFLOPS、公開値の79 TFLOPSに対してそれぞれ約91%、約97%。perf_mode=noneのFP8はBF16とほぼ同じ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/matmul-rate-ja.png)
*図 19-1: TensorE だけを測ったスループット*

起動を引いた約 224.0 µs を 1,024 で割ると、1 命令あたり約 219 ns で、予想の 213.3 ns より約 3 % 長い。この差には、行列積の間隔そのもののずれと、1 回しか出さない DMA や PSUM からの書き出しの時間が混ざっている。

2 つを分けるには、回数を変えて測り、時間の差を取ればよい。どちらの測定にも同じだけ含まれる起動と DMA の時間は、引き算で消える。8,192 回では、起動を含めて 1 命令あたり 218 ns、全体で約 1,785.7 µs だった。

$$
\frac{1{,}785.7 - 238.3}{8{,}192 - 1{,}024} \approx 0.216\ \text{µs} = 216\ \text{ns}
$$

neuron-explorer で命令の列を見ても、行列積は 216 ns おきに始まっていた。1 命令は始まりから終わりまで 379 ns かかるが、前の命令が終わる前に次の命令が始まるので、スループットを決めるのは 379 ns ではなく 216 ns の間隔である。この間隔から求めたスループットは約 77.7 TFLOPS で、公開値の約 98 % にあたる。

同じカーネルの回数を 9,472 回まで増やしても、1 命令あたり 218 ns のままだったが、9,536 回以上では 641〜642 ns に延びた。詳しくは 第 41 章 で扱う。そのため、この章の約 77.7 TFLOPS は、このカーネルとこの測定環境での、9,472 回までの命令の列についての値である。

公開値では cFP8 が BF16 の 2 倍の 158 TFLOPS だが、`perf_mode=none` の FP8 では TensorE は BF16 と同じ $128 \times 128$ の行列を置き、1 サイクルに同じ回数の積和を行うので、速くならない。この 2 倍に近づくには、1 命令で 2 倍の行を扱う `double_row` モードを使う。第 55 章 で実際に測る。
:::

# 結果の考察

この章の本質は、起動の影響を小さくすれば、TensorE は公開されている演算性能にかなり近いところまで出せることである。入力を一度だけ運び、同じ行列積をひたすら繰り返すカーネルで測ると、BF16 でも、同じ命令を使う FP8 でも、測定のばらつきの範囲で同じ演算性能になった。型を小さくしただけでは演算性能そのものは上がらず、運ぶバイト数が減るだけだということである。

もう 1 つ分かったのは、命令の列が長くなりすぎると、ある回数を境に 1 命令あたりの時間が約 3 倍に延びることである。境界を超えると、どの行列積も 1 つ前の行列積が終わるまで始まらなくなり、重ねて実行できなくなる。この重なりの仕組みは 第 41 章 で詳しく見る。

残る問いは、流し込む側の列の本数をそろえたまま、置きっぱなしにする側の行列を小さくしていっても、同じだけの演算性能が出るかどうかである。トークンを 1 個ずつ作る decode の段階では、どちらの行列を置きっぱなしにするかを選ぶ余地があり、この選び方が性能を左右する。次の章でこの選び方を実機で測る。
