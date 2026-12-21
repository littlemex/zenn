---
title: "TensorE の時間は流す列の数で決まる"
---

# はじめに

第 7 章 では、TensorE の最大のスループットを公開文書の TFLOPS で表の値として置いた。しかし、TensorE は FLOP の数そのもので時間が決まる部品ではない。第 3 章 で見たとおり、TensorE は stationary の行列を格子に置き、moving の行列の列を流し込んで計算する systolic array である。この章では、TensorE の時間が FLOP ではなく流す列の数で決まることを、stationary の形を変えた測定で確かめ、コードから命令の数を数えて部品の下限を出す。

# TensorE の時間は列の数で決まる

TensorE は、stationary の行列を格子に置いたまま、moving の行列の列を 1 サイクルに 1 本ずつ流す。1 回の `nc_matmul` の命令で、stationary は最大で `[128, 128]`、moving は最大で `[128, 512]` である。流す列が $N$ 本なら、1 命令はほぼ $N$ サイクルかかる。stationary が 128 列でも 1 列でも、流す列の数は同じなので、時間も同じになる。

これを trn2.48xlarge で確かめた。行列積で掛けて足し合わせる軸を、縮める軸と呼ぶ。縮める軸の長さを $K = 1024$ とし、moving が 512 列の行列積を、stationary の列の数だけ変えて測った。1 命令が縮めるのは 128 なので、どちらのケースも命令は $1024 \div 128 = 8$ 回である。

| ケース | stationary の列 | FLOP | 時間 |
|---|---|---|---|
| `matmul_k1024_m128_n512` | 128 | $2 \times 1024 \times 128 \times 512 \approx 1.3 \times 10^{8}$ | 28.0 µs |
| `matmul_k1024_m1_n512` | 1 | $2 \times 1024 \times 1 \times 512 \approx 1.0 \times 10^{6}$ | 28.0 µs |

FLOP が 128 倍違っても、時間は同じ 28.0 µs だった。この 28.0 µs には、カーネルの起動と DMA の時間も入っている。TensorE の分は、8 命令で 1 命令 512 列なので $8 \times 512 \div (2.4 \times 10^{9}) \approx 1.7$ µs である。この 2 つのケースでは各 `nc_matmul` がその直前の DMA を待つので、TensorE の約 1.7 µs が DMA の待ちに隠れている可能性があり、この比較だけでは TensorE の時間を切り分けられない。そこで、データを SBUF に置いたまま行列積を繰り返す測定で比べる。stationary が `[128, 1]` で 256 命令の `two_engines_mm` は 74.3 µs、stationary が `[128, 128]` の行列積を 256 命令にした測定は全体で約 74.2 µs で、FLOP が 128 倍違っても時間はほぼ同じだった。

公開の 79 TFLOPS は、格子のすべてのセルを使う stationary が 128 列のときの値と読める。1 サイクルに $128 \times 128$ 個のセルが乗算と加算を 1 回ずつ行うと数えると、$2.4 \times 10^{9} \times 2 \times 128 \times 128 \approx 7.9 \times 10^{13}$ FLOP/秒で、公開の 79 TFLOPS と合う。stationary が 1 列なら、使うセルは格子の 128 分の 1 なので、FLOP で見た性能も 128 分の 1 になる。トークンを stationary に置く推論のカーネルでは、トークンが 1 個のとき、TensorE の FLOP で見た性能は $79 \div 128 \approx 0.6$ TFLOPS になる。このとき、407 GB/s の HBM に対する分かれ目も $194 \div 128 \approx 1.5$ FLOP/バイトまで下がり、重みとベクトルの積の演算強度である約 1 FLOP/バイトとの差は小さくなる。演算強度が分かれ目より低いので HBM から重みを読む時間が下限を決めることは変わらないが、TensorE の時間は HBM の時間の約 $1 \div 1.5 \approx 0.67$ 倍まで近づく。

だから TensorE の部品の下限、つまり TensorE の仕事 $W_{\text{TensorE}}$ を最大のスループット $R_{\text{TensorE}}$ で割った時間は、FLOP を TFLOPS で割るのではなく、流す列の数をクロックで割って出す。

$$
\frac{W_{\text{TensorE}}}{R_{\text{TensorE}}} = \frac{\text{命令の数} \times \text{1 命令で流す列の数}}{2.4 \times 10^{9}\ \text{サイクル/秒}}
$$

# コードで命令を数える

TensorE の最大のスループットを実測で確かめるために、データを SBUF に置いたまま行列積を何度も繰り返すカーネル [`matmul_rate`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L94-L113) を書いた。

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

最初の 2 回の `dma_copy` で、stationary の `[128, 128]` と moving の `[128, 512]` を SBUF に 1 回だけ運ぶ。そのあとのループで、同じ 2 枚を使った `nc_matmul` を `reps` 回、ここでは 1,024 回繰り返す。結果は PSUM の同じ場所に足し込む。最後に VectorE で PSUM から SBUF に写し、HBM に書く。転送は最初と最後だけなので、時間のほとんどは TensorE の仕事になる。

コードから TensorE の仕事を数える。命令は 1,024 回で、1 命令で 512 列を流すので、流す列は合計で $1024 \times 512 = 524{,}288$ 本である。部品の下限は次のとおりである。

$$
\frac{524{,}288}{2.4 \times 10^{9}} \approx 218\ \mu\text{s}
$$

# ワークショップ: stationary の列を変えて測る

:::message alert
**目標**: stationary の列の数が 128 倍違っても、流す列の数が同じなら TensorE の時間は変わらないことを確かめる。
:::

:::message
**問い**: FLOP ではなく流す列の数が時間を決めることを確かめるには、何をそろえて何を変えたケースを比べればよいだろうか。
:::

:::details 答えの一例
縮める軸の長さ $K$ と moving の列数を固定し、stationary の列の数だけを変えた 2 つのケースを比べる。流す列の数が同じなら、FLOP が何倍違っても時間は変わらないはずである。

この章では、$K = 1024$、moving が 512 列で、stationary が 128 列の `matmul_k1024_m128_n512` と、stationary が 1 列の `matmul_k1024_m1_n512` を使う。どちらも命令は $1024 \div 128 = 8$ 回で、流す列は合計 $8 \times 512 = 4{,}096$ 本である。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-05b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-05b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_k1024_m128_n512 matmul_k1024_m1_n512 2>/dev/null" | tee /tmp/nkiw-05b.jsonl
```

```bash
python3 - <<'EOF'
import json
K, N = 1024, 512
STATIONARY_COLS = {"matmul_k1024_m128_n512": 128, "matmul_k1024_m1_n512": 1}
print(f"{'case':24} {'correct':>7} {'stationary cols':>15} {'FLOP':>12} {'measured[us]':>13}")
rows = []
for line in open("/tmp/nkiw-05b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    m = STATIONARY_COLS[r["case"]]
    f = 2 * K * m * N
    t = r["device_us_mean"]
    rows.append((r["case"], r["correct"], m, f, t))
    print(f"{r['case']:24} {str(r['correct']):>7} {m:15} {f:12} {t:13.1f}")
t0, t1 = rows[0][4], rows[1][4]
f0, f1 = rows[0][3], rows[1][3]
print(f"FLOP ratio = {f0 / f1:.0f}, time ratio = {t0 / t1:.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`stationary cols` は stationary の列の数、`FLOP` はそのケースの演算の回数、`measured[us]` はデバイスの時計の平均である。最後の行に、2 つのケースの FLOP の比と時間の比を示す。

```text
case                     correct  stationary cols          FLOP  measured[us]
matmul_k1024_m128_n512      True              128     134217728          28.0
matmul_k1024_m1_n512        True                1        1048576          28.0
FLOP ratio = 128, time ratio = 1.00
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

2 つのケースの FLOP の比は［ア］倍だが、時間の比は［イ］である。これは、どちらのケースも流す列の数が同じ［ウ］本だからである。
:::

:::details 答えと解説
［ア］は 128、［イ］は 1.00、［ウ］は 4,096、である。

stationary が 128 列でも 1 列でも、1 命令が流す moving の列は 512 本で、命令は 8 回ある。流す列の合計が同じ 4,096 本なら、格子のどれだけのセルを使っているかに関わらず、TensorE の時間は変わらない。FLOP で見た性能だけを比べると、stationary が 1 列のケースは 128 分の 1 の性能にしか見えないが、これは格子を使い切っていないからであり、TensorE が遅く働いているからではない。
:::

# 結果の考察

この章の本質は、TensorE の時間が演算の回数ではなく、格子に流す列の数で決まることである。入力の形を変えて演算の回数を変えても、流す列の数が同じなら時間は変わらない。前の章で測った行列積のケースも、この列の数の数え方でほぼ上限どおりに説明できる。TensorE の仕事を列の数で数えるこの考え方は、stationary を小さくするカーネル、たとえばトークン 1 個をまとめて処理するカーネルの性能の上限を見積もるときに重要になる。TensorE 単体の性能の上限は列の数で出せるようになったが、実際のカーネルには行列積のほかに要素ごとの演算が並ぶことが多い。次の章では、互いの結果を使わない 2 つの演算を同時に動かしたときに、性能の上限と実測がどう変わるかを見る。
