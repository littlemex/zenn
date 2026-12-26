---
title: "TensorE の時間は流す列の数で決まる"
---

# はじめに

ベルトコンベアの脇に検査員が並び、流れてくる品物を 1 個ずつ検査する場面を考える。1 分間に流れる品物の数はベルトが決め、検査員を増やしても変わらない。検査員を減らしても同じで、空いた検査台がただ待つだけである。

第 8 章 では、TensorE の最大のスループットを公開文書の TFLOPS で表の値として置いた。しかし、TensorE は FLOP の数そのもので時間が決まる部品ではない。第 4 章 で見たとおり、TensorE は stationary の行列を格子に置き、moving の行列の列を流し込んで計算する systolic array である。ベルトに当たるのが moving の列、検査員に当たるのが stationary の列で、流れる列の数が時間を決め、使う検査員の数では決まらない。この章では、TensorE の時間が FLOP ではなく流す列の数で決まることを、stationary の形を変えた測定で確かめ、コードから命令の数を数えて部品の下限を出す。

# TensorE の時間は列の数で決まる

TensorE は、BF16 を通常の設定で計算するとき、stationary の行列を格子に置いたまま、moving の行列の列を最大で 1 サイクルに 1 本流す。1 回の `nc_matmul` の命令で、stationary は最大で `[128, 128]`、moving は最大で `[128, 512]` である。流す列が $N$ 本なら、1 命令はほぼ $N$ サイクルかかる。この本では、第 4 章 の文書どおり、TensorE のクロックを 2.4 GHz として計算する。1 秒に $2.4 \times 10^{9}$ サイクル進むので、サイクル数をこの値で割ると秒になる。stationary が 128 列でも 1 列でも、流す列の数は同じなので、時間も同じになる。

これを trn2.48xlarge で確かめた。行列積で掛けて足し合わせる軸を、縮める軸と呼ぶ。縮める軸の長さを $K = 1024$ とし、moving が 512 列の行列積を、stationary の列の数だけ変えて測った。1 命令が縮めるのは 128 なので、どちらのケースも命令は $1024 \div 128 = 8$ 回である。

| ケース | stationary の列 | FLOP | 時間 |
|---|---|---|---|
| `matmul_k1024_m128_n512` | 128 | $2 \times 1024 \times 128 \times 512 \approx 1.3 \times 10^{8}$ | 25.2 µs |
| `matmul_k1024_m1_n512` | 1 | $2 \times 1024 \times 1 \times 512 \approx 1.0 \times 10^{6}$ | 25.1 µs |

FLOP が 128 倍違っても、時間はほぼ同じ 25.2 µs と 25.1 µs だった。この時間には、カーネルの起動と DMA の時間も入っている。TensorE の分は、8 命令で 1 命令 512 列なので $8 \times 512 \div (2.4 \times 10^{9}) \approx 1.7$ µs である。この 2 つのケースでは各 `nc_matmul` がその直前の DMA を待つので、TensorE の約 1.7 µs が DMA の待ちに隠れている可能性があり、この比較だけでは TensorE の時間を切り分けられない。第 10 章 で測る `two_engines_mm` は、stationary `[128, 1]` の行列積を SBUF 上で 256 命令繰り返し、測定は約 72.8 µs である。TensorE の下限は $256 \times 512 \div (2.4 \times 10^{9}) \approx 54.6$ µs なので、差の大部分はカーネルの起動と最初と最後の DMA である。

公開の 79 TFLOPS は、格子のすべてのセルを使う stationary が 128 列のときの値と読める。stationary が 1 列なら、使うセルは格子の 128 分の 1 なので、FLOP で見た性能も 128 分の 1 になる。

この数え方は、トークンを 1 個ずつ処理する推論で効いてくる。トークンを stationary に、重みを moving に置くと、stationary は 1 列になる。1 命令で流す重みは `[128, 512]` で、1 個 2 バイトの BF16 なら約 131 KB である。

- TensorE が 512 列を流す時間は、$512 \div (2.4 \times 10^{9}) \approx 0.21$ µs である。
- 第 6 章 で測った 407 GB/s でこの重みを読む時間は、約 0.32 µs である。

下限を決めるのは HBM だが、TensorE の時間もその約 3 分の 2 ある。FLOP を 79 TFLOPS で割ると TensorE の時間は約 0.0017 µs となり、無視できると誤解してしまう。

だから TensorE の部品の下限、つまり TensorE の仕事 $W_{\text{TensorE}}$ を最大のスループット $R_{\text{TensorE}}$ で割った時間は、FLOP を TFLOPS で割るのではなく、流す列の数をクロックで割って出す。

$$
\frac{W_{\text{TensorE}}}{R_{\text{TensorE}}} = \frac{\text{命令の数} \times \text{1 命令で流す列の数}}{2.4 \times 10^{9}\ \text{サイクル/秒}}
$$

この式は、命令が隙間なく流れたときの時間である。実際の測定は、命令の間の隙間などがあるぶん、これより少し長くなる。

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

`double_fp8` は、FP8 で 1 命令の仕事を増やす `perf_mode` を選ぶための設定である。この章で使うのは BF16 なので、`perf_mode` は `none` のままでよい。

最初の 2 回の `dma_copy` で、stationary の `[128, 128]` と moving の `[128, 512]` を SBUF に 1 回だけ運ぶ。そのあとのループで、同じ 2 枚を使った `nc_matmul` を `reps` 回、ここでは 1,024 回繰り返す。結果は PSUM の同じ場所に足し込む。最後に VectorE で PSUM から SBUF に写し、HBM に書く。転送は最初と最後だけなので、時間のほとんどは TensorE の仕事になる。

コードから TensorE の仕事を数える。命令は 1,024 回で、1 命令で 512 列を流すので、流す列は合計で $1024 \times 512 = 524{,}288$ 本である。部品の下限は次のとおりである。

$$
\frac{524{,}288}{2.4 \times 10^{9}} \approx 218\ \mu\text{s}
$$

第 4 章 で測った `matmul_rate_bf16` の実測は 238.5 µs である。約 16 µs かかる起動の費用を引くと約 222.5 µs になり、予想の 218 µs との差は約 2 %である。残りの差は、ループの前後にある DMA と PSUM からの退避の時間である。

このカーネルは格子を使い切るので、FLOP を 79 TFLOPS で割っても同じ 218 µs になる。2 つの数え方が分かれるのは、格子を使い切らないときである。stationary を `[128, 1]` にすると、FLOP からの予想は約 1.7 µs に減るが、列の数からの予想は 218 µs のままである。

# ワークショップ: stationary の列を変えて測る

:::message alert
**目標**: stationary の列の数を 128 倍変えても、流す列の数が同じならカーネル全体の時間は変わらないことを確かめる。TensorE だけの時間は、第 10 章 の測定で確かめる。
:::

:::message
**問い**: FLOP ではなく流す列の数が時間を決めることを確かめるには、何をそろえて何を変えたケースを比べればよいだろうか。
:::

:::details 答えの一例
縮める軸の長さ $K$ と moving の列数を固定し、stationary の列の数だけを変えた 2 つのケースを比べる。流す列の数が同じなら、FLOP が何倍違っても時間は変わらないはずである。

この章では、$K = 1024$、moving が 512 列で、stationary が 128 列の `matmul_k1024_m128_n512` と、stationary が 1 列の `matmul_k1024_m1_n512` を使う。どちらも命令は $1024 \div 128 = 8$ 回で、流す列は合計 $8 \times 512 = 4{,}096$ 本である。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_k1024_m128_n512 matmul_k1024_m1_n512 2>/dev/null" | tee /tmp/nkiw-05b.jsonl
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
case                     correct stationary cols         FLOP  measured[us]
matmul_k1024_m128_n512      True             128    134217728          25.2
matmul_k1024_m1_n512        True               1      1048576          25.1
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

TensorE の時間を決めるのは、演算の回数ではなく、格子に流す列の数である。格子の一部しか使わなくても、列が通り過ぎる時間は短くならない。使われないセルは、時間を縮めずにただ空いている。

だから、公開の TFLOPS で時間を予想してよいのは、格子を使い切るときだけである。stationary が小さいカーネルを FLOP で見積もると、TensorE の時間を実際よりずっと短く見誤る。トークンを 1 個ずつ処理する推論がその代表である。迷ったら、コードから命令の数と 1 命令で流す列の数を数えればよい。

これで、TensorE だけが働くときの時間を予想できるようになった。しかし、実際のカーネルでは、行列積のほかに要素ごとの演算も並ぶ。次の章では、互いの結果を使わない 2 つの演算を別々のエンジンで同時に動かすと、全体の時間がどう決まるかを見る。
