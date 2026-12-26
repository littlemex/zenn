---
title: "FP8 にするだけでは速くならない: TensorE の double_row"
---

# はじめに

写真の解像度を落とせば、送るデータの量は必ず減る。ところが印刷の時間は、それだけでは変わらないことがある。プリンターが 1 回の動きで決まった数の画素しか刷らないなら、画素のデータが軽くなっても動きにかかる時間は同じだからである。軽い画素を 1 回に 2 倍刷るモードがあり、それを設定で選んだときに初めて、同じ時間で 2 倍の画素を刷れる。

数を表すビット数を減らす低精度も、同じ形をしている。BF16 の数を FP8 に変えると、HBM から運ぶバイト数は必ず半分になる。しかし、行列積を計算する TensorE が 1 命令で処理する行数は、それだけでは増えない。この章では、trn2 の NeuronCore-v3 で BF16 と FP8 を比べ、double_row というモードを指定して初めて FP8 の演算性能が 2 倍になることを、予想してから実測で確かめる。

# 低精度はバイト数に必ず効き、演算には演算器が対応するときだけ効く

1 つの数のバイト数は、2 つの費用に直接つながる。1 つは HBM と SBUF のあいだの転送で、同じ要素数のテンソルなら BF16 は FP32 の半分、FP8 は 4 分の 1 のバイト数で済み、roofline で言う演算強度 $F/B$ が上がる。実際の時間がバイト数の比まで縮むかは 1 回の DMA の大きさで変わり、これは次の章で測る。もう 1 つは TensorE の演算性能で、小さい型のときに 1 サイクルで処理する積を増やせる演算器があり、この章で見る double_row のモードがその例である。バイト数は型を小さくすれば転送の側で必ず減るのに対し、演算性能は演算器が対応しているときだけ上がる。

# 精度の階段

浮動小数点の数は符号、指数部、仮数部でできている。指数部が広いほど範囲が広く、仮数部が広いほど値を細かく表せる。

| 型 | ビット | FP32 に対するバイト数 | 指数部と仮数部 |
|---|---|---|---|
| FP32 | 32 | 1 | 指数部 8 ビット、仮数部 23 ビット |
| BF16 | 16 | 1/2 | 指数部 8 ビット、仮数部 7 ビット |
| FP8 E4M3 | 8 | 1/4 | 指数部 4 ビット、仮数部 3 ビット |

BF16 は、指数部を FP32 と同じ 8 ビットに残し、仮数部だけを削った型である。表せる値の範囲が FP32 とほぼ同じなので、値が大きすぎて表せなくなる overflow や、小さすぎて 0 になる underflow が起きにくく、低精度の入り口として広く使われる。FP8 は BF16 に比べて指数部も仮数部も短く、範囲と細かさの両方を手放す。この章の FP8 のケースは、NumPy の側で入力を `ml_dtypes.float8_e4m3` にして渡しており、値を小さくするスケールは使っていない。

# PSUM は FP32 のまま積む

低精度にすると丸めの誤差が積み重なる場所がある。行列積の部分和を積む場所で、足し込む先の精度が粗いと、何百回、何千回と繰り返す足し込みのたびに丸めの誤差が積み重なる。この本のカーネルは `nc_matmul` の `dst` にどれも FP32 の PSUM のバンクを渡し、部分和を FP32 で積んでいる。

```python
    ps = nl.ndarray((st.shape[-1], mv.shape[-1]), dtype=nl.float32, buffer=nl.psum)
    mode = nisa.matmul_perf_mode.double_row if double_fp8 else nisa.matmul_perf_mode.none
    for i in range(reps):
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0, perf_mode=mode)
```

これは[TensorE の演算性能を測るカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L105-L108)の一部である。入力の `s` と `m` が BF16 でも FP8 でも、足し込む先は FP32 である。PSUM で FP32 に積むのは、足し込みのたびに生じる丸めの誤差を小さく抑えるためで、入力の丸めを取り消すものではない。

# ワークショップ: 型ごとに TensorE の演算性能を測る

:::message alert
**目標**: trn2 の TensorE が、入力を FP8 にしただけでは BF16 と同じ演算性能で、double_row のモードを指定したときだけ 2 倍の演算性能になることを実機で確かめる。
:::

:::message
**問い**: SBUF に置いた 2 つの行列の積を 1024 回積むカーネルがある。BF16 と FP8 のケースの入力は $[128, 128]$ と $[128, 512]$、FP8 の double_row のケースの入力は $[128, 2, 128]$ と $[128, 2, 512]$ で、出力の形はどれも $[128, 512]$ である。3 つのケースの時間と演算性能はどうなるだろうか。何を実行して何を比べれば、目標を確かめられるだろうか。
:::

:::details 答えの一例
3 つのケース `matmul_rate_bf16`、`matmul_rate_fp8`、`matmul_rate_fp8_double` を実行し、デバイスの時計で測った時間から演算性能を出して公開値と比べる。[1024 回の行列積](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L94-L104)は、BF16 と FP8 で同じコードを使う。double_row のモードは、partition の 128 と free の最初の次元の 2 を合わせて縮約し、1 命令で $2 \times 128 = 256$ 行を縮約する。

![nc_matmul の 1 命令の比較。通常のモードは stationary と moving が 128 行を縮約し、double_row のモードは同じ時間で 256 行を縮約する](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/double-row-instruction-ja.png)
*図 55-1: nc_matmul の 1 命令の比較*

第 9 章 のとおり、TensorE の 1 命令の時間は流し込む moving の列の本数で決まり、縮約する行の数にはよらない。3 つのケースとも moving は 512 列、命令は 1024 回で変わらないので時間はほぼ同じになり、縮約する行数が 2 倍の `matmul_rate_fp8_double` は演算性能も 2 倍になるはずである。17.18 GFLOP を公開値 79 TFLOPS でこなす時間は約 217 µs で、これが 3 つのケースに共通する予想の時間になる。

| ケース | 1 命令で縮約する行 | 予想 |
|---|---|---|
| `matmul_rate_bf16` | 128 | 約 217 µs、79 TFLOPS に近い演算性能 |
| `matmul_rate_fp8` | 128 | `matmul_rate_bf16` とほぼ同じ |
| `matmul_rate_fp8_double` | 256 | 時間は同じ約 217 µs、演算性能は約 2 倍 |
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドで 3 つのケースを実行し、結果の JSON を `/tmp/nkiw-ch20a.jsonl` に書く。2 つ目のコマンドで、その JSON から演算性能を計算し、公開値と並べて表にする。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_rate_bf16 matmul_rate_fp8 matmul_rate_fp8_double 2>/dev/null" | tee /tmp/nkiw-ch20a.jsonl
```

```bash
python3 - <<'EOF'
import json
REPS = 1024
SPEC = {"matmul_rate_bf16": 79e12, "matmul_rate_fp8": 79e12, "matmul_rate_fp8_double": 158e12}
ROWS = {"matmul_rate_bf16": 128, "matmul_rate_fp8": 128, "matmul_rate_fp8_double": 256}
print(f"{'case':24} {'correct':>7} {'rows/instr':>10} {'GFLOP':>7} {'measured[us]':>13} {'TFLOPS':>7} {'spec[TFLOPS]':>12} {'measured/spec':>13}")
for line in open("/tmp/nkiw-ch20a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows = ROWS[r["case"]]
    flop = 2 * 128 * 512 * rows * REPS
    t = r["device_us_mean"]
    tflops = flop / (t * 1e-6) / 1e12
    spec = SPEC[r["case"]] / 1e12
    print(f"{r['case']:24} {str(r['correct']):>7} {rows:10d} {flop / 1e9:7.2f} {t:13.1f} {tflops:7.1f} {spec:12.0f} {tflops / spec:13.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`correct` はカーネルの出力が正解と一致したかを表す。`rows/instr` はカーネルの作りから決まる、1 命令で縮約する行数である。`GFLOP` が 1024 回ぶんの演算の回数、`measured` がデバイスの時計で測った時間、`TFLOPS` が測った演算性能である。`spec` のうち `matmul_rate_bf16` の 79 と `matmul_rate_fp8_double` の 158 は NeuronCore-v3 1 個の公開値だが、`matmul_rate_fp8` の 79 は公開値ではなく、double_row を使わなければ BF16 と同じ行数になるという予想値である。最後の列が測定値と `spec` の比である。

```text
case                     correct rows/instr   GFLOP  measured[us]  TFLOPS spec[TFLOPS] measured/spec
matmul_rate_bf16            True        128   17.18         238.3    72.1           79          0.91
matmul_rate_fp8             True        128   17.18         238.0    72.2           79          0.91
matmul_rate_fp8_double      True        256   34.36         238.4   144.2          158          0.91
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`matmul_rate_bf16` と `matmul_rate_fp8` は、`GFLOP` も時間もほぼ同じで、演算性能はどちらも約［ア］TFLOPS だった。`matmul_rate_fp8_double` は、`GFLOP` が［イ］に増えたのに、時間は約［ウ］µs でほとんど変わらなかった。そのため演算性能は約［エ］TFLOPS になった。FP8 の公開値 158 TFLOPS に対する割合は、double_row なしで約［オ］%、ありで約［カ］% である。
:::

:::details 答えと解説
［ア］は 72、［イ］は 34.36、［ウ］は 238、［エ］は 144、［オ］は 46、［カ］は 91 である。［オ］は $72.2 \div 158$ で求める。

![型ごとの TensorE の演算性能。測定は BF16 約 72、FP8 約 72、FP8 double_row 約 144 TFLOPS、NeuronCore-v3 1 個の公開の値は BF16 79、cFP8 158 TFLOPS](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/tensore-rate-dtype-ja.png)
*図 55-2: 型ごとの TensorE の演算性能*

入力を FP8 にしただけでは、TensorE の時間は BF16 と同じだった。FP8 にすると転送のバイト数は BF16 の半分になるが、このカーネルは SBUF に置いた入力を 1024 回使い回すので、その効果は時間にほとんど現れない。転送の効果は次の章で測る。double_row のモードを指定したケースだけが、同じ時間で 2 倍の演算をこなし、約 144 TFLOPS になった。

測った約 238 µs は、予想した約 217 µs より約 21 µs 長い。このうち約 14 µs は、行列積の回数によらず 1 回だけかかる起動の固定費で、第 12 章 で測った値である。固定費を除くと、BF16 の演算性能は約 77 TFLOPS、公開値の約 97 % になる。
:::

# 結果の考察

低精度には 2 つの効き目があり、現れる条件が違う。1 つは運ぶバイト数が減ることで、型を小さくすれば必ず起きる。もう 1 つは演算性能が上がることで、こちらは演算器がその型をどう処理するかで決まる。trn2 の TensorE では、BF16 を FP8 に変えただけでは 1 命令で処理する行数も時間も変わらず、double_row を指定して初めて 1 命令で 2 倍の行を同じ時間で処理し、演算性能が 2 倍になった。速くなったのは、同じ時間に多くの計算を詰め込めたからである。

したがって、低精度を使う前に、カーネルの時間が何で決まっているかを確かめる必要がある。演算で決まるなら、double_row を使えるかが決め手になる。第 52 章 のカーネルのように重みの読み込みで決まるなら、決め手はバイト数である。では、バイト数を半分にすれば、読み込みの時間も半分になるのだろうか。次の章でこれを測る。
