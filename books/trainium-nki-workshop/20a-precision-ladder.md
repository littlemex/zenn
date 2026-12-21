---
title: "精度を落とす低精度と、TensorE がそれに応える double_row"
---

# はじめに

スマートフォンの写真を送るとき、解像度を落とせば送るデータの量は必ず減り、送信は確実に速くなる。ところが、写真を印刷する時間は、解像度を落としても普通のプリンターでは変わらない。画素が粗いときにまとめて印刷できる専用の仕組みを持つプリンターだけが、印刷も速くなる。

カーネルの数を表すビット数を減らす低精度も同じ形をしている。1 つの数を FP32 の 32 ビットから BF16 の 16 ビット、FP8 の 8 ビットへと減らすと、HBM から運ぶバイト数は必ず減る。かわりに、TensorE の演算が速くなるかは、TensorE がその型を専用の仕組みで受け止めるかどうかで決まる。この章では、trn2 の NeuronCore-v3 で、BF16 から FP8 にしただけでは TensorE の時間が変わらないことと、double_row という専用の仕組みを使ったときだけ 2 倍の演算性能が出ることを測る。表せる値の範囲と細かさを手放す代わりに何を得るか、どちらも実測で確かめる。

# 低精度はバイト数に必ず効き、演算には演算器が対応するときだけ効く

1 つの数のバイト数は、2 つの費用に直接つながる。1 つは HBM と SBUF のあいだの転送である。同じ要素の数のテンソルなら、BF16 は FP32 の半分、FP8 は 4 分の 1 のバイト数で済む。roofline の章の言葉で言うと、演算の回数 $F$ は変わらずに、転送するバイト数 $B$ だけが減る。演算強度 $F/B$ が上がるので、カーネルの点は、転送で時間が決まる memory-bound の側から、演算で時間が決まる compute-bound の側へ動く。実際の時間がバイト数の比まで縮むかは 1 回の DMA の大きさで変わる。これは次の章で測る。

もう 1 つは TensorE の演算性能である。行列積の演算器には、小さい型のときに 1 サイクルに処理する積を増やせるものがある。この章で見る NeuronCore-v3 の double_row のモードがその例である。ただし、増えるかどうかは型と演算器の世代で決まる。バイト数は転送の側で必ず減り、演算性能は演算器が対応しているときだけ上がる。

# 精度の階段

浮動小数点の数は、符号、指数部、仮数部の 3 つでできている。指数部が広いほど表せる値の範囲が広く、仮数部が広いほど値を細かく表せる。

| 型 | ビット | FP32 に対するバイト数 | 指数部と仮数部 |
|---|---|---|---|
| FP32 | 32 | 1 | 指数部 8 ビット、仮数部 23 ビット |
| BF16 | 16 | 1/2 | 指数部 8 ビット、仮数部 7 ビット |
| FP8 E4M3 | 8 | 1/4 | 指数部 4 ビット、仮数部 3 ビット |

BF16 は、指数部を FP32 と同じ 8 ビットに残し、仮数部だけを削った型である。表せる値の範囲が FP32 とほぼ同じなので、FP32 で学習した重みや activation を BF16 にしても、値が大きすぎて表せなくなる overflow や、小さすぎて 0 になる underflow が起きにくい。低精度の入り口として BF16 が広く使われる理由はここにある。FP8 は指数部も削るので、範囲と細かさのどちらか、またはその両方を手放す。

この章の FP8 のケースは、NumPy の側で入力を `ml_dtypes.float8_e4m3` の E4M3 にして渡し、乱数か小さな整数をそのまま変換している。次の節で見るスケールは使っていない。

# PSUM は FP32 のまま積む

低精度にすると丸めの誤差が積み重なる場所がある。行列積の部分和を積む場所である。行列積は、積を作って足すことを何百回、何千回と繰り返す。足し込む先の精度が粗いと、足すたびの丸めの誤差が積み重なる。この本のカーネルは、`nc_matmul` の `dst` にどれも FP32 の PSUM のバンクを渡し、部分和を FP32 で積んでいる。

```python
    ps = nl.ndarray((st.shape[-1], mv.shape[-1]), dtype=nl.float32, buffer=nl.psum)
    mode = nisa.matmul_perf_mode.double_row if double_fp8 else nisa.matmul_perf_mode.none
    for i in range(reps):
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0, perf_mode=mode)
```

これは、この章で測る[TensorE の演算性能を測るカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L105-L108)の一部である。この抜き出しの 1 行目が、PSUM のバンクを FP32 で取っている。入力の `s` と `m` が BF16 でも FP8 でも、足し込む先は FP32 である。PSUM で FP32 に積むのは、そのあとの足し込みで誤差が重なるのを防ぐためで、入力の丸めを取り消すものではない。

# 量子化はスケールで割って狭い型に収める

FP8 のように範囲の狭い型に値を入れるには、値をスケール $s$ で割ってから丸める。この操作を量子化と呼ぶ。

$$
x_q = \operatorname{round}\!\left(\frac{x}{s}\right), \qquad \hat{x} = x_q \cdot s
$$

$x_q$ が低精度の型で保存される値で、$\hat{x}$ が計算に使うときに戻した値である。$\operatorname{round}$ は、その型で表せるいちばん近い値への丸めを表す。$s$ の選び方で精度が決まる。テンソル全体で 1 つのスケールを持つ per-tensor では、テンソルの最大の絶対値を、型が表せる最大の値 $Q_\text{max}$ に合わせる。

$$
s_\text{tensor} = \frac{\max_i |x_i|}{Q_\text{max}}
$$

per-tensor の弱点は、大きな外れ値が 1 つあるだけで $s$ が大きくなり、ほかの大多数の値が粗い目盛りに押し込められることである。テンソルを小さなまとまり $g$ に分けて、まとまりごとにスケールを持つ方法もある。

$$
s_g = \frac{\max_{i \in g} |x_i|}{Q_\text{max}}
$$

外れ値を含むまとまりだけが粗くなり、ほかのまとまりは自分の範囲に合った細かい目盛りを保てる。次の章の MX 形式は、この考え方を規格にしたものである。

# ワークショップ: 型ごとに TensorE の演算性能を測る

:::message alert
**目標**: trn2 の TensorE が、入力を FP8 にしただけでは BF16 と同じ演算性能で、double_row のモードを指定したときだけ 2 倍の演算性能になることを実機で確かめる。
:::

:::message
**問い**: SBUF に置いた $[128, 128]$ と $[128, 512]$ の行列の積を 1024 回積むカーネルを、BF16、FP8、FP8 の double_row で実行できる。何を実行して何を比べれば、目標を確かめられるだろうか。
:::

:::details 答えの一例
3 つのケース `matmul_rate_bf16`、`matmul_rate_fp8`、`matmul_rate_fp8_double` を実行し、デバイスの時計で測った時間から演算性能を出して、NeuronCore-v3 1 個の公開値と比べる。[1024 回の行列積](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L94-L104)のカーネルは、BF16 と FP8 で同じコードを使う。double_row のモードでは、NKI のタイルの partition の 128 と free の最初の次元の 2 を合わせて縮約する。stationary は $[128, 2, M]$、moving は $[128, 2, N]$ の形で渡し、1 命令で $2 \times 128 = 256$ 行を縮約する。

![nc_matmul の 1 命令の比較。通常のモードは stationary と moving が 128 行を縮約し、double_row のモードは同じ時間で 256 行を縮約する](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/double-row-instruction-ja.png)
*図 49-1: nc_matmul の 1 命令の比較*

図 49-1 のとおり、BF16 と FP8 は同じ 128 行を縮約するので、測った時間が同じなら演算性能も同じになるはずである。double_row は同じ命令の数で 256 行を縮約するので、FLOP 数が 2 倍になり、時間が同じなら演算性能も 2 倍になるはずである。測る前の予想は次のとおりである。

| ケース | 1 命令で縮約する行 | 予想 |
|---|---|---|
| `matmul_rate_bf16` | 128 | 公開値 79 TFLOPS に近い値 |
| `matmul_rate_fp8` | 128 | `matmul_rate_bf16` とほぼ同じ |
| `matmul_rate_fp8_double` | 256 | `matmul_rate_bf16` の約 2 倍 |
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 3 つのケースを実行し、結果の JSON を `/tmp/nkiw-ch20a.jsonl` に書く。2 つ目のコマンドで、その JSON から演算性能を計算し、公開値と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch20a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch20a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_rate_bf16 matmul_rate_fp8 matmul_rate_fp8_double 2>/dev/null" | tee /tmp/nkiw-ch20a.jsonl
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

コマンドの結果の一例を示す。`rows/instr` が 1 命令で縮約する行数、`GFLOP` が 1024 回ぶんの演算の回数、`measured` がデバイスの時計で測った時間、`TFLOPS` が測った演算性能、`spec` が比べる NeuronCore-v3 1 個の公開値、最後の列が測定値と公開値の比である。

```text
case                     correct rows/instr   GFLOP  measured[us]  TFLOPS spec[TFLOPS] measured/spec
matmul_rate_bf16            True        128   17.18         240.1    71.6           79          0.91
matmul_rate_fp8              True        128   17.18         239.9    71.6           79          0.91
matmul_rate_fp8_double       True        256   34.36         240.1   143.1          158          0.91
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`matmul_rate_bf16` と `matmul_rate_fp8` の演算性能はどちらも約［ア］TFLOPS で、ほぼ同じだった。`matmul_rate_fp8_double` は、1 命令で縮約する行数が［イ］倍になり、演算性能も約［ウ］倍の約［エ］TFLOPS になった。3 つのケースとも、測定値は公開値の約［オ］% だった。
:::

:::details 答えと解説
［ア］は 72、［イ］は 2、［ウ］は 2、［エ］は 143、［オ］は 91 である。

![型ごとの TensorE の演算性能。測定は BF16 約 72、FP8 約 72、FP8 double_row 約 143 TFLOPS、NeuronCore-v3 1 個の公開の値は BF16 79、cFP8 158 TFLOPS](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/tensore-rate-dtype-ja.png)
*図 49-2: 型ごとの TensorE の演算性能*

入力を FP8 にしただけでは、TensorE の時間は BF16 と同じだった。FP8 にして減るのは BF16 の半分になる転送のバイト数で、1 回の行列積の時間は変わらない。double_row のモードを指定したケースだけが、同じ時間で 2 倍の演算をこなし、約 143 TFLOPS になった。測った約 72 TFLOPS と約 143 TFLOPS は、それぞれ NeuronCore-v3 1 個の公開値の 79 TFLOPS と 158 TFLOPS の約 91 % にあたる。公開の値は roofline の演算の上限で、この測定はその上限の 91 % まで届いている。TensorE の FP8 の演算性能を引き出すには、行列積の命令に double_row のモードを指定し、入力を専用の形に並べる必要がある。量子化してスケールで値を狭い型に収めるだけでは、trn2 の TensorE は速くならない。
:::

# 結果の考察

この章の本質は、数を表すビット数を減らす低精度が、転送と演算の両方に同じようには効かないということである。ビット数を減らせば、メモリとの間で運ぶバイト数は必ず減る。一方、行列の積を計算する専用の演算器は、ふつう決まった数の行をひとまとめに縮約する作りになっていて、入力の型を小さくしただけではこの縮約の単位は変わらない。この章で見た trn2 の TensorE がまさにその例で、入力を FP8 にしただけでは演算性能は変わらなかった。縮約できる行数を増やす専用のモードを呼び出して初めて、演算性能が上がった。第 46 章 で見たように重みの読み込みで時間が決まるカーネルでは、低精度の効き目は演算性能ではなく、メモリから運ぶバイト数の側に現れる。次の章では、この転送の側で低精度がどれだけ効くかを測り、専用のモードとは別の仕組みで型を小さくする、trn2 には無い機能を位置づける。
