---
title: "低精度と量子化で TensorE と HBM をどう使うか"
---

# はじめに

ここまでの章は、データをどう動かすかを変えて時間を縮めてきた。この章では、データそのものを軽くする。1 つの数を表すビットの数を、FP32 の 32 ビットから BF16 の 16 ビット、FP8 の 8 ビット、FP4 の 4 ビットへと減らす。ビットの数を減らすと HBM から運ぶバイト数が減り、型によっては TensorE が 1 回に処理できる要素の数も増える。かわりに、表せる値の範囲と細かさが減る。

この章で読者が持ち帰るのは 3 つである。1 つ目は、低精度にしてよい場所と、FP32 のまま残す場所の分け方である。2 つ目は、量子化の式と、スケールをテンソル全体で 1 つ持つか、小さなまとまりごとに持つかの違いである。3 つ目は、trn2 の NeuronCore-v3 で実際にどの型でどれだけの演算性能が出るかで、ここが GPU と比べるときの要点になる。trn2 の TensorE の演算性能は FP8 にしただけでは BF16 と同じで、trn2 は FP4 の行列積を持たない。測った数字と公開文書で、その範囲をはっきりさせる。

# 低精度はバイト数に必ず効き、演算には演算器が対応するときだけ効く

1 つの数のバイト数は、2 つの費用に直接つながる。

1 つは HBM と SBUF のあいだの転送である。同じ要素の数のテンソルなら、BF16 は FP32 の半分、FP8 は 4 分の 1 のバイト数で済む。roofline の章の言葉で言うと、演算の回数 $F$ は変わらずに、転送するバイト数 $B$ だけが減る。演算強度 $F/B$ が上がるので、カーネルの点は、転送で時間が決まる memory-bound の側から、演算で時間が決まる compute-bound の側へ動く。expert の FFN の章と疎な行の章で見た expert のように、重みの読み込みで時間が決まるカーネルでは、バイト数が減ると転送の時間の下限が下がる。実際の時間がバイト数の比まで縮むかは 1 回の DMA の大きさで変わり、この章の最後の節で測る。

もう 1 つは TensorE の演算性能である。行列積の演算器には、小さい型のときに 1 サイクルに処理する積を増やせるものがある。この章で見る NeuronCore-v3 の double_row のモードと、NeuronCore-v4 の MX 形式の行列積がその例である。ただし、増えるかどうかは型と演算器の世代で決まる。バイト数は転送の側で必ず減り、演算性能は演算器が対応しているときだけ上がる、と考えるのが安全である。

# 精度の階段

浮動小数点の数は、符号、指数部、仮数部の 3 つでできている。指数部が広いほど表せる値の範囲が広く、仮数部が広いほど値を細かく表せる。

| 型 | ビット | FP32 に対するバイト数 | 指数部と仮数部 |
|---|---|---|---|
| FP32 | 32 | 1 | 指数部 8 ビット、仮数部 23 ビット |
| BF16 | 16 | 1/2 | 指数部 8 ビット、仮数部 7 ビット |
| FP8 E4M3 | 8 | 1/4 | 指数部 4 ビット、仮数部 3 ビット |
| FP8 E5M2 | 8 | 1/4 | 指数部 5 ビット、仮数部 2 ビット |
| FP4 E2M1 | 4 | 1/8 | 指数部 2 ビット、仮数部 1 ビット |

BF16 は、指数部を FP32 と同じ 8 ビットに残し、仮数部だけを削った型である。表せる値の範囲が FP32 とほぼ同じなので、FP32 で学習した重みや activation (層が出す値) を BF16 にしても、値が大きすぎて表せなくなる overflow や、小さすぎて 0 になる underflow が起きにくい。低精度の入り口として BF16 が広く使われる理由はここにある。FP8 と FP4 は指数部も削るので、範囲と細かさのどちらか、またはその両方を手放す。そのため FP8 から下では、値の範囲が型に収まらないときに、量子化の節で見るスケールが要る。

この章の FP8 のケースは、NumPy の側で入力を `ml_dtypes.float8_e4m3` の E4M3 にして渡している。trn2 の NeuronCore-v3 で NumPy と一致することを確かめたのはこの型で、E5M2 などほかの FP8 の型はこの本では測っていない。この章の FP8 のケースはどれも、乱数か小さな整数を E4M3 にそのまま変換していて、量子化のスケールは使っていない。

# PSUM は FP32 のまま積む

低精度にすると丸めの誤差が積み重なる場所がある。行列積の部分和を積む場所である。

行列積は、積を作って足すことを何百回、何千回と繰り返す。足し込む先の精度が粗いと、足すたびの丸めの誤差が積み重なる。この本のカーネルは、`nc_matmul` の `dst` にどれも FP32 の PSUM のバンクを渡し、部分和を FP32 で積んでいる。

```python
    ps = nl.ndarray((st.shape[-1], mv.shape[-1]), dtype=nl.float32, buffer=nl.psum)
    mode = nisa.matmul_perf_mode.double_row if double_fp8 else nisa.matmul_perf_mode.none
    for i in range(reps):
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0, perf_mode=mode)
```

これは、あとの節で使う [TensorE の演算性能を測るカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/kernels/shapes.py#L105-L108)の一部である。この抜き出しの 1 行目が、PSUM のバンクを FP32 で取っている。入力の `s` と `m` が BF16 でも FP8 でも、足し込む先は FP32 である。

一方、入力と転送をどこまで低精度にしてよいかは、ハードウェアではなくモデルの側の判断で決まる。重みを FP8 にしてよいか、activation を FP8 にしてよいか、softmax の指数のような精度に敏感な計算を FP32 のまま残すか、は精度を測って決める。たとえば flash attention の章のカーネルは、FP32 の PSUM のスコアから指数を計算し、その結果を BF16 にして TensorE の transpose に渡している。このとき BF16 にした時点の丸めの誤差は戻らない。PSUM で FP32 に積むのは、そのあとの足し込みで誤差が重なるのを防ぐためで、入力の丸めを取り消すものではない。

# 量子化はスケールで割って狭い型に収める

FP8 や FP4 のように範囲の狭い型に値を入れるには、値をスケール $s$ で割ってから丸める。この操作を量子化と呼ぶ。

$$
x_q = \operatorname{round}\!\left(\frac{x}{s}\right), \qquad \hat{x} = x_q \cdot s
$$

$x_q$ が低精度の型で保存される値で、$\hat{x}$ が計算に使うときに戻した値である。$\operatorname{round}$ は、その型で表せるいちばん近い値への丸めを表す。$s$ の選び方で精度が決まる。テンソル全体で 1 つのスケールを持つ per-tensor では、テンソルの最大の絶対値を、型が表せる最大の値 $Q_\text{max}$ に合わせる。

$$
s_\text{tensor} = \frac{\max_i |x_i|}{Q_\text{max}}
$$

per-tensor の弱点は、大きな外れ値が 1 つあるだけで $s$ が大きくなり、ほかの大多数の値が粗い目盛りに押し込められることである。そこで、テンソルを小さなまとまり $g$ に分けて、まとまりごとにスケールを持つ方法がある。

$$
s_g = \frac{\max_{i \in g} |x_i|}{Q_\text{max}}
$$

外れ値を含むまとまりだけが粗くなり、ほかのまとまりは自分の範囲に合った細かい目盛りを保てる。この考え方を規格にしたものが、microscaling を略した MX 形式である。MX 形式では、まとまりを 32 要素にし、スケールを指数部だけの 8 ビット、つまり 2 のべき乗で持つ。スケールのぶんの追加は 32 要素に 8 ビットで、1 要素あたり $8 \div 32 = 0.25$ ビットにとどまる。1 要素あたりの合計は、MXFP8 が $8 + 0.25 = 8.25$ ビット、MXFP4 が $4 + 0.25 = 4.25$ ビットになる。

# TensorE の演算性能は型でどれだけ上がるか

この章の測定では、trn2 の TensorE の演算性能は、入力を FP8 にしただけでは BF16 と同じで、行列積を double_row のモードにすると通常のモードの 2 倍になる。Trainium2 の 1 チップの dense の演算性能は、公開の仕様で [FP8 が 1,299 TFLOPS、BF16 が 667 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。dense は、0 の要素を飛ばさずにすべての積を計算する通常の行列積を指す。コア 1 個の測定と比べる上限には、NeuronCore-v3 1 個の公開の値を使う。BF16 で 79 TFLOPS、公開文書が cFP8 と書く FP8 で 158 TFLOPS である。仕様に FP4 の行は無い。

この差が NKI のどのコードで出るかを測るために、SBUF に置いた $[128, 128]$ と $[128, 512]$ の行列の積を、同じ PSUM のバンクに 1024 回積むカーネルを用意した。入力は最初に 1 回だけ読むので、時間のうち回数に比例する部分は TensorE だけで決まる。回数に比例しない部分として、起動、2 つの入力の読み込み、PSUM から SBUF へのコピー、結果の書き出しが残る。

```python
def matmul_rate(st, mv, reps=1024, double_fp8=False):
    """reps matmuls of SBUF-resident st[128, 128] and mv[128, 512], summed in one PSUM bank (= reps * st.T @ mv).

    The operands are loaded once, so the time is TensorE alone: the cost of one matmul for this data type.
    double_fp8=True asks TensorE for the FP8 double-row mode of NeuronCore-v3: st[128, 2, M] and mv[128, 2, N],
    so one instruction contracts 2 x 128 = 256 elements (two FP8 products per cell per cycle).
    """
    s = nl.ndarray(st.shape, dtype=st.dtype, buffer=nl.sbuf)
    m = nl.ndarray(mv.shape, dtype=mv.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=st)
    nisa.dma_copy(dst=m, src=mv)
```

[1024 回の行列積](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/kernels/shapes.py#L94-L104)のカーネルは、BF16 と FP8 で同じコードを使う。型は入力の配列の型でだけ変わる。`workshop.py` の側では、値を $-2$ から $2$ の整数にしてから型を変えている。小さな整数は BF16 でも FP8 E4M3 でも誤差なく表せるので、1024 回積んだ結果を NumPy と許容誤差 $10^{-6}$ で比べられる。

trn2.48xlarge の物理コア 1 個で、固定したイメージと nrtpy 2.36.47、LNC=2 の環境で、デバイスの時計で 20 回の平均を測った結果が次の表である。時間には 1 回の起動の約 16 µs を含む。

表の「縮約する行」は、1 命令で掛けて足し合わせる行の数である。行列積では、2 つの入力の同じ行どうしを掛けて足すので、その次元が結果から消える。これを縮約と呼ぶ。

演算の回数は、積と和を 1 回ずつ数える。1 回の行列積は、出力の $128 \times 512$ 個のマスのそれぞれで 128 個の積と 128 個の和を計算するので、$2 \times 128 \times 128 \times 512$ 回である。1024 回では次の値になる。

$$
2 \times 128 \times 128 \times 512 \times 1024 \approx 17.2 \times 10^{9}
$$

これが約 17.2 GFLOP である。演算性能は、起動の時間を含んだままの時間で割って、$17.2 \times 10^{9} \div (240 \times 10^{-6}) \approx 72 \times 10^{12}$、つまり約 72 TFLOPS になる。double_row のケースは同じ命令の数で 2 倍の約 34.4 GFLOP を計算するので、約 143 TFLOPS になる。どちらも起動などの固定の時間を含んだ時間で割っているので、TensorE の演算性能を低めに見積もった値である。

| ケース | 1 命令で縮約する行 | 時間 | 演算性能 |
|---|---|---|---|
| `matmul_rate_bf16` | 128 | 240.1 µs | 約 72 TFLOPS |
| `matmul_rate_fp8` | 128 | 239.9 µs | 約 72 TFLOPS |
| `matmul_rate_fp8_double` | 256 | 240.1 µs | 約 143 TFLOPS |

![NeuronCore-v3 の TensorE の型ごとの演算性能。測定は BF16 72、FP8 72、FP8 double_row 143 TFLOPS、NeuronCore-v3 1 個の公開の値は BF16 79、cFP8 158 TFLOPS](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch19-tensore-rate.png)

1 行目と 2 行目が、この章でいちばん大事な測定である。入力を FP8 にしただけでは、TensorE の時間は BF16 と同じだった。FP8 にして減るのは BF16 の半分になる転送のバイト数で、1 回の行列積の時間は変わらない。入力の読み込みを含む `matmul_bf16_k1024` と `matmul_fp8_k1024` でも、時間は 27.9 µs と 27.8 µs で並んだ。このカーネルの 1 回の DMA は BF16 で 128 KiB 以下と小さく、バイト数が半分になっても時間は変わらなかった。小さい DMA でバイト数の減りが時間に出にくいことは、メモリの節で測る。

TensorE の FP8 の演算性能を引き出すには、行列積の命令に `perf_mode=nisa.matmul_perf_mode.double_row` を付け、入力を専用の形に並べる必要がある。

![nc_matmul の 1 命令の比較。通常のモードは stationary [128, M] と moving [128, N] で 128 行を縮約し、double_row のモードは [128, 2, M] と [128, 2, N] で 256 行を同じ時間で縮約する](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch19-double-row.png)

NKI のタイルは、最初の次元を partition、それ以降の次元を free と呼ぶ。double_row のモードでは、縮約する次元を partition の 128 と、free の最初の次元の 2 に分ける。TensorE に渡す 2 つの入力のうち、stationary は $[128, 2, M]$、moving は $[128, 2, N]$ の形で渡し、1 命令で $2 \times 128 = 256$ 行を縮約する。

```python
        def mk2(mk=mk, dbl=dbl):
            d_ = mk()
            if dbl:  # [128, 2, *]: the contraction is split over the partitions and the first free dimension
                t = d_["st"].dtype
                d_ = dict(st=RNG.integers(-2, 3, (128, 2, 128)).astype(np.float32).astype(t), mv=RNG.integers(-2, 3, (128, 2, 512)).astype(np.float32).astype(t))
            return d_
        add(f"matmul_rate_{dt}{'_double' if dbl else ''}", "low-precision", sh.matmul_rate, mk2,
            lambda st, mv: 1024 * np.einsum("pkm,pkn->mn", _np(st).reshape(128, -1, st.shape[-1]), _np(mv).reshape(128, -1, mv.shape[-1])),
            tol=1e-6, double_fp8=dbl)
```

[double_row の入力と答え合わせ](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/workshop.py#L123-L131)では、入力を $[128, 2, 128]$ と $[128, 2, 512]$ で作り、NumPy の答えを `einsum("pkm,pkn->mn")` で出している。添字の p と k の両方で足すので、partition の 128 と free の 2 をまとめて縮約することになり、カーネルの計算と同じ式になる。

double_row は通常のモードと同じ時間で 2 倍の行を縮約するので、演算性能は通常のモードの 2 倍の約 143 TFLOPS になる。測った約 143 TFLOPS は、NeuronCore-v3 1 個の公開の cFP8 の 158 TFLOPS の約 91% にあたる。BF16 でも、測った約 72 TFLOPS は公開の 79 TFLOPS の約 91% にあたる。どちらの測定値も、起動の約 16 µs を含んだ時間から出している。メモリの節と同じように `copy_f512` の 15.9 µs を固定の時間として引くと、時間は約 224 µs になり、BF16 で約 77 TFLOPS、double_row で約 153 TFLOPS、どちらも公開の値の約 97% になる。公開の値は roofline の演算の上限で、この測定はその上限の 91% から 97% に届いている。

stationary と moving の両方を FP8 にしたこの測定の範囲では、trn2 で FP8 の演算性能を得るには、量子化した重みを置くだけでなく、行列積のタイルを $[128, 2, M]$ と $[128, 2, N]$ の形に並べ直すカーネルが要る。データの並べ方がタイリングと layout の章の話と同じくらい性能を決める。

# MX 形式の行列積を持つコアと持たないコア

trn2 の NeuronCore-v3 は、MX 形式の行列積を持たない。MX 形式の行列積の `nc_matmul_mx` と、MX 形式への量子化の `quantize_mx` は、公開文書で NeuronCore-v4 以降の命令とされており、NeuronCore-v4 は Trainium3 のコアである。

NeuronCore-v4 の TensorE は、[MXFP8 と MXFP4 のどちらでも 315 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html) で、BF16 の 4 倍の演算性能で動く。MX 形式では、32 要素のまとまりが 8 ビットのスケールを共有する。NeuronCore-v4 では、TensorE の配列の 1 つのマスが 4 組の MX の積を処理する。そのため、$128 \times 128$ の配列が、プログラムからは $512 \times 128$ の配列に見える。この仕組みは、公開文書が Double-FP8 の性能モードと呼ぶ trn2 の double_row のモードに近い。ただしデータの並べ方の要件は別で、[MXFP の行列積の並べ方](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/mxfp-matmul.html)に従う。

ここで大事なのは、公開の値では Trainium3 でも MXFP4 と MXFP8 の演算性能の上限が同じという点である。MXFP4 にすると重みのバイト数は MXFP8 の約半分になるが、TensorE の演算性能の上限は MXFP8 と変わらない。MXFP4 が効くのは、重みの読み込みで時間が決まる memory-bound のカーネルと、重みを HBM に載せる容量の側である。

# MX 形式を持たないコアに MXFP4 のモデルを載せると何が起きるか

MXFP4 で配られた gpt-oss を trn2 の vLLM Neuron で動かすと、MXFP4 だった重みは BF16 になり、その重みを読むバイト数は MXFP4 のままの場合の約 3.8 倍になる。

vLLM Neuron では、[MXFP4 は Trainium3 の gpt-oss だけに対応する](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/guides/features-guide.html)。Trainium2 では worker が `mxfp4` の指定を拒み、gpt-oss は BF16 に戻して動く。Trainium2 での重みの量子化の経路は、前もってスケールを決めた checkpoint を読む FP8 の静的な量子化である。

1 要素 4.25 ビットの重みが 16 ビットになるので、$16 \div 4.25 \approx 3.8$ より、HBM に載せる重みも、decode で 1 トークンごとに読む重みも、MXFP4 のままの場合の約 3.8 倍のバイト数になる。expert の FFN の章と疎な行の章で見たとおり、decode の FFN は重みの読み込みで時間が決まる。重みの読み込みだけで時間が決まると仮定した、測定ではなくビット数の比からの見積もりでは、1 トークンの時間の比は MXFP4 のままの場合の約 3.8 倍が上限になる。メモリの節の測定のとおり、1 回の DMA が小さいときは、時間の比はバイト数の比より小さくなる。FP8 の checkpoint を用意できるなら、BF16 の半分のバイト数で済む。演算性能も上がるかは、行列積のカーネルが double_row のモードを使うかで決まる。

# GPU と比べるときの公平な見方

FP4 の行列積を持つ GPU と trn2 は、それぞれのチップの中で型を小さくしたときに演算性能が何倍になるかで比べる。比べるのは公開の仕様の値、つまり roofline の演算の上限である。8 個の Blackwell の GPU を載せた HGX B200 の dense の演算性能は、NVIDIA の公開の仕様で [FP4 が 72 PFLOPS、FP8 が 36 PFLOPS、BF16 が 18 PFLOPS](https://www.nvidia.com/en-us/data-center/hgx/) である。NVIDIA の表の FP8 と BF16 の値は sparse の値で、dense はその半分と注記されているので、ここでは半分にした値を書いた。1 PFLOPS は 1,000 TFLOPS である。GPU 1 個あたりでは、8 で割って FP4 で 9,000 TFLOPS、FP8 で 4,500 TFLOPS、BF16 で 2,250 TFLOPS になり、B200 の FP4 は B200 の FP8 の 2 倍の演算性能である。

| 項目 | Trainium2 1 チップ | Blackwell B200 1 個 |
|---|---|---|
| BF16 の dense の演算性能 | 667 TFLOPS | 2,250 TFLOPS |
| FP8 の dense の演算性能 | 1,299 TFLOPS、double_row のカーネルが要る | 4,500 TFLOPS |
| FP4 の dense の演算性能 | FP4 の行列積を持たず、FP8 の double_row の値までを使う | 9,000 TFLOPS |
| FP4 の行列積 | 持たない。vLLM Neuron の gpt-oss は BF16 に戻る | 持つ |

Trainium2 の値は [Trainium2 の仕様](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)、B200 の値は [HGX の仕様](https://www.nvidia.com/en-us/data-center/hgx/)の 8 個分を 8 で割った値である。B200 の FP8 と BF16 は、sparse の値を半分にした換算値である。表の値はどれも仕様の上限で、カーネルが届いた値ではない。チップ 1 個の絶対値はチップの大きさと値段が違うので、そのまま比べる意味は薄い。

FP4 の行列積を持つ GPU は、compute-bound の prefill や大きなバッチの演算では FP4 にすると演算性能の上限が FP8 の 2 倍になり、memory-bound の decode では重みのバイト数が FP8 の半分になる。trn2 で型を小さくして得られるのは FP8 までで、演算の側は double_row のカーネルで上限が BF16 の約 2 倍、メモリの側は FP8 の checkpoint で BF16 の半分のバイト数になる。FP4 で配られたモデルを FP4 のまま動かすことが目的なら、MX 形式の行列積を持つ Trainium3 か、FP4 の行列積を持つ GPU を選ぶことになる。

# メモリの側で低精度が効く量

memory-bound のカーネルでは、低精度の効き目は読むバイト数の側に現れるが、この章の測定では、1 回の DMA が小さくなるとバイト数の比ほどには時間が縮まなかった。これを確かめるために、同じ要素数の配列を FP32、BF16、FP8 で HBM から読むだけのカーネル [`stream_dtype`](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/kernels/extras.py#L62-L74) を用意した。

```python
    n, _, F = a.shape
    ring = nl.ndarray((P, 8, F), dtype=a.dtype, buffer=nl.sbuf)
    c = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for i in range(n):
        nisa.dma_copy(dst=ring[:, i % 8, :], src=a[i], dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar)
        nisa.tensor_copy(dst=c, src=ring[:, i % 8, 0:1], engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=c, op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc)
    return out
```

入力は $[64, 128, 1024]$ で、1 回の DMA が $128 \times 1024$ 要素のタイルを 1 枚運ぶ。DMA で読んだタイルは SBUF の 8 個の置き場に順に入り、偶数回目と奇数回目で発行するキューを分けている。各タイルの先頭の列だけを足し合わせて答えにしているので、VectorE の仕事はタイル 1 枚につき $[128, 1]$ の 2 命令で、3 つの型で同じである。型による時間の差は読み込みの側から出る。[3 つの型のケース](https://github.com/littlemex/awsome-aws-neuron/blob/9d79c5427e4c11ab83693a2c16f25d5f8c5ce6f2/micro-benchmarks/nki-workshop/workshop.py#L182-L184)は、この同じカーネルに型だけを変えた入力を渡す。TensorE の測定と同じ条件で測った結果は次のとおりである。

| ケース | 全体のバイト数 | 1 回の DMA | 時間 | 起動の 16 µs を除いた帯域 |
|---|---|---|---|---|
| `stream_dtype_fp32` | 32 MiB | 512 KiB | 103.1 µs | 約 385 GB/s |
| `stream_dtype_bf16` | 16 MiB | 256 KiB | 64.5 µs | 約 346 GB/s |
| `stream_dtype_fp8` | 8 MiB | 128 KiB | 53.4 µs | 約 224 GB/s |

起動の固定の 16 µs を除くと、時間は 87.1 µs、48.5 µs、37.4 µs になる。FP32 に対する比は BF16 で 0.56、FP8 で 0.43 である。バイト数の比は 0.5 と 0.25 なので、BF16 の 0.56 はバイト数の比に近いが、FP8 の 0.43 はバイト数の比の 0.25 から大きく離れている。trn2 の実際の選択肢である BF16 から FP8 への切り替えで見ると、BF16 に対する FP8 の時間の比は $37.4 \div 48.5 \approx 0.77$ で、バイト数の比の 0.5 に届いていない。

この測定と合う説明は、要素数を揃えたまま型を小さくすると、1 回の DMA が運ぶバイト数も小さくなることである。FP32 のタイルは 512 KiB だが、FP8 のタイルは 128 KiB しかない。DMA の章には、FP32 の 32 MiB を 2 本のキューで読むケースがある。1 回の DMA が 512 KiB の `stream_b4096_q2`、256 KiB の `stream_b2048_q2`、128 KiB の `stream_b1024_q2` である。この 3 つの時間から同じように 16 µs を引いて帯域を出すと、約 386 GB/s、約 361 GB/s、約 241 GB/s になり、この表の 3 つの値との差は最大で約 7% である。命令の数は 3 つの型で同じ 64 回なので、DMA と VectorE の命令ごとの固定の費用は型を小さくしても減らない。この測定では、その 2 つの固定の費用を分けていない。

FP8 にすると重みのバイト数は BF16 の半分、FP32 の 4 分の 1 になるが、1 回の DMA のバイト数も一緒に小さくなると、時間はバイト数ほど減らない。FP8 では測っていない見込みだが、FP32 のケースの帯域が 512 KiB でほぼ頭打ちになることから、FP8 の重みを読むカーネルでは、1 回の DMA で運ぶ要素数を増やして、1 回あたりのバイト数を 512 KiB 以上に保つ並べ方が有効と考えられる。FP8 は 1 要素が 1 バイトなので、1 回の DMA に $512 \times 1024 = 524{,}288$ 要素以上を載せることになる。

# まとめ

低精度にすると転送のバイト数は確実に減るが、TensorE の演算性能が上がるかは型とコアの世代で決まる。trn2 の NeuronCore-v3 の物理コア 1 個の測定では、FP8 にしただけでは BF16 と同じ約 72 TFLOPS で、タイルを $[128, 2, M]$ と $[128, 2, N]$ に並べる double_row のモードで約 143 TFLOPS になった。どちらも起動の約 16 µs を含んだ時間から出した値で、NeuronCore-v3 1 個の公開の上限の約 91% にあたる。MX 形式の行列積は Trainium3 からで、trn2 の vLLM Neuron は MXFP4 の指定を受け付けず gpt-oss を BF16 に戻す。FP4 で配られたモデルを FP4 のまま動かすなら、Trainium3 か FP4 の行列積を持つ GPU を選ぶことになる。メモリの側では、同じ要素数を FP8 で読むと、起動の 16 µs を除いて FP32 の 0.43 倍の時間になった。バイト数の比の 0.25 に届かなかったことは、1 回の DMA が 128 KiB に小さくなったことで説明できる。FP32 の測定からの見込みでは、1 回の DMA を 512 KiB 以上に保つ並べ方で低精度の効き目を引き出せる。
