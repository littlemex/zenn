---
title: "低精度と量子化で TensorE と HBM をどう使うか"
---

# はじめに

ここまでの章は、データをどう動かすかを変えて時間を縮めてきた。この章では、データそのものを軽くする。1 つの数を表すビットの数を FP32 の 32 ビットから BF16 の 16 ビット、FP8 の 8 ビット、FP4 の 4 ビットへと減らすと、HBM から運ぶバイト数が減り、型によっては TensorE が 1 回に処理できる要素の数も増える。かわりに、表せる値の範囲と細かさが減る。

この章で読者が持ち帰るのは 3 つである。1 つ目は、低精度にしてよい場所と、FP32 のまま残す場所の分け方である。2 つ目は、量子化の式と、スケールをテンソル全体で 1 つ持つか、小さなまとまりごとに持つかの違いである。3 つ目は、trn2 の NeuronCore-v3 で実際にどの型がどの速さで動くかで、ここが GPU と比べるときの要点になる。trn2 で FP8 にしただけでは TensorE は速くならず、FP4 の行列積は持たない。測った数字と公開文書で、その範囲をはっきりさせる。

# 低精度はバイト数と演算の両方に効く

1 つの数のバイト数は、2 つの費用に直接つながる。

1 つは HBM と SBUF のあいだの転送である。同じ要素の数のテンソルなら、BF16 は FP32 の半分、FP8 は 4 分の 1 のバイト数で済む。roofline で見ると、演算の回数 $F$ は変わらずに転送するバイト数 $B$ が減るので、演算強度 $F/B$ が上がり、カーネルの点は memory-bound の側から compute-bound の側へ動く。前の 2 章の expert のように重みの読み込みで時間が決まるカーネルでは、これがそのまま時間に効く。

もう 1 つは TensorE の演算の速さである。行列積の演算器は、型が小さいほど 1 サイクルに多くの積を処理できるように作られていることが多い。ただし、これは型と演算器の世代による。ScalarE や VectorE のような要素ごとの演算器は、型を小さくしても速さがほとんど変わらないことがある。低精度の効き目は、まず転送の側で確実に出て、演算の側では演算器が対応しているときだけ出る、と考えるのが安全である。

# 精度の階段

浮動小数点の数は、符号、指数部、仮数部の 3 つでできている。指数部が広いほど表せる値の範囲が広く、仮数部が広いほど値を細かく表せる。

| 型 | ビット | FP32 に対するバイト数 | 指数部と仮数部 |
|---|---|---|---|
| FP32 | 32 | 1 | 指数部 8 ビット、仮数部 23 ビット |
| BF16 | 16 | 1/2 | 指数部 8 ビット、仮数部 7 ビット |
| FP8 E4M3 | 8 | 1/4 | 指数部 4 ビット、仮数部 3 ビット |
| FP8 E5M2 | 8 | 1/4 | 指数部 5 ビット、仮数部 2 ビット |
| FP4 E2M1 | 4 | 1/8 | 指数部 2 ビット、仮数部 1 ビット |

BF16 は、指数部を FP32 と同じ 8 ビットに残し、仮数部だけを削った型である。表せる値の範囲が FP32 とほぼ同じなので、FP32 で学習した重みや活性を BF16 にしても、値が大きすぎて表せなくなる overflow や、小さすぎて 0 になる underflow が起きにくい。低精度の入り口として BF16 が広く使われる理由はここにある。FP8 と FP4 は指数部も削るので、範囲と細かさのどちらか、またはその両方を手放す。そのため FP8 から下では、次の節で見るスケールが必須になる。

NKI では FP8 の型の名前に注意が要る。trn2 の NeuronCore-v3 で使える E4M3 は `nl.float8_e4m3` で、NumPy の側では `ml_dtypes.float8_e4m3` が対応する。名前の似た `float8_e4m3fn` は NaN の表し方が違う別の型で、NKI 0.7 では NeuronCore-v4 からの対応だった。型が対応していない組み合わせは、コンパイルか実行のときのエラーとして出るので、FP8 と書けば動くと決めつけず、型の名前まで確かめてほしい。

# PSUM は FP32 のまま積む

全部を低精度にすると壊れる場所がある。行列積の部分和を積む場所である。

行列積は、積を作って足すことを何百回、何千回と繰り返す。足し込む先の精度が粗いと、足すたびの丸めの誤差が積み重なる。TensorE は部分和を PSUM に FP32 で積む。これはハードウェアの決まりで、NKI のコードで選ぶものではない。`nc_matmul` の `dst` に FP32 の PSUM のバンクを渡すのは、この決まりに合わせているからである。

```python
    ps = nl.ndarray((st.shape[-1], mv.shape[-1]), dtype=nl.float32, buffer=nl.psum)
    mode = nisa.matmul_perf_mode.double_row if double_fp8 else nisa.matmul_perf_mode.none
    for i in range(reps):
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0, perf_mode=mode)
```

[TensorE の速さを測るカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/shapes.py#L105-L108)の 1 行目が、PSUM のバンクを FP32 で取っている。入力の `s` と `m` が BF16 でも FP8 でも、足し込む先は FP32 である。

一方、入力と転送をどこまで低精度にしてよいかは、ハードウェアではなくモデルの側の判断で決まる。重みを FP8 にしてよいか、活性を FP8 にしてよいか、softmax の指数のような精度に敏感な計算を FP32 のまま残すか、は精度を測って決める。たとえば attention の value の行列は、query や key より誤差に強いとされ、BF16 にして TensorE の transpose に渡すことがある。このとき BF16 にした時点の丸めの誤差は戻らない。PSUM で FP32 に積むのは、そのあとの足し込みで誤差が重なるのを防ぐためで、入力の丸めを取り消すものではない。

# 量子化はスケールで値の範囲を折りたたむ

FP8 や FP4 のように範囲の狭い型に値を入れるには、値をスケール $s$ で割ってから丸める。この操作を量子化と呼ぶ。

$$
x_q = \operatorname{round}\!\left(\frac{x}{s}\right), \qquad \hat{x} = x_q \cdot s
$$

$x_q$ が低精度の型で保存される値で、$\hat{x}$ が計算に使うときに戻した値である。$s$ の選び方で精度が決まる。テンソル全体で 1 つのスケールを持つ per-tensor では、テンソルの最大の絶対値を、型が表せる最大の値 $Q_\text{max}$ に合わせる。

$$
s_\text{tensor} = \frac{\max_i |x_i|}{Q_\text{max}}
$$

per-tensor の弱点は、大きな外れ値が 1 つあるだけで $s$ が大きくなり、ほかの大多数の値が粗い目盛りに押し込められることである。そこで、テンソルを小さなまとまり $g$ に分けて、まとまりごとにスケールを持つ方法がある。

$$
s_g = \frac{\max_{i \in g} |x_i|}{Q_\text{max}}
$$

外れ値を含むまとまりだけが粗くなり、ほかのまとまりは自分の範囲に合った細かい目盛りを保てる。この考え方を規格にしたものが、microscaling を略した MX の形式である。MX では、まとまりを 32 要素にし、スケールを指数部だけの 8 ビット、つまり 2 のべき乗で持つ。スケールのぶんの追加は 32 要素に 8 ビットで、1 要素あたり 0.25 ビットにとどまる。MXFP8 は 1 要素 8 ビットに 0.25 ビット、MXFP4 は 4 ビットに 0.25 ビットになる。

# TensorE は型でどれだけ速くなるか

ここからが trn2 の話である。公開されている [Trainium2 の仕様](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)では、1 チップの dense の演算性能は FP8 で 1,299 TFLOPS、BF16 で 667 TFLOPS である。1 チップには NeuronCore-v3 が 8 個あるので、1 個あたり FP8 で約 162 TFLOPS、BF16 で約 83 TFLOPS になる。仕様に FP4 の行は無い。

この差が NKI のどのコードで出るかを測るために、SBUF に置いた $[128, 128]$ と $[128, 512]$ の行列の積を、同じ PSUM のバンクに 1024 回積むカーネルを用意した。入力は最初に 1 回だけ読むので、時間は TensorE だけで決まる。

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

[1024 回の行列積](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/shapes.py#L94-L104)のカーネルは、BF16 と FP8 で同じコードを使う。型は入力の配列の型でだけ変わる。`workshop.py` の側では、値を $-2$ から $2$ の整数にしてから型を変えている。小さな整数は BF16 でも FP8 E4M3 でも誤差なく表せるので、1024 回積んだ結果を NumPy と誤差 0 で比べられる。

trn2.48xlarge の物理コア 1 個で測った結果が次の表である。演算の回数は 1 回の行列積で $2 \times 128 \times 128 \times 512$、1024 回で約 17.2 GFLOP になる。

| ケース | 1 命令で縮約する行 | 時間 | 演算性能 |
|---|---|---|---|
| `matmul_rate_bf16` | 128 | 240.1 µs | 約 72 TFLOPS |
| `matmul_rate_fp8` | 128 | 239.9 µs | 約 72 TFLOPS |
| `matmul_rate_fp8_double` | 256 | 240.1 µs | 約 143 TFLOPS |

![NeuronCore-v3 の TensorE の型ごとの演算性能。測定は BF16 72、FP8 72、FP8 double_row 143 TFLOPS、公開仕様をコア数で割った値は 83、83、162 TFLOPS](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch19-tensore-rate.png)

1 行目と 2 行目が、この章でいちばん大事な測定である。入力を FP8 にしただけでは、TensorE の時間は BF16 と同じだった。FP8 で 1 回の行列積が速くなるのではなく、転送のバイト数が半分になるだけである。

TensorE の FP8 の速さを引き出すには、行列積の命令に `perf_mode=double_row` を付け、入力を専用の形に並べる必要がある。

![nc_matmul の 1 命令の比較。通常のモードは stationary [128, M] と moving [128, N] で 128 行を縮約し、double_row のモードは [128, 2, M] と [128, 2, N] で 256 行を同じ時間で縮約する](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch19-double-row.png)

double_row のモードでは、縮約する次元を partition の 128 と、free の最初の次元の 2 に分ける。stationary は $[128, 2, M]$、moving は $[128, 2, N]$ の形で渡し、1 命令で $2 \times 128 = 256$ 行を縮約する。形を間違えると、NKI 0.7 は「double FP8 mode requires stationary free dimension = 2」というエラーでコンパイルを止める。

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

[double_row の入力と答え合わせ](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L123-L131)では、入力を $[128, 2, 128]$ と $[128, 2, 512]$ で作り、NumPy の答えを `einsum("pkm,pkn->mn")` で出している。添字の p と k の両方で足すので、partition の 128 と free の 2 をまとめて縮約することになり、カーネルの計算と同じ式になる。

測ると、double_row の 1024 回は 240.1 µs で、通常のモードと同じ時間だった。1 命令で 2 倍の行を縮約しているので、演算性能は約 143 TFLOPS になる。公開仕様から出した 1 コアあたり約 162 TFLOPS の FP8 は、このモードを使ったときの値と考えられる。BF16 も同じで、測った 72 TFLOPS は 1 コアあたりの仕様の約 83 TFLOPS の 87% にあたる。

ここから言えるのは、trn2 で FP8 の演算性能を得るには、量子化した重みを置くだけでなく、行列積のタイルを $[128, 2, X]$ の形に並べ直すカーネルが要るということである。データの並べ方がタイリングと layout の章の話と同じくらい性能を決める。

# MX 形式の行列積を持つコアと持たないコア

trn2 の NeuronCore-v3 は、MX の形式の行列積を持たない。NKI 0.7 の `nki.isa.nc_matmul_mx` と `nki.isa.quantize_mx` は、どちらも説明に「Available only on NeuronCore-v4 and newer」とあり、NeuronCore-v4 は Trainium3 のコアである。

[Trainium3 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html)によると、NeuronCore-v4 の TensorE は MXFP8 と MXFP4 のどちらでも 315 TFLOPS で、BF16 の 4 倍の速さで動く。32 要素のまとまりが 8 ビットのスケールを共有し、各演算の要素が 4 組の MX の積を処理することで、128 × 128 の配列をプログラムからは 512 × 128 の配列として見せる。同じ文書は、この仕組みを Trainium2 の Double-FP8 の性能モードに近いものとしたうえで、データの並べ方の要件は別だと書いている。具体的な並べ方は [MXFP の行列積の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/mxfp-matmul.html)にある。

ここで大事なのは、Trainium3 でも MXFP4 と MXFP8 の演算の速さが同じという点である。MXFP4 にすると重みのバイト数は MXFP8 の約半分になるが、TensorE の時間は縮まない。MXFP4 が効くのは、重みの読み込みで時間が決まる memory-bound のカーネルと、重みを HBM に載せる容量の側である。

# MX 形式を持たないコアに MXFP4 のモデルを載せると何が起きるか

カーネルの外から見るために、vLLM の Neuron の対応を見る。[vLLM Neuron の機能ガイド](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/guides/features-guide.html)には、MXFP4 は Trainium3 の gpt-oss だけに対応し、Trainium2 では worker が `mxfp4` の指定を起動時のエラーで拒み、gpt-oss は BF16 に戻して動く、と書かれている。Trainium2 での重みの量子化は、ModelOpt で較正した checkpoint を読む FP8 の静的な量子化である。KV キャッシュは、これとは別に `kv_cache_dtype` で FP8 にできる。

MXFP4 で配られたモデルを trn2 で動かすと、重みは BF16 になる。1 要素 4.25 ビットのものが 16 ビットになるので、HBM に載せる重みは約 3.8 倍、decode で 1 トークンごとに読む重みのバイト数も約 3.8 倍になる。前の 2 章で見たとおり、decode の FFN は重みの読み込みで時間が決まるので、この 3.8 倍はほぼそのまま 1 トークンの時間に出る。FP8 の checkpoint を用意できるなら、BF16 の半分のバイト数で済む。

# GPU と比べるときの公平な見方

FP4 の行列積を持つ GPU と比べると、trn2 が不利になる場所ははっきりしている。NVIDIA が公開している [HGX の仕様](https://www.nvidia.com/en-us/data-center/hgx/)では、8 個の Blackwell の GPU を載せた HGX B200 の dense の演算性能は、FP4 で 72 PFLOPS、FP8 で 36 PFLOPS、BF16 で 18 PFLOPS である。表の FP8 と BF16 の値は sparse の値で、dense はその半分と注記されているので、ここでは半分にした値を書いた。GPU 1 個あたりでは FP4 で 9 PFLOPS、FP8 で 4.5 PFLOPS になり、FP4 は自分の FP8 の 2 倍で動く。

| 項目 | Trainium2 1 チップ | Blackwell B200 1 個 |
|---|---|---|
| BF16 の dense の演算性能 | 667 TFLOPS | 2.25 PFLOPS |
| FP8 の dense の演算性能 | 1,299 TFLOPS、double_row のカーネルが要る | 4.5 PFLOPS |
| FP4 の dense の演算性能 | 行列積の型として持たない | 9 PFLOPS |
| MXFP4 のモデルの重み | vLLM Neuron では BF16 に戻る | FP4 のまま読める |

Trainium2 の値は [Trainium2 の仕様](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)、B200 の値は [HGX の仕様](https://www.nvidia.com/en-us/data-center/hgx/)の 8 個分を 8 で割った値である。チップ 1 個の絶対値はチップの大きさと値段が違うので、そのまま比べる意味は薄い。この表で見るべきは、それぞれのチップの中で型を小さくしたときに何倍になるかである。

FP4 の行列積を持つ GPU は、compute-bound の prefill や大きなバッチの演算で FP4 にすると FP8 の 2 倍の演算性能を得られ、memory-bound の decode では重みのバイト数が FP8 の半分になる。trn2 は、演算の側では FP8 の double_row が上限で、FP4 による 2 倍は得られない。メモリの側では、MXFP4 の重みを読む行列積が無いので、vLLM Neuron で MXFP4 のモデルを動かすと BF16 の重みを読むことになる。FP4 のモデルをそのまま持ち込む比べ方では、trn2 は演算でも重みの読み込みでも不利になる。

trn2 の側でできることは、FP8 の checkpoint を用意して重みのバイト数を BF16 の半分にすることと、行列積のカーネルを double_row の形に並べて TensorE の FP8 の速さを使うことである。それでも FP4 の 2 倍の差は残る。FP4 で配られたモデルを速く動かすことが目的なら、MX の行列積を持つ Trainium3 か、FP4 の行列積を持つ GPU を選ぶことになる。

# メモリの側で低精度が効く量

ここまでは TensorE の側を見てきた。memory-bound のカーネルでは、低精度の効き目は読むバイト数の側に現れる。これを確かめるために、同じ要素数の配列を fp32、bf16、fp8 で HBM から読むだけのカーネル `stream_dtype` を用意した。[stream_dtype の本体](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/extras.py#L62-L74)は次のとおりである。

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

入力は $[64, 128, 1024]$ で、1 回の DMA が $128 \times 1024$ 要素のタイルを 1 枚運ぶ。DMA は 8 個の置き場に順に入り、偶数回目と奇数回目で発行するキューを分けている。各タイルの先頭の列だけを足し合わせて答えにしているので、VectorE の仕事は小さく、時間はほぼ読み込みで決まる。[3 つの型のケース](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L182-L184)は、この同じカーネルに型だけを変えた入力を渡す。測った結果は次のとおりである。

| ケース | 全体のバイト数 | 1 回の DMA | 時間 | 起動の 16 µs を除いた帯域 |
|---|---|---|---|---|
| `stream_dtype_fp32` | 32 MiB | 512 KiB | 103.1 µs | 約 385 GB/s |
| `stream_dtype_bf16` | 16 MiB | 256 KiB | 64.5 µs | 約 346 GB/s |
| `stream_dtype_fp8` | 8 MiB | 128 KiB | 53.4 µs | 約 224 GB/s |

起動の固定の 16 µs を除くと、時間は 87.1 µs、48.5 µs、37.4 µs になる。fp32 に対する比は bf16 で 0.557、fp8 で 0.43 である。バイト数の比は 0.5 と 0.25 なので、bf16 はほぼバイト数どおりに縮むが、fp8 はバイト数の比ほどには縮まない。

理由は、要素数を揃えたまま型を小さくすると、1 回の DMA が運ぶバイト数も小さくなることにある。fp32 のタイルは 512 KiB だが、fp8 のタイルは 128 KiB しかない。疎な行の章で見たとおり、2 本のキューで読むときの帯域は 1 回の DMA が 512 KiB で約 386 GB/s、256 KiB で約 361 GB/s、128 KiB で約 241 GB/s で、この表の 3 つの値とよく合う。命令の数は 3 つの型で同じ 64 回なので、命令ごとの固定の費用は型を小さくしても減らない。

ここから言えるのは、fp8 で重みのバイト数を半分や 4 分の 1 にしても、DMA の 1 回の大きさを保たなければ時間はバイト数ほど減らないということである。fp8 の重みを読むカーネルでは、1 回の DMA で運ぶ要素数を bf16 のときの 2 倍に増やし、1 回あたりのバイト数を 512 KiB 以上に保つように並べ直す必要がある。

# まとめ

低精度にすると転送のバイト数は確実に減るが、TensorE が速くなるかは型とコアの世代で決まる。trn2 の NeuronCore-v3 では FP8 にしただけでは BF16 と同じ約 72 TFLOPS で、タイルを $[128, 2, X]$ に並べる double_row のモードで約 143 TFLOPS になった。MX の行列積は Trainium3 からで、vLLM Neuron は trn2 で MXFP4 を受け付けずに BF16 に戻すので、FP4 の行列積を持つ GPU と比べると、FP4 のモデルでは trn2 が演算と重みの読み込みの両方で不利になる。メモリの側では、同じ要素数を fp8 で読むと fp32 の 0.43 倍の時間になったが、バイト数の比の 0.25 に届かなかったのは 1 回の DMA が 128 KiB に小さくなったからで、低精度の効き目を引き出すには DMA の大きさを保つ並べ方が要る。
