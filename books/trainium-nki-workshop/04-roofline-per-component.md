---
title: "部品ごとの roofline"
---

# はじめに

前の章の roofline は、演算器が 1 つ、帯域が 1 つの機械を考えていた。チップの仕様書の数字で概算するなら、それで足りる。しかし、上限との差がどこから来るかを細かく議論するには、もう一段、コアの中身を部品に分けて整理する必要がある。第 2 章で見たとおり、NeuronCore-v3 は TensorE、VectorE、ScalarE、GpSimd、DMA という、別々に動く部品でできているからである。roofline は、この部品ごとに出せる。

この章では、部品ごとに下限を出し、それを組み合わせてカーネル全体の下限を出す方法を説明する。そのうえで、部品の最大の速さを公開文書と実測で決め、TensorE の時間が FLOP の数ではなく流す列の数で決まることを、NKI のコードと実測で確かめる。最後に、演算が 2 つになったときに下限がどう変わるかを見て、以降の章で使う上限のモデルを層に分けてまとめる。

# 部品が複数あるときの下限

NeuronCore の部品を $c = 1, 2, \ldots$ と番号で呼ぶ。カーネルが部品 $c$ にさせる仕事の量を $W_c$、部品 $c$ の最大の速さを $R_c$ とする。仕事の量の単位は部品ごとに違ってよい。TensorE ならサイクルの数、DMA ならバイト数、ScalarE なら要素の数である。

それぞれの部品は、自分の仕事を最大の速さより速くは進められない。だから、部品 $c$ は少なくとも $W_c / R_c$ の時間だけ働く。カーネルはすべての部品の仕事を終えなければならないので、時間は次の式を下回らない。

$$
T \ge \max_c \frac{W_c}{R_c}
$$

前の章の $T \ge \max(F/P,\ B/BW)$ は、この式で部品を演算器と DMA の 2 つにした特別な場合である。前の章と同じ論証なので、部品どうしが重なるかどうかによらず、この不等式は成り立つ。

等号になる条件も前の章と同じ形である。時間がいちばん長い部品が最初から最後まで最大の速さで働き、ほかのすべての部品の仕事がその時間の中に収まるときに限り、時間は下限に一致する。部品が増えると、この条件はそろいにくくなる。ある部品の出力を別の部品が待つ依存があると、待つ部品は働けない時間を持つからである。

# 部品の最大の速さ

下限を出すには、部品ごとの $R_c$ が要る。NeuronCore-v3 1 個について、公開文書の値と trn2.48xlarge での実測の値を並べる。

| 部品 | 公開文書の値 | 仕事の数え方 | trn2.48xlarge での実測 |
|---|---|---|---|
| TensorE | 2.4 GHz、BF16 で 79 TFLOPS、FP8 で 158 TFLOPS | 流す列の数をサイクルとして数える | BF16 の行列積 1,024 回で約 72 TFLOPS |
| ScalarE | 1.2 GHz、FP32 で 1.2 TFLOPS | 処理する要素の数 | `[128, 512]` の ReLU 1 命令が約 0.34 µs |
| VectorE | 0.96 GHz、FP32 で 1.0 TFLOPS | 処理する要素の数 | 第 8 章で測る |
| DMA | チップの HBM が 2.9 TB/s | 運ぶバイト数 | ほかのコアが止まっている間に約 407 GB/s |

公開文書の値は、[NKI の Trainium2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)と [NeuronCore-v3 の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)のものである。

この表を前の章の図と同じ軸に描くと、部品ごとの屋根が並ぶ。横軸は HBM から読む 1 バイトあたりの演算の回数である。

![Per-component rooflines of one NeuronCore-v3 against HBM at 407 GB/s. TensorE FP8 with double row reaches 158 TFLOPS at a ridge of about 388 FLOP per byte; TensorE BF16 reaches 79 TFLOPS at about 194; ScalarE FP32 reaches 1.2 TFLOPS at about 2.9; VectorE FP32 reaches 1 TFLOPS at about 2.5](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roofline-components.png)

図から読めることは 2 つある。1 つ目は、TensorE の分かれ目が約 194 FLOP/バイトと高いことである。トークン 1 個の推論の行列とベクトルの積は演算強度が約 1 なので、TensorE を使い切るにはほど遠く、HBM から重みを読む時間が全体を決める。2 つ目は、ScalarE と VectorE の分かれ目が約 3 FLOP/バイトと低いことである。要素ごとの演算は 1 要素あたり数 FLOP しかしないので、データを HBM から読んでくるなら、ほとんどの場合 HBM の帯域が上限を決める。しかし、データがすでに SBUF にあるなら HBM は関係なく、ScalarE や VectorE の速さそのものが上限になる。融合したカーネルでは、まさにこの場合が起きる。

ScalarE と VectorE の公開の TFLOPS から時間を出すのは難しい。1 要素あたり何 FLOP と数えるかが、関数によって違うからである。たとえば ReLU と指数関数を同じ 1 FLOP と数えるのは不自然である。そこでこの本では、ScalarE と VectorE については、要素の数あたりの時間を実測して、部品の速さとして使う。表の 0.34 µs は、後で見る `two_engines_act` のケースから出した値である。

DMA の 407 GB/s は、物理コア 1 個が 256 MiB を読んだ `stream_256m_grid1` の値で、ほかのコアが止まっているときの値である。チップの 2.9 TB/s を 8 個の物理コアで等しく分けると約 362 GB/s なので、すべてのコアが同時に読むときは、1 個あたりの帯域はこれに近づく。どちらの値を使ったかは、下限を出すたびに書く。

# TensorE の時間は列の数で決まる

TensorE は、FLOP の数で時間が決まる部品ではない。第 2 章で見たとおり、TensorE は stationary の行列を格子に置き、moving の行列の列を 1 サイクルに 1 本ずつ流す。1 回の `nc_matmul` の命令で、stationary は最大で `[128, 128]`、moving は最大で `[128, 512]` である。流す列が $N$ 本なら、1 命令はほぼ $N$ サイクルかかる。stationary が 128 列でも 1 列でも、流す列の数は同じなので、時間も同じになる。

これを trn2.48xlarge で確かめた。縮める軸 $K = 1024$ で、moving が 512 列の行列積を、stationary の列の数だけ変えて測った。

| ケース | stationary の列 | FLOP | 時間 |
|---|---|---|---|
| `matmul_k1024_m128_n512` | 128 | $2 \times 1024 \times 128 \times 512 \approx 1.3 \times 10^{8}$ | 28.0 µs |
| `matmul_k1024_m1_n512` | 1 | $2 \times 1024 \times 1 \times 512 \approx 1.0 \times 10^{6}$ | 28.0 µs |

FLOP が 128 倍違っても、時間は同じ 28.0 µs だった。だから TensorE の部品の下限は、FLOP を TFLOPS で割るのではなく、流す列の数をクロックで割って出す。

$$
\frac{W_{\text{TensorE}}}{R_{\text{TensorE}}} = \frac{\text{命令の数} \times \text{1 命令で流す列の数}}{2.4 \times 10^{9}\ \text{サイクル/秒}}
$$

公開の 79 TFLOPS は、格子のすべてのセルを使う stationary が 128 列のときの値である。stationary が 1 列なら、格子の 128 分の 1 しか使わないので、FLOP で見た性能も 128 分の 1 になる。トークンを stationary に置く推論のカーネルでは、トークンが 1 個のとき、TensorE の FLOP で見た性能は約 0.6 TFLOPS にしかならない。

# コードで命令を数える

TensorE の最大の速さを実測で確かめるために、データを SBUF に置いたまま行列積を何度も繰り返すカーネルを書いた。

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

[kernels/shapes.py の matmul_rate](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/shapes.py#L94-L113)

最初の 2 回の `dma_copy` で、stationary の `[128, 128]` と moving の `[128, 512]` を SBUF に 1 回だけ運ぶ。そのあとのループで、同じ 2 枚を使った `nc_matmul` を `reps` 回、ここでは 1,024 回繰り返し、結果を PSUM の同じ場所に足し込む。最後に VectorE で退避して HBM に書く。転送は最初と最後だけなので、時間のほとんどは TensorE の仕事になる。`perf_mode` は FP8 のための特別な動作の指定で、第 19 章で使う。ここでは `none` である。

コードから TensorE の仕事を数える。命令は 1,024 回で、1 命令で 512 列を流すので、流す列は合計で $1024 \times 512 = 524{,}288$ 本である。部品の下限は次のとおりである。

$$
\frac{524{,}288}{2.4 \times 10^{9}} \approx 218\ \mu\text{s}
$$

trn2.48xlarge で物理コア 1 個で測ると、BF16 の `matmul_rate_bf16` は 240.1 µs だった。起動の費用の約 16 µs を引くと約 224 µs で、部品の下限の約 97% の速さで TensorE が働いている。FLOP で見ると、$1024 \times 2 \times 128 \times 128 \times 512 \approx 1.72 \times 10^{10}$ FLOP を 240.1 µs で終えているので、約 72 TFLOPS である。公開の 79 TFLOPS の約 9 割にあたる。

# 演算が 2 つになったとき

演算が 2 つあるときは、2 つの関係によって下限の考え方が変わる。

1 つ目は、2 つの演算が順番に並ぶ場合である。行列積の結果に活性化関数をかけるのがその例である。2 つを別々のカーネルにすると、間の結果を HBM に書いて読み戻す転送が増え、DMA の仕事 $W_{\text{DMA}}$ が増える。2 つを 1 つのカーネルにまとめると、間の結果は PSUM や SBUF に残り、転送が消える。まとめたカーネルを fused kernel と呼ぶ。trn2.48xlarge で測ると、行列積のあと ReLU をかけるカーネルは、まとめた `mm_relu_fused` が 114.8 µs、間に HBM の往復を入れた `mm_relu_hbm` が 121.7 µs だった。この差の詳細は第 9 章で読む。

2 つ目は、2 つの演算が互いに関係しない場合である。別々の部品で同時に走らせれば、下限は 2 つの和ではなく、長い方で決まる。これを NKI のカーネルで確かめた。

```python
def two_engines(st, mv, a, reps=256, mode="both"):
    s = nl.ndarray(st.shape, dtype=st.dtype, buffer=nl.sbuf)
    m = nl.ndarray(mv.shape, dtype=mv.dtype, buffer=nl.sbuf)
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=st)
    nisa.dma_copy(dst=m, src=mv)
    nisa.dma_copy(dst=x, src=a)
    ps = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.psum)
    y = nl.ndarray((P, 2, 512), dtype=nl.float32, buffer=nl.sbuf)
    r = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=r, value=0.0)
    nisa.memset(dst=y, value=0.0)
    for i in range(reps):
        if mode in ("mm", "both"):
            nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0)
        if mode in ("act", "both"):
            nisa.activation(dst=y[:, i % 2, :], op=nl.relu, data=x)
```

[kernels/combine.py の two_engines](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/combine.py#L47-L69)

ループの中に、TensorE の `nc_matmul` と ScalarE の `activation` が交互に書いてある。2 つの命令の間にはデータの受け渡しがない。行列積は `s` と `m` から `ps` へ、ReLU は `x` から `y` へ書くだけである。`y[:, i % 2, :]` は、ReLU の書き先を 2 つの場所で交互に使う指定で、同じ場所への書き込みが続かないようにしている。`mode` で、行列積だけ、ReLU だけ、両方を選ぶ。

部品ごとの下限を出す。TensorE は 256 命令で 1 命令 512 列なので、$256 \times 512 \div (2.4 \times 10^{9}) \approx 55$ µs である。ScalarE は 256 命令で、1 命令が約 0.34 µs なので約 87 µs である。2 つを同時に走らせたときの下限は長い方の約 87 µs で、起動の費用を足すと約 103 µs になる。

![Two independent operations on two engines, measured on one physical core. TensorE only takes 74.3 microseconds, ScalarE only takes 102.0, and both in one kernel take 102.1, the length of the longer one](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/two-ops.png)

実測では、行列積だけの `two_engines_mm` が 74.3 µs、ReLU だけの `two_engines_act` が 102.0 µs、両方の `two_engines_both` が 102.1 µs だった。両方を入れても、和の約 176 µs ではなく、長い方の 102.0 µs とほぼ同じ時間で終わった。TensorE と ScalarE が別々の部品として同時に動き、短い方の仕事が長い方の時間の中に収まったからである。部品ごとの下限の式の等号の条件が、ここではほぼ満たされている。表の ScalarE の 1 命令 0.34 µs は、この `two_engines_act` の 102.0 µs から起動の費用を引き、256 命令で割って出した値である。

この 2 つ目の場合は、第 11 章でさらに詳しく扱う。

# 上限のモデルの層

ここまでの考え方を、以降の章で使う上限のモデルとして層に分けてまとめる。表の下の行ほど、コアの中身を細かく分け、部品の間の制約を足したものになる。

| 層 | 足すこと | 下限への効き方 |
|---|---|---|
| L0 roofline | チップの演算性能と HBM の帯域の 2 つだけ | $\max(F/P,\ B/BW)$。仕様書の数字で概算するときに使う |
| L1 部品ごとの roofline | TensorE、ScalarE、VectorE、DMA のそれぞれの仕事と速さ | $\max_c W_c / R_c$。TensorE は列の数、DMA はバイト数で数える |
| L2 依存 | ある部品の出力を別の部品が待つ順序 | 待つ部品が働けない時間が加わり、下限より延びる |
| L3 容量 | PSUM の 8 個の bank と、SBUF の上で使い回す場所の数 | 場所が足りないと、重なるはずの仕事が順番になる |
| L4 固定の費用 | 命令ごと、カーネルごとにかかる時間 | 小さな仕事を多く出すほど効く |

L4 の固定の費用は、trn2.48xlarge で測ると次の大きさだった。カーネルの起動は約 16 µs で、これは第 5 章の `copy_f512` から出す。DMA の命令は 1 回あたり約 0.9 µs で、これは第 6 章で測る。ScalarE の `[128, 512]` の命令は 1 回あたり約 0.34 µs で、この章の `two_engines_act` から出した。

L0 と L1 は不等式で、どんなカーネルでも成り立つ下限である。L2 から L4 は、カーネルの書き方によって下限と実測の差を作る原因の分類である。以降の章では、まず L1 で下限を出し、実測との差を L2 から L4 のどれで説明できるかを考える。たとえば第 9 章の `mm_relu_fused` は、TensorE の仕事が約 14 µs、DMA が運ぶバイト数で見た仕事が約 26 µs しかないのに、実測は 114.8 µs である。筆者は、この差の大半を、小さな DMA の命令を約 128 回出していることによる L4 の固定の費用と見ている。1 回 0.9 µs の命令が 128 回で約 115 µs になるからである。

# まとめ

部品が複数あるコアでは、下限は $T \ge \max_c W_c / R_c$ で、部品ごとの仕事を部品ごとの速さで割った時間のうち最大のものになる。TensorE の時間は FLOP ではなく流す列の数で決まり、BF16 の行列積を繰り返すカーネルは列の数から出した下限の約 97% で動いた。関係のない 2 つの演算を別々の部品で動かすと、時間は和ではなく長い方で決まり、下限と実測の差は依存、容量、固定の費用の 3 つの層で読む。
