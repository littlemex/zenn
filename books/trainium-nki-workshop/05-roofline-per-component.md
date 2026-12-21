---
title: "部品ごとの roofline"
---

# はじめに

第 2 章の roofline は、演算器が 1 つ、帯域が 1 つの機械を考えて、カーネルの時間の下限を出した。性能の上限は、時間で言えば下限である。この章でも時間の下限として書く。チップの仕様書の数字で概算するなら、第 2 章の形で足りる。しかし、下限と実測の差がどこから来るかを細かく議論するには、コアの中身を部品に分けて整理する必要がある。第 3 章で見たとおり、NeuronCore-v3 は、行列積の TensorE、要素ごとの演算の VectorE と ScalarE、GpSimd、データを運ぶ DMA という、別々に動く部品でできているからである。roofline は、この部品ごとに出せる。

この章では、部品ごとに下限を出し、それを組み合わせてカーネル全体の下限を出す方法を説明する。そのうえで、部品の最大のスループットを公開文書と実測で決める。次に、TensorE の時間が FLOP の数ではなく流す列の数で決まることを、NKI のコードと実測で確かめる。最後に、演算が 2 つになったときに、下限と、実測が下限に届くかどうかがどう変わるかを見て、以降の章で使う上限のモデルを層に分けてまとめる。

# 部品が複数あるときの下限

NeuronCore の部品を $c = 1, 2, \ldots$ と番号で呼ぶ。カーネルが部品 $c$ にさせる仕事の量を $W_c$ とする。部品 $c$ が単位時間に進められる仕事の量の最大、つまり最大のスループットを $R_c$ とする。仕事の量の単位は部品ごとに違ってよい。TensorE ならサイクルの数、DMA ならバイト数、ScalarE なら要素の数である。

それぞれの部品は、最大のスループットを超えて仕事を進められない。だから、部品 $c$ は少なくとも $W_c / R_c$ の時間だけ働く。カーネルはすべての部品の仕事を終えなければならないので、時間は次の式を下回らない。

$$
T \ge \max_c \frac{W_c}{R_c}
$$

第 2 章の式は $T \ge \max(F/P,\ B/BW)$ だった。演算の回数 $F$ を演算性能 $P$ で割った時間と、運ぶバイト数 $B$ を帯域 $BW$ で割った時間の、長い方である。これは、上の式で部品を演算器と DMA の 2 つにした特別な場合にあたる。第 2 章と同じ論証なので、部品が同時に働いても順番に働いても、この不等式は成り立つ。

等号になる条件も第 2 章と同じ形である。時間がいちばん長い部品が最初から最後まで最大のスループットで働き、ほかのすべての部品の仕事がその時間の中に収まるときに限り、時間は下限に一致する。部品が増えると、この条件はそろいにくくなる。ある部品の出力を別の部品が待つ依存があると、待つ部品は働けない時間を持つからである。

# 部品の最大のスループット

下限を出すには、部品ごとの最大のスループット $R_c$ が要る。NeuronCore-v3 1 個について、公開されている [Trainium2 のアーキテクチャの値](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)と [NeuronCore-v3 の値](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)を、trn2.48xlarge での実測の値と並べる。この章の実測は、どれも固定したコンテナイメージと nrtpy 2.36.47 を使い、物理コア 1 個で動かし、デバイスの時計で測った 20 回の平均である。GpSimd はこの章では扱わないので、表には入れていない。

| 部品 | 公開文書の値 | 仕事の数え方 | trn2.48xlarge での実測 |
|---|---|---|---|
| TensorE | 2.4 GHz、BF16 で 79 TFLOPS、double row の FP8 で 158 TFLOPS | 流す列の数をサイクルとして数える | BF16 の行列積 1,024 回で、起動の費用を含めて約 72 TFLOPS |
| ScalarE | 1.2 GHz、FP32 で 1.2 TFLOPS | 処理する要素の数 | `[128, 512]` (65,536 要素) の ReLU 1 命令が、ループの外の転送を含む見積もりで約 0.34 µs |
| VectorE | 0.96 GHz、FP32 で 1.0 TFLOPS | 処理する要素の数 | 第 9 章で測る |
| DMA | チップの HBM が 2.9 TB/s | 運ぶバイト数 | 物理コア 1 個で、ほかのコアが止まっている間に、起動の費用を含めて約 407 GB/s |

この表を第 2 章の図と同じ軸に描くと、部品ごとの roofline が並ぶ。横軸は HBM から読む 1 バイトあたりの演算の回数である。第 2 章と同じく、この値を演算強度、線が折れる点を分かれ目と呼ぶ。演算強度が分かれ目より低いカーネルでは HBM の帯域が、高いカーネルでは部品の演算性能が上限を決める。HBM の帯域には、ほかのコアが止まっているときの実測の 407 GB/s を使った。

![Per-component rooflines of one NeuronCore-v3 against HBM at 407 GB/s. TensorE FP8 with double row reaches 158 TFLOPS at a ridge of about 388 FLOP per byte; TensorE BF16 reaches 79 TFLOPS at about 194; ScalarE FP32 reaches 1.2 TFLOPS at about 2.9; VectorE FP32 reaches 1 TFLOPS at about 2.5](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roofline-components.png)

図から読めることは 2 つある。1 つ目は、TensorE の分かれ目が BF16 で約 194 FLOP/バイトと高いことである。トークン 1 個の推論は、重みの行列とベクトルの積である。BF16 の重みは 1 要素が 2 バイトで、1 要素につき乗算と加算の 2 FLOP を使うので、演算強度は約 1 FLOP/バイトになる。この値は、重みを stationary に置いて格子のすべてのセルを使うときの分かれ目である約 194 FLOP/バイトを大きく下回るので、重みを stationary に置く場合は HBM から重みを読む時間が下限を決める。トークン 1 個を stationary に置く場合は、後の節で見るとおり分かれ目そのものが下がる。2 つ目は、分かれ目が ScalarE で約 2.9 FLOP/バイト、VectorE で約 2.5 FLOP/バイトと低いことである。公開の TFLOPS で引いたこの線では、1 要素あたり数 FLOP の要素ごとの演算は、データを HBM から読んでくるなら HBM の帯域が上限を決める。ただし、この章で実測する ReLU は FP32 の 65,536 要素、つまり 262,144 バイトを約 0.34 µs で処理し、バイトに直すと約 770 GB/s で、407 GB/s の約 1.9 倍にとどまる。1 要素に複数の命令をかける演算では、HBM から読む場合でも ScalarE や VectorE の時間が下限を決めうる。しかし、データがすでにコアの中のメモリである SBUF にあるなら HBM は関係なく、ScalarE や VectorE のスループットそのものが上限になる。複数の演算を 1 つにまとめる第 10 章のカーネルでは、間の結果が HBM を通らないので、その演算の下限はこの数え方で出す。

ScalarE と VectorE の公開の TFLOPS から時間を出すのは難しい。1 要素あたり何 FLOP と数えるかが、関数によって違うからである。たとえば ReLU と指数関数を同じ 1 FLOP と数えるのは不自然である。そこでこの本では、ScalarE と VectorE については、要素の数あたりの時間を実測して、部品のスループットとして使う。実測の値は、あるカーネルが達したスループットであり、最大であることを示した値ではない。だから、実測の値で割った時間は、厳密な下限ではなく下限の見積もりである。表の 0.34 µs は、後で見る `two_engines_act` のケースから出した値である。

DMA の 407 GB/s は、物理コア 1 個が 256 MiB を、起動の費用を含む 659.7 µs で読んだ `stream_256m_grid1` から出した値である。256 MiB は $256 \times 2^{20} \approx 2.684 \times 10^{8}$ バイトなので、$2.684 \times 10^{8} \div (659.7 \times 10^{-6}) \approx 4.07 \times 10^{11}$ バイト/秒、つまり約 407 GB/s である。これは、ほかのコアが止まっているときの値で、起動の費用を含むので DMA の最大のスループットより低めに出ている。1 GiB を読む `stream_1g_grid1` は 2,581.7 µs で、$2^{30} \div (2581.7 \times 10^{-6}) \approx 4.16 \times 10^{11}$ バイト/秒、つまり約 416 GB/s になる。407 GB/s で割った DMA の時間は、416 GB/s で割った時間より約 2% 長い見積もりである。チップの 2.9 TB/s を、チップ 1 個に載る 8 個の物理コアで等しく分けると $2.9\ \text{TB/s} \div 8 \approx 363$ GB/s である。8 個の物理コアがすべて同時に読むときは、1 個あたりの平均の帯域はこの値を超えない。この本では、どちらの値を使ったかを、下限を出すたびに書く。

# TensorE の時間は列の数で決まる

TensorE は、FLOP の数で時間が決まる部品ではない。第 3 章で見たとおり、TensorE は stationary の行列を格子に置き、moving の行列の列を 1 サイクルに 1 本ずつ流す。1 回の `nc_matmul` の命令で、stationary は最大で `[128, 128]`、moving は最大で `[128, 512]` である。流す列が $N$ 本なら、1 命令はほぼ $N$ サイクルかかる。stationary が 128 列でも 1 列でも、流す列の数は同じなので、時間も同じになる。

これを trn2.48xlarge で確かめた。行列積で掛けて足し合わせる軸を、縮める軸と呼ぶ。縮める軸の長さを $K = 1024$ とし、moving が 512 列の行列積を、stationary の列の数だけ変えて測った。1 命令が縮めるのは 128 なので、どちらのケースも命令は $1024 \div 128 = 8$ 回である。

| ケース | stationary の列 | FLOP | 時間 |
|---|---|---|---|
| `matmul_k1024_m128_n512` | 128 | $2 \times 1024 \times 128 \times 512 \approx 1.3 \times 10^{8}$ | 28.0 µs |
| `matmul_k1024_m1_n512` | 1 | $2 \times 1024 \times 1 \times 512 \approx 1.0 \times 10^{6}$ | 28.0 µs |

FLOP が 128 倍違っても、時間は同じ 28.0 µs だった。この 28.0 µs には、カーネルの起動と DMA の時間も入っている。TensorE の分は、8 命令で 1 命令 512 列なので $8 \times 512 \div (2.4 \times 10^{9}) \approx 1.7$ µs である。ただし、この 2 つのケースでは各 `nc_matmul` がその直前の DMA を待つので、TensorE の約 1.7 µs が DMA の待ちに隠れている可能性があり、この比較だけでは TensorE の時間を切り分けられない。そこで、後の節で載せる、データを SBUF に置いたまま行列積を繰り返す 2 つのカーネルで比べる。stationary が `[128, 1]` で 256 命令の `two_engines_mm` は 74.3 µs、stationary が `[128, 128]` の `matmul_rate` を 256 命令にしたケースは 1 命令あたり 0.290 µs、全体で約 74.2 µs で、FLOP が 128 倍違っても時間はほぼ同じだった。どちらも起動の費用を含む値である。だから TensorE の部品の下限、つまり TensorE の仕事 $W_{\text{TensorE}}$ を最大のスループット $R_{\text{TensorE}}$ で割った時間は、FLOP を TFLOPS で割るのではなく、流す列の数をクロックで割って出す。

$$
\frac{W_{\text{TensorE}}}{R_{\text{TensorE}}} = \frac{\text{命令の数} \times \text{1 命令で流す列の数}}{2.4 \times 10^{9}\ \text{サイクル/秒}}
$$

公開の 79 TFLOPS は、格子のすべてのセルを使う stationary が 128 列のときの値と読める。1 サイクルに $128 \times 128$ 個のセルが乗算と加算を 1 回ずつ行うと数えると、$2.4 \times 10^{9} \times 2 \times 128 \times 128 \approx 7.9 \times 10^{13}$ FLOP/秒で、公開の 79 TFLOPS と合う。stationary が 1 列なら、使うセルは格子の 128 分の 1 なので、FLOP で見た性能も 128 分の 1 になる。トークンを stationary に置く推論のカーネルでは、トークンが 1 個のとき、TensorE の FLOP で見た性能は $79 \div 128 \approx 0.6$ TFLOPS になる。このとき、407 GB/s の HBM に対する分かれ目も $194 \div 128 \approx 1.5$ FLOP/バイトまで下がり、重みとベクトルの積の演算強度である約 1 FLOP/バイトとの差は小さくなる。演算強度が分かれ目より低いので HBM から重みを読む時間が下限を決めることは変わらないが、TensorE の時間は HBM の時間の約 $1 \div 1.5 \approx 0.67$ 倍まで近づく。

# コードで命令を数える

TensorE の最大のスループットを実測で確かめるために、データを SBUF に置いたまま行列積を何度も繰り返すカーネル [`matmul_rate`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L94-L113) を書いた。docstring は省いて載せる。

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

最初の 2 回の `dma_copy` で、stationary の `[128, 128]` と moving の `[128, 512]` を SBUF に 1 回だけ運ぶ。そのあとのループで、同じ 2 枚を使った `nc_matmul` を `reps` 回、ここでは 1,024 回繰り返す。結果は、行列積の結果を受けるメモリである PSUM の同じ場所に足し込む。最後に VectorE で PSUM から SBUF に写し、HBM に書く。転送は最初と最後だけなので、時間のほとんどは TensorE の仕事になる。`perf_mode` は FP8 のための特別な動作の指定で、第 20 章で使う。ここでは `none` である。

コードから TensorE の仕事を数える。命令は 1,024 回で、1 命令で 512 列を流すので、流す列は合計で $1024 \times 512 = 524{,}288$ 本である。部品の下限は次のとおりである。

$$
\frac{524{,}288}{2.4 \times 10^{9}} \approx 218\ \mu\text{s}
$$

trn2.48xlarge の物理コア 1 個で測ると、BF16 の `matmul_rate_bf16` は 240.1 µs だった。この時間には、カーネルを 1 回実行するたびにかかる固定の時間が入っている。これを起動の費用と呼ぶ。第 6 章で測ると約 16 µs で、これを引くと約 224 µs である。部品の下限の約 218 µs と比べると $218 \div 224 \approx 0.97$ である。約 224 µs にはループの外の DMA と PSUM からの写しの時間も残っているので、TensorE は、列の数から出した最大のスループットの約 97% 以上で働いていると見積もれる。

FLOP で見ると、$1024 \times 2 \times 128 \times 128 \times 512 \approx 1.72 \times 10^{10}$ FLOP を、起動の費用を含む 240.1 µs で終えているので、約 72 TFLOPS である。公開の 79 TFLOPS の約 9 割にあたる。97% より低く見えるのは、こちらは起動の費用を引いていないからである。

# 演算が 2 つになったとき

演算が 2 つあるときは、2 つの関係によって下限の考え方が変わる。

1 つ目は、2 つの演算が順番に並ぶ場合である。行列積の結果に活性化関数をかけるのがその例である。2 つを別々のカーネルにすると、間の結果を HBM に書いて読み戻す転送が増え、DMA の仕事 $W_{\text{DMA}}$ が増える。2 つを 1 つのカーネルにまとめると、間の結果は PSUM や SBUF に残り、転送が消える。まとめたカーネルを fused kernel と呼ぶ。trn2.48xlarge で測ると、行列積のあと ReLU をかけるカーネルは、まとめた `mm_relu_fused` が 114.8 µs、間に HBM の往復を入れた `mm_relu_hbm` が 121.7 µs だった。この差の詳細は第 10 章で読む。

2 つ目は、2 つの演算が互いの結果を使わない場合である。部品ごとの下限の式は、順番に走らせても同時に走らせても、長い方の時間を返す。違うのは実測が下限に届くかどうかで、別々の部品で同時に走らせれば、実測は 2 つの和ではなく長い方に近づく。これを NKI のカーネル [`two_engines`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L47-L75) で確かめた。docstring と、ループの後で結果を HBM に書く行は省いて載せる。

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

ループは `reps` の既定の 256 回まわる。ループの中に、TensorE の `nc_matmul` と ScalarE の `activation` が交互に書いてある。2 つの命令の間にはデータの受け渡しがない。行列積は `s` と `m` から `ps` へ、ReLU は `x` から `y` へ書くだけである。`y[:, i % 2, :]` は、ReLU の書き先を 2 つの場所で交互に使う指定で、同じ場所への書き込みが続かないようにしている。コードの `P` は 128 で、SBUF と PSUM のパーティションの数である。前の章の式の演算性能 $P$ とは別のものである。`mode` で、行列積だけ、ReLU だけ、両方を選ぶ。

部品ごとの時間を出す。TensorE の下限は、256 命令で 1 命令 512 列なので、$256 \times 512 \div (2.4 \times 10^{9}) \approx 55$ µs である。ScalarE の時間には、ReLU だけを走らせた `two_engines_act` の実測 102.0 µs から起動の費用の約 16 µs を引いた約 86 µs を使う。この値はループの外の転送の時間も含み、256 命令で割ると 1 命令あたり $86 \div 256 \approx 0.34$ µs である。この約 86 µs は、ScalarE の最大のスループットから出した下限ではなく、同じカーネルの実測である。2 つを同時に走らせたときに届きうる時間は長い方の約 86 µs で、起動の費用を足すと約 102 µs になる。だから、ここで確かめるのは下限との一致ではなく、行列積を足しても時間が延びないことである。

![Two independent operations on two engines, measured on one physical core. TensorE only takes 74.3 microseconds, ScalarE only takes 102.0, and both in one kernel take 102.1, the length of the longer one](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/two-ops.png)

実測では、行列積だけの `two_engines_mm` が 74.3 µs、ReLU だけの `two_engines_act` が 102.0 µs、両方の `two_engines_both` が 102.1 µs だった。行列積だけの 74.3 µs は、TensorE の下限の約 55 µs に起動の費用を足した約 71 µs に近い。両方を入れても、2 つの和から起動の費用の 1 回分を引いた $74.3 + 102.0 - 16 \approx 160$ µs ではなく、長い方の 102.0 µs とほぼ同じ時間で終わった。TensorE と ScalarE が別々の部品として同時に動き、短い方の仕事が長い方の時間の中に収まったからである。部品ごとの下限の式の等号の条件のうち、短い方の仕事が長い方の時間の中に収まるという部分が、ここでは満たされている。ScalarE が最大のスループットで働いているかどうかは、この測定からは分からない。2 つの演算が互いの結果を使わない場合は、第 12 章でさらに詳しく扱う。

# 上限のモデルの層

ここまでの考え方を、以降の章で使う上限のモデルとして層に分けてまとめる。表の下の行ほど、コアの中身を細かく分け、部品の間の制約を足したものになる。

| 層 | 足すこと | 下限、または下限と実測の差への効き方 |
|---|---|---|
| L0 roofline | チップの演算性能 $P$ と HBM の帯域 $BW$ の 2 つだけ | 演算の回数 $F$ と運ぶバイト数 $B$ から $\max(F/P,\ B/BW)$。仕様書の数字で概算するときに使う |
| L1 部品ごとの roofline | TensorE、ScalarE、VectorE、DMA のそれぞれの仕事 $W_c$ と最大のスループット $R_c$ | $\max_c W_c / R_c$。TensorE は列の数、DMA はバイト数で数える |
| L2 依存 | ある部品の出力を別の部品が待つ順序 | 待つ部品が働けない時間が加わり、実測が下限より延びる |
| L3 容量 | PSUM にある 8 個の bank と呼ぶ区画と、SBUF の上で使い回す場所の数 | 場所が足りないと、同時に進むはずの仕事が順番になる |
| L4 固定の費用 | 命令ごと、カーネルごとにかかる時間 | 小さな仕事を多く出すほど効く |

L4 の固定の費用は、trn2.48xlarge で測ると次の大きさだった。カーネルの起動は約 16 µs で、これは第 6 章の `copy_f512` から出す。`dge_mode` が hwdge の DMA の命令は 1 回あたり約 0.9 µs で、これは第 7 章で測る。ScalarE については固定の分だけを分けて測っておらず、この章で出した約 0.34 µs は `[128, 512]` の ReLU 1 命令の全体の時間である。

L0 と L1 は不等式で、$P$、$BW$、$R_c$ に本当の最大の値を入れる限り、どんなカーネルでも成り立つ下限である。407 GB/s や ReLU の約 0.34 µs のような実測の値を入れたときは、下限の見積もりになる。L2 から L4 は、カーネルの書き方によって下限と実測の差を作る原因の分類である。以降の章では、まず L1 で下限を出し、実測との差を L2 から L4 のどれで説明できるかを考える。

たとえば第 10 章の `mm_relu_fused` で L1 の下限を出す。TensorE の仕事は 64 命令で 1 命令 512 列なので、$64 \times 512 \div (2.4 \times 10^{9}) \approx 14$ µs である。DMA が運ぶのは、BF16 の入力 `[8192, 128]` と重み `[8192, 512]`、FP32 の出力 `[128, 512]` を合わせて $(8192 \times 128 + 8192 \times 512) \times 2 + 128 \times 512 \times 4 \approx 1.07 \times 10^{7}$ バイト、つまり約 10.7 MB で、ほかのコアが止まっているときの 407 GB/s で割ると約 26 µs である。L1 の下限は長い方の約 26 µs で、起動の費用を足しても約 42 µs だが、実測は 114.8 µs である。実測との差は $114.8 - 42 \approx 73$ µs である。筆者は、この差の原因として L4 の固定の費用をまず疑っている。このカーネルは、stationary に 64 回、重みに 64 回、出力に 1 回の、合わせて 129 回の小さな DMA の命令を出すからである。第 7 章で hwdge の DMA について測る 1 命令あたり約 0.9 µs を仮に当てはめると $129 \times 0.9 \approx 116$ µs で、差の約 73 µs と同じ桁になる。ただし 116 µs は差の約 73 µs を超えるので、129 回の固定の費用が順番にすべて足されるという説明は成り立たない。固定の費用の一部が重なっているか、`dge_mode` を指定していないこのカーネルの DMA では 1 命令あたりの費用が約 0.9 µs と違うかである。各 `nc_matmul` がその重みの DMA を待つ L2 の依存とも切り分けていないので、L4 は候補であり、内訳を測った結論ではない。

# まとめ

部品が複数あるコアでは、下限は $T \ge \max_c W_c / R_c$ で、部品ごとの仕事を部品ごとの最大のスループットで割った時間のうち最大のものになる。TensorE の時間は FLOP ではなく流す列の数で決まり、trn2.48xlarge の物理コア 1 個で BF16 の行列積を繰り返すカーネルでは、起動の費用を引くと、TensorE が列の数から出した最大のスループットの約 97% 以上で働いたと見積もれた。互いの結果を使わない 2 つの演算を別々の部品で同時に動かすと、実測は和ではなく長い方に近づき、`two_engines` の実測は長い方だけを走らせたときとほぼ同じ時間だった。下限と実測の差は、依存、容量、固定の費用の 3 つの層で読む。
