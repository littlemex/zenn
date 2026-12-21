---
title: "MoE の expert 1 個を NKI で書き ReLU² と SwiGLU を比べる"
---

# はじめに

この章では、Mixture of Experts を略した MoE の層にある expert 1 個を、1 本の NKI カーネルとして書く。expert は feed-forward network を略した FFN の小さなもので、重みの行列で幅を広げる up の射影、活性化関数、重みの行列で幅を戻す down の射影の 3 つのステップでできている。ここまでの章で別々に見てきた DMA、TensorE、ScalarE、VectorE、transpose、PSUM の使い方が、1 本のカーネルの中で全部つながる。

扱う活性化関数は 2 つある。1 つは ReLU を 2 乗する ReLU² で、重みの行列は up と down の 2 枚で済む。もう 1 つは SwiGLU で、gate という 3 枚目の行列を読み、gate 側に SiLU を当ててから up 側と要素ごとに掛ける。この章を読み終えると、2 つの違いが NKI のコードのどの行に現れ、実行時間のどこに効くかを、roofline の言葉で説明できるようになる。

# expert 1 個の計算と形

expert 1 個は、トークンの数を $T$、隠れ層の幅を $H$、中間の幅を $I$ として次の式で書ける。$x$ は $[T, H]$ の入力、$W_\text{up}$ と $W_\text{gate}$ は $[H, I]$、$W_\text{down}$ は $[I, H]$ の重みである。

$$
\text{ReLU}^2:\quad y = \left(\max(x W_\text{up}, 0)\right)^2 W_\text{down}
$$

$$
\text{SwiGLU}:\quad y = \left(\operatorname{silu}(x W_\text{gate}) \odot x W_\text{up}\right) W_\text{down}
$$

$\odot$ は要素ごとの積である。$\operatorname{silu}(z) = z \cdot \sigma(z)$ で、$\sigma(z) = 1 / (1 + e^{-z})$ はシグモイド関数である。この章のカーネルは $H = 4096$、$I = 2048$、重みと入力は BF16 で、$T = 1$ と $T = 128$ の 2 通りを測る。$T = 1$ は推論の decode で 1 トークンずつ進む場面に、$T = 128$ は 128 トークンをまとめて処理する場面にあたる。

コードを書く前に、時間を 2 つの測定値から見積もる。物理コア 1 個の BF16 の行列積は `matmul_rate` の測定で約 72 TFLOPS、HBM の帯域は `stream_256m_grid1` の測定で約 407 GB/s である。重みは BF16 で 1 要素が 2 バイトなので、ReLU² の 2 枚は $2 \times 4096 \times 2048 \times 2$ バイト $= 32$ MiB になり、読み込みの時間は $32\,\text{MiB} \div 407\,\text{GB/s} \approx 82$ µs である。演算は、行列 1 枚につき積と和を 1 回ずつ数えて $T \times H \times I \times 2$ 回なので、ReLU² の 2 枚では $T = 128$ のとき $2 \times 128 \times 4096 \times 2048 \times 2 \approx 4.3 \times 10^9$ 回、つまり約 4.3 GFLOP になり、72 TFLOPS で割ると約 60 µs である。SwiGLU は行列が 3 枚なので、どちらも 1.5 倍になる。

| 見積もり | ReLU² | SwiGLU |
|---|---|---|
| 重みのバイト数 | 2 枚、32 MiB | 3 枚、48 MiB |
| 重みの読み込みの時間 (407 GB/s) | 約 82 µs | 約 124 µs |
| $T = 128$ の演算の回数 | 約 4.3 GFLOP | 約 6.4 GFLOP |
| $T = 128$ の演算の時間 (72 TFLOPS) | 約 60 µs | 約 89 µs |

実行時間は、重みの読み込みの時間と演算の時間のどちらよりも短くはならない。この見積もりでは、$T = 128$ でも重みの読み込みの方が演算より長いので、どちらの expert も、時間の下限を決めるのは重みの読み込みである。roofline の言葉では、下限が memory-bound の側にある。この章では、表の重みの読み込みの時間を、重みのバイト数で決まる下限と呼ぶ。この下限は、物理コア 1 個で測った約 407 GB/s を帯域の上限とみなしたときの時間の下限で、カーネルがこの時間で終わるという予測ではない。

![expert 1 個の流れ。SBUF の xT から TensorE の up の行列積で PSUM へ、ScalarE と VectorE の活性化で BF16 に、transpose で hT に、down の行列積で y へ進む。w_up と w_gate と w_down は HBM から 128 × 512 の DMA で読む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch17-expert-flow.png)

図のとおり、カーネルは up の行列積、活性化、transpose、down の行列積の 4 つのステップでできている。重みは HBM から 128 行 × 512 列ずつ読み、入力と途中の値はすべて SBUF と PSUM の中に置いたままにする。

# 入力を partition に並べる

TensorE の行列積は、$[128, M]$ の stationary と $[128, N]$ の moving という 2 つのタイルを掛けて、$[M, N]$ の結果を PSUM に書く。2 つのタイルに共通する 128 の向きが partition で、行列積で掛けて足し合わせると消える次元、つまり縮約する次元をここに置く。$x W_\text{up}$ の縮約する次元は隠れ層の幅 $H$ なので、入力は、トークンの数 $T$ を先に置いた $[T, H]$ ではなく、転置した $x^\top = [H, T]$ で受け取り、$H$ を 128 行ずつに切って partition に並べる。

```python
def _rows_to_partitions(xt):
    """xt[K, T] -> SBUF [128, K / 128, T]: the contraction dimension K on the partitions, as TensorE needs it."""
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s
```

[入力を partition に並べる関数](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L8-L14)は、SBUF に $[128, K/128, T]$ の置き場を 1 つ取り、縮約する次元 $K = 4096$ を 128 行ずつ 32 回の DMA で写す。`s[:, k, :]` は k 番目の 128 行で、形は $[128, T]$ なので、そのまま TensorE の stationary に渡せる。入力は $T \le 128$ の BF16 なので、32 枚を合わせても最大 $4096 \times 128 \times 2$ バイト $= 1$ MiB で、up の射影が終わるまで SBUF に置いたまま使う。

# 1 つの PSUM のバンクに縮約を積む

up の射影の結果は、トークンの数 $T$ と中間の幅 $I$ で $[T, I]$ の形になり、PSUM のバンクの幅に合わせて 512 列ずつに切って作る。PSUM の 1 つのバンクには FP32 で 512 列が入り、TensorE はその中で部分和を足し込み続けられる。

```python
def _project(s, w, c, accumulate_into):
    """accumulate_into[T, 512] = sum_k s[:, k, :].T @ w[k*128:(k+1)*128, c*512:(c+1)*512]."""
    KB = s.shape[1]
    for k in range(KB):
        m = nl.ndarray((P, CW), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, c * CW:(c + 1) * CW])
        nisa.nc_matmul(dst=accumulate_into, stationary=s[:, k, :], moving=m, accumulate=k > 0)
```

[512 列ぶんの射影](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L17-L23)は、縮約する 4096 行を 128 行ずつに分けて 32 回の行列積を重ねる。k 回目のループは、重みの 128 行 × 512 列を 1 回の DMA で SBUF の `m` に読み、`nc_matmul` で `s[:, k, :]` を stationary、`m` を moving として掛けて、$[T, 512]$ の結果を PSUM に足す。`accumulate=k > 0` は、最初の 1 回だけ PSUM を上書きし、2 回目からは前の部分和に足すという指定である。32 回が終わると、PSUM には $c$ 番目の 512 列である $x W[:, 512c : 512(c+1)]$ が FP32 で残る。

重みを読む DMA は、この関数の中にしか無い。1 回の DMA は $128 \times 512 \times 2$ バイト $= 128$ KiB で、ReLU² の up は 4 つの 512 列のそれぞれで 32 回、合わせて $4 \times 32 = 128$ 回の DMA になる。

# 活性化の行が ReLU² と SwiGLU の分かれ目

2 つの expert の違いは、PSUM の結果を、活性化の結果 $h$ を置く SBUF の `hb` に変える次の数行に集まっている。

```python
    for c in range(I // CW):
        pu = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
        _project(s, w_up, c, pu)
        if act == "relu2":
            r = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=r, op=nl.relu, data=pu)
            nisa.tensor_tensor(dst=hb[:, c * CW:(c + 1) * CW], data1=r, data2=r, op=nl.multiply, engine=nisa.engine.vector)
        else:
            pg = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
            _project(s, w_gate, c, pg)
            g = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=g, op=nl.silu, data=pg)
            nisa.tensor_tensor(dst=hb[:, c * CW:(c + 1) * CW], data1=g, data2=pu, op=nl.multiply, engine=nisa.engine.vector)
```

[活性化の分岐](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L40-L52)の ReLU² 側は、ScalarE の `activation` が PSUM の `pu` を直接読んで ReLU を当て、VectorE の `tensor_tensor` が同じ値どうしを掛けて 2 乗にする。2 乗の結果は BF16 の `hb` に書かれるので、FP32 から BF16 への変換もこの 1 命令で済む。PSUM から HBM へ一度も戻さずに活性化を当てるところは、カーネル融合の章で見た形そのものである。

SwiGLU 側は、`_project` をもう 1 回呼んで gate の 512 列を別の PSUM のバンク `pg` に作る。ScalarE が `pg` に SiLU を当て、VectorE が SiLU の結果と、PSUM に残っている up の結果 `pu` を掛ける。違いは 2 点に絞れる。1 つ目に、gate の行列を読む DMA と行列積が 512 列ごとに 32 回ずつ増える。2 つ目に、要素ごとの積の相手が自分自身ではなく PSUM の `pu` になる。ScalarE と VectorE の命令の数はどちらも 512 列ごとに 1 回ずつで変わらない。

SwiGLU は 1 つの 512 列のために `pu` と `pg` の 2 つを PSUM に同時に置くので、up のステップで同時に使う PSUM のバンクは ReLU² の 2 倍になる。

# transpose して down の縮約を partition に移す

down の射影の縮約する次元は中間の幅 $I$ である。ところが `hb` はトークンの数 $T$ を先に置いた $[T, I]$ で、partition に並んでいるのはトークンであり、$I$ は partition でない側 (free の向き) に並んでいる。そこで TensorE の transpose で $h^\top = [I, T]$ に直し、$I$ を partition の向きに移してから down の行列積に渡す。

```python
    hT = nl.ndarray((P, I // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(I // P):
        pt = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=hb[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=hT[:, j, :], src=pt, engine=nisa.engine.vector)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    for c in range(H // CW):
        pd = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
        _project(hT, w_down, c, pd)
        nisa.tensor_copy(dst=y[:, c * CW:(c + 1) * CW], src=pd, engine=nisa.engine.vector)
```

[transpose と down の射影](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L53-L62)は、$I = 2048$ を 128 列ずつ 16 回 transpose する。`nc_transpose` は TensorE で動かし、結果はいったん PSUM の `pt` に出るので、VectorE の `tensor_copy` で SBUF の `hT` に移す。そのあと down の射影は、隠れ層の幅 $H = 4096$ を 8 つの 512 列に切り、それぞれで 16 回の行列積を PSUM に積む。512 列ができるたびに VectorE の `tensor_copy` で SBUF の `y` に写し、8 つがそろった `y` を最後に 1 回の DMA で HBM に書く。down の DMA は $8 \times 16 = 128$ 回で、ReLU² と SwiGLU で同じである。

重みを読む DMA の回数をカーネル全体で数えると、ReLU² は up の 128 回と down の 128 回で 256 回、SwiGLU は gate の 128 回が足されて 384 回になる。どれも 128 KiB の DMA である。重み以外の DMA は、入力を写す 32 回と、結果を HBM に書く 1 回である。

# 測った時間と重みのバイト数の下限

us-east-2 の trn2.48xlarge で、`workshop.py` の 4 つのケースを測った。設定は、論理コア 1 個が物理コア 2 個を持つ LNC=2 と nrtpy 2.36.47 で、カーネルは物理コア 1 個だけで動かした。時間はデバイスの時計で測った 20 回の平均で、1 回の実行ごとに起動の固定の費用の約 16 µs を含む。出力はどれも NumPy の計算と相対誤差 $3 \times 10^{-2}$ の範囲で一致した。

| ケース | 重み | $T = 1$ の時間 | $T = 128$ の時間 |
|---|---|---|---|
| `expert_relu2` | 2 枚、32 MiB | 239.6 µs | 244.4 µs |
| `expert_swiglu` | 3 枚、48 MiB | 339.2 µs | 344.4 µs |

![expert の時間と重みのバイト数による下限の比較。ReLU² は下限 82 µs に対して 240 µs と 244 µs、SwiGLU は下限 124 µs に対して 339 µs と 344 µs。達成した帯域は ReLU² が約 150 GB/s、SwiGLU が約 156 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch17-expert-bounds.png)

図の下限は、最初の節で見積もった重みの読み込みの時間で、ReLU² が 82 µs、SwiGLU が 124 µs である。達成した帯域は、$T = 1$ の時間から起動の固定の費用の約 16 µs を除き、その時間で重みのバイト数を割った値である。行列積、活性化、transpose の時間も分母に入るカーネル全体の実効の値で、DMA だけの帯域ではない。ReLU² は $32\,\text{MiB} \div 223.6\,\mu\text{s} \approx 150$ GB/s、SwiGLU は $48\,\text{MiB} \div 323.2\,\mu\text{s} \approx 156$ GB/s になる。この表と図から 3 つのことが読み取れる。

1 つ目に、トークンの数 $T$ が 1 のときと 128 のときの差は 5 µs ほどである。$T$ を変えても DMA と行列積の命令の数は同じである。行列積 1 回の時間が stationary の列数が 1 でも 128 でも変わらないことは、TensorE の章で測った `matmul_k1024_m128_n512` と `matmul_k1024_m1_n512` がどちらも 28.0 µs だったことから分かる。最初の節の演算の時間は $T = 128$ の見積もりだが、このカーネルでは命令の数が同じなので、TensorE にかかる時間は $T = 1$ にしても $T$ に比例しては短くならない。同じ重みを読むあいだに処理するトークンを 128 個に増やすと、1 トークンあたりの時間は ReLU² で 239.6 µs から $244.4 / 128 \approx 1.9$ µs に下がる。

2 つ目に、$T = 1$ で SwiGLU は ReLU² より $339.2 - 239.6 = 99.6$ µs 長い。増えた仕事は、3 枚目の行列の 16 MiB を読む 128 回の DMA と、それを掛ける 128 回の行列積である。16 MiB を 99.6 µs で割ると約 168 GB/s で、DMA と行列積の 1 組あたりでは $99.6 / 128 \approx 0.78$ µs である。この約 168 GB/s は、上で求めたカーネル全体の約 150 GB/s と約 156 GB/s より 1 割ほど高く、gate の追加ぶんには transpose、down の結果の写し、入力と出力の DMA が含まれないことと合う。重みのバイト数で決まる下限は、ReLU² の 82 µs に対して SwiGLU が 124 µs で、ReLU² の 1.5 倍である。測った時間は SwiGLU が ReLU² の $339.2 / 239.6 \approx 1.42$ 倍で、起動の固定の費用の約 16 µs を除くと $323.2 / 223.6 \approx 1.45$ 倍になる。

3 つ目に、起動の固定の費用を含む測った時間は、重みのバイト数で決まる下限の 2.7〜3.0 倍ある。起動の固定の費用の約 16 µs を除いても、下限の 2.6〜2.8 倍である。上で求めた約 150 GB/s と約 156 GB/s は、物理コア 1 個が 1 MiB の DMA を 2 本のキューに交互に出して読んだときの約 407 GB/s と比べると、4 割弱にあたる。

この差の候補の 1 つは DMA の出し方である。このカーネルは読みやすさを優先して、128 KiB の DMA を 1 回ずつ、キューも DGE のモードも指定せずに発行し、`_project` のループの中で読み込みの直後にその重みを使う。起動の固定の費用を除いた時間を重みの DMA の回数で割ると、ReLU² で $223.6 / 256 \approx 0.87$ µs、SwiGLU で $323.2 / 384 \approx 0.84$ µs と、ほぼ同じ値になる。DMA はどれも 128 KiB なので、この 2 つの値がそろうことは、達成した帯域がそろうことの言い換えである。DMA の回数とバイト数のどちらが効いているかは、次の段落の読むだけのケースで分ける。この値は、DMA の章で hwdge について測った命令ごとの固定の費用の約 0.9 µs と同じ大きさだが、128 KiB を約 407 GB/s で運ぶ約 0.32 µs と、行列積、活性化、transpose の時間も含む。このカーネルは DGE のモードを指定していないので、hwdge の固定の費用だけで説明できたとは言えない。

DMA を 128 KiB に刻む影響は、読むだけのケースでも見える。同じ 32 MiB を 2 本のキューに交互に出して読むだけの時間は、1 MiB の DMA を使う `stream_b8192_q2` が 99.3 µs、128 KiB の DMA を使う `stream_b1024_q2` が 155.3 µs だった。ReLU² の expert の 239.6 µs は、この 155.3 µs よりさらに $239.6 - 155.3 = 84.3$ µs 長い。expert の DMA は重みの各行から 1 KiB ずつを飛び飛びに読むが、同じ 1 KiB の刻みで読むだけの `stream_p128_c256_contiguous` と `stream_p128_c256_strided` は 87.2 µs と 87.4 µs だったので、飛び飛びに読むことはこの差の説明にならない。この 84.3 µs には、キューを指定しない発行、256 回の行列積、活性化、transpose、PSUM から SBUF への写し、入力と出力の DMA の時間がまとめて入っている。行列積だけなら最初の節の見積もりで約 60 µs なので、読み込みと行列積が重ならずに順に進んでいれば差の大半を説明できるが、この章の測定は内訳を分けていない。

下限との差を縮めるために試せるのは、パイプラインと allocation の章と DMA の章で見た、重みの DMA を大きくまとめ、次の行を前の行列積のあいだに読み始めるやり方である。同じリポジトリの nki-roofline のベンチマークに、DMA の発行の仕方を組み直す前と後を、別の expert で測った結果がある。その expert は隠れ層の幅 8192、中間の幅 4096、FP8 の重みで、2 個の物理コアをまとめた論理コア 1 個で動かす。組み直した後のケースの名前は `expert_relu2_i4096_tb1_tuned` と `expert_relu2_i4096_tb128_tuned` である。組み直した点は 4 つで、DMA を 1 本のキューにまとめること、2 乗を 512 列ごとに計算すること、up の重みを 1 回 8 KiB の DMA で読むこと、down の重みを 1 回の DMA で 4 ブロック読むことである。この組み直しで、1 トークンでは 148.5 µs が 138.6 µs に、128 トークンでは 175.2 µs が 158.2 µs に[縮んだ](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md#L76-L88)。

この expert は幅もデータ型もコアの数もこの章のカーネルと違うので、時間そのものは比べられない。読み取れるのは、同じ重みを読む expert でも、DMA の出し方と 2 乗を計算する場所を組み直すと、組み直す前と比べて時間が 1 トークンでは約 7%、128 トークンでは約 10% 短くなったという結果である。4 つの変更のどれが効いたかと、この章のカーネルで下限の 2.7〜3.0 倍ある時間が同じ組み直しでどこまで縮むかは、この結果からは言えない。この組み直しをしても、同じ中間の幅 $I$ なら SwiGLU が読む重みは ReLU² の 1.5 倍のままである。

# ReLU² と SwiGLU をどう選ぶか

NKI のコードから見ると、2 つの活性化の違いはモデルの精度ではなく、読むバイト数と使う PSUM のバンクの数に現れる。

| 項目 | ReLU² | SwiGLU |
|---|---|---|
| 読む重み | $W_\text{up}$、$W_\text{down}$ の 2 枚 | $W_\text{gate}$ を足した 3 枚 |
| up 側の行列積と DMA | 512 列ごとに 32 回 | 512 列ごとに 64 回 |
| 活性化の命令 | ScalarE の ReLU、VectorE の 2 乗 | ScalarE の SiLU、VectorE の積 |
| up のステップで 512 列ごとに使う PSUM のバンク | 1 | 2 |
| 同じ $I$ のときの、重みのバイト数で決まる下限の比 | 1 | 1.5 |

隠れ層の幅を $H$ として、SwiGLU の中間の幅 $I$ を ReLU² の 3 分の 2 にすると、$3 \times H \times \tfrac{2}{3} I = 2 \times H \times I$ で重みのバイト数がそろい、重みのバイト数で決まる下限と、重みの DMA と行列積の回数もそろう。そろうと言えるのは下限と回数までで、この幅の組では時間を測っていない。このカーネルは $I$ が 512 の倍数であることを前提にするので、ちょうど 3 分の 2 にできるのは ReLU² の $I$ が 1536 の倍数の場合である。どちらを選ぶかは、モデルの精度で決めることである。カーネルの側から言えるのは 2 つである。同じ $I$ なら、SwiGLU は ReLU² の 1.5 倍の重みを読む。この章の測定では、トークンの数 $T = 1$ で SwiGLU の時間は ReLU² の 1.42 倍になった。

DMA の出し方を直す手は時間を下限に近づけるが、下限そのものは動かさない。下限を下げるのは、読む重みを減らす手である。次の章では、使われない行を読まずに飛ばす方法を、indirect DMA のコードで見る。

# まとめ

expert 1 個は、up の射影を PSUM に積み、ScalarE と VectorE で活性化を当て、transpose で縮約の向きを変えてから down の射影を積む、という 4 ステップの NKI カーネルで書ける。隠れ層の幅 $H = 4096$、中間の幅 $I = 2048$、BF16 の expert を trn2.48xlarge の物理コア 1 個で測ると、トークンの数 $T$ が 1 のときと 128 のときの時間の差は約 5 µs で、SwiGLU は gate の 3 枚目の重みを読むぶん、$T = 1$ で ReLU² の 239.6 µs の約 1.42 倍の 339.2 µs になった。128 KiB の DMA を 1 回ずつ発行するこの章のカーネルでは、測った時間は、約 407 GB/s の帯域と重みのバイト数で決まる時間の下限の 2.7〜3.0 倍だった。
