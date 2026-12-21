---
title: "カーネル融合で HBM の往復を消す"
---

# はじめに

ここまでの章では、1 つのカーネルに 1 つの演算がある場合を見てきた。実際のモデルでは、演算は順番につながっている。行列積の結果に活性化関数をかけ、その結果をまた次の行列積に渡す。この章からは、演算を足していく。

演算を 1 つずつ別のカーネルで実行すると、中間の結果は毎回 HBM に書き出され、次のカーネルが HBM から読み直す。2 つの演算を 1 つのカーネルにまとめれば、中間の結果をチップの上に置いたまま次の演算に渡せる。このように複数の演算を 1 つのカーネルにまとめることを、カーネル融合と呼ぶ。英語では kernel fusion で、まとめたカーネルを fused kernel と呼ぶ。

この章の目的は、融合で何が縮むのかを数えられるようになることである。融合で消えるものは 3 つある。中間の結果を運ぶバイト数、その転送を待つ時間、そしてカーネルを分けたときに増える起動の時間である。どれが効くかはカーネルの大きさで変わる。この章では、2 ステップの要素ごとの演算と、行列積と relu の組を、融合した場合と HBM を往復させた場合で比べる。測った差をバイト数の分と残りに分け、起動の時間は別に見積もる。

# 融合で何が変わるか

## バイト数で数える

融合でまず減るのは、HBM との間で運ぶバイト数である。演算が 3 つ順につながっている場合で数える。

演算を別々のカーネルで実行すると、各カーネルは「HBM から SBUF に読む、計算する、HBM に書き戻す」を繰り返す。演算 1 の結果は HBM に書かれ、演算 2 のカーネルがそれを読む。演算 2 の結果も同じように HBM を往復する。3 つの演算の間には 2 つの中間の結果があり、それぞれが 1 回書かれて 1 回読まれる。演算 3 の結果は最後の出力なので、融合しても書き出す必要がある。

3 つを 1 つのカーネルにまとめると、入力を 1 回読んだあとは、中間の結果をチップの上の SBUF か PSUM に置いたまま次の演算に渡せる。HBM に書くのは最後の出力だけになる。

入力のバイト数を $B_{\text{in}}$、出力を $B_{\text{out}}$、中間の結果の合計を $B_{\text{mid}}$ とすると、HBM との間で運ぶバイト数は次のように変わる。

$$
B_{\text{分けた場合}} = B_{\text{in}} + 2B_{\text{mid}} + B_{\text{out}}, \qquad B_{\text{融合}} = B_{\text{in}} + B_{\text{out}}
$$

中間の結果は書いて読むので 2 倍になっている。HBM の帯域から決まる時間の下限は運ぶバイト数に比例するので、融合でこの下限が縮む割合は 2 つの式の比になる。実測の時間がこの比のとおりに縮むのは、カーネルの時間が帯域で決まっている場合である。

例えば、$x$ を読み、2 倍し、1 を足して書くという 2 ステップの要素ごとの演算を考える。演算が 2 つなので、中間の結果は 2 倍した結果の 1 つだけである。入力、中間の結果、出力はどれも同じ大きさなので、そのバイト数を $B$ と書くと、分けた場合は $B + 2B + B = 4B$、融合した場合は $B + B = 2B$ を運ぶ。帯域から決まる時間の下限は、融合した場合に分けた場合の半分になる。カーネルの時間が帯域で決まっているなら、実測の比もこれに近づく。

この予想を [`two_step`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L29-L54) というカーネルで確かめた。

```python
def two_step(a, scratch, mode="fused"):
    n, _, F = a.shape
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    t = nl.ndarray((P, 4, F), dtype=a.dtype, buffer=nl.sbuf)
    q = (nisa.engine.sync, nisa.engine.scalar)
    if mode == "fused":
        for i in range(n):
            s = t[:, i % 4, :]
            nisa.dma_copy(dst=s, src=a[i], dge_mode=nisa.dge_mode.hwdge, engine=q[i % 2])
            nisa.tensor_scalar(dst=s, data=s, op0=nl.multiply, operand0=2.0, engine=nisa.engine.vector)
            nisa.tensor_scalar(dst=s, data=s, op0=nl.add, operand0=1.0, engine=nisa.engine.vector)
            nisa.dma_copy(dst=out[i], src=s, dge_mode=nisa.dge_mode.hwdge, engine=q[(i + 1) % 2])
        return out
    for src, dst, op, v in ((a, scratch, nl.multiply, 2.0), (scratch, out, nl.add, 1.0)):
        for i in range(n):
            s = t[:, i % 4, :]
            nisa.dma_copy(dst=s, src=src[i], dge_mode=nisa.dge_mode.hwdge, engine=q[i % 2])
            nisa.tensor_scalar(dst=s, data=s, op0=op, operand0=v, engine=nisa.engine.vector)
            nisa.dma_copy(dst=dst[i], src=s, dge_mode=nisa.dge_mode.hwdge, engine=q[(i + 1) % 2])
    return out
```

入力の `a` は $[n, 128, F]$ の FP32 で、`a[i]` が $[128, F]$ のタイル 1 枚である。測定では $n = 64$、$F = 1{,}024$ で、全体は 32 MiB、タイル 1 枚は 512 KiB になる。`t` は SBUF の上の 4 区画のリングで、DMA の章の `stream` と同じく、少ない SBUF で長い配列を処理するために使い回す。DMA は Sync と ScalarE の 2 本のキューから交互に起動する。`tensor_scalar` は、テンソルの全要素に 1 つの数を掛けたり足したりする命令で、ここでは VectorE で実行する。

`mode="fused"` では、タイルを 1 枚読むごとに、2 倍する命令と 1 を足す命令を続けて SBUF の上で実行し、結果を 1 回書く。各タイルは読み 1 回、書き 1 回である。

`mode="hbm"` では、まず全部のタイルについて 2 倍した結果を HBM の `scratch` に書き、次に `scratch` を全部読み直して 1 を足し、`out` に書く。計算は同じで、HBM との転送が読み 2 回、書き 2 回に増える。VectorE の命令の数はどちらの場合も 128 回で同じで、DMA の命令の数は 128 回から 256 回に増える。2 つのループは、2 つの演算を別々のカーネルにしたときの転送を、1 つのカーネルの中で再現したものである。起動は 1 回のままなので、実際に 2 つのカーネルに分けた場合の 2 回目の起動は、この比較に入っていない。

trn2.48xlarge の 1 つの物理コアで、起動の約 16 µs を含むデバイスの時計の値を、20 回の平均で取った。2 つとも結果は NumPy と一致した。

| 書き方 | HBM との転送 | 時間 |
|---|---|---|
| 融合した場合 | 64 MiB | 233.0 µs |
| HBM を往復させた場合 | 128 MiB | 409.5 µs |

HBM を往復させた場合は、融合した場合の約 1.76 倍の時間がかかった。起動の 16 µs を引いて比べると、$393.5 \div 217.0 \approx 1.81$ 倍である。転送の量の比の 2 倍に近い。往復で増えた 64 MiB (約 67 MB) に対して、増えた時間は $409.5 - 233.0 = 176.5$ µs である。割ると約 380 GB/s になり、この本で読み込みについて測った 1 つの物理コアの帯域、約 407 GB/s に近い。往復で増えた時間は、ほぼ帯域で運ぶ時間だったと読める。ただし、往復させた場合は DMA の命令の数も 2 倍になるので、この比較ではバイト数の効果と命令の数の効果は分かれない。2 倍に届かないのは、VectorE の 128 回の命令のように、どちらの場合にも同じだけかかる時間が含まれるからと考えられるが、その内訳は測っていない。カーネルの時間が帯域で決まっている場合、融合の効き目はバイト数の比でほぼ見積もれる。

roofline の言葉で言い直すと、融合は演算の回数を変えずにメモリの側のバイト数を減らすので、演算強度 (運ぶ 1 バイトあたりの演算の回数) が上がる。演算強度が、演算で決まる範囲とメモリで決まる範囲の分かれ目より低いカーネルでは、性能の上限は帯域の側で決まっているので、融合で上限が上がる。時間で言えば下限が下がる。分かれ目より高いカーネルでは、上限は演算の側で決まっているので、バイト数を減らしても上限は動かない。roofline から言えるのは上限の動きまでで、実測の時間がどれだけ縮むかは、そのカーネルが上限にどれだけ近いかで変わる。

融合で時間が何分の 1 になったという例を自分のカーネルに当てはめるときは、その例が何回分の往復を消したのかを確かめる必要がある。往復を 1 回しか消さない場所に、往復を 10 回消した例と同じ倍率は期待できない。

## 待つ時間と起動の時間

バイト数のほかに、融合で消えるものが 2 つある。

1 つ目は、転送を待つ時間である。中間の結果を HBM に書いてから読み直すとき、読む DMA は書く DMA が終わるまで始められない。そのあとの演算も、読む DMA が終わるまで始められない。このように、前の命令が終わらないと次の命令を始められないつながりを、この章では依存の鎖と呼ぶ。往復の 2 つの DMA と同時に進められる仕事がカーネルに残っていない場合、2 つの DMA にかかった時間はそのままカーネル全体の時間に足される。ほかのタイルの転送や行列積が同時に進む場合は、足される時間はそれより短くなりうる。DMA の章で見たとおり、DMA には転送の量によらない固定の時間がある。往復のバイト数が小さくても、この固定の時間は消えない。

2 つ目は、カーネルの起動の時間である。演算を別々のカーネルにすると、カーネルの数だけ起動の時間がかかる。この本の測定では、起動の時間は 1 回約 16 µs だった。これは nrtpy からカーネルを直接起動した場合の値で、$[128, 512]$ のタイル 1 枚を写すだけのカーネルにかかった 15.9 µs から取った。そのカーネルの 2 回の DMA の時間も含む値である。

# HBM の往復を入れたカーネルと融合したカーネル

`two_step` は、中間の結果が 32 MiB と大きく、帯域で決まる例だった。次に、中間の結果が小さい例を測る。行列積のあとに relu をかけるカーネル [`mm_relu`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L17-L44) を 2 通りに書いた。2 通りとも 1 つのカーネルの中に入れたので、起動の時間は同じである。違いは、行列積の結果を HBM に往復させるかどうかと、往復の前に PSUM から SBUF へ写す命令が要るかどうかである。

2 通りのデータの通り道を先に図で示す。

![mm_relu の 2 つのデータの通り道。HBM を往復させた場合は TensorE、PSUM、VectorE の写し、SBUF、DMA の書き込み、HBM、DMA の読み込み、SBUF、ScalarE の relu の順に進む。融合した場合は TensorE、PSUM、PSUM を読む ScalarE の relu の 3 つで済む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/fusion-paths.png)

```python
def mm_relu(xt, w, scratch, mode="fused"):
    K, T = xt.shape
    N = w.shape[1]
    s = _load_stationary(xt)
    ps = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(K // P):
        m = nl.ndarray((P, N), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=m, accumulate=k > 0)
    h = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
    if mode == "fused":
        nisa.activation(dst=h, op=nl.relu, data=ps)
    else:
        z = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=z, src=ps, engine=nisa.engine.vector)
        nisa.dma_copy(dst=scratch, src=z)
        z2 = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=z2, src=scratch)
        nisa.activation(dst=h, op=nl.relu, data=z2)
    out = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=h)
    return out
```

計算するのは $h = \mathrm{relu}(x^{\top} w)$ である。`xt` は $[K, T]$ で、$T$ 個のトークンの入力を転置した形、`w` は $[K, N]$ の重みである。`scratch` は HBM の上の $[T, N]$ の置き場で、往復させる場合だけ使う。

[`_load_stationary`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L8-L14) は、`xt` を 128 行ずつ SBUF の $[128, K/128, T]$ の配列に読み込む関数である。

```python
def _load_stationary(xt):
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s
```

2 番目の次元が $K/128$ 枚のタイルの番号で、`s[:, k, :]` が $k$ 枚目の $[128, T]$ のタイルになる。トークンの入力は小さいので、全部を最初に SBUF に置いておける。

`mm_relu` のループは、TensorE の章の行列積と同じ形である。重みを 128 行ずつ運び、トークンを stationary に、重みを moving にして、PSUM の `ps` に足し込む。

違いはループのあとにある。`mode="fused"` では、`nisa.activation` の `data` に PSUM の `ps` を直接渡す。ScalarE は PSUM を読めるので、PSUM の結果を SBUF に移す仕事と relu をかける仕事が 1 つの命令で済む。

`mode="hbm"` では、まず VectorE の `tensor_copy` で PSUM の結果を SBUF の `z` に写し、`z` を DMA で HBM の `scratch` に書く。次に、`scratch` を DMA で SBUF の `z2` に読み戻し、`z2` に relu をかける。行列積と relu を別々のカーネルにしたときに起きることを、1 つのカーネルの中で再現した形である。

## 測った値

$K = 8{,}192$、$T = 128$、$N = 512$ で、入力は BF16 である。`two_step` のときと同じく、trn2.48xlarge の 1 つの物理コアで、起動の約 16 µs を含むデバイスの時計の値を、20 回の平均で取った。2 つとも結果は NumPy と一致した。

| 書き方 | 時間 |
|---|---|
| 融合した場合 | 114.8 µs |
| HBM を往復させた場合 | 121.7 µs |

融合した場合は、HBM を往復させた場合と比べて 6.9 µs、約 6% 短かった。

同じ比較は [nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md) にもある。nki-roofline のカーネルは、$128 \times 512$ の結果を 64 回足し込む行列積のあとに relu をかける。nki-roofline の値は neuron-explorer のデバイスの時間で、融合した場合が 24.7 µs、HBM を往復させた場合が 30.6 µs である。差は 5.9 µs で、往復させた場合の約 19% にあたり、この章の 6.9 µs と近い。測り方が違うので、全体の時間はこの章の値と直接は比べず、差だけを並べた。カーネル全体の時間が短いほど、同じ程度の差が占める割合は大きくなる。

![融合と HBM 往復の時間の棒グラフ。mm_relu は融合した場合が 114.8 µs、HBM を往復させた場合が 121.7 µs。rmsnorm_qkv はトークン 1 個で 41.3 と 44.5 µs、トークン 128 個で 42.0 と 57.1 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/fusion-measured.png)

図には、次の章で扱う RMSNorm と QKV 射影の融合の結果も並べた。

## 6.9 µs の内訳

往復させた中間の結果は $[128, 512]$ の FP32 で 256 KiB である。書いて読むので 512 KiB、約 0.52 MB を運ぶ。この本で測った 1 つの物理コアの読み込みの帯域、約 407 GB/s を書き込みにも当てはめると、$0.52\ \text{MB} \div 407\ \text{GB/s} \approx 1.3$ µs にしかならない。バイト数で説明できるのは、$1.3 \div 6.9 \approx 0.19$ で、実測の差 6.9 µs の約 2 割である。

残りは、バイト数に比例しない時間である。往復の場合、PSUM からの写し、HBM への書き込み、HBM からの読み込み、relu の 4 つが依存の鎖でつながり、前の命令の結果が出るまで次の命令を始められない。この本の測定では、DMA の命令 1 回の固定の時間は hwdge で約 0.9 µs、swdge で約 0.8 µs である。hwdge と swdge は、`dma_copy` の `dge_mode` で選ぶ方式の名前である。`mm_relu` の `dma_copy` は `dge_mode` を指定していないので、大きい方の 0.9 µs で数えて、2 回分にバイト数の 1.3 µs を足しても、$2 \times 0.9 + 1.3 \approx 3.1$ µs である。残りの約 4 µs は、VectorE の写しと、鎖の上で前の命令を待つ時間と考えられるが、この測定では分けていない。VectorE の写しは、往復のバイト数とも DMA とも別に、ScalarE が PSUM を直接読むことで要らなくなる命令である。

つまり、この大きさの中間の結果では、融合で縮んだ時間の大部分は、バイト数に比例しない時間だった。バイト数で数える見積もりは、中間の結果が大きく、カーネルが帯域で決まるときに当たる。中間の結果が小さいときは、バイト数の比ではなく、同じ形の往復を測った差から見積もる方が近い。PSUM にある $[128, 512]$ の FP32 を往復させるこの形では、1 往復の差は約 7 µs だった。この値はどの往復にも使える定数ではなく、図に並べた `rmsnorm_qkv` の 1 往復の差は、トークン 1 個の場合に 3.2 µs、128 個の場合に 15.1 µs である。

実際に行列積と relu を 2 つのカーネルに分けると、ここにもう 1 回分の起動の時間が足される。nrtpy から直接起動したこの本の測定の約 16 µs を足すと、分けた場合は融合した場合より約 23 µs 長くなる見積もりで、融合した場合の 114.8 µs の約 20% にあたる。

## このカーネルの時間は下限からまだ遠い

融合した場合の 114.8 µs を、部品ごとの時間の下限と比べる。性能の上限は、時間で言えば下限にあたる。

TensorE は、moving の 512 列の行列積を 64 回する。同じ形の行列積を 1,024 回繰り返したこの本の測定は 240.1 µs で、起動の 16 µs を引くと 1 回あたり $(240.1 - 16) \div 1{,}024 \approx 0.22$ µs である。64 回なら約 14 µs になる。

DMA が運ぶバイト数は次のように数える。BF16 は 1 要素 2 バイトなので、入力は $8{,}192 \times 128 \times 2$ バイトで 2 MiB、重みは $8{,}192 \times 512 \times 2$ バイトで 8 MiB である。出力の 256 KiB を合わせると 10.25 MiB、約 10.7 MB になる。約 407 GB/s なら約 26 µs かかる。

DMA と TensorE が完全に重なって動くとすると、長い方の約 26 µs に起動の 16 µs を足した約 42 µs が、このカーネルの時間の下限の見積もりになる。この下限は、1 回 1 MiB の DMA で測った読み込みの帯域を書き込みにも当てはめ、relu の 1 命令を数えていない値である。実測の 114.8 µs は、この下限の約 2.7 倍にあたる。

実測が 114.8 µs と長いのは、DMA の回数が多いからと考えられる。融合した場合、このカーネルは stationary のタイルを 64 回、重みを 64 回、出力を 1 回、合わせて 129 回の DMA を出す。重みの DMA は 1 回 128 KiB で 1 パーティションあたり 1 KiB、stationary は 1 回 32 KiB である。どちらも、この本の測定で帯域が頭打ちになった 1 命令あたり 512 KiB より小さく、1 回あたりの固定の時間が効く大きさである。起動の 16 µs を引いた約 99 µs は行列積と relu の時間も含むが、129 回で割ると 1 回あたり約 0.77 µs で、DMA 1 回の固定の時間の 0.8〜0.9 µs に近い。この一致は見立てと矛盾しないというだけで、内訳を測った結果ではない。別の測定と照らすと、重みと同じ 1 回 128 KiB の DMA を 2 本のキューから 128 回出した `stream_p128_c256_contiguous` は 87.2 µs で、起動を引くと 1 回あたり約 0.56 µs だった。64 回なら約 36 µs で、重みの 8 MiB を約 407 GB/s で運ぶ約 21 µs より長い。この大きさの DMA では、帯域から計算した時間より、1 回あたりの時間に回数を掛けた時間の方が長い。`mm_relu` の `dma_copy` はキューも指定していない。`stream` では、1 回 64 KiB の DMA をキュー 1 本で出すと 496.9 µs、2 本で 261.8 µs だったので、キューの使い方も効いている可能性があるが、この章では分けていない。

この場合は、融合で縮んだ 6.9 µs よりも、DMA をまとめて縮む時間の方が大きいと見込める。融合したあとも、下限の見積もりの約 42 µs まで約 73 µs の開きがあるからである。例えば重みを 1 回 1 MiB の DMA で運べば、重みの DMA の回数は 64 回から 8 回になる。この書き方の `mm_relu` は、この章では測っていない。DMA をまとめる書き方と、DMA と行列積を重ねる書き方は、タイリングとパイプラインの章で扱う。融合はカーネルの時間を縮める手段の 1 つで、どの手段がいちばん効くかは、部品ごとの時間を並べてから決める。

# 融合をどこまで広げるか

融合は 2 つの演算だけでなく、もっと多くの演算に広げられる。例えば Transformer の attention の部分では、正規化、attention の入力を作る行列積である QKV 射影、attention そのもの、出力の射影などが順につながる。これを 1 つのカーネルにまとめ、中間の結果が SBUF と PSUM に収まれば、その結果を HBM に出さずに済む。

融合の範囲を広げるほど、消える往復は増えるが、書くのは難しくなる。難しさは 3 つある。

1 つ目は、行に沿った和のような集計である。集計は、全要素を見ないと答えが出ない。どのエンジン (ScalarE か VectorE か) で、どの順に計算し、どこで次の演算を始めるかを決める必要がある。

2 つ目は、データの形である。前の演算の結果の並び方が、次の演算の入力に合うとは限らない。例えば、正規化ではトークンをパーティションに置く方が都合がよく、行列積では縮約する次元をパーティションに置く必要がある。この食い違いを埋めるには、チップの上で行と列を入れ替える命令が要る。次の章でこの例を見る。

3 つ目は、SBUF と PSUM の容量である。中間の結果をチップの上に置いておくには、その分の置き場が要る。置き場が足りなくなれば、結局 HBM に出すことになる。

NKI で手でカーネルを書けば、どの中間の結果をどこに置くかを自分で決められる。これが、手でカーネルを書く理由の 1 つである。

# まとめ

融合で消えるのは、中間の結果を運ぶバイト数、その転送を待つ時間、カーネルの起動の時間の 3 つである。trn2.48xlarge の 1 つの物理コアで測った範囲では、2 ステップの要素ごとの演算は、HBM を往復させた場合に融合した場合の約 1.76 倍の時間がかかり、転送の量の比の 2 倍に近かった。同じ物理コアで測った行列積と relu の融合では、往復の 512 KiB を運ぶ時間は帯域から計算して約 1.3 µs だが、実測の差は 6.9 µs で、差の大部分はバイト数に比例しない時間だった。この差には、ScalarE が PSUM を直接読むことで要らなくなった VectorE の写しの分も含まれる。融合したあとの 114.8 µs は、時間の下限の見積もりの約 42 µs の約 2.7 倍で、残りの開きは DMA の回数によると考えられる。次の章では、Transformer の入口にある RMSNorm と QKV 射影を 1 つのカーネルにまとめ、集計と形の入れ替えを含む融合を読む。
