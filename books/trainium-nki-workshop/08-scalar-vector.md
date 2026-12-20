---
title: "ScalarE と VectorE"
---

# はじめに

行列積のあとには、必ず別の計算が続く。活性化関数をかける、正規化のために行ごとの和を取る、2 つのベクトルを要素ごとに掛け合わせる、といった計算である。NeuronCore では、こうした計算を ScalarE と VectorE の 2 つの演算器が受け持つ。

この章の目的は、2 つの演算器の使い分けを知り、それぞれの命令 1 回の時間を見積もれるようになることである。結論を先に書く。ScalarE の時間は、試した 5 つの活性化関数でほぼ同じだった。どの関数を選んでも ScalarE の時間はほとんど変わらないので、関数の選び方は ScalarE の時間ではなく、その関数のために要る重みの行列の数などで決まる。VectorE の時間はデータ型で変わり、FP32 では BF16 の 1.5〜1.8 倍かかった。

この章では、まず 2 つの演算器の役割の違いを文書から整理する。次に、NKI の命令 `nisa.activation` と `nisa.tensor_tensor` をコードで読む。最後に、活性化関数と要素どうしの演算の時間を測り、命令 1 回の時間を出す。

# 2 つの演算器の役割

[Trainium と Inferentia2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)は、ScalarE と VectorE の違いを、出力の 1 要素が入力の何要素に依存するかで説明している。ScalarE は、出力の各要素が入力の 1 要素だけに依存する計算を受け持つ。活性化関数がその代表である。VectorE は、出力の各要素が入力の複数の要素に依存しうる計算を受け持つ。2 つのテンソルの要素どうしの演算や、行に沿った和や最大値がその例である。

どちらの演算器も 128 本の通り道を持ち、通り道 1 本が SBUF と PSUM のパーティション 1 個に対応する。つまり、128 個のパーティションのデータを同時に処理し、各パーティションの中では自由な次元に沿って要素を順に処理する。この形は、DMA の章で見た「128 個のパーティションを使い切る」という決まりが演算器にも当てはまることを意味する。パーティションを 1 個しか使わないデータでは、128 本のうち 1 本しか働かない。

[Trainium2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)にある数字を並べる。

| 演算器 | クロック | 1 サイクルに入出力できる要素の数 | 主な仕事 |
|---|---|---|---|
| ScalarE | 1.2 GHz | 128 | 活性化関数、倍率と足し算つきの関数、そのままの写し |
| VectorE | 0.96 GHz | BF16 と FP16 で 512、ほかの型で 256 | 要素どうしの演算、行に沿った集計、PSUM からの追い出し |

VectorE の性能は FP32 で 1.0 TFLOPS とされている。VectorE には BF16 と FP16 のための速いモードもあり、条件を満たすと命令の処理量が 2 倍か 4 倍になる。この速いモードは、プログラムの側で明示的に選ぶ必要はない。

ほかに GpSimd という演算器があり、8 個のプログラムできるプロセッサでできている。GpSimd は、ほかの演算器で書けない計算や、前の章で見た記述子の作成に使われる。GpSimd は PSUM を読めない。

4 つの演算器は、それぞれ自分の命令の列を持ち、互いに独立に並んで動く。演算器の間でデータの受け渡しがあるときは、ハードウェアのセマフォで順番がそろえられる。この並んで動く性質は、2 つの演算器を同時に動かす章で測る。

# ScalarE の命令

ScalarE の命令の中心は `nisa.activation` である。[activation の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.activation.html)によると、この命令は次の式を要素ごとに計算する。

$$
y = f(x \cdot \text{scale} + \text{bias})
$$

$f$ が活性化関数、scale が倍率、bias が足す値である。倍率と足し算は関数をかける前に行われ、関数だけをかける場合と比べて時間は増えない、と文書に書かれている。さらに、計算した $y$ を自由な次元に沿って足し合わせる集計も、同じ命令の中で行える。

入力は SBUF でも PSUM でもよい。行列積の結果が PSUM にあるとき、ScalarE はそれを直接読んで関数をかけ、SBUF に書ける。つまり、PSUM から追い出す仕事と関数をかける仕事を、1 つの命令で済ませられる。このことは、次の章のカーネル融合で効いてくる。

![ScalarE と VectorE の命令 1 回が要素ごとに何をするかの図。ScalarE は読み出し、倍率、足し算、関数、集計、書き込みの順。VectorE は 2 つのテンソルを読み、演算し、自由な次元に沿って集計し、書き込む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/scalar-pipeline.png)

活性化関数をかけるだけのカーネルは次のとおりである。

```python
def activation(a, op="relu"):
    f = {"relu": nl.relu, "silu": nl.silu, "gelu": nl.gelu, "exp": nl.exp, "square": nl.square}[op]
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    y = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.activation(dst=y, op=f, data=x)
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y)
    return out
```

[kernels/basics.py の activation](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/basics.py#L98-L107)

`op` の文字列から NKI の関数を選び、`nisa.activation` の `op` に渡している。relu は負の値を 0 にする関数、silu は $x \cdot \sigma(x)$、gelu は Transformer でよく使われる滑らかな関数、exp は指数関数、square は 2 乗である。`data=x` が入力で、`dst=y` が書き込み先である。ここでは `scale` と `bias` を省いたので、倍率は 1、足す値は 0 になる。

# VectorE の命令

VectorE の基本の命令は `nisa.tensor_tensor` で、2 つのテンソルの要素どうしの演算をする。第 5 章の足し算のカーネルで使ったものと同じである。

```python
def add(a, b):
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    nisa.dma_copy(dst=y, src=b)
    z = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=y, op=nl.add, engine=nisa.engine.vector)
    nisa.dma_copy(dst=out, src=z)
    return out
```

[kernels/basics.py の add](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/basics.py#L21-L31)

`data1` と `data2` が 2 つの入力で、`op=nl.add` で足し算を選ぶ。`engine=nisa.engine.vector` は、この命令を VectorE で実行することを指定する。

VectorE には、ほかに次のような命令がある。この本のあとの章で使うものを挙げる。

| 命令 | 計算 | 使う章 |
|---|---|---|
| `tensor_copy` | PSUM や SBUF の値を写す | TensorE の章の追い出し |
| `tensor_reduce` | 自由な次元に沿って和や最大値を取る | FlashAttention |
| `scalar_tensor_tensor` | $(x \;\text{op}_0\; a) \;\text{op}_1\; b$ を 1 命令で計算する | RMSNorm と QKV 射影の融合 |
| `nc_transpose` | $[32, 32]$ までのパーティションと自由な次元の入れ替え | レイアウト |

`scalar_tensor_tensor` の $a$ には、パーティションごとに 1 個の値を持つ $[128, 1]$ のテンソルを渡せる。この値は自由な次元に沿って全要素に配られる。[scalar_tensor_tensor の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.scalar_tensor_tensor.html)によると、この配りは追加の時間なしで行われ、命令全体は `tensor_tensor` 1 回とほぼ同じ時間で済む。

# 時間を測る

## 1 回だけかけるカーネルでは差が見えない

上の `activation` のカーネルを、$[128, 2048]$ の FP32 で、relu、silu、exp、square の 4 つの関数について測った。1 つの物理コアで、起動の約 16 µs を含むデバイスの時計の値である。結果は 4 つとも NumPy と一致した。

| 関数 | relu | silu | exp | square |
|---|---|---|---|---|
| 時間 | 21.7 µs | 21.6 µs | 21.6 µs | 21.6 µs |

4 つの関数の差は 0.1 µs 以内だった。ただし、この測定では、関数の違いが見えなくて当然である。21.6 µs のうち約 16 µs は起動の時間で、残りの多くは 1 MiB の入力を読む DMA と 1 MiB の出力を書く DMA である。DMA の章の約 405 GB/s で数えると、1 MiB の転送は約 2.6 µs かかり、2 回で約 5.2 µs になる。ScalarE が 2,048 列をかける時間は、1 サイクルに 1 列なら $2{,}048 \div 1.2\,\text{GHz} \approx 1.7$ µs で、DMA の陰に隠れやすい。

## 命令を重ねて ScalarE だけを測る

ScalarE そのものの時間を測るには、データを 1 回だけ運び、同じ命令を何度も続ける必要がある。この測定は、同じリポジトリの [nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-roofline/README.md) で行った。$[128, 512]$ の FP32 の配列に関数を 256 回かけ、neuron-explorer でデバイスの時間を取った。neuron-explorer の時間はカーネルの起動を含まず、何もしないカーネルで 3.0 µs だった。測った単位は論理コア 1 個で、2 つの物理コアがそれぞれ同じ仕事をしている。

| 関数 | relu | silu | gelu | exp | square | copy |
|---|---|---|---|---|---|---|
| SBUF から読む | 88.4 µs | 88.6 µs | 88.4 µs | 88.4 µs | 88.4 µs | 100.2 µs |
| PSUM から読む | 84.3 µs | 84.2 µs | 84.4 µs | 84.3 µs | 84.3 µs | 95.9 µs |

relu、silu、gelu、exp、square の差は 0.3 µs 以内だった。silu や gelu は、relu よりずっと込み入った式だが、ScalarE の上では同じ時間で計算される。何もしないカーネルの 3.0 µs を引いて 256 回で割ると、512 列の命令 1 回は約 0.33 µs である。

copy は、値をそのまま写す命令で、関数をかける命令より約 12 µs 長かった。1 命令あたり約 0.05 µs 長いことになる。この差の理由は、この測定では分けていない。

PSUM から読むと、SBUF から読むより約 4 µs 短かった。行列積の結果を PSUM から直接読んで関数をかけても、遅くならないことが分かる。

もう 1 つの測定として、本書の [two_engines](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/combine.py#L47-L75) のカーネルの ScalarE だけを動かすケースがある。$[128, 512]$ の FP32 に relu を 256 回かけ、1 つの物理コアで 102.0 µs だった。起動の 16 µs を引いて 256 回で割ると、命令 1 回は約 0.34 µs で、nki-roofline の測定とほぼ同じ値になる。

文書の 1.2 GHz と 1 サイクル 128 要素から素朴に見積もると、512 列の命令 1 回は $512 \div 1.2\,\text{GHz} \approx 0.43$ µs になる。2 つの測定はどちらも約 0.33 µs で、見積もりより短い。この差がどこから来るかは、公開の文書からは確かめられなかった。この本では、ScalarE の命令 1 回の時間として、512 列で約 0.33 µs という測定の値を使う。

nki-roofline では、列の数を 2 倍の 1,024 列にした測定もした。relu を SBUF から 256 回かけて 143.0 µs だった。512 列の 88.4 µs との差の 54.6 µs を 256 回で割ると、512 列を足すごとに約 0.21 µs 増える。時間が列の数に対して直線で増えると仮定すると、512 列の命令 1 回の約 0.33 µs のうち、約 0.21 µs が列の数に比例する部分で、残りの約 0.13 µs が列の数によらない固定の部分になる。固定の部分があるので、列の少ない命令をたくさん出すと、ScalarE の時間はこの固定の部分で決まる。

<!-- NEED-CASE: ScalarE switching cost: 256 activations over [128, 512] fp32 alternating two functions (e.g. exp and relu, or silu and gelu) against the same function 256 times, to see whether changing the function between instructions costs extra time. -->

関数を命令ごとに切り替えた場合の時間は、まだ測っていない。上の測定は、同じ関数を 256 回続けたものである。

## VectorE はデータ型で変わる

VectorE は、nki-roofline で、$[128, 2048]$ の要素どうしの掛け算を 256 回して測った。

| データ型 | 時間 | 命令 1 回 | 1 サイクルあたりの要素 |
|---|---|---|---|
| FP32 | 302.5 µs | 約 1.17 µs | 約 234 |
| BF16 | 166.8 µs | 約 0.64 µs | 約 427 |

命令 1 回の時間は、何もしないカーネルの 3.0 µs を引いて 256 回で割った値である。1 サイクルあたりの要素の数は、$128 \times 2{,}048$ 要素を命令 1 回のサイクル数で割った値で、サイクル数は命令 1 回の時間に 0.96 GHz を掛けて出した。

FP32 は 1 サイクルに約 234 要素で、文書の FP32 の 256 要素の約 91% である。BF16 は約 427 要素で、文書の BF16 の 512 要素の約 83% である。FP32 の時間は BF16 の約 1.8 倍で、データパスの幅の 2 倍の差とほぼ合う。列を 512 にした測定では、FP32 が 96.1 µs、BF16 が 62.8 µs で、差は約 1.5 倍に縮んだ。列が少ないと、命令ごとの固定の時間の割合が大きくなり、幅の差が見えにくくなるからと考えられる。

VectorE の時間は、次の式で見積もれる。

$$
T_{\text{VectorE}} \approx \frac{128 \times F}{W \times 0.96\,\text{GHz}} + t_0
$$

$F$ はパーティションあたりの要素の数、$W$ は 1 サイクルあたりの要素の数で、FP32 なら 256、BF16 なら 512 である。$t_0$ は命令ごとの固定の時間で、文書は自由な次元が小さい命令におよそ 100 サイクルの固定の時間がかかりうるとしている。

# どちらの演算器に何を任せるか

この章の測定から、2 つの演算器の使い分けをまとめる。

関数をかける計算は ScalarE に任せる。試した 5 つの関数はどれも同じ時間で、倍率と足し算も同じ命令に含められる。PSUM の値を直接読めるので、行列積の結果に関数をかけながら追い出せる。

要素どうしの演算と行に沿った集計は VectorE に任せる。BF16 のデータなら FP32 の約半分の時間で済む。中間の値を FP32 で持つか BF16 で持つかは、精度と時間の兼ね合いで決める。

どちらの演算器も、128 個のパーティションを使い切ったときに最も効率がよい。パーティションを 1 個しか使わないデータでは、128 本の通り道のうち 1 本しか働かず、時間は変わらないまま仕事の量が 128 分の 1 になる。

最後に、ScalarE は DMA の起動のキューも兼ねていることに注意する。DMA の章で見たとおり、`hwdge` の DMA は Sync か ScalarE の命令の列から起動する。ScalarE に計算の命令をたくさん積むと、そのうしろに並んだ DMA の起動が待たされる。

# まとめ

ScalarE は、試した 5 つの活性化関数をほぼ同じ時間で計算し、512 列の命令 1 回は約 0.33 µs だった。VectorE の時間はデータ型で変わり、FP32 では BF16 の 1.5〜1.8 倍かかった。次の章では、行列積と活性化関数を 1 つのカーネルにまとめ、間の結果を HBM に出さない書き方を測る。
