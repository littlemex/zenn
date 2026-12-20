---
title: "ScalarE と VectorE"
---

# はじめに

行列積のあとには、たいてい別の計算が続く。活性化関数をかける、正規化のために行ごとの和を取る、2 つのベクトルを要素ごとに掛け合わせる、といった計算である。NeuronCore では、こうした計算を ScalarE と VectorE の 2 つの演算器が受け持つ。

この章の目的は、2 つの演算器の使い分けを知り、それぞれの命令 1 回の時間を見積もれるようになることである。ScalarE の時間は、FP32 の入力で試した 5 つの活性化関数でほぼ同じだった。そのため、関数を選ぶときの時間の差は、ScalarE の時間からではなく、その関数のために要る重みの行列の数などから生まれる。たとえば第 17 章の expert では、SwiGLU は重みの行列を 3 つ使い、ReLU の 2 乗は 2 つ使う。VectorE の時間はデータ型で変わり、要素どうしの掛け算のカーネルの時間は、FP32 が BF16 と比べて 512 列で約 1.5 倍、2,048 列で約 1.8 倍だった。

以下、2 つの演算器の役割を整理し、NKI の命令 `nisa.activation` と `nisa.tensor_tensor` をコードで読み、最後に命令 1 回の時間を測る。

# 2 つの演算器の役割

ScalarE と VectorE の違いは、[出力の 1 要素が入力の何要素に依存するか](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)にある。ScalarE は、出力の各要素が入力の 1 要素だけに依存する計算を受け持つ。活性化関数がその代表である。VectorE は、出力の各要素が入力の複数の要素に依存しうる計算を受け持つ。2 つのテンソルの要素どうしの演算や、行に沿った和や最大値がその例である。

どちらの演算器も 128 本の通り道を持ち、通り道 1 本が SBUF と PSUM のパーティション 1 個に対応する。つまり、演算器は 128 個のパーティションのデータを同時に処理し、各パーティションの中では自由な次元に沿って要素を順に処理する。自由な次元は、形が $[128, F]$ のテンソルの $F$ の側である。この章では、自由な次元の要素の数 $F$ を列の数と呼ぶ。DMA の章で見た「128 個のパーティションを使い切る」という決まりは、演算器にも当てはまる。パーティションを 1 個しか使わないデータでは、128 本のうち 1 本しか働かない。

Trainium2 での 2 つの演算器の[クロックと 1 サイクルに入出力できる要素の数](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)を表に並べる。

| 演算器 | クロック | 1 サイクルに入出力できる要素の数 | 主な仕事 |
|---|---|---|---|
| ScalarE | 1.2 GHz | 128 | 活性化関数、倍率と足し算つきの関数、そのままの写し |
| VectorE | 0.96 GHz | BF16 と FP16 で 512、ほかの型で 256 | 要素どうしの演算、行に沿った集計、PSUM からの追い出し |

ScalarE の 128 要素は、128 個のパーティションから 1 要素ずつと考えると、1 サイクルに 1 列にあたる。ただし「時間を測る」の節の測定は、この読み方から出る時間より短かった。表の「PSUM からの追い出し」は、TensorE の章で見た、PSUM の結果を SBUF へ写す仕事である。

VectorE の性能は FP32 で 1.0 TFLOPS とされている。VectorE には BF16 と FP16 の命令の処理量を増やすモードもあり、条件を満たすと、このモードを使わない場合と比べて命令の処理量が 2 倍か 4 倍になる。プログラムの側でこのモードを明示的に選ぶ必要はない。

ほかに GpSimd という演算器があり、8 個のプログラムできるプロセッサでできている。GpSimd は、ほかの演算器で書けない計算や、DMA の章で見た記述子の作成に使われる。GpSimd は PSUM を読めない。

TensorE、ScalarE、VectorE、GpSimd の 4 つの演算器は、それぞれ自分の命令の列を持ち、互いに独立に並んで動く。演算器の間でデータの受け渡しがあるときは、セマフォと呼ばれるハードウェアの待ち合わせの仕組みで順番がそろえられる。この並んで動く性質は、2 つの演算器を同時に動かす章で測る。

# ScalarE の命令

ScalarE の命令の中心は `nisa.activation` である。この命令は[次の式を要素ごとに計算する](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.activation.html)。

$$
y = f(x \cdot \text{scale} + \text{bias})
$$

$f$ が活性化関数、scale が倍率、bias が足す値である。倍率と足し算は関数をかける前に行われ、関数だけをかける場合と比べて[時間は増えない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.activation.html)。さらに、計算した $y$ を自由な次元に沿って足し合わせる集計も、同じ命令の中で行える。

入力は SBUF でも PSUM でもよい。行列積の結果が PSUM にあるとき、ScalarE はそれを直接読んで関数をかけ、SBUF に書ける。つまり、PSUM から追い出す仕事と関数をかける仕事を、1 つの命令で済ませられる。このことは、2 つの計算を 1 つのカーネルにまとめる次の章の融合で効いてくる。

次の図は、ScalarE と VectorE の命令 1 回の流れを並べたものである。VectorE の側は次の節で使う。

![ScalarE と VectorE の命令 1 回が要素ごとに何をするかの図。ScalarE は読み出し、倍率、足し算、関数、集計、書き込みの順に進む。VectorE は 2 つのテンソルを読み、演算し、自由な次元に沿って集計し、書き込む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/scalar-pipeline.png)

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

[kernels/basics.py の activation](https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-workshop/kernels/basics.py#L98-L107)

`op` の文字列から NKI の関数を選び、`nisa.activation` の `op` に渡している。relu は負の値を 0 にする関数、silu はシグモイド関数 $\sigma$ を使った $x \cdot \sigma(x)$、gelu は Transformer でよく使われる滑らかな関数、exp は指数関数、square は 2 乗である。`data=x` が入力で、`dst=y` が書き込み先である。ここでは `scale` と `bias` を省いたので、倍率は 1、足す値は 0 になる。

# VectorE の命令

VectorE の基本の命令は `nisa.tensor_tensor` で、2 つのテンソルの要素どうしの演算をする。上の図の VectorE の側のうち、2 つのテンソルを読み、演算し、書き込む部分がこの命令の流れである。`tensor_tensor` は集計をせず、自由な次元に沿った集計は、あとの表の `tensor_reduce` のような別の命令でする。第 5 章の足し算のカーネルで使ったものと同じである。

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

[kernels/basics.py の add](https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-workshop/kernels/basics.py#L21-L31)

`data1` と `data2` が 2 つの入力で、`op=nl.add` で足し算を選ぶ。`engine=nisa.engine.vector` は、この命令を VectorE で実行することを指定する。

VectorE で実行できる命令のうち、この本に出てくるものを表に挙げる。

| 命令 | 計算 | 使う章 |
|---|---|---|
| `tensor_copy` | PSUM や SBUF の値を写す | TensorE の章の追い出し |
| `tensor_reduce` | 自由な次元に沿って和や最大値を取る | FlashAttention |
| `scalar_tensor_tensor` | $(x \;\text{op}_0\; a) \;\text{op}_1\; b$ を 1 命令で計算する | RMSNorm と QKV 射影の融合 |
| `nc_transpose` | パーティションと自由な次元の入れ替え。VectorE で実行する場合は $[32, 32]$ まで | レイアウト。この本のカーネルは TensorE で実行する |

`scalar_tensor_tensor` の式の $x$ は入力のテンソル (引数の `data`)、$a$ は 1 つ目の演算の相手 (`operand0`)、$b$ は 2 つ目の演算の相手 (`operand1`) である。$a$ には、パーティションごとに 1 個の値を持つ $[128, 1]$ のテンソルを渡せる。この値は、そのパーティションの自由な次元の全要素に同じ値として使われる。この使われ方をブロードキャストと呼び、[追加の時間はかからない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.scalar_tensor_tensor.html)。

`nc_transpose` は TensorE でも実行できる。この本のカーネルは `engine=nisa.engine.tensor` を指定して TensorE で実行する。

# 時間を測る

この節では、ScalarE と VectorE の命令 1 回の時間を、2 通りの測り方で出す。1 つはこの本のケースで、もう 1 つは同じリポジトリの [nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-roofline/README.md) である。どちらもデバイスの時間を測るが、測る単位と起動の扱いが違うので、命令 1 回の時間に直すときに引く値も違う。

| 測り方 | 測る単位 | カーネルの起動の時間 | 命令 1 回の時間に直すときに引く値 |
|---|---|---|---|
| この本のケース | 1 つの物理コア | 含む | 起動の約 16 µs |
| nki-roofline | 論理コア 1 個。2 つの物理コアがそれぞれ同じ仕事をする | 含まない | 何もしないカーネルの 3.0 µs |

## 1 回だけかけるカーネルの時間は起動と DMA で決まる

上の `activation` のカーネルを、この本のケースとして、$[128, 2048]$ の FP32 で、relu、silu、exp、square の 4 つの関数について測った。gelu はこのケースに入れておらず、次の nki-roofline の測定に入っている。結果は 4 つとも NumPy と一致した。

| 関数 | relu | silu | exp | square |
|---|---|---|---|---|
| 時間 | 21.6 µs | 21.6 µs | 21.7 µs | 21.6 µs |

4 つの関数の差は 0.1 µs 以内だった。ただし、この測定だけでは、関数ごとの差があるかどうかは判断できない。21.6 µs から起動の約 16 µs を引くと、残りは約 5.6 µs である。この中に、1 MiB の入力を読む DMA、ScalarE の命令 1 回、1 MiB の出力を書く DMA が入る。1 MiB は $128 \times 2{,}048 \times 4$ バイトである。

1 つの物理コアが 256 MiB を約 660 µs で読んだ測定の約 407 GB/s を帯域の上限として数えると、1 MiB の転送は少なくとも約 2.6 µs かかり、2 回で少なくとも約 5.2 µs になる。この 407 GB/s は `hwdge` の DMA を 2 つのキューから続けて出したときの値で、このカーネルの DMA 1 回が同じ帯域に届くかは測っていない。ScalarE が 2,048 列に関数をかける時間は、1 サイクルに 1 列なら $2{,}048 \div 1.2\,\text{GHz} \approx 1.7$ µs である。2 つの見積もりを足すと約 6.9 µs で、残りの約 5.6 µs を超える。超える理由の 1 つは、引いた約 16 µs が第 5 章の $[128, 512]$ のコピーのカーネルの時間で、その中に 256 KiB の DMA が 2 回含まれ、起動だけの時間より大きいことである。つまり約 5.6 µs は、コピーのカーネルと比べて増えた時間であり、DMA と ScalarE の時間の合計ではない。ScalarE の側の 1 サイクルに 1 列という見積もりも、次の節の測定と比べると長すぎる。どちらにしても、このカーネルの時間の大半は起動と DMA で、ScalarE の命令 1 回の時間を取り出すには別の測り方が要る。

## 命令を重ねて ScalarE だけを測る

ScalarE そのものの時間を測るには、データを 1 回だけ運び、同じ命令を何度も続ける必要がある。この測定は nki-roofline で行った。$[128, 512]$ の FP32 の配列に関数を 256 回かけ、neuron-explorer でデバイスの時間を取った。neuron-explorer の時間はカーネルの起動を含まず、何もしないカーネルで 3.0 µs だった。測った単位は論理コア 1 個で、2 つの物理コアがそれぞれ同じ仕事をしている。

| 関数 | relu | silu | gelu | exp | square | copy |
|---|---|---|---|---|---|---|
| SBUF から読む | 88.4 µs | 88.6 µs | 88.4 µs | 88.4 µs | 88.4 µs | 100.2 µs |
| PSUM から読む | 84.3 µs | 84.2 µs | 84.4 µs | 84.3 µs | 84.3 µs | 95.9 µs |

relu、silu、gelu、exp、square の差は 0.2 µs 以内だった。silu や gelu は、relu よりずっと込み入った式だが、この測定では ScalarE の上で同じ時間で計算された。何もしないカーネルの 3.0 µs を引いて 256 回で割ると、512 列の命令 1 回は $(88.4 - 3.0) \div 256 \approx 0.33$ µs である。

copy は、値をそのまま写す命令で、関数をかける命令より約 12 µs 長かった。1 命令あたり約 0.05 µs 長いことになるが、この差の理由は測定で切り分けていない。

PSUM から読むと、SBUF から読むより約 4 µs 短かった。行列積の結果を PSUM から直接読んで関数をかけても、時間は増えないことが分かる。

もう 1 つの測定として、この本の [two_engines](https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-workshop/kernels/combine.py#L47-L75) のカーネルの ScalarE だけを動かすケースがある。$[128, 512]$ の FP32 に relu を 256 回かけ、1 つの物理コアで 102.0 µs だった。起動の 16 µs を引いて 256 回で割ると、命令 1 回は $(102.0 - 16) \div 256 \approx 0.34$ µs である。このカーネルは入力 3 つの DMA、memset 2 回、出力 2 つの DMA を含み、コピーのカーネルより前後の仕事が多いので、0.34 µs は多めに出た値である。1 つの物理コアで測ったこの値は、論理コア 1 個で測った nki-roofline の値とほぼ同じである。

「2 つの演算器の役割」の表の 1.2 GHz と 1 サイクル 128 要素から素朴に見積もると、512 列の命令 1 回は $512 \div 1.2\,\text{GHz} \approx 0.43$ µs になる。公開の値をこう読むなら、0.43 µs は時間の下限のはずである。ところが 2 つの測定は約 0.33 µs と約 0.34 µs で、この下限より短い。したがって、1 サイクルに 1 列という読み方は、この命令の時間の下限としては使えない。読み方のどこが実際と違うのかは、公開の文書からは確かめられなかった。この本では、ScalarE の命令 1 回の時間として、512 列で約 0.33 µs という測定の値を使う。

nki-roofline では、列の数を 2 倍の 1,024 列にした測定もした。relu を SBUF から 256 回かけて 143.0 µs だった。512 列の 88.4 µs との差の 54.6 µs を 256 回で割ると、512 列を足すごとに命令 1 回が約 0.21 µs 長くなる。1.2 GHz で数えると $54.6 \div 256 \times 1.2\,\text{GHz} \approx 256$ サイクルで、1 サイクルに約 2 列、つまり表の 128 要素の約 2 倍を処理した計算になる。

時間が列の数に対して直線で増えると仮定すると、列の数が $F$ の命令 1 回の時間は、µs の単位で次の式になる。

$$
T_{\text{ScalarE}} \approx 0.12 + 0.21 \times \frac{F}{512}
$$

0.12 µs は、512 列の約 0.33 µs から約 0.21 µs を引いた値で、列の数によらない固定の部分である。測ったのは FP32 の 512 列と 1,024 列の 2 点だけなので、直線であることはこの測定では確かめていない。512 列より少ない側でもこの直線が成り立つ場合、列の少ない命令をたくさん出すと、ScalarE の時間はこの固定の部分で決まる。

## relu と exp を交互に切り替えても時間は変わらなかった

ここまでの測定は、同じ関数を 256 回続けたものだった。実際のカーネルでは、silu のあとに exp をかけるように、命令ごとに違う関数を使うことがある。関数を切り替えるたびに余分な時間がかかるなら、関数の並べ方を工夫する必要がある。そこで、関数を命令ごとに切り替えるカーネルを書いた。

```python
def act_sequence(a, ops=("relu",), reps=256):
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    y = nl.ndarray((P, 2, a.shape[1]), dtype=a.dtype, buffer=nl.sbuf)
    for i in range(reps):
        nisa.activation(dst=y[:, i % 2, :], op=ACTS[ops[i % len(ops)]], data=x)
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y[:, (reps - 1) % 2, :])
    return out
```

[kernels/extras.py の act_sequence](https://github.com/littlemex/awsome-aws-neuron/blob/226d40737c14144b51258f84bbdd8fc1a4097b0b/micro-benchmarks/nki-workshop/kernels/extras.py#L13-L26)

`P` は 128 で、`ACTS` は関数の名前から NKI の関数を引く辞書である。どちらも extras.py の先頭で定義している。`ops` は関数の名前の組で、`i` 番目の命令は `ops[i % len(ops)]` の関数を使う。`ops=("relu",)` なら relu を 256 回続け、`ops=("relu", "exp")` なら relu と exp を命令ごとに交互にかける。書き込み先の `y` は 2 つの区画を持ち、命令ごとに交互に書く。出力には、最後の命令が書いた区画を写す。

このカーネルを、この本のケースとして、$[128, 512]$ の FP32 の入力で測った。結果は 3 つとも NumPy と一致した。

| 関数の並べ方 | 時間 |
|---|---|
| relu を 256 回 | 100.5 µs |
| exp を 256 回 | 100.7 µs |
| relu と exp を命令ごとに交互に 256 回 | 100.4 µs |

3 つの差は 0.3 µs 以内で、relu と exp を命令ごとに切り替えても余分な時間は見えなかった。0.3 µs を 256 回で割ると約 0.001 µs なので、切り替え 1 回の時間は、あってもこの大きさより小さい。このカーネルは第 5 章のコピーのカーネルと同じ $[128, 512]$ の FP32 を読み書きするので、コピーのカーネルの約 16 µs を引くと 256 回の命令の時間が残る。256 回で割ると、命令 1 回は $(100.5 - 16) \div 256 \approx 0.33$ µs で、nki-roofline の測定と同じである。FP32 の $[128, 512]$ で試した範囲では、ScalarE で使う関数の種類も、relu と exp の並べ方も、時間を決めなかった。

## VectorE はデータ型で変わる

VectorE は、nki-roofline で、$[128, 2048]$ の要素どうしの掛け算を 256 回して測った。測る単位と起動の扱いは、ScalarE の nki-roofline の測定と同じである。

| データ型 | 時間 | 命令 1 回 | 1 サイクルあたりの要素 |
|---|---|---|---|
| FP32 | 302.5 µs | 約 1.17 µs | 約 233 |
| BF16 | 166.8 µs | 約 0.64 µs | 約 427 |

命令 1 回の時間は、何もしないカーネルの 3.0 µs を引いて 256 回で割った値である。1 サイクルあたりの要素の数は、命令 1 回が扱う $128 \times 2{,}048 = 262{,}144$ 要素を、命令 1 回のサイクル数で割った値である。FP32 では、サイクル数が $1.17\,\text{µs} \times 0.96\,\text{GHz} \approx 1{,}123$ で、$262{,}144 \div 1{,}123 \approx 233$ 要素になる。

FP32 は 1 サイクルに約 233 要素で、「2 つの演算器の役割」の表の FP32 の 256 要素を上限とすると、その約 91% である。BF16 は約 427 要素で、同じ表の BF16 の 512 要素を上限とすると、その約 83% である。この 2 つの割合は、命令ごとの固定の時間を含んだ値なので、上限より小さく出る。FP32 の時間は BF16 の約 1.8 倍で、表の 256 要素と 512 要素から出る 2 倍より小さい。列を 512 にした測定では、FP32 が 96.1 µs、BF16 が 62.8 µs で、FP32 と BF16 のカーネルの時間の比は約 1.5 倍に縮んだ。列が少ないと、データ型によらない命令ごとの固定の時間の割合が大きくなるからである。固定の時間を除くために 2,048 列と 512 列の差を取ると、1,536 列ぶんの $128 \times 1{,}536 = 196{,}608$ 要素に、FP32 で $(302.5 - 96.1) \div 256 \approx 0.81$ µs、BF16 で $(166.8 - 62.8) \div 256 \approx 0.41$ µs かかっている。0.96 GHz で数えると、1 サイクルに FP32 で約 254 要素、BF16 で約 504 要素で、表の 256 要素の約 99% と 512 要素の約 98% にあたる。この掛け算の測定で見えた BF16 の処理量は、FP32 の約 2 倍だった。

要素どうしの掛け算の `tensor_tensor` の時間は、次の式で見積もれる。

$$
T_{\text{VectorE}} \approx \frac{128 \times F}{W \times 0.96\,\text{GHz}} + t_0
$$

$F$ は列の数、つまりパーティションあたりの要素の数である。$W$ は 1 サイクルあたりの要素の数の上限で、公開の値の FP32 なら 256、BF16 なら 512 を使う。第 1 項は、この上限から出る時間の下限である。$t_0$ は命令ごとの固定の時間で、次の段落で 2,048 列の測定から求める。

式の第 1 項は、2,048 列の FP32 で $262{,}144 \div (256 \times 0.96\,\text{GHz}) \approx 1.07$ µs、BF16 で $262{,}144 \div (512 \times 0.96\,\text{GHz}) \approx 0.53$ µs である。上の表の命令 1 回の時間からこれを引くと、$t_0$ は FP32 で $1.17 - 1.07 \approx 0.10$ µs、BF16 で $0.64 - 0.53 \approx 0.11$ µs になり、0.96 GHz で約 100 サイクルにあたる。この $t_0 \approx 0.10$ µs を 512 列の測定に当てると、式は FP32 で $0.27 + 0.10 \approx 0.37$ µs、BF16 で $0.13 + 0.10 \approx 0.23$ µs となり、測定の $(96.1 - 3.0) \div 256 \approx 0.36$ µs と $(62.8 - 3.0) \div 256 \approx 0.23$ µs に近い。

# どちらの演算器に何を任せるか

関数をかける計算は ScalarE に任せる。試した 5 つの関数はどれもほぼ同じ時間で、倍率と足し算も同じ命令に含められる。PSUM の値を直接読めるので、行列積の結果に関数をかけながら追い出せる。

要素どうしの演算と行に沿った集計は VectorE に任せる。BF16 のデータは、2,048 列の掛け算の測定で FP32 の約 55% の時間で済んだ。中間の値を FP32 で持つか BF16 で持つかは、精度と時間の兼ね合いで決める。

どちらの演算器も、128 個のパーティションを使い切ったときに最も効率がよい。命令 1 回の時間が列の数で決まる場合、パーティションを 1 個しか使わない命令は、同じ時間で 128 分の 1 の要素しか処理しない。カーネル全体の時間の差はレイアウトの章で測る。

ScalarE は DMA の起動のキューも兼ねている。DMA の章で見たとおり、この本のカーネルは `hwdge` の DMA を Sync か ScalarE の命令の列から起動する。この本ではこの待ちを測っていないが、ScalarE に計算の命令をたくさん積むと、そのうしろに並んだ DMA の起動は待たされると考えられる。

# まとめ

ScalarE は、FP32 の入力で試した 5 つの活性化関数をほぼ同じ時間で計算し、512 列の命令 1 回は約 0.33 µs で、表の値を 1 サイクルに 1 列と読んだ見積もりの約 0.43 µs より短かった。VectorE の要素どうしの掛け算の時間はデータ型で変わり、カーネルの時間は FP32 が BF16 と比べて 512 列で約 1.5 倍、2,048 列で約 1.8 倍だった。列の数に比例する部分は、公開の 256 要素と 512 要素にほぼ合った。次の章では、行列積と活性化関数を 1 つのカーネルにまとめ、間の結果を HBM に出さない書き方を測る。
