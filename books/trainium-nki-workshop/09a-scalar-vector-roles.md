---
title: "ScalarE と VectorE の役割分担"
---

# はじめに

厨房には、材料を運ぶ係と鍋を振る係のほかに、もう 2 種類の担当者がいる。1 人は、流れてくる皿を 1 枚ずつ受け取り、前の皿がどうだったかとは関係なく、今渡された 1 皿だけを見て同じ味付けをかけていく担当者である。もう 1 人は、2 つの小皿を 1 つに混ぜ合わせたり、並んだ皿の中身を 1 つの合計にしたりする担当者である。NeuronCore では、行列積のあとに続く計算をこの 2 種類の担当者が受け持つ。味付けの担当者が ScalarE、混ぜ合わせの担当者が VectorE である。

行列積のあとには、たいてい別の計算が続く。活性化関数をかける、正規化のために行ごとの和を取る、2 つのベクトルを要素ごとに掛け合わせるといった計算である。この章の目的は、ScalarE と VectorE それぞれが受け持つ計算の形を知り、NKI の命令 `nisa.activation` と `nisa.tensor_tensor` をコードで読むことである。それぞれの命令が実際にどれだけ速いかは、次の 2 つの章で測る。

# 2 つの演算器の役割

ScalarE と VectorE の違いは、[出力の 1 要素が入力の何要素に依存するか](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)にある。ScalarE は、出力の各要素が入力の 1 要素だけに依存する計算を受け持つ。活性化関数がその代表である。VectorE は、出力の各要素が入力の複数の要素に依存しうる計算を受け持つ。2 つのテンソルの要素どうしの演算や、行に沿った和や最大値がその例である。

どちらの演算器も 128 本の通り道を持ち、通り道 1 本が SBUF と PSUM のパーティション 1 個に対応する。演算器は 128 個のパーティションのデータを同時に処理し、各パーティションの中では自由な次元に沿って要素を順に処理する。自由な次元は、形が $[128, F]$ のテンソルの $F$ の側である。この章では、自由な次元の要素の数 $F$ を列の数と呼ぶ。第 13 章 で見た「128 個のパーティションを使い切る」という決まりは、演算器にも当てはまる。パーティションを 1 個しか使わないデータでは、128 本のうち 1 本しか働かない。

Trainium2 での 2 つの演算器の[クロックと 1 サイクルに入出力できる要素の数](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)を表に並べる。

| 演算器 | クロック | 1 サイクルに入出力できる要素の数 | 主な仕事 |
|---|---|---|---|
| ScalarE | 1.2 GHz | 128 | 活性化関数、倍率と足し算つきの関数、そのままの写し |
| VectorE | 0.96 GHz | BF16 と FP16 で 512、ほかの型で 256 | 要素どうしの演算、行に沿った集計、PSUM からの追い出し |

表の「PSUM からの追い出し」は、第 17 章 で見た、PSUM の結果を SBUF へ写す仕事である。ほかに GpSimd という演算器があり、ほかの演算器で書けない計算や、第 13 章 で見た記述子の作成に使われる。TensorE、ScalarE、VectorE、GpSimd はそれぞれ自分の命令の列を持ち、独立に並んで動く。この性質は 第 29 章 で測る。

![ScalarE の活性化命令が 1 要素ずつ scale、bias、関数、集計、書き込みと進み、VectorE が 2 つのテンソルを読んで演算し集計してから書き込む様子を示す図](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/scalar-vector-pipeline-ja.png)
*図 21-1: ScalarE と VectorE の命令 1 回の流れ*

# ScalarE の命令

ScalarE の命令の中心は `nisa.activation` である。この命令は[次の式を要素ごとに計算する](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.activation.html)。

$$
y = f(x \cdot \text{scale} + \text{bias})
$$

$f$ が活性化関数、scale が倍率、bias が足す値である。倍率と足し算は関数をかける前に行われ、関数だけをかける場合と比べて[時間は増えない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.activation.html)。

入力は SBUF でも PSUM でもよい。行列積の結果が PSUM にあるとき、ScalarE はそれを直接読んで関数をかけ、SBUF に書ける。PSUM から追い出す仕事と関数をかける仕事を、1 つの命令で済ませられるということである。このことは、2 つの計算を 1 つのカーネルにまとめる 第 24 章 の融合で効いてくる。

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

[kernels/basics.py の activation](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L98-L107)

`op` の文字列から NKI の関数を選び、`nisa.activation` の `op` に渡している。relu、silu、gelu、exp、square はどれも NKI が用意する活性化関数で、`data=x` が入力、`dst=y` が書き込み先である。ここでは `scale` と `bias` を省いたので、倍率は 1、足す値は 0 になる。

# VectorE の命令

VectorE の基本の命令は `nisa.tensor_tensor` で、2 つのテンソルの要素どうしの演算をする。`tensor_tensor` は集計をせず、自由な次元に沿った集計は、下の表の `tensor_reduce` のような別の命令でする。第 11 章 の足し算のカーネルで使ったものと同じである。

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

[kernels/basics.py の add](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L21-L31)

`data1` と `data2` が 2 つの入力で、`op=nl.add` で足し算を選ぶ。`engine=nisa.engine.vector` は、この命令を VectorE で実行することを指定する。第 11 章 の `add_f512` がこのカーネルを $[128, 512]$ の FP32 で動かしたケースで、17.5 µs だった。

VectorE で実行できる命令のうち、この本に出てくるものを表に挙げる。

| 命令 | 計算 | 使う章 |
|---|---|---|
| `tensor_copy` | PSUM や SBUF の値を写す | 第 17 章 |
| `tensor_reduce` | 自由な次元に沿って和や最大値を取る | 第 45 章 |
| `scalar_tensor_tensor` | $(x \;\text{op}_0\; a) \;\text{op}_1\; b$ を 1 命令で計算する | 第 26 章 |
| `nc_transpose` | パーティションと自由な次元の入れ替え | 第 26 章 |

`scalar_tensor_tensor` の $a$ には $[128, 1]$ のテンソルを渡せ、各パーティションの自由な次元の全要素に同じ値として配られる。この配り方をブロードキャストと呼び、[追加の時間はかからない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.scalar_tensor_tensor.html)。

# ワークショップ: 入力の数が違う 2 つの命令を実機で確かめる

:::message alert
**目標**: `nisa.activation` と `nisa.tensor_tensor` が、入力の数の違いのとおりに、実機でもどちらも正しい結果を返すことを確かめる。それぞれの命令が実際にどれだけ速いかは 第 22 章 と 第 23 章 で測る。
:::

:::message
**問い**: `activation` は入力 `data` が 1 つ、`add` は `data1` と `data2` の 2 つだった。入力の数が違うこの 2 つの命令が、実機でも書かれたとおりに動くことを確かめるには、何を実行して何を見ればよいだろうか。
:::

:::details 答えの一例
ScalarE の `act_relu` と VectorE の `add_f512` を実機で実行し、デバイスの結果が NumPy の答えと一致したかを表す `correct` を見る。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-09a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-09a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r act_relu add_f512 2>/dev/null" | tee /tmp/nkiw-09a.jsonl
```

```bash
python3 - <<'EOF'
import json
data_in = {"act_relu": 1, "add_f512": 2}
engine = {"act_relu": "ScalarE", "add_f512": "VectorE"}
print(f"{'case':9} {'engine':7} {'data_in':7} {'correct':>7}")
for line in open("/tmp/nkiw-09a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    print(f"{r['case']:9} {engine[r['case']]:7} {data_in[r['case']]:7d} {str(r['correct']):>7}")
EOF
```
:::

コマンドの結果の一例を示す。`engine` と `data_in` は上のコードからすでに分かる値で、`correct` がデバイスの結果と NumPy の答えの一致を表す。

```text
case      engine  data_in correct
act_relu  ScalarE       1    True
add_f512  VectorE       2    True
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`data_in` が 1 の `act_relu` は［ア］で動き、2 の `add_f512` は［イ］で動く。2 つのケースの `correct` はどちらも［ウ］である。
:::

:::details 答えと解説
［ア］は ScalarE、［イ］は VectorE、［ウ］は `True` である。

`nisa.activation` は出力の 1 要素が入力の 1 要素だけで決まる計算を表し、動く演算器は ScalarE に決まっている。`nisa.tensor_tensor` は `engine=nisa.engine.vector` を渡して VectorE で動く。入力の数の違いが、どちらの演算器が受け持つかの違いにそのまま対応し、実機でも書かれたとおりに正しく動くことを確かめられた。
:::

# 結果の考察

この章の本質は、行列積のあとに続く計算が 2 種類に分かれ、NeuronCore ではそれぞれを別の演算器が受け持つことである。出力の 1 要素が入力の 1 要素だけで決まる計算は ScalarE が受け持ち、活性化関数がその代表である。出力の 1 要素が複数の入力の要素に依存しうる計算は VectorE が受け持ち、2 つのテンソルの要素どうしの演算や、行に沿った集計がその例である。どちらの演算器も 128 本の通り道を持ち、通り道をすべて使い切るデータで最もよく働く。

ScalarE の命令は、倍率と足し算と関数と集計を 1 回の呼び出しにまとめられる。行列積の結果を置く場所から直接読んで関数をかけられるので、結果を別の場所へ写す仕事と関数をかける仕事を 1 つの命令で済ませられる。この性質は、複数の計算を 1 つのカーネルにまとめる 第 24 章 の融合で活きてくる。

役割が分かれていることは分かっても、それぞれの演算器が実際にどれだけ速く動くかはまだ確かめていない。カーネルを 1 回だけ呼び出して時間を測るだけでは、その時間に起動の固定の時間とデータを運ぶ時間が混ざってしまい、命令そのものの時間を見分けられない。第 22 章 では、この測り方を実際に試し、何が混ざっているかを確かめる。
