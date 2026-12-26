---
title: "ScalarE と VectorE の役割分担"
---

# はじめに

厨房で、料理の仕上げを 2 種類の係が受け持っているとする。味付けの係は、目の前の 1 皿だけを見て、決まった味付けをする。ほかの皿の中身を知る必要はない。混ぜ合わせの係は、2 つの皿を 1 つに混ぜたり、1 列に並んだ皿の中身を 1 つに集めたりする。こちらは、複数の皿がそろわないと 1 皿を仕上げられない。

NeuronCore では、味付けの係が ScalarE、混ぜ合わせの係が VectorE である。行列積のあとには、活性化関数をかける、行ごとの和を取るといった計算が続き、主にこの 2 つの演算器が受け持つ。見分ける目安は、出力の 1 要素を作るのに入力の何要素が要るかである。

この章の目的は、この見分け方を身につけ、NKI の命令 `nisa.activation` と `nisa.tensor_tensor` をコードで読めるようになることである。命令そのものの時間は、次の 2 つの章で測る。

# 2 つの演算器の役割

ScalarE と VectorE の違いは、[出力の 1 要素が入力の何要素に依存するか](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)にある。ScalarE は出力の各要素が入力の 1 要素だけに依存する計算を基本の役割として受け持ち、VectorE は出力の各要素が入力の複数の要素に依存しうる計算を受け持つ。数えるのは要素であり、命令に渡すテンソルの数ではない。行ごとの和は、渡すテンソルが 1 つでも、出力の 1 要素が 1 行ぶんの全要素に依存する。

ScalarE の名前は 1 要素だけを見て計算するという意味であり、一度に 1 要素しか処理しないという意味ではない。どちらの演算器も 128 本の通り道を持ち、通り道 1 本が SBUF と PSUM のパーティション 1 個に対応する。自由な次元は形が $[128, F]$ のテンソルの $F$ の側で、この章では要素の数 $F$ を列の数と呼ぶ。第 13 章 で見た「128 個のパーティションを使い切る」という決まりは演算器にも当てはまり、パーティションを 1 個しか使わないデータでは 128 本のうち 1 本しか働かない。

Trainium2 での 2 つの演算器の[クロックと 1 サイクルに入出力できる要素の数](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)を表に並べる。

| 演算器 | クロック | 1 サイクルに入出力できる要素の数 | 主な仕事 |
|---|---|---|---|
| ScalarE | 1.2 GHz | 128 | 活性化関数、倍率と足し算つきの関数、そのままの写し |
| VectorE | 0.96 GHz | BF16 と FP16 で 512、ほかの型で 256 | 要素どうしの演算、行に沿った集計、PSUM からの追い出し |

通り道は 128 本なので、形が $[128, F]$ のデータを 1 サイクルに処理できる要素数で割ると、演算器が働く時間の下限が見積もれる。この下限は表の値から計算するとマイクロ秒よりずっと小さく、実測の時間の大半は演算そのものではない何かで占められていることになる。

表の「PSUM からの追い出し」は、第 17 章 で見た PSUM の結果を SBUF へ写す仕事である。TensorE と ScalarE と VectorE はそれぞれ自分の命令の列を持ち、依存のない命令どうしなら同時に動けるが、前の結果を使う命令はできるまで待つ。この性質は 第 29 章 で測る。

![ScalarE の活性化命令が 1 要素ずつ scale、bias、関数、集計、書き込みと進み、VectorE が 2 つのテンソルを読んで演算し集計してから書き込む様子を示す図](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/scalar-vector-pipeline-ja.png)
*図 21-1: ScalarE と VectorE の命令 1 回の流れ*

図の集計は、集計つきの命令だけが通る道である。この章で読む `nisa.activation` と `nisa.tensor_tensor` は集計をせず、結果をそのまま書き込む。

# ScalarE の命令

ScalarE の命令の中心は `nisa.activation` である。この命令は[次の式を要素ごとに計算する](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.activation.html)。

$$
y = f(x \cdot \text{scale} + \text{bias})
$$

$f$ が活性化関数、scale が倍率、bias が足す値である。倍率と足し算は関数をかける前に行われ、関数だけをかける場合と比べて[時間は増えない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.activation.html)。

入力は SBUF でも PSUM でもよく、行列積の結果を PSUM から直接読んで関数をかけ SBUF に書けば、追い出す仕事と関数をかける仕事を 1 命令で済ませられる。これは 第 24 章 の融合で効いてくる。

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

`op` の文字列から NKI の関数を選び `nisa.activation` に渡す。`scale` と `bias` を省いたので倍率は 1、足す値は 0 になる。

# VectorE の命令

VectorE の基本の命令は `nisa.tensor_tensor` で、2 つのテンソルの要素どうしの演算をする。自由な次元に沿った集計は下の表の `tensor_reduce` のような別の命令でする。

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

`data1` と `data2` が 2 つの入力で、`op=nl.add` で足し算を選ぶ。`tensor_tensor` は VectorE のほか GpSimdE でも実行できるため `engine=nisa.engine.vector` で指定するが、`nisa.activation` は既定が ScalarE なので要らない。第 11 章 の `add_f512` はこのカーネルを $[128, 512]$ の FP32 で動かし 15.9 µs だった。先ほどの下限よりずっと長いのは起動とデータ転送を含むからである。

VectorE の命令のうち、この本で使うものを表に挙げる。

| 命令 | 計算 | 使う章 |
|---|---|---|
| `tensor_copy` | PSUM や SBUF の値を写す | 第 17 章 |
| `tensor_reduce` | 自由な次元に沿って和や最大値を取る | 第 45 章 |
| `scalar_tensor_tensor` | $(x \;\text{op}_0\; a) \;\text{op}_1\; b$ を 1 命令で計算する | 第 26 章 |
| `nc_transpose` | パーティションと自由な次元の入れ替え | 第 26 章 |

`scalar_tensor_tensor` の $a$ に $[128, 1]$ のテンソルを渡すと、各パーティションの全要素に同じ値が配られる。これをブロードキャストと呼び、[追加の時間はかからない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.scalar_tensor_tensor.html)。

# ワークショップ: 依存する要素の数を数え、実機で正しさを確かめる

:::message alert
**目標**: 出力の 1 要素が入力の何要素に依存するかを数え、演算器の役割分担と結び付ける。そのうえで、`nisa.activation` と `nisa.tensor_tensor` が実機で正しい答えを返すことを確かめる。
:::

:::message
**問い**: relu、足し算、行ごとの和について、出力の 1 要素が入力の何要素に依存するかを、式を見ずに数えるにはどうすればよいだろうか。また、実機の `correct` が `True` のとき、何が分かり、何が分からないだろうか。
:::

:::details 答えの一例
入力の要素を 1 つずつ変え、出力の左上の 1 要素が変わる回数を数えれば、依存する要素の数が分かる。実機の `correct` からは計算結果の正しさだけが分かり、演算器は分からない。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目は手元の計算、2 つ目が実機のテストコマンドである。

```bash
python3 - <<'EOF'
x = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]
y = [[10.0] * 4, [20.0] * 4]
calcs = {
    "relu": ([x], lambda t: max(t[0][0][0], 0.0)),
    "add": ([x, y], lambda t: t[0][0][0] + t[1][0][0]),
    "row_sum": ([x], lambda t: sum(t[0][0])),
}
print(f"{'calc':8} {'tensors':>7} {'depends':>7}")
for name, (tensors, f) in calcs.items():
    base = f(tensors)
    depends = 0
    for t in tensors:
        for row in t:
            for j in range(len(row)):
                row[j] += 1.0
                depends += f(tensors) != base
                row[j] -= 1.0
    print(f"{name:8} {len(tensors):7d} {depends:7d}")
EOF
```

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r act_relu add_f512 2>/dev/null" | tee /tmp/nkiw-09a.jsonl
```

```bash
python3 - <<'EOF'
import json
for line in open("/tmp/nkiw-09a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    print(f"{r['case']:9} {str(r['correct']):>7}")
EOF
```
:::

コマンドの結果の一例を示す。`tensors` は渡したテンソルの数、`depends` は出力の左上の 1 要素に影響した要素の総数、`correct` はデバイスの結果と NumPy の答えの一致を表す。

```text
calc     tensors depends
relu           1       1
add            2       2
row_sum        1       4
```

```text
case      correct
act_relu     True
add_f512     True
```

:::message
**穴埋め問題**: 2 つの表を読んで、空欄を埋めよう。

`relu` と `row_sum` は、渡すテンソルの数がどちらも［ア］だが、`depends` は 1 と［イ］で異なる。1 行の要素が 512 個なら、`row_sum` の `depends` は［ウ］になる。実機の `correct` が `True` であることから分かるのは、［エ］が正しいことである。
:::

:::details 答えと解説
［ア］は 1、［イ］は 4、［ウ］は 512、［エ］は計算結果である。

テンソルの数が同じでも、依存する要素の数は違う。`relu` は 1 要素で決まるので ScalarE に向き、`row_sum` は 1 行の全要素が要るので VectorE に向く。どちらの演算器で動くかは `correct` では分からず、`engine` の指定をコードで読んで知る。
:::

# 結果の考察

この章の本質は、行列積のあとに続く計算を、出力の 1 要素を作るのに入力の何要素が要るかで見分けることである。1 要素だけで決まる計算は ScalarE に向き、活性化関数がその代表である。複数の要素が要る計算は VectorE に向き、2 つのテンソルの足し算や行ごとの和がその例である。

実機では、2 つの命令がどちらも正しい答えを返した。ただし、正しい答えは、どの演算器がどれだけの時間働いたかを教えてくれない。どの演算器で動くかはコードから読めるが、かかる時間は測らなければ分からない。

カーネルを 1 回呼び出して時間を測れば、命令そのものにかかる時間が分かるだろうか。第 22 章 でこの測り方を試し、何が混ざっているかを確かめる。
