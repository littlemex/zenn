---
title: "カーネル融合でバイト数を減らす"
---

# はじめに

調理の途中で、できかけの皿をいったん倉庫の冷蔵庫に預け、次の工程でまた取り出して運ぶとしたらどうなるか。預けるのに運ぶ時間がかかり、取り出すのにも運ぶ時間がかかる。次の工程が同じ調理台で待っているなら、皿を台の上に置いたままにすればよく、倉庫までの往復は要らない。NeuronCore でも同じことが起きる。1 つの演算の結果を次の演算が使うとき、間の結果を HBM に書いて読み直すか、SBUF や PSUM に置いたまま渡すかを選べる。後者をカーネル融合と呼ぶ。英語では kernel fusion で、まとめたカーネルを fused kernel と呼ぶ。

この章の目的は、融合が運ぶバイト数をどれだけ減らすかを数えられるようになることである。式を立てたあと、2 ステップの要素ごとの演算を融合した場合と HBM を往復させた場合で測り、バイト数の比と実測の比を比べる。

# バイト数で数える

演算を別々のカーネルで実行すると、各カーネルは「HBM から SBUF に読む、計算する、HBM に書き戻す」を繰り返す。演算が 3 つ順につながっている場合で数える。演算 1 の結果は HBM に書かれ、演算 2 のカーネルがそれを読む。演算 2 の結果も同じように HBM を往復する。3 つの演算の間には 2 つの中間の結果があり、それぞれが 1 回書かれて 1 回読まれる。演算 3 の結果は最後の出力なので、融合しても書き出す必要がある。

3 つを 1 つのカーネルにまとめると、入力を 1 回読んだあとは、中間の結果をチップの上の SBUF か PSUM に置いたまま次の演算に渡せる。HBM に書くのは最後の出力だけになる。入力のバイト数を $B_{\text{in}}$、出力を $B_{\text{out}}$、中間の結果の合計を $B_{\text{mid}}$ とすると、HBM との間で運ぶバイト数は次のように変わる。

$$
B_{\text{分けた場合}} = B_{\text{in}} + 2B_{\text{mid}} + B_{\text{out}}, \qquad B_{\text{融合}} = B_{\text{in}} + B_{\text{out}}
$$

中間の結果は書いて読むので 2 倍になっている。HBM の帯域から決まる時間の下限は運ぶバイト数に比例するので、融合でこの下限が縮む割合は 2 つの式の比になる。実測の時間がこの比のとおりに縮むのは、カーネルの時間が帯域で決まっている場合である。

例えば、$x$ を読み、2 倍し、1 を足して書くという 2 ステップの要素ごとの演算を考える。演算が 2 つなので、中間の結果は 2 倍した結果の 1 つだけである。入力、中間の結果、出力はどれも同じ大きさなので、そのバイト数を $B$ と書くと、分けた場合は $B + 2B + B = 4B$、融合した場合は $B + B = 2B$ を運ぶ。帯域から決まる時間の下限は、融合した場合に分けた場合の半分になる。

# 2 ステップのカーネルを読む

この予想を [`two_step`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L29-L54) というカーネルで確かめる。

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

[kernels/extras.py の two_step](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L29-L54)

入力の `a` は $[n, 128, F]$ の FP32 で、`a[i]` が $[128, F]$ のタイル 1 枚である。測定では $n = 64$、$F = 1{,}024$ で、全体は 32 MiB、タイル 1 枚は 512 KiB になる。`t` は SBUF の上の 4 区画のリングで、第 13 章 の `stream` と同じく、少ない SBUF で長い配列を処理するために使い回す。DMA は Sync と ScalarE の 2 本のキューから交互に起動する。`tensor_scalar` は、テンソルの全要素に 1 つの数を掛けたり足したりする命令で、ここでは VectorE で実行する。

`mode="fused"` では、タイルを 1 枚読むごとに、2 倍する命令と 1 を足す命令を続けて SBUF の上で実行し、結果を 1 回書く。各タイルは読み 1 回、書き 1 回である。`mode="hbm"` では、まず全部のタイルについて 2 倍した結果を HBM の `scratch` に書き、次に `scratch` を全部読み直して 1 を足し、`out` に書く。計算は同じで、HBM との転送が読み 2 回、書き 2 回に増える。VectorE の命令の数はどちらの場合も 128 回で同じで、DMA の命令の数は 128 回から 256 回に増える。2 つのループは、2 つの演算を別々のカーネルにしたときの転送を、1 つのカーネルの中で再現したものである。起動は 1 回のままなので、実際に 2 つのカーネルに分けた場合の 2 回目の起動は、この比較に入っていない。

# ワークショップ: 融合した場合と往復させた場合を測る

:::message alert
**目標**: 演算の回数が同じでも、融合で運ぶバイト数を半分にすると、時間がバイト数の比に近い割合で縮むことを実機で確かめる。
:::

:::message
**問い**: `two_step` の `mode="fused"` と `mode="hbm"` を比べるには、運ぶバイト数をそれぞれ数え、下限の比を予想してから実測の比と比べればよい。$n = 64$、$F = 1{,}024$ の FP32 のとき、2 つのモードがそれぞれ運ぶバイト数はいくつで、その比はいくつだろうか。
:::

:::details 答えの一例
タイル 1 枚は $128 \times 1{,}024 \times 4\ \text{B} = 512$ KiB、64 枚で 32 MiB である。融合した場合は入力を読んで出力を書くだけなので 64 MiB を運ぶ。往復させた場合は、入力を読む、中間結果を書く、中間結果を読む、出力を書くの 4 回ぶんで 128 MiB を運ぶ。バイト数の比は 128 ÷ 64 = 2 倍である。帯域から決まる下限の比も 2 倍になるはずなので、実測の比がこれにどれだけ近いかを確かめる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-10a.jsonl` に書く。2 つ目のコマンドで、バイト数から決まる下限と実測を並べる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-10a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-10a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r two_step_fused two_step_hbm 2>/dev/null" | tee /tmp/nkiw-10a.jsonl
```

```bash
python3 - <<'EOF'
import json
BW = 407e9
MiB = 2 ** 20
BYTES = {"two_step_fused": 64 * MiB, "two_step_hbm": 128 * MiB}
print(f"BW = {BW / 1e9:.0f} GB/s")
print(f"{'case':16} {'correct':>7} {'bytes[MiB]':>10} {'bound[us]':>9} {'measured[us]':>13} {'measured/bound':>15}")
for line in open("/tmp/nkiw-10a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    b = BYTES[r["case"]]
    bound = b / BW * 1e6
    t = r["device_us_mean"]
    print(f"{r['case']:16} {str(r['correct']):>7} {b / MiB:10.1f} {bound:9.1f} {t:13.1f} {t / bound:15.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`bytes` が運ぶバイト数、`bound` がそのバイト数を帯域で割った下限、`measured` が起動を含む 20 回の平均、最後の列が実測が下限の何倍かである。

```text
BW = 407 GB/s
case             correct  bytes[MiB]  bound[us]  measured[us]  measured/bound
two_step_fused      True        64.0      164.9         233.0            1.41
two_step_hbm        True       128.0      329.8         409.5            1.24
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`bytes` の比は［ア］倍で、`bound` の比も同じ［イ］倍である。`measured` の比は約［ウ］倍で、`bound` の比より［エ］。`measured/bound` は往復させた場合の方が［オ］。
:::

:::details 答えと解説
［ア］は 2、［イ］は 2、［ウ］は 1.76、［エ］は小さい、［オ］は小さい、である。

バイト数の比も下限の比もちょうど 2 倍だが、実測の比は 1.76 倍で 2 倍より小さい。`measured/bound` は融合した場合が 1.41、往復させた場合が 1.24 で、往復させた場合の方が下限に近い。往復で増えた 64 MiB に対して増えた時間 $409.5 - 233.0 = 176.5$ µs を割ると約 380 GB/s になり、第 3 章 で測った約 407 GB/s に近い。往復で増えた時間は、ほぼ帯域で運ぶ時間だったと読める。ただし、往復させた場合は DMA の命令の数も 2 倍になるので、この比較ではバイト数の効果と命令の数の効果は分かれない。比が 2 倍に届かないのは、VectorE の 128 回の命令のように、融合してもしなくても同じだけかかる時間が両方の場合に含まれるからと考えられるが、その内訳はこの測定では分けていない。
:::

# 結果の考察

この章の本質は、カーネルを融合すると、演算の回数を変えずに HBM との間で運ぶデータの量だけが減ることである。運ぶ量が時間の下限を決めているカーネルでは、融合によって下限がその分だけ下がり、実測の時間もほぼ同じ割合で縮んだ。下限を決めているのが運ぶ量なのか演算の量なのかを先に見分けておくと、融合がどれだけ効くかを測る前に見積もれる。

ワークショップで確かめた比は、演算が 2 つ続くだけの単純な場合の値である。演算の数がもっと多く、間の結果をいくつも HBM に書いては読む書き方なら、融合で消せる往復はもっと多く、時間の縮み方も大きくなる。逆に、往復がもともと少ない場所では、同じだけの縮小は期待できない。融合の効き目は、その書き方が何回分の往復を消すかで決まる。

また、融合で運ぶ量を減らしても、計算そのものにかかる時間が長いカーネルでは、時間の下限はほとんど動かない。この章で融合した 2 つの演算の間の結果は大きく、運ぶ量が時間を決めていた。中間の結果がずっと小さいカーネルでも、同じように融合は効くのだろうか。第 25 章 では、行列積のあとに関数をかける、中間の結果がはるかに小さいカーネルで同じ比較をする。
