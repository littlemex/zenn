---
title: "カーネル融合でバイト数を減らす"
---

# はじめに

100 人分の料理を作るとする。全員分の野菜を切って倉庫の冷蔵庫に預け、あとで全部取り出して炒めると、倉庫との往復が余分にかかる。1 皿分を切ったら、そのまま同じ調理台で炒めて仕上げれば、この往復は要らない。調理台に 100 人分を並べる広さが無くても、1 皿ずつ仕上げれば場所は足りる。NeuronCore では、倉庫が HBM、調理台が SBUF や PSUM に当たる。続けて行う演算を 1 つのカーネルにまとめ、間の結果を HBM に戻さずに次の演算へ渡すことを、カーネル融合と呼ぶ。英語では kernel fusion である。

この章の目的は、融合が運ぶバイト数をどれだけ減らすかを数えられるようになることである。式を立てたあと、2 ステップの要素ごとの演算を融合した場合と HBM を往復させた場合で測り、バイト数の比と実測の比を比べる。

# バイト数で数える

演算を別々のカーネルで実行すると、各カーネルは「HBM から SBUF に読む、計算する、HBM に書き戻す」を繰り返す。演算が 3 つ順につながっている場合で数える。演算 1 の結果は HBM に書かれ、演算 2 のカーネルがそれを読む。演算 2 の結果も同じように HBM を往復する。3 つの演算の間には 2 つの中間の結果があり、それぞれが 1 回書かれて 1 回読まれる。演算 3 の結果は最後の出力なので、融合しても書き出す必要がある。

3 つを 1 つのカーネルにまとめると、入力を 1 回読んだあとは、中間の結果をチップの上の SBUF か PSUM に置いたまま次の演算に渡せる。HBM に書くのは最後の出力だけになる。入力のバイト数を $B_{\text{in}}$、出力を $B_{\text{out}}$、中間の結果の合計を $B_{\text{mid}}$ とすると、HBM との間で運ぶバイト数は次のように変わる。

$$
B_{\text{分けた場合}} = B_{\text{in}} + 2B_{\text{mid}} + B_{\text{out}}, \qquad B_{\text{融合}} = B_{\text{in}} + B_{\text{out}}
$$

中間の結果は書いて読むので 2 倍になっている。この式が成り立つのは、中間の結果を使うのが次の演算だけで、必要な分が SBUF か PSUM に収まる場合である。中間の結果の全体が収まる必要はなく、要素ごとの演算ならタイル 1 枚の結果があれば次の演算をそのタイルについて進められるので、場所を使い回せば SBUF より大きい配列でも融合できる。HBM の帯域から決まる時間の下限は運ぶバイト数に比例するので、融合でこの下限が縮む割合は 2 つの式の比になる。実測の時間がこの比のとおりに縮むのは、カーネルの時間が帯域で決まっている場合である。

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

入力の `a` は $[n, 128, F]$ の FP32 で、`a[i]` が $[128, F]$ のタイル 1 枚である。測定では $n = 64$、$F = 1{,}024$ で、全体は 32 MiB、タイル 1 枚は 512 KiB になる。`t` は SBUF の上の 4 区画のリングで、大きさは 512 KiB × 4 = 2 MiB である。中間の結果は全体で 32 MiB あり、28 MiB の SBUF には入りきらないが、第 13 章 の `stream` と同じように区画を使い回すので 2 MiB で足りる。DMA は Sync と ScalarE の 2 本のキューから交互に起動する。`tensor_scalar` は、テンソルの全要素に 1 つの数を掛けたり足したりする命令で、ここでは VectorE で実行する。

`mode="fused"` では、タイルを 1 枚読むごとに、2 倍する命令と 1 を足す命令を続けて SBUF の上で実行し、結果を 1 回書く。各タイルは読み 1 回、書き 1 回である。`mode="hbm"` では、まず全部のタイルについて 2 倍した結果を HBM の `scratch` に書き、次に `scratch` を全部読み直して 1 を足し、`out` に書く。計算は同じで、HBM との転送が読み 2 回、書き 2 回に増える。VectorE の命令の数はどちらの場合も 128 回で同じで、DMA の命令の数は 128 回から 256 回に増える。2 つのループは、2 つの演算を別々のカーネルにしたときの転送を、1 つのカーネルの中で再現したものである。起動は 1 回のままなので、実際に 2 つのカーネルに分けた場合の 2 回目の起動は、この比較に入っていない。

# ワークショップ: 融合した場合と往復させた場合を測る

:::message alert
**目標**: 融合で減る時間をバイト数から予想し、実測の差と比べる。さらに、実測の比が下限の比と一致しない理由を説明できるようになる。
:::

:::message
**問い**: $n = 64$、$F = 1{,}024$ の FP32 で、`mode="hbm"` は `mode="fused"` より何 MiB 多く運ぶだろうか。帯域を 407 GB/s とすると、時間は何 µs 増えるだろうか。また、起動のようにバイト数に関係しない時間が両方に同じだけ含まれるとき、実測の比は 2 倍より大きくなるだろうか、小さくなるだろうか。
:::

:::details 答えの一例
タイル 1 枚は $128 \times 1{,}024 \times 4\ \text{B} = 512$ KiB、64 枚で 32 MiB である。融合した場合は読みと書きで 64 MiB、往復させた場合は読み 2 回と書き 2 回で 128 MiB を運ぶ。差は 64 MiB なので、増える時間は $64 \times 2^{20} \div (407 \times 10^9) \approx 165$ µs と予想できる。

両方に共通する時間を $T_0$、64 MiB を運ぶ時間を $x$ と書くと、実測の比は $(T_0 + 2x) \div (T_0 + x)$ になる。$T_0$ が 0 なら 2 倍で、$T_0$ が大きいほど 1 倍に近づくので、実測の比は 2 倍より小さくなるはずである。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドで 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-10a.jsonl` に書く。2 つ目のコマンドで、バイト数から決まる下限と実測を並べる。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r two_step_fused two_step_hbm 2>/dev/null" | tee /tmp/nkiw-10a.jsonl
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

コマンドの結果の一例を示す。`correct` は計算結果が正しい値と一致したかで、`True` でなければ時間を比べる意味が無い。`bytes` が運ぶバイト数、`bound` がそのバイト数を帯域で割った下限、`measured` が起動を含む 20 回の平均、最後の列が実測が下限の何倍かである。

```text
BW = 407 GB/s
case             correct  bytes[MiB]  bound[us]  measured[us]  measured/bound
two_step_fused      True        64.0      164.9         234.4            1.42
two_step_hbm        True       128.0      329.8         408.3            1.24
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

往復させると、`measured` は約［ア］µs 増えた。`bound` の増加は約［イ］µs なので、実測の増加の方が少し［ウ］。増えた 64 MiB を［ア］µs で割ると、約［エ］GB/s になる。`measured` の比は約［オ］倍で、`bound` の比の 2 倍より［カ］。
:::

:::details 答えと解説
［ア］は 173.9、［イ］は 164.9、［ウ］は大きい、［エ］は 386、［オ］は 1.74、［カ］は小さい、である。

増えた時間は、バイト数からの予想より約 5% 長いだけだった。約 386 GB/s という帯域も、第 6 章 で測った約 407 GB/s に近い。往復で増えた時間の大部分は、データを運ぶ時間で説明できる。ただし、DMA の命令の数も 2 倍になっているので、バイト数の効果と命令の数の効果は、この比較では分けられない。

比が 2 倍に届かない理由の 1 つは、起動の時間である。約 15 µs の起動はどちらの場合にも 1 回ずつ入るが、これを両方から引いても比は約 1.79 倍で、まだ 2 倍に届かない。残りの候補は、最初のタイルが届くまでの待ちや、VectorE の計算のうち DMA と重ならなかった部分である。VectorE は別のタイルの DMA と並行して動けるので、計算の時間がそのまま全体に足されるとは限らない。どれがどれだけ効いたかは、この測定だけでは分からない。
:::

# 結果の考察

カーネル融合は、計算を減らす工夫ではなく、中間の結果を HBM に書いて読み直す往復を消す工夫である。ワークショップでは、同じ計算のまま往復を消すと時間が大きく縮み、縮んだ時間の大部分は、運ばずに済んだバイト数で説明できた。

一方、運ぶ量が半分になっても、時間は半分にはならなかった。カーネルの時間には、起動のように、運ぶ量を減らしても残る部分があるからである。バイト数の比は、時間がどこまで縮みうるかの目安であり、縮み方そのものではない。

融合が効くかどうかは、運ぶ時間と計算の時間のどちらが長いかで見分ける。運ぶ時間の方が長ければ、往復を消した分だけ下限が下がる。ただし、下がるのは計算の時間に並ぶところまでであり、初めから計算の時間の方が長ければ、往復を消しても下限は動かない。

では、中間の結果が小さく、運ぶ時間がもともと短いカーネルでは、融合する意味は無いのだろうか。第 25 章 では、行列積のあとに関数をかけるカーネルで同じ比較をし、バイト数だけでは見えない効果があるかを確かめる。
