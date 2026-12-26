---
title: "TensorE と ScalarE がそれぞれの仕事をする"
---

# はじめに

厨房で、2 人の料理人が別々の料理を作っている。一方は揚げ物、もう一方は和え物で、材料も道具も別である。それぞれが自分の注文票を上から順にこなし、相手の手元を待たない。このとき、2 品がそろうまでの時間は、2 人の時間の合計ではなく、遅い方の時間で決まる。ただし、和え物に揚げ物を載せるなら、和え物の係は揚がるのを待つ。同じ流し台を使うときも、待つことがある。

NeuronCore の TensorE、ScalarE、VectorE、GpSimd も、それぞれ自分の命令の列を持ち、独立に進む。命令の列が注文票に、揚げ物を待つことがデータの依存に、流し台の順番待ちが取り合いに当たる。順番を守る必要がある 2 つの演算の関係を、この章ではデータの依存と呼ぶ。

2 人が同時に働いたときの時間を予想するには、まず 1 人ずつの時間を知る必要がある。この章では、部品ごとの時間の下限の式を演算器が複数ある場合に広げ、TensorE だけの仕事と ScalarE だけの仕事の時間を測る。2 つを同時に動かすのは次の章である。

# 演算器が並んで動く仕組みと式

4 つの演算器は、[4 本の独立した命令の列を並列に、非同期に実行する](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)。演算器の間にデータの依存があるときは、ハードウェアのセマフォで順番をそろえる。NKI の命令はプログラムの順に 1 列に並んで見えるが、コンパイラはそれを演算器ごとの列に振り分け、依存のない命令どうしは相手を待たずに先へ進める。

演算器が同時に動くとき、取り合いが起きることがある。代表的な例を 2 つ挙げる。1 つはデータの置き場で、NeuronCore-v3 では VectorE と ScalarE が [PSUM を同時に読み書きできるのは、同じ bank に重ならないときだけである](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)。もう 1 つは命令の列そのもので、`engine=nisa.engine.scalar` を指定した DMA は ScalarE の命令の列から起動されるので、ScalarE が計算で忙しいとその DMA の起動は後ろに並ぶ。ある演算の結果を別の演算が使うときや、2 つの演算が同じ場所に書くときのように順番を守る必要がある関係を、この章ではデータの依存と呼ぶ。

部品ごとの時間の下限の式を、演算器が複数ある場合に広げる。NeuronCore で時間を使うのは TensorE、ScalarE、VectorE、GpSimd と DMA で、この章ではこの 5 つをまとめて部品と呼ぶ。起動を除いたカーネルの時間 $T$ は、どの部品についても、その部品が忙しい時間 $T_e$ より短くならない。

$$
T \ge \max_{e \in \{\text{TensorE},\, \text{ScalarE},\, \text{VectorE},\, \text{GpSimd},\, \text{DMA}\}} T_e
$$

TensorE、ScalarE、VectorE、GpSimd の $T_e$ は、その演算器の命令の時間の合計である。TensorE の 1 回の行列積は、moving の列数を $N$ とすると $\max(N, 64)$ サイクルと数える。この章では $N = 512$ なので 1 回は 512 サイクルである。DMA は複数のキューが並んで動くので、命令の時間の合計ではなく、第 13 章 のモデルの値を使う。$T_e$ が実際に忙しい時間であれば、この下限は依存や取り合いがあっても成り立つ。下限に等しくなるのは、いちばん長く忙しい部品が待たずに動き続けるときで、止まればその分だけ $T$ は下限より長くなる。

測るカーネルは、TensorE の行列積と ScalarE の relu を、データの依存なしで同じループに 256 回ずつ並べて書かれている。この章ではまず、行列積だけの `mode="mm"` と relu だけの `mode="act"` で、それぞれ単独の仕事の時間を測る。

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
    if mode in ("mm", "both"):
        nisa.tensor_copy(dst=r, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray((P + 1, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[0:1, :], src=r)
    nisa.dma_copy(dst=out[1:P + 1, :], src=y[:, (reps - 1) % 2, :])
    return out
```

[kernels/combine.py の two_engines](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L47-L75)

`st` は $[128, 1]$、`mv` は $[128, 512]$ で、どちらも BF16 の行列積の入力である。`a` は $[128, 512]$ の FP32 で relu をかける入力である。最初に 3 つとも SBUF に運び、ループの間は DMA を出さない。`mode="mm"` では行列積だけ、`mode="act"` では relu だけ、`mode="both"` では両方を出す。行列積は `accumulate=i > 0` で 256 回の結果を同じ PSUM に足し込み、relu は毎回同じ `x` を読んで `y` の 2 つの区画に交互に書く。行列積は `s` と `m` を読んで `ps` に書き、relu は `x` を読んで `y` に書くので、2 つの命令の列の間にデータの依存は無く、セマフォで順番をそろえる必要がない。

`P` は 128 で、SBUF のパーティションの数である。`out` は 1 行目が行列積の結果、残りが relu の結果で、どのモードでも同じ形で書き出し、使わなかった方には `memset` の 0 が残る。

# ワークショップ: TensorE と ScalarE の仕事をそれぞれ測る

:::message alert
**目標**: TensorE だけの仕事と ScalarE だけの仕事の時間を、測る前に予想し、実測と比べる。ここで得た 2 つの時間を、次の章で 2 つを同時に動かすときの基準にする。
:::

:::message
**問い**: `mm` と `act` の時間は、それぞれ何 µs になるだろうか。測る前に、これまでの章で学んだ値を使って予想しよう。2 つの予想は、同じ作り方でできるだろうか。
:::

:::details 答えの一例
`mm` と `act` をそれぞれ測り、測る前に作った予想と比べる。2 つの予想は作り方が違う。TensorE の予想は仕組みから作る。moving の 512 列を 2.4 GHz で 1 サイクルに 1 列流すので、256 回で $256 \times 512 / 2.4\,\text{GHz} \approx 54.6$ µs である。ScalarE の予想は前に測った値から作る。第 21 章 で測った relu 1 回あたり約 0.33 µs を 256 回分にすると $256 \times 0.33 \approx 84.5$ µs である。どちらの予想にも起動の固定費を足してから実測と比べる。別の確かめ方として、`reps` を変えて仕事の量を 2 倍にし、起動を除いた時間も 2 倍になるかを見る方法もある。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 行目は `mm` と `act` を測り `/tmp/nkiw-two-engines-basics.jsonl` に書き、2 行目は起動の固定費として `copy_f512` を測り `/tmp/nkiw-launch.jsonl` に書く。2 つ目のコマンドは、この 2 つの結果を読み、予想の値を計算して実測と並べる。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r two_engines_mm two_engines_act 2>/dev/null" | tee /tmp/nkiw-two-engines-basics.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
STARTUP = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
REPS = 256
CLOCK = 2.4e9
COLS = 512
SCALAR_RATE = 0.33
tensor_time = REPS * COLS / CLOCK * 1e6
scalar_time = REPS * SCALAR_RATE
MODEL = {
    "two_engines_mm": tensor_time,
    "two_engines_act": scalar_time,
}
print(f"{'case':20} {'correct':>7} {'model[us]':>9} {'est[us]':>9} {'measured[us]':>12} {'measured/est':>14}")
for line in open("/tmp/nkiw-two-engines-basics.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    model = MODEL[r["case"]]
    bound = STARTUP + model
    t = r["device_us_mean"]
    print(f"{r['case']:20} {str(r['correct']):>7} {model:9.1f} {bound:9.1f} {t:12.1f} {t / bound:14.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`model` は仕事の時間の予想、`est` はそれに起動の固定費を足した見積もり、`measured` はデバイスの時計で 20 回測った平均、最後の列は実測が `est` の何倍かを表す。

```text
case                 correct model[us] est[us] measured[us] measured/est
two_engines_mm          True      54.6    69.0         72.6           1.05
two_engines_act         True      84.5    98.9        100.3           1.01
```

`est` は下限ではなく見積もりである。固定費は別のカーネルで測った値なので、実測が `est` を下回ることもありうる。`est` と実測の両方に固定費が入るので最後の列の比は 1 に近く見えやすい。

:::message
**穴埋め問題**: 結果の表を読んで計算し、空欄を埋めよう。

`est` から `model` を引くと、起動の固定費は約［ア］µs と分かる。実測からこの固定費を引くと、`mm` の仕事の時間は約［イ］µs で、`model` の約［ウ］倍である。同じ計算をすると、`act` は約［エ］倍である。予想のうち、クロックと列数だけから作ったのは［オ］の方である。この 2 行だけでは、2 つの演算器を同時に動かしたときに互いを遅らせるかどうかは［カ］。
:::

:::details 答えと解説
［ア］は 14.4、［イ］は 58.2、［ウ］は約 1.07、［エ］は約 1.02、［オ］は `mm`、［カ］は分からない、である。

`mm` は $72.6 - 14.4 = 58.2$ µs で $58.2 / 54.6 \approx 1.07$、`act` は $100.3 - 14.4 = 85.9$ µs で $85.9 / 84.5 \approx 1.02$ となる。固定費を引くと `mm` のずれは表の比 1.05 より大きく見えるが、予想は仕事の時間をおおむね言い当てている。［カ］が分からないのは、どちらの測定でもループの間に計算しているのが片方の演算器だけだからで、互いに遅らせるかどうかは 2 つを同時に動かして初めて分かる。
:::

# 結果の考察

この章の本質は、複数の演算器が動くカーネルの時間を考える前に、演算器ごとの仕事の時間を別々に知っておくことである。全体の時間は、いちばん長く忙しい部品の時間より短くならない。どの部品がどれだけ忙しいかが分かれば、全体がどこまで速くなりうるかも分かる。

ワークショップでは、TensorE だけの仕事と ScalarE だけの仕事を測り、どちらも予想に近い時間になった。仕組みから計算できる部品もあれば、一度測った値を使う部品もあるが、どちらも仕事の量から時間を見積もれる。

まだ確かめていないことが 1 つある。2 つの演算器を同時に動かしても、それぞれの時間が単独のときと変わらないかどうかである。変わらず仕事がうまく重なれば、全体の時間は合計ではなく長い方に近づくはずである。第 30 章 では、2 つの仕事を同じループに並べ、この予想を確かめる。
