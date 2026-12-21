---
title: "TensorE と ScalarE がそれぞれの仕事をする"
---

# はじめに

厨房に、互いに関係のない 2 品を仕上げる 2 人の料理人がいるとする。一方が揚げ物を作り、もう一方が和え物を作る。2 人は材料も道具も別で、片方の手元を待たない。揚げ物の係がどれだけ時間を使うかは、和え物の係が何をしていようと変わらない。

NeuronCore にも、これと同じ関係が成り立つ場面がある。TensorE、ScalarE、VectorE、GpSimd は、それぞれ自分の命令の列を持ち、独立に動く。ある演算の結果を別の演算が使う関係を、この章ではデータの依存と呼ぶ。依存のない 2 つの演算を別々の演算器に任せれば、それぞれの演算器がかかる時間は、自分が受け持った仕事の量だけで決まり、もう一方の演算器の仕事とは関係がない。この章の目的は、このことを TensorE と ScalarE のそれぞれ単独の仕事で実際に測って確かめ、部品ごとの時間の下限の式を、演算器が複数ある場合に広げることである。

結論を先に書く。1 つの物理コアで測った時間は、カーネルを 1 回実行するたびにかかる約 16 µs の起動の時間を含めて、TensorE だけの仕事が 74.3 µs、ScalarE だけの仕事が 102.0 µs だった。どちらも、クロックから計算した予想の近くに収まった。次の章では、この 2 つの仕事を同じループに並べたとき、全体の時間がどちらの仕事の時間に近づくかを確かめる。

# 演算器が並んで動く仕組みと式

4 つの演算器は、[4 本の独立した命令の列を並列に、非同期に実行する](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)。演算器の間にデータの依存があるときは、ハードウェアのセマフォで順番をそろえる。セマフォは、ある命令が終わったことを、それを待つ別の演算器に知らせるカウンタである。NKI の命令はプログラムの順に 1 列に並んで見えるが、コンパイラはそれを演算器ごとの列に振り分け、依存のない命令どうしは別の演算器で同時に進められる。

演算器が同時に動くとき、取り合うものが 2 つある。1 つはデータの置き場である。NeuronCore-v3 では、VectorE と ScalarE が [PSUM を同時に読み書きできるのは、同じ bank に重ならないときだけである](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)。もう 1 つは命令の列そのものである。`engine=nisa.engine.scalar` を指定した DMA は、ScalarE の命令の列から起動されるので、ScalarE が計算で忙しいとその DMA の起動は計算の後ろに並ぶ。

部品ごとの時間の下限の式を、演算器が複数ある場合に広げる。NeuronCore で時間を使うのは、4 つの演算器と DMA である。4 つの演算器は TensorE、ScalarE、VectorE、GpSimd である。この章では、この 5 つをまとめて部品と呼ぶ。1 つの演算器は自分の命令を順に実行するので、起動を除いたカーネルの時間 $T$ は、どの部品についても、その部品がこのカーネルで忙しい時間 $T_e$ より短くならない。

$$
T \ge \max_{e \in \{\text{TensorE},\, \text{ScalarE},\, \text{VectorE},\, \text{GpSimd},\, \text{DMA}\}} T_e
$$

TensorE、ScalarE、VectorE、GpSimd の $T_e$ は、その演算器の命令の時間の合計である。TensorE なら、moving の列数 $N$ に対する $\max(N, 64)$ サイクルの和を使う。DMA は複数のキューが並んで動くので、命令の時間の合計ではなく、第 12 章 のモデルの値を使う。この下限は、部品どうしに依存や取り合いがあっても成り立つ。時間が下限に等しくなるのは、いちばん長い部品が動いている間に、ほかの部品の仕事がすべて重なって終わるときである。

測るカーネルは、TensorE の行列積と ScalarE の relu を、データの依存がないまま同じループに 256 回ずつ並べられるように書かれている。この章ではまず、行列積だけを出す `mode="mm"` と、relu だけを出す `mode="act"` の 2 つのモードで、それぞれの演算器単独の仕事の時間を測る。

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

`st` は $[128, 1]$、`mv` は $[128, 512]$ で、どちらも BF16 の行列積の入力である。`a` は $[128, 512]$ の FP32 で、relu をかける入力である。最初に 3 つとも SBUF に運び、ループの間は DMA を出さない。`mode="mm"` では行列積だけ、`mode="act"` では relu だけ、`mode="both"` では両方を出す。行列積は `accumulate=i > 0` で 256 回の結果を同じ PSUM に足し込み、relu は毎回同じ `x` を読んで `y` の 2 つの区画に交互に書く。ループの中の行列積と relu の間には、データの依存が 1 つもない。行列積は `s` と `m` を読んで `ps` に書き、relu は `x` を読んで `y` に書くので、2 つの命令の列はループの間セマフォで順番をそろえる必要がない。

# ワークショップ: TensorE と ScalarE の仕事をそれぞれ測る

:::message alert
**目標**: TensorE だけの仕事の時間と ScalarE だけの仕事の時間が、それぞれクロックから計算したモデルの値に近いことを実機で確かめる。
:::

:::message
**問い**: TensorE と ScalarE のそれぞれ単独の仕事の時間を確かめるには、`two_engines` のどのモードを測り、何と比べればよいだろうか。
:::

:::details 答えの一例
`mm` と `act` の 2 つのモードをそれぞれ測り、測る前にクロックから予想を作る。TensorE は moving の 512 列を 2.4 GHz で 1 サイクルに 1 列流すので、256 回で $256 \times 512 / 2.4\,\text{GHz} \approx 54.6$ µs である。ScalarE は 第 19 章 で測った $[128, 512]$ の relu 1 回あたり約 0.33 µs を使うと、256 回で $256 \times 0.33 \approx 84.5$ µs である。どちらの予想にも起動の約 16 µs を足したものを、それぞれの実測と比べる。別の確かめ方として、`reps` を変えて仕事の量を 2 倍にし、起動を除いた時間も 2 倍になるかを見る方法もある。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで `mm` と `act` の 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-two-engines-basics.jsonl` に書く。2 つ目のコマンドで、その JSON から予想の値を計算し、実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-two-engines-basics && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-two-engines-basics:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r two_engines_mm two_engines_act 2>/dev/null" | tee /tmp/nkiw-two-engines-basics.jsonl
```

```bash
python3 - <<'EOF'
import json
STARTUP = 16.0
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
print(f"{'case':20} {'correct':>7} {'model[us]':>9} {'bound[us]':>9} {'measured[us]':>12} {'measured/bound':>14}")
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

コマンドの結果の一例を示す。`model` はクロックから計算した仕事の時間の予想、`bound` はそれに起動の約 16 µs を足した見積もり、`measured` はデバイスの時計で 20 回測った平均、最後の列は実測が `bound` の何倍かを表す。

```text
case                 correct model[us] bound[us] measured[us] measured/bound
two_engines_mm          True      54.6      70.6         74.3           1.05
two_engines_act         True      84.5     100.5        102.0           1.02
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

TensorE だけの仕事 `mm` の実測は約［ア］µs で、クロックから計算した見積もり約 70.6 µs の約［イ］倍である。ScalarE だけの仕事 `act` の実測は約 102.0 µs で、見積もり約［ウ］µs の約［エ］倍である。どちらも見積もりとの比が 1 に近いことから、それぞれの演算器単独の仕事の時間は、［オ］から計算した単純な式でおおむね説明できることが分かる。
:::

:::details 答えと解説
［ア］は 74.3、［イ］は約 1.05、［ウ］は約 100.5、［エ］は約 1.02、［オ］はクロックの周波数と命令の回数である。

`mm` の実測 74.3 µs は見積もり 70.6 µs より約 5% 長く、`act` の実測 102.0 µs は見積もり 100.5 µs より約 2% 長い。どちらの差も 1 割に満たない。TensorE の仕事は moving の列数とクロックの周波数から、ScalarE の仕事は 1 回あたりの時間と繰り返しの回数から、それぞれ単独で計算でき、実測はその計算値の近くに収まった。この章で確かめたのは、ほかの演算器が何をしていてもいなくても、ある演算器自身の仕事にかかる時間は変わらないということである。次の章では、この 2 つの仕事を同じループに並べたとき、全体の時間が 2 つの仕事の合計になるのか、それとも別の値に近づくのかを確かめる。
:::

# 結果の考察

この章の本質は、互いに依存のない演算を受け持つ演算器は、それぞれ自分の仕事の量だけで自分の時間が決まり、ほかの演算器の仕事には左右されないことである。ワークショップでは、行列積だけを担当する TensorE の時間と、relu だけを担当する ScalarE の時間を別々に測り、どちらも、命令の回数とクロックの周波数から計算した単純な予想に近いことを確かめた。

この結果は、2 つの演算器を同じカーネルの同じループの中に並べて動かしたときに、何が起こるかを考える土台になる。それぞれの演算器が自分の仕事の分だけ時間を使うという性質が保たれるなら、2 つを並べて動かしたときの全体の時間は、2 つの時間を単純に足し合わせたものにはならないはずである。

次の章では、実際にこの 2 つの仕事を同じループに並べて測り、全体の時間が 2 つの仕事の合計に近づくのか、それとも別の値に近づくのかを確かめる。第 27 章
