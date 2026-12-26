---
title: "要素ごとの演算は 128 本の partition を使い切れているかで決まる"
---

# はじめに

128 台の料金所が並んだ高速道路の入口を考える。1 台だけを開けると、車は 1 列に並んで順番を待つ。残りの 127 台も開ければ、同じ台数の車を 128 列に分けて同時に通せる。ただし、料金所をすべて開けても、そこへ車を運んでくる道路が混んでいれば、それ以上は速くならない。

要素ごとの演算もこれと同じである。料金所が partition、車が要素、道路が DMA にあたる。この章では、使う partition の本数を変えると時間がどう変わるか、そして、いつ道路の側が時間を決めるようになるかを確かめる。

# 要素ごとの演算はレイアウトで時間が変わる

行列積の命令は、縮約する次元を partition に置くよう求める。要素ごとの演算にはこの決まりが無く、すべての入力で置き方を揃えれば、どの次元を partition に置いてもよい。しかしエンジンは 128 本の partition を並列に処理するので、partition を何本使うかで時間が変わる。例として、2 つの入力をそれぞれの重みで混ぜる $a \cdot x + b \cdot h$ を要素ごとに計算する [`elementwise_gate`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L50-L69) を使う。

```python
def elementwise_gate(x, h, a, b):
    R, F = x.shape
    t = {}
    for n, v in (("x", x), ("h", h), ("a", a), ("b", b)):
        t[n] = nl.ndarray((R, F), dtype=v.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=t[n], src=v)
    ax = nl.ndarray((R, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=ax, data1=t["a"], data2=t["x"], op=nl.multiply, engine=nisa.engine.vector)
    bh = nl.ndarray((R, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=bh, data1=t["b"], data2=t["h"], op=nl.multiply, engine=nisa.engine.vector)
    y = nl.ndarray((R, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=y, data1=ax, data2=bh, op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((R, F), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y)
    return out
```

4 つの入力を SBUF に読み込み、VectorE の `tensor_tensor` で掛け算を 2 回、足し算を 1 回して HBM に書き戻す。SBUF に置いたテンソルは、先頭の次元が partition に対応する。入力の形 $[R, F]$ なら、$R$ 本の partition が $F$ 個ずつ要素を持つ。$R$ 本は同時に進むので、VectorE の時間を決めるのは全体の $R \times F$ 個ではなく、1 本あたりの $F$ 個である。

この違いは、LLM が 1 トークンずつ文を生成する decode で問題になる。1 トークンが 8192 個の数で表されるとき、その方向をチャネルと呼ぶ。トークンを partition に置くと形は $[1, 8192]$ になり、128 本のうち 1 本しか使わない。チャネルを partition に置くと、形は $[128, 64]$ になる。[同じリポジトリの nki-roofline のカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md)でも、同じ隠れ次元の演算をどちらに置くかで比べており、使う本数が少ないほど時間が長いという向きは、このあとのワークショップで測る結果と合う。

# 置き方を変えることと、読み方を変えること

この章で変えるのは、テンソルのどの次元を partition に置くかである。NKI には、要素を読む順番と間隔を細かく指定する access pattern という書き方もある。これは、ふつうのスライスでは書きにくい読み方を表すための道具で、使うだけで速くなるものではない。読み方を工夫しても、使う partition が 1 本のままなら、VectorE の時間は縮まない。

# ワークショップ: 3 つのレイアウトで同じ a・x + b・h を測る

:::message alert
**目標**: 要素の数が同じでも、使う partition の本数で時間が変わることを実機で確かめる。さらに、本数を増やすと、時間を決める側が VectorE から DMA に替わることを確かめる。
:::

:::message
**問い**: 入力 $x, h, a, b$ と出力は、どれも 1 要素 4 バイトの float32 である。VectorE は 0.96 GHz で動き、1 サイクルに partition あたり 1 要素を処理するとする。DMA は 407 GB/s で運ぶとする。$[1, 8192]$、$[128, 64]$、$[128, 8192]$ のそれぞれについて、掛け算 2 回と足し算 1 回にかかる VectorE の時間、4 つの入力と 1 つの出力を運ぶ DMA の時間、そして時間を決めるのは VectorE と DMA のどちらかを答えよう。
:::

:::details 答えの一例
1 本の partition が並べる要素の数を $F$ とすると、VectorE は掛け算 2 回と足し算 1 回で $3F \div (0.96 \times 10^9)$ 秒かかる。$[1, 8192]$ と $[128, 8192]$ はどちらも 1 本の partition が 8192 個を並べるので、このモデルでは同じ約 25.6 µs になる。$[128, 64]$ は 1 本あたり 64 個なので約 0.2 µs である。

DMA が運ぶ量は、配列 5 つに 4 バイトを掛けた $5 \times R \times F \times 4$ バイトである。$[128, 8192]$ では 20,971,520 バイト、つまり 20 MiB になり、407 GB/s で割ると約 51.5 µs である。$[1, 8192]$ と $[128, 64]$ はどちらも合わせて 160 KiB で、DMA の時間は 1 µs に満たない。

`vec` は $F$ に比例し、`dma` は $R \times F$ に比例するので、2 つの比を取ると $F$ が消え、$\text{vec} / \text{dma} \approx 64 / R$ となる。使う partition が約 64 本より少なければ VectorE が、多ければ DMA が長い。要素の数を増やしても両方が同じ割合で伸びるだけなので、どちらが長いかは変わらない。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目の枠は 2 行で、3 つのケースと起動の固定費の目安 `copy_f512` をそれぞれ JSON に書く。2 つ目の枠は、その 2 つを読み、VectorE と DMA の見積もりと実測を並べる。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r gate_1x8192 gate_128x64 gate_128x8192 2>/dev/null" | tee /tmp/nkiw-15c.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
FIXED = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
VFREQ = 0.96e9
BW = 407e9
SHAPE = {
    "gate_1x8192": (1, 8192),
    "gate_128x64": (128, 64),
    "gate_128x8192": (128, 8192),
}
print(f"{'case':16} {'correct':>7} {'vec[us]':>8} {'dma[us]':>8} {'bound_by':>9} {'sum[us]':>8} {'measured[us]':>13} {'after_fixed[us]':>16} {'after_fixed/sum':>15}")
for line in open("/tmp/nkiw-15c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    R, F = SHAPE[r["case"]]
    vec = 3 * F / VFREQ * 1e6
    dma = 5 * R * F * 4 / BW * 1e6
    bound_by = "VectorE" if vec >= dma else "DMA"
    s = vec + dma
    t = r["device_us_mean"]
    after_fixed = t - FIXED
    print(f"{r['case']:16} {str(r['correct']):>7} {vec:8.2f} {dma:8.2f} {bound_by:>9} {s:8.2f} {t:13.1f} {after_fixed:16.2f} {after_fixed / s:15.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`vec` が VectorE のモデル、`dma` が 407 GB/s で運び続けられたと仮定した DMA の時間、`bound_by` がどちらが大きいか、`sum` がその 2 つを重ならないと仮定して足した値、`after_fixed` が実測から固定の時間を引いた値である。

```text
case             correct   vec[us]  dma[us]  bound_by  sum[us]  measured[us]  after_fixed[us]  after_fixed/sum
gate_1x8192          True     25.60     0.40   VectorE    26.00          42.8            28.38             1.09
gate_128x64          True      0.20     0.40       DMA     0.60          15.5             1.10             1.83
gate_128x8192        True     25.60    51.53       DMA    77.13          79.9            65.46             0.85
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

1. $[1, 8192]$ から $[128, 64]$ に変えると、要素の数は同じまま、`vec` は［ア］分の 1 になる。一方、`dma` は［イ］。そのため `bound_by` は VectorE から［ウ］に替わる。
2. $[1, 8192]$ から $[128, 8192]$ に変えると、要素の数は 128 倍になるのに、`after_fixed` は約［エ］倍にしかならない。`vec` が変わらないのは、［オ］あたりの要素の数が同じだからである。
3. $[128, 8192]$ の `after_fixed` は、`dma` だけの値より［カ］く、`sum` より［キ］い。このことから、転送と計算は［ク］と考えられる。
:::

:::details 答えと解説
［ア］は 128、［イ］は変わらない、［ウ］は DMA、［エ］は 2.3、［オ］は partition、［カ］は大き、［キ］は小さ、［ク］は一部が重なって進んでいる、である。

![同じ a・x + b・h を 3 つのレイアウトで測った実測。[1, 8192] は 1 本の partition だけを使い 42.8 µs、[128, 64] は 128 本すべてを使い 15.5 µs、[128, 8192] は 128 本すべてを長く使い 79.9 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/layout-elementwise-ja.png)
*図 40-1: 同じ a・x + b・h を 3 つのレイアウトで*

$[1, 8192]$ は 1 本の partition だけを使うレイアウトで、VectorE が 1 サイクルに処理できる 128 要素のうち 1 要素しか使っていない。$[128, 64]$ は 128 本すべてを使うので、同じ要素数でも VectorE のモデルは約 128 分の 1 まで縮む。`after_fixed` と `sum` の差は、$[1, 8192]$ で 2.4 µs、$[128, 64]$ で 0.5 µs である。$[128, 64]$ の比が 1.83 と大きく見えるのは、もとの `sum` が 0.60 µs と小さいからである。差の原因には、命令や転送を始めるたびにかかる時間など、モデルに入れていないものが考えられる。

$[128, 8192]$ の 65.46 µs は、転送と計算が完全に重なった場合の 51.53 µs と、まったく重ならない場合の 77.13 µs の間にある。`vec` が同じ $[1, 8192]$ はほぼ見積もりどおりの時間だったので、VectorE の見積もりが大きすぎるとは考えにくい。転送と計算の一部が重なって進んだと考えるのが自然である。どの転送とどの計算が重なったかは、プロファイラで見ないと分からない。
:::

# 結果の考察

要素ごとの演算では、どの次元を partition に置いても答えは変わらないが、時間は大きく変わる。1 本の partition に要素を集めると、残りの 127 本は何もせずに待つ。同じ要素を 128 本に配れば、計算の時間は大きく縮む。

ただし、縮むのは計算の時間だけである。運ぶデータの量は置き方を変えても同じなので、本数を増やしていくと、やがて転送のほうが長くなる。そこから先は、partition の使い方を工夫しても速くならない。遅い演算を見つけたら、まず partition を使い切れているかを確かめ、使い切れていれば次に転送を疑う。この順番が、この章で持ち帰ってほしいことである。

最も大きな形では、転送と計算を別々に足した見積もりより、実測のほうが短かった。2 つの仕事の一部が、同時に進んでいたと考えられる。では、意図して重ねれば、もっと短くできるだろうか。第 41 章 では、置き方はそのままにして、読み込みと計算を時間の上でどう並べるかを扱う。
