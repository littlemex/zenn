---
title: "要素ごとの演算は 128 本の partition を使い切れているかで決まる"
---

# はじめに

128 台の料金所が並んだ高速道路の入口を考える。車の台数が同じでも、1 台の料金所だけを開けて残り 127 台を閉じていれば、車は 1 列に並んで進むしかない。127 台をすべて開ければ、同じ台数の車が同時にさばける。行列積では、縮約と集計という 2 つの向きの選び方が問題になった。要素ごとの演算では、向きよりも、128 本の partition のうち何本を実際に使っているかが、そのまま時間に表れる。

# 要素ごとの演算はレイアウトで時間が変わる

行列積と違い、要素ごとの演算には縮約がないので、どの次元を partition に置いても答えは同じになる。しかしエンジンは 128 本の partition を並列に処理するので、partition を何本使うかで時間が変わる。例として、2 つの入力をそれぞれの重みで混ぜる $a \cdot x + b \cdot h$ を要素ごとに計算する [`elementwise_gate`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L50-L69) を使う。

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

4 つの入力を SBUF に読み込み、VectorE の `tensor_tensor` で掛け算を 2 回、足し算を 1 回して HBM に書き戻す。入力の形 $[R, F]$ の $R$ が partition の数になる。

同じ現象は、LLM の 1 トークンの decode でも起きる。隠れ次元の要素が並ぶ方向をチャネルと呼ぶと、1 トークンでトークンを partition に置くと 128 本のうち 1 本しか使わない。同じリポジトリの nki-roofline のカーネルでは、隠れ次元 8192 の要素ごとの演算が、[トークンを partition に置くと 1 トークンでも 453.8 µs かかり、チャネルを partition に置くと 13.9 µs で済んだ](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md)。要素ごとの演算では、トークンが少ない形のときにチャネルの次元を partition に置く。

# access pattern は表現のための API

NumPy 風のスライスでは書けない読み方を表すのが access pattern である。access pattern は、テンソルの要素を 1 次元に並べたアドレスの上で、どの順に、どの間隔で要素を読むかを入れ子のループとして書く。access pattern は、時間を縮めるための API ではなく、表現のための API である。正しく書けても時間が縮むとは限らない。第 13 章 で確かめたとおり、1 回に運ぶ連続した塊が小さくなると転送の時間は伸びる。間隔を空けた読み方そのものの時間が必ず伸びるわけではなく、128 本の partition に 512 列ずつの連続したタイルで読んでも、partition ごとに離れた位置から読んでも、差は 1 µs に満たなかった。連続した読み方ならふつうのスライスで足りるので、間隔を空けた読み方や型を変えた読み直しのように、スライスで書けない読み方が要るときに access pattern を使う。

# ワークショップ: 3 つのレイアウトで同じ a・x + b・h を測る

:::message alert
**目標**: 要素の数が同じでも partition の使い方で時間が変わること、要素の数が増えると今度は DMA が効いてくることの両方を実機で確かめる。
:::

:::message
**問い**: $[1, 8192]$ と $[128, 64]$ は要素の数が同じ 8,192 個である。VectorE が 1 サイクルに partition あたり 1 要素を処理するというモデルで、この 2 つと、要素の数が 128 倍の $[128, 8192]$ の時間をそれぞれ予測すると何 µs になるだろうか。
:::

:::details 答えの一例
VectorE は [0.96 GHz で動く](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)ので、1 本の partition が並べる要素の数を $n$ とすると、掛け算 2 回と足し算 1 回で $3n \div (0.96 \times 10^9)$ 秒かかる。$[1, 8192]$ と $[128, 8192]$ はどちらも 1 本の partition が 8192 個を並べるので、このモデルでは同じ約 25.6 µs になる。$[128, 64]$ は 1 本あたり 64 個なので約 0.2 µs である。

ただし 4 つの入力と 1 つの出力を読み書きする DMA の時間も別にある。$[128, 8192]$ は合わせて 20 MiB あり、1 つの物理コアの DMA の実測である 407 GB/s を上限に置くと転送は少なくとも約 52 µs かかる。$[1, 8192]$ と $[128, 64]$ はどちらも合わせて 160 KiB で、DMA の下限は 1 µs に満たない。読み込みと計算がまったく重ならないと仮定すると、時間は固定の約 16 µs に VectorE の時間と DMA の時間を足した値に近づくはずである。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 3 つのケースを実行し、結果の JSON を `/tmp/nkiw-15c.jsonl` に書く。2 つ目のコマンドで、その JSON から VectorE と DMA のそれぞれの見積もりと実測を並べる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-15c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-15c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r gate_1x8192 gate_128x64 gate_128x8192 2>/dev/null" | tee /tmp/nkiw-15c.jsonl
```

```bash
python3 - <<'EOF'
import json
FIXED = 16.0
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

コマンドの結果の一例を示す。`vec` が VectorE のモデル、`dma` が DMA の下限、`bound_by` がどちらが大きいか、`sum` がその 2 つを重ならないと仮定して足した値、`after_fixed` が実測から固定の 16 µs を引いた値である。

```text
case             correct   vec[us]  dma[us]  bound_by  sum[us]  measured[us]  after_fixed[us]  after_fixed/sum
gate_1x8192          True     25.60     0.40   VectorE    26.00          44.1            28.10             1.08
gate_128x64          True      0.20     0.40       DMA     0.60          17.2             1.20             1.99
gate_128x8192        True     25.60    51.53       DMA    77.13          81.2            65.20             0.85
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$[1, 8192]$ と $[128, 8192]$ は、どちらも VectorE のモデルが同じ約［ア］µs になる。partition あたりの要素の数が同じだからである。$[128, 8192]$ だけ `bound_by` が［イ］になるのは、4 つの入力と 1 つの出力を合わせた転送が［ウ］MiB あり、DMA の下限が VectorE のモデルより長くなるからである。$[1, 8192]$ と $[128, 64]$ の `after_fixed/sum` は 1 より［エ］く、$[128, 8192]$ の `after_fixed/sum` は 1 より［オ］い。
:::

:::details 答えと解説
［ア］は 25.6、［イ］は DMA、［ウ］は 20、［エ］は大き、［オ］は小さ、である。

![同じ a・x + b・h を 3 つのレイアウトで測った実測。[1, 8192] は 1 本の partition だけを使い 44.1 µs、[128, 64] は 128 本すべてを使い 17.2 µs、[128, 8192] は 128 本すべてを長く使い 81.2 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/layout-elementwise-ja.png)
*図 40-1: 同じ a・x + b・h を 3 つのレイアウトで*

$[1, 8192]$ は 1 本の partition だけを使うレイアウトで、VectorE が 1 サイクルに処理できる 128 要素のうち 1 要素しか使っていない。$[128, 64]$ は 128 本すべてを使うので、同じ要素数でも VectorE のモデルは約 128 分の 1 まで縮む。どちらも `after_fixed` が `sum` よりわずかに大きいのは、このモデルが数え切れていない命令ごとの固定の時間がまだ残っているからである。$[128, 8192]$ は要素の数が 128 倍で DMA が効いてくるケースで、`after_fixed` は `sum` の約 85% だった。読み込みと演算の一部が重なって進んでいるか、どちらかの見積もりが実際より大きいかのどちらかで、この測定だけでは切り分けられない。
:::

# 結果の考察

要素ごとの演算の時間は、partition を何本使っているかと、データを運ぶ量の両方で決まる。partition の本数を使い切れていない形では、使う本数を増やすほど時間が縮むが、本数をすでに使い切っている形では増やす余地が無く、代わりにデータを運ぶ量が時間を決める側に回る。どちらが時間を決めるかは、形を見ただけでは分からず、両方を見積もって比べて初めて分かる。

縮約は partition、集計は free、stationary は時間の大半を決める側、要素ごとの演算は使う partition の本数。第 37 章 から積み上げてきたこれらの基準は、どれも空間の中でテンソルをどう置くかという問いである。しかしエンジンの時間は、空間の置き方だけでは決まらない。第 41 章 では、同じレイアウトのまま、読み込みと計算をどう時間の軸に並べるかを扱う。
