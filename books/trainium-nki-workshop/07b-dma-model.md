---
title: "DMA の時間を見積もるモデル"
---

# はじめに

第 13 章 では、DMA の時間に 2 つの振る舞いがあることを見た。1 回の転送が小さいと、時間は DMA の回数で決まる。1 回の転送が大きいと、時間は運ぶバイト数と帯域で決まる。第 2 章 の roofline も、演算の時間とメモリの時間の長い方が全体の時間を決める形だった。この章では、DMA の 1 回ごとの時間を、同じ形の式でまとめ、測定と比べてどこまで当たるかを確かめる。

# 2 つの時間のどちらが長いか

DMA の時間は次の式で書ける。$n$ は DMA の回数、$S$ は 1 回の DMA のバイト数、$c$ は 1 回ごとの固定の時間、$q$ は起動のキューの数、$BW$ は帯域、$L$ はカーネルの起動の時間である。

$$
T \approx L + n \times \max\left(\frac{c}{q},\ \frac{S}{BW}\right)
$$

固定の時間は、キューの本数だけ並んで進むと置いて $c/q$ とする。測ったのは Sync と ScalarE の 2 本までなので、$q$ は 1 か 2 である。転送の時間 $S/BW$ は、8,192 B の測定でキューを 2 本にしても縮まなかったので $q$ で割らない。DMA 1 回ごとに、2 つのうち長い方がその回の時間を決め、それが $n$ 回続く。$\max$ の形は、固定の時間と転送の時間が完全に重なって進む場合の時間で、時間の下限の側の見積もりになる。2 つがまったく重ならなければ和の $c/q + S/BW$ になり、これが上限の側の見積もりになる。

![DMA 1 回の時間は 2 つの時間の長い方。512 B・キュー 1 本では固定の時間 c/q が転送の時間 S/BW より長く固定の時間が勝ち、8,192 B・キュー 1 本では転送の時間 S/BW の方が長く転送の時間が勝つ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dma-model-ja.png)
*図 14-1: DMA 1 回の時間は 2 つの時間の長い方*

$L = 16$ µs、$c = 0.95$ µs、$BW = 405$ GB/s を入れる。どのケースも、1 つの物理コアで 128 個のパーティションに書いている。$c$ は 第 13 章 の 512 B でキュー 1 本の測定の約 0.94 µs を丸めた値、$BW$ は同じ章の 8,192 B の測定と 256 MiB の測定から決めた値である。

# ワークショップ: モデルと実測を比べる

:::message alert
**目標**: $T \approx L + n \times \max(c/q,\ S/BW)$ というモデルの値が、第 13 章 で流した 9 つのケースの実測とどれだけ近いかを実機で確かめる。
:::

:::message
**問い**: モデルがどこで当たり、どこで外れるかを確かめるには、各ケースについて何を計算して何と比べればよいだろうか。
:::

:::details 答えの一例
ケースごとに $c/q$ と $S/BW$ を計算し、大きい方を使ってモデルの時間 $L + n \times \max(c/q, S/BW)$ を求め、実測をその値で割った比を見る。比が 1 に近いケースほどモデルが当たっており、比が離れているケースでは、$c/q$ と $S/BW$ が近い値になっていないかを疑う。
:::

:::details テストコマンド
第 13 章 と同じ 9 つのケースを使う。付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch07b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch07b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r stream_b512_q1 stream_b512_q2 stream_b1024_q2 stream_b2048_q1 stream_b2048_q2 stream_b4096_q2 stream_b8192_q1 stream_b8192_q2 stream_b16384_q2 2>/dev/null" | tee /tmp/nkiw-ch07b.jsonl
```

```bash
python3 - <<'EOF'
import json, re
L, c, BW = 16.0, 0.95, 405e9
rows = {}
for line in open("/tmp/nkiw-ch07b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    m = re.match(r"stream_b(\d+)_q(\d)", r["case"])
    blk, q = int(m.group(1)), int(m.group(2))
    n = 33554432 // (128 * blk)
    S = 128 * blk
    cq, sbw = c / q, S / BW * 1e6
    model = L + n * max(cq, sbw)
    t = r["device_us_mean"]
    rows[(blk, q)] = (r["correct"], cq, sbw, model, t, t / model)
print(f"{'block_B':>7} {'q':>2} {'c/q[us]':>8} {'S/BW[us]':>9} {'model[us]':>10} {'measured[us]':>13} {'meas/model':>11}")
for (blk, q), (ok, cq, sbw, model, t, ratio) in sorted(rows.items()):
    print(f"{blk:7d} {q:2d} {cq:8.3f} {sbw:9.3f} {model:10.1f} {t:13.1f} {ratio:11.3f}")
EOF
```
:::

コマンドの結果の一例を示す。`c/q` と `S/BW` が下限の式の 2 つの項、`model` が $L + n \times \max(c/q, S/BW)$ の値、`meas/model` は実測をモデルの値で割った比である。

```text
block_B  q  c/q[us]  S/BW[us]  model[us]  measured[us]  meas/model
    512  1    0.950     0.162      502.4         496.9       0.989
    512  2    0.475     0.162      259.2         261.8       1.010
   1024  2    0.475     0.324      137.6         155.3       1.129
   2048  1    0.950     0.647      137.6         139.2       1.012
   2048  2    0.475     0.647       98.9         108.9       1.102
   4096  2    0.475     1.295       98.9         102.9       1.041
   8192  1    0.950     2.589       98.9          99.3       1.005
   8192  2    0.475     2.589       98.9          99.3       1.005
  16384  2    0.475     5.178       98.9          98.2       0.993
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`meas/model` が 1 から最も離れているのは 1,024 B・キュー 2 本の約［ア］倍で、次に離れているのは 2,048 B・キュー 2 本の約［イ］倍である。この 2 つに共通するのは、`c/q` の［ウ］µs と `S/BW` の値が、ほかのケースに比べて互いに近いことである。
:::

:::details 答えと解説
［ア］は 1.129、［イ］は 1.102、［ウ］は 0.475 である。

1,024 B・キュー 2 本では `c/q` が 0.475 µs、`S/BW` が 0.324 µs で、比は 1.47 倍しか離れていない。2,048 B・キュー 2 本でも 0.475 µs と 0.647 µs で 1.36 倍しか離れていない。これに対し、512 B・キュー 1 本は 0.950 µs と 0.162 µs で 5.9 倍、8,192 B・キュー 2 本は 0.475 µs と 2.589 µs で 5.4 倍離れており、どちらも `meas/model` は 1.01 以内に収まっている。2 つの時間が重ならないと置いた和 $c/q + S/BW$ で計算すると、1,024 B・キュー 2 本は $137.6 + 256 \times (0.475 + 0.324 - \max(0.475, 0.324))$ の分だけ `model` より大きくなり、実測の 155.3 µs は $\max$ の値 137.6 µs と、この和に近い値との間に収まる。2 つの時間が近いと、短い方が長い方の間に収まりきらず、その分だけ時間が延びる、と読める。
:::

# 結果の考察

この章の本質は、命令 1 回ごとの固定の時間と、運ぶバイト数で決まる転送の時間のうち、長い方だけを使う見積もりが、たいていの場合はよく当たるが、2 つの時間が互いに近い値のときだけ、見積もりより実測が長くなることである。これは 第 2 章 で見た、長い方の仕事が休まず動き短い方がその間にすっぽり収まるときにしか等号が成り立たないという考え方と同じで、2 つの時間が近いと短い方が長い方の中に収まりきらず、その分だけ時間が延びる。このモデルは、この誤差を踏まえたうえで、時間の下限の目安として使う。また、このモデルからは、命令 1 回ごとの固定の時間が全体にほとんど効かなくなるように、1 回の転送をどれだけ増やすべきかも読み取れる。次の章では、データの運び先の数を減らすと、このモデルがどう崩れるかを確かめる。
