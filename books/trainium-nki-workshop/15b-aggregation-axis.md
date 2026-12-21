---
title: "集計は free に置くという基準と、基準がぶつかったときの transpose の代金"
---

# はじめに

第 37 章 では、行列積が縮約する次元を partition に置けば、TensorE が歩き回らずに計算できることを見た。レイアウトを決めるもう 1 つの基準は、合計や最大値を取る集計の向きである。この章では集計の基準を説明し、縮約の基準とぶつかったときにカーネルへ挟む transpose が、どれだけの代金を取るかを実機で確かめる。

# 集計する次元を free に置く

`tensor_reduce` は [free の次元に沿った集計だけに対応し](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_reduce.html)、partition の次元である 0 番目の軸は集計できない。あとで集計したい次元は free に置いておく。

attention の softmax は、この制約に合うようにレイアウトが選ばれている。第 37 章 の行列積で、PSUM のスコアは partition がクエリ、free がキーになっている。softmax で必要なのは、クエリごとに、すべてのキーにわたる最大値と合計である。集計する次元はキーで、それがちょうど free に来ているので、[最大値の集計](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L128)は次の 1 行で書ける。

```python
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ps, axis=1)
```

`data=ps` は PSUM の $[128, 512]$ のスコアで、`axis=1` が free の次元を指す。結果の `mx` は $[128, 1]$ で、クエリごとのこのブロックの中の最大値である。VectorE は PSUM を直接読めるので、スコアを SBUF に写さずに集計できる。

これで、レイアウトを決める基準が 2 つそろった。後の行列積が縮約する次元は partition に、後の集計がまとめたい次元は free に置く。attention のスコアでは、縮約が $d$、集計がキーなので、両方を同時に満たせる。

同じカーネルの続きでは、2 つの基準がぶつかる。スコアの指数関数を取った `p` は、集計のためにキーを free に置いた $[128, 512]$ である。ところが次の $V$ との行列積はキーで縮約するので、キーを partition に置きたい。カーネルは `p` を 128 列ずつ `nc_transpose` で転置し、キーを partition に移してから $V$ と掛ける。2 つの基準が同じテンソルの中でぶつかるときは、片方の基準に合わせて置き、もう片方のために transpose を入れる。

layernorm の分散のように、partition の方向にまとめた値が必要になることもある。その場合も、入力を転置してから `tensor_reduce` で集計するか、全要素が 1 の $[128, 1]$ のタイルを stationary にした `nc_matmul` で縮約を集計に流用するか、どちらかで対応する。

# ワークショップ: 基準がぶつかったときの transpose の代金

この本の [`transpose`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L35-L47) は、[TensorE の transpose のモード](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)を使い、128 列ずつ切り出して PSUM に転置を書く。

```python
def transpose(x):
    T, F = x.shape
    xs = nl.ndarray((T, F), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=x)
    out = nl.ndarray((F, T), dtype=x.dtype, buffer=nl.shared_hbm)
    for j in range(F // P):
        pt = nl.ndarray((P, T), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=xs[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
        t = nl.ndarray((P, T), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=t, src=pt, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out[j * P:(j + 1) * P, :], src=t)
    return out
```

:::message alert
**目標**: 基準がぶつかって挟んだ transpose が、起動の固定時間と転送だけでは説明できない、無視できない代金を取ることを実機で確かめる。
:::

:::message
**問い**: $[128, 4096]$ の bf16 を転置する `transpose_128x4096` を測ったとき、その時間が起動の固定時間と転送だけで説明できるかを確かめるには、何を見積もり、実測と何を比べればよいだろうか。
:::

:::details 答えの一例
測る前に、起動の固定時間と転送の下限を見積もっておく。固定時間はどのカーネルにも乗る約 16 µs である。転送は、読み書きするデータが合わせて 2 MiB、1 つの物理コアの DMA の実測である 407 GB/s を上限に置くと、$2 \times 2^{20} \div (407 \times 10^9) \approx 5.15$ µs である。2 つを足すと約 21 µs になる。転置の回数は $4096 / 128 = 32$ 回なので、この 32 回の転置そのものと、PSUM からのコピー、書き出しの命令ごとの固定の時間が、この約 21 µs を超えて残るかどうかが問いになる。実測がこの約 21 µs に近ければ、transpose そのものの代金は小さい。実測がそれよりずっと長ければ、transpose の中身にも時間がかかっている。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで `transpose_128x4096` を実行し、結果の JSON を `/tmp/nkiw-15a.jsonl` に書く。2 つ目のコマンドで、その JSON から固定時間と転送の下限を引いた残りを計算する。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-15a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-15a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r transpose_128x4096 2>/dev/null" | tee /tmp/nkiw-15a.jsonl
```

```bash
python3 - <<'EOF'
import json
FIXED = 16.0
BW = 407e9
BYTES = 2 * 2 ** 20
transfer = BYTES / BW * 1e6
print(f"fixed = {FIXED:.2f} us, transfer bound = {transfer:.2f} us, fixed + transfer = {FIXED + transfer:.2f} us")
print(f"{'case':24} {'correct':>7} {'measured[us]':>13} {'after_fixed[us]':>16} {'remainder[us]':>14} {'remainder_pct':>14}")
for line in open("/tmp/nkiw-15a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    after_fixed = t - FIXED
    remainder = after_fixed - transfer
    print(f"{r['case']:24} {str(r['correct']):>7} {t:13.1f} {after_fixed:16.2f} {remainder:14.2f} {remainder / t * 100:13.1f}%")
EOF
```
:::

コマンドの結果の一例を示す。`after_fixed` は実測から固定の 16 µs を引いた値、`remainder` はそこから転送の下限をさらに引いた値、`remainder_pct` は実測に対するその割合である。

```text
fixed = 16.00 us, transfer bound = 5.15 us, fixed + transfer = 21.15 us
case                     correct  measured[us]  after_fixed[us]  remainder[us]  remainder_pct
transpose_128x4096          True          42.2             26.20          21.05          49.9%
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

実測 42.2 µs から固定の 16 µs を引くと約［ア］µs になる。そこから転送の下限の約 5.15 µs を引いた残りは約［イ］µs で、これは実測全体の約［ウ］% にあたる。この残りは、32 回の転置、32 回の PSUM からのコピー、32 回の書き出しの命令ごとの固定の時間のどれか、またはその組み合わせで説明されるが、この測定だけでは内訳を分けられない。
:::

:::details 答えと解説
［ア］は 26.2、［イ］は 21.05、［ウ］は約 50 である。

![transpose_128x4096 の実測 42.2 µs を、固定の約 16 µs、転送の下限の約 5 µs、残りの約 21 µs に分けた棒](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/layout-transpose-cost-ja.png)
*図 38-1: transpose_128x4096 の内訳*

実測の約半分が、固定時間でも転送でも説明できない残りである。どの内訳であっても、この約 21 µs はレイアウトが合っていれば要らなかった時間で、しかも TensorE で行うと本来の行列積と同じエンジンを取り合う。
:::

# 結果の考察

縮約する次元と集計する次元が同じ回の中でぶつかると、どちらかを置き直すための transpose が挟まる。この transpose は、起動のたびにかかる決まった時間と、データを運ぶ時間だけでは説明しきれない、見えない時間を取る。この時間への向き合い方には順序がある。まず、レイアウトの設計を変えて transpose そのものを無くせないかを考える。それができないときは、transpose にかかる手間を小さくする方法を探す。例えば転置する前に数値の精度を落とせば、PSUM に出る結果もそれを SBUF に写す量も小さくなる。最後の手段として、TensorE ではなくデータを運ぶ仕組みに転置を任せる方法もあるが、この本ではその方法までは測っていない。

縮約と集計の 2 つの基準は、レイアウトを決める最初の判断である。しかし行列積には、2 つの入力のどちらを先に TensorE へ読み込んでおくかという、もう 1 つの選択が残っている。第 39 章 では、この stationary と moving の割り当てが時間をどれだけ変えるかを測る。
