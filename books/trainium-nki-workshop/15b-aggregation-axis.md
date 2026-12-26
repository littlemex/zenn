---
title: "集計は free に置くという基準と、基準がぶつかったときの transpose の代金"
---

# はじめに

128 人が縦に並び、1 人が 1 枚ずつ、数字が横に並んだ細長い紙を持っているとする。自分の紙の中の最大値なら、全員が同時に、ほかの人と相談せずに見つけられる。ところが、全員の紙の 3 番目の数字の最大値を知りたいときは、人をまたいで数字を集めなければならない。

人の並びが partition、紙の横方向が free である。合計や最大値を取る集計は、紙の横方向、つまり free に沿うと素直に進む。一方、第 37 章 で見た行列積の縮約は、TensorE が人をまたいで足し合わせる計算なので、縮約する次元を partition に置く。

では、同じ次元を先に集計し、次に縮約したいときはどうするか。紙を配り直して縦と横を入れ替えるしかない。これが transpose である。この章では、2 つの基準がぶつかる場面を attention で見つけ、配り直しの代金を実機で測る。

# 集計する次元を free に置く

`tensor_reduce` は [free の次元に沿った集計だけに対応し](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_reduce.html)、partition の次元である 0 番目の軸は集計できない。あとで集計したい次元は free に置いておく。

attention の softmax は、この制約に合うようにレイアウトが選ばれている。第 37 章 の行列積で、PSUM のスコアは partition がクエリ、free がキーになっている。softmax で必要なのは、クエリごとに、すべてのキーにわたる最大値と合計である。集計する次元はキーで、それがちょうど free に来ているので、[最大値の集計](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L128)は次の 1 行で書ける。

```python
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ps, axis=1)
```

`data=ps` は PSUM の $[128, 512]$ のスコアで、`axis=1` が free の次元を指す。結果の `mx` は $[128, 1]$ で、クエリごとのこのブロックの中の最大値である。VectorE は PSUM を直接読めるので、スコアを SBUF に写さずに集計できる。

これで、レイアウトを決める基準が 2 つそろった。後の行列積が縮約する次元は partition に、後の集計がまとめたい次元は free に置く。基準はテンソルごとに当てはめる。入力の $Q$ と $K$ では、縮約する $d$ を partition に置く。$d$ は行列積で消え、出てくるスコアはクエリが partition、キーが free になる。次の集計はキーの向きなので、スコアは置き直さずにそのまま使える。

同じカーネルの続きでは、2 つの基準がぶつかる。スコアの指数関数を取った `p` では、キーという 1 つの次元が 2 回使われるからである。1 回目は合計を取る集計で、キーは free にあってほしい。2 回目は $V$ との行列積の縮約で、キーは partition にあってほしい。1 つの次元を同時に両方へは置けないので、カーネルは集計に合わせた $[128, 512]$ のまま合計を取り、そのあと `nc_transpose` でキーを partition に移す。partition に置けるのは 128 個までなので、512 個のキーは 128 個ずつ 4 回に分けて転置する。

特徴量を partition に置いた layernorm のように、partition の方向の合計が必要になることもある。方法は 2 つある。1 つは、転置してから `tensor_reduce` で集計する方法である。もう 1 つは、全要素が 1 の $[128, 1]$ のタイルと行列積を取る方法である。$\sum_k 1 \cdot x_{kj} = \sum_k x_{kj}$ なので、縮約がそのまま partition の方向の合計になる。分散に要る 2 乗の合計は、先に各要素を 2 乗しておけば同じ方法で求まる。ただし、この方法で求まるのは合計で、最大値は求められない。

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
測る前に、起動の固定時間と転送の下限を見積もっておく。固定時間はどのカーネルにも乗る値で、`copy_f512` の実測を目安にする。ただし `copy_f512` 自身の転送も含むので、この値は起動の固定費の近似である。転送は、読み書きするデータが合わせて 2 MiB、第 6 章 で見た 1 つの物理コアの DMA の実測である 407 GB/s を上限に置くと、$2 \times 2^{20} \div (407 \times 10^9) \approx 5.15$ µs である。転置は $4096 / 128 = 32$ 回に分けて行う。実測が固定時間と転送の下限の和に近ければ、転置を挟む代金は小さい。実測がそれよりずっと長ければ、転置、PSUM からのコピー、命令を始める時間、上限に届かない転送のどれかに時間がかかっている。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目の枠は 2 行ある。1 行目は `transpose_128x4096` を測り、2 行目は起動の固定費の目安として `copy_f512` を測る。2 つ目の枠は、この 2 つの結果を読み、実測から固定費と転送の下限を引いた残りを表にする。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r transpose_128x4096 2>/dev/null" | tee /tmp/nkiw-15a.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
FIXED = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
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

コマンドの結果の一例を示す。`after_fixed` は実測から固定の時間を引いた値、`remainder` はそこから転送の下限をさらに引いた値、`remainder_pct` は実測に対するその割合である。

```text
fixed = 14.38 us, transfer bound = 5.15 us, fixed + transfer = 19.54 us
case                     correct  measured[us]  after_fixed[us]  remainder[us]  remainder_pct
transpose_128x4096          True          37.9             23.52          18.37          48.5%
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

表の `after_fixed` から転送の下限を引いた残りは約［ア］µs で、実測全体の約［イ］% にあたる。$[128, 4096]$ の転置は 128 列ずつ［ウ］回に分かれるので、残りを 1 回あたりにならすと約［エ］µs になる。この残りには、32 回の転置、32 回の PSUM からのコピー、読み書きの命令を始めるための時間、そして転送が 407 GB/s に届かなかった分が混ざっている。この測定だけでは内訳を分けられない。
:::

:::details 答えと解説
［ア］は 18.37、［イ］は約 48、［ウ］は 32、［エ］は $18.37 \div 32 \approx 0.57$ である。［エ］は残りを回数で割った平均で、転置の命令 1 個の時間ではない。

![transpose_128x4096 の実測を、固定の時間、転送の下限、残りに分けた棒](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/layout-transpose-cost-ja.png)
*図 38-1: transpose_128x4096 の内訳*

実測の半分近くが、固定時間でも転送の下限でも説明できない残りである。ただし、これは HBM から読んで HBM に書き戻す単独のカーネルの値なので、attention の途中に挟む転置の代金と同じではない。attention の `p` は 512 列なので転置は 4 回で済み、HBM との往復も要らない。それでも、転置の命令は TensorE を使い、PSUM からのコピーは VectorE を使う。レイアウトが合っていれば、どちらも要らない仕事である。
:::

# 結果の考察

レイアウトの基準は 2 つある。縮約する次元は partition に、集計する次元は free に置く。この 2 つは、同じ次元を集計にも縮約にも使うときにぶつかる。attention のキーがその例で、softmax では集計され、$V$ との行列積では縮約される。どちらかに合わせて置けば、もう一方の前で transpose が要る。

転置は値を 1 つも変えないが、ただではない。実測は、起動とデータの転送の見積もりだけでは説明できない長さになった。転置の命令、PSUM からのコピー、命令を始める時間、上限に届かない転送が、そこに混ざっている。どれが主な原因かは、この測定だけでは決められない。

だから、最初に考えるのは転置を速くすることではなく、無くすことである。前後の計算を見渡し、置き方を変えて transpose を消せないかを確かめる。消せないときは、転置の回数や運ぶデータの量を減らせないかを考える。DMA に転置を任せる方法もあるが、この本では測っていない。どの方法が効くかは、時間の主な原因によって変わる。

次元の置き場所が決まっても、行列積にはもう 1 つの選択が残る。2 つの入力のどちらを先に TensorE へ読み込んでおくかである。第 39 章 では、この stationary と moving の割り当てが時間をどれだけ変えるかを測る。
