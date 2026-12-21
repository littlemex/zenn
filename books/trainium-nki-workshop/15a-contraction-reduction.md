---
title: "縮約は partition、集計は free に置くレイアウトの基本"
---

# はじめに

128 人のレジ係が横に並んだ店を考える。各レジ係の手元には、自分の担当分のレシートが縦に積み上がっていく。レジ係どうしは手元を伸ばして助け合えないので、1 人のレジ係の中でレシートを足し合わせる計算はすぐにできるが、複数のレジ係の売上をまとめて 1 つの数字にするには、誰かがレジ係の間を歩いて金額を集めて回らなければならない。

Trainium のエンジンも同じ形をしている。128 本並んだ partition は 128 人のレジ係にあたり、各 partition の中で奥に伸びる free の方向が、1 人のレジ係が積み上げるレシートにあたる。この章では、どちらの計算をどちらの向きに置けば歩き回らずに済むかを決める 2 つの基準を扱う。

# すべては partition × free の 2 次元になる

SBUF と PSUM は、128 本の partition と、それぞれの partition に続く free の方向からなる 2 次元のメモリである。3 次元や 4 次元のテンソルを扱うときも、最後にはどの次元を 128 本の partition に割り当て、残りをどう free の方向に並べるかという選択になる。

NKI では、SBUF のテンソルの最初の次元が partition になる。この本のカーネルは `nl.ndarray((P, ...), buffer=nl.sbuf)` のように、最初の次元を 128 以下にして SBUF のテンソルを作る。HBM のテンソルを `dma_copy` で SBUF に写すと、写し先の最初の次元が partition になる。HBM 側のどの次元をそこに対応させるかは、写すときのスライスと HBM に置くときの形で決まる。レイアウトは、計算の直前ではなく、テンソルを HBM に置く時点で決めておく値である。

# 縮約する次元を partition に置く

TensorE の行列積は、partition の方向に沿って内積を取る。stationary と moving の partition の大きさは[同じでなければならず、128 を超えてはならない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。2 つの入力が共有する partition の次元が、縮約の次元になる。縮約する次元とは、行列積で 2 つの入力の要素を掛けて足し合わせ、結果からは消える次元である。縮約したい次元が最初から partition に来ていれば、TensorE は SBUF に読み込んだ形のまま、歩き回らずに 1 回の `nc_matmul` で縮約を終えられる。

attention のスコア $Q K^\top$ は、ヘッドの次元 $d$ で縮約する。この本の [attention のカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L113-L118)は、クエリとキーを最初から $[d, S]$ の形で受け取る。次はその冒頭である。

```python
    d, S = qt.shape
    scale = 1.0 / float(d) ** 0.5
    out = nl.ndarray((S, d), dtype=nl.float32, buffer=nl.shared_hbm)
    for qi in range(S // P):
        q = nl.ndarray((d, P), dtype=qt.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q, src=qt[:, qi * P:(qi + 1) * P])
```

入力 `qt` は $Q$ を転置した $[d, S]$ である。SBUF の `q` は $[d, 128]$ で、最初の次元、つまり partition が $d$ になる。キーの `kt` も同じ $[d, S]$ の形で受け取る。`q` を stationary、`k` を moving にした行列積で、$d$ に沿った内積がそのまま計算され、PSUM に $[128, 512]$ のスコアができる。

![左に qT と kT を、ヘッドの次元 d を partition に置いて並べ、nc_matmul で PSUM に 128 クエリ × 512 キーのスコアを作る。右で、キーの方向である free に沿って最大値を取り、クエリごとに 1 つの値にする](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/layout-contraction-ja.png)
*図 33-1: QK^T のスコア計算で d を partition に置く*

もし $Q$ を $[S, d]$ の形で HBM に置いていたら、SBUF に読み込んだときの partition は $S$ になり、縮約したい $d$ は free に回る。そのまま行列積にはできないので、前に transpose を挟む必要がある。第 31 章 の `matmul_tiled` が $A$ を転置した `at` で受け取ったのも同じ理由で、縮約の次元 $K$ を partition に置くために $A$ を $[K, M]$ の形で渡している。

# 集計する次元を free に置く

レイアウトを決めるもう 1 つの基準は、合計や最大値を取る集計の向きである。`tensor_reduce` は [free の次元に沿った集計だけに対応し](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_reduce.html)、partition の次元である 0 番目の軸は集計できない。あとで集計したい次元は free に置いておく。

attention の softmax は、この制約に合うようにレイアウトが選ばれている。前の節の行列積で、PSUM のスコアは partition がクエリ、free がキーになっている。softmax で必要なのは、クエリごとに、すべてのキーにわたる最大値と合計である。集計する次元はキーで、それがちょうど free に来ているので、[最大値の集計](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L128)は次の 1 行で書ける。

```python
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ps, axis=1)
```

`data=ps` は PSUM の $[128, 512]$ のスコアで、`axis=1` が free の次元を指す。結果の `mx` は $[128, 1]$ で、クエリごとのこのブロックの中の最大値である。VectorE は PSUM を直接読めるので、スコアを SBUF に写さずに集計できる。図 33-1 の右側は、この集計の結果である。

これで、レイアウトを決める基準が 2 つそろった。後の行列積が縮約する次元は partition に置き、後の集計がまとめたい次元は free に置く。attention のスコアでは、行列積の縮約が $d$、集計がキーなので、2 つの基準を同時に満たせる。

同じカーネルの続きでは、2 つの基準がぶつかる。スコアの指数関数を取った `p` は、集計のためにキーを free に置いた $[128, 512]$ である。ところが次の $V$ との行列積はキーで縮約するので、キーを partition に置きたい。カーネルは `p` を 128 列ずつ `nc_transpose` で転置し、キーを partition に移してから $V$ と掛ける。2 つの基準が同じテンソルの中でぶつかるときは、片方の基準に合わせて置き、もう片方のために transpose を入れる。

layernorm の分散のように、partition の方向にまとめた値が必要になることもある。その場合の代わりの手は [2 つある](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_reduce.html)。1 つは入力のタイルを `nc_transpose` で転置してから `tensor_reduce` で集計する方法、もう 1 つはすべての要素が 1 の $[128, 1]$ のタイルを stationary にして入力のタイルを moving にした `nc_matmul` を使う方法である。後者は、stationary の列がすべて 1 なら内積が moving の各列について 128 本の partition の値を足し合わせたものになることを使い、集計を行列積に置き換える。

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
*図 33-2: transpose_128x4096 の内訳*

実測の約半分が、固定時間でも転送でも説明できない残りである。どの内訳であっても、この約 21 µs はレイアウトが合っていれば要らなかった時間で、しかも TensorE で行うと本来の行列積と同じエンジンを取り合う。
:::

# 結果の考察

縮約する次元と集計する次元が同じ回の中でぶつかると、どちらかを置き直すための transpose が挟まる。この transpose は、起動のたびにかかる決まった時間と、データを運ぶ時間だけでは説明しきれない、見えない時間を取る。この時間への向き合い方には順序がある。まず、レイアウトの設計を変えて transpose そのものを無くせないかを考える。それができないときは、transpose にかかる手間を小さくする方法を探す。例えば転置する前に数値の精度を落とせば、PSUM に出る結果もそれを SBUF に写す量も小さくなる。最後の手段として、TensorE ではなくデータを運ぶ仕組みに転置を任せる方法もあるが、この本ではその方法までは測っていない。

縮約と集計の 2 つの基準は、レイアウトを決める最初の判断である。しかし行列積には、2 つの入力のどちらを先に TensorE へ読み込んでおくかという、もう 1 つの選択が残っている。第 34 章 では、この stationary と moving の割り当てが時間をどれだけ変えるかを測る。
