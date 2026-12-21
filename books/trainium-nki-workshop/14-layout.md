---
title: "どの次元を partition に置くかを決めるレイアウト"
---

# はじめに

前の章では、大きな行列を $128 \times 512$ のタイルに刻んだ。この章では、テンソルのどの次元を partition に置き、どの次元を free に残すかという選択を扱う。この選択をレイアウトと呼ぶ。同じ計算でも、レイアウトの選び方 1 つで、transpose が要るかどうか、集計が素直に書けるかどうか、エンジンの 128 本の partition を使い切れるかどうかが決まる。

この章を読み終えると、読者は次の 4 つができるようになる。1 つ目に、行列積の前に、縮約する次元を partition に置くレイアウトを選べる。縮約する次元とは、行列積で 2 つの入力の要素を掛けて足し合わせ、結果からは消える次元である。2 つ目に、集計したい次元を free に置ける。3 つ目に、どうしても必要な transpose を、TensorE と PSUM で書ける。4 つ目に、要素ごとの演算で、partition を 1 本しか使わないレイアウトと 128 本使うレイアウトの差を、測った時間から説明できる。

# すべては partition × free の 2 次元になる

SBUF と PSUM は、128 本の partition と、それぞれの partition に続く free の方向からなる 2 次元のメモリである。3 次元や 4 次元のテンソルを扱うときも、最後にはどの次元を 128 本の partition に割り当て、残りをどう free の方向に並べるかという選択になる。

NKI では、SBUF のテンソルの最初の次元が partition になる。この本のカーネルは、`nl.ndarray((P, ...), buffer=nl.sbuf)` のように、最初の次元を 128 以下にして SBUF のテンソルを作る。HBM のテンソルを `dma_copy` で SBUF に写すと、写し先の最初の次元が partition になる。HBM 側のどの次元をそこに対応させるかは、写すときのスライスと、HBM に置くときの形で決まる。

たとえば、attention のクエリ $Q$ を、ヘッドの次元 $d = 128$ と系列の長さ $S$ の 2 次元で持つとする。置き方は 2 通りある。$d$ を partition に置いて $[d, S]$ とするか、$S$ を partition に置いて $[S, d]$ とするかである。どちらも数学的には同じ行列を表す。しかし、次の計算がどの次元を縮約し、どの次元を集計するかによって、片方は素直に計算でき、もう片方は余計な transpose が要る。レイアウトは、計算の直前ではなく、テンソルを HBM に置く時点で決めておく。

# 縮約する次元を partition に置く

TensorE の行列積は、partition の方向に沿って内積を取る。stationary と moving の partition の大きさは[同じでなければならず、128 を超えてはならない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。2 つの入力が共有する partition の次元が、縮約の次元になる。したがって、縮約したい次元が最初から partition に来ていれば、TensorE は SBUF に読み込んだ形のまま行列積ができる。

attention のスコア $Q K^\top$ は、ヘッドの次元 $d$ で縮約する。この本の [attention のカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/b74215bd4f77743adde2d654abc226f82e643bdf/micro-benchmarks/nki-workshop/kernels/models.py#L113-L118)は、クエリとキーを最初から $[d, S]$ の形で受け取る。次はその冒頭である。

```python
    d, S = qt.shape
    scale = 1.0 / float(d) ** 0.5
    out = nl.ndarray((S, d), dtype=nl.float32, buffer=nl.shared_hbm)
    for qi in range(S // P):
        q = nl.ndarray((d, P), dtype=qt.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q, src=qt[:, qi * P:(qi + 1) * P])
```

1 行目で、入力 `qt` の形から $d$ と $S$ を取り出す。`qt` は $Q$ を転置した $[d, S]$ である。5 行目と 6 行目で、128 個のクエリの分を SBUF に読み込む。SBUF の `q` は $[d, 128]$ で、最初の次元、つまり partition が $d$ になる。キーの `kt` も同じ $[d, S]$ の形で受け取り、抜き出しの後に続く行で、512 個ずつ $[d, 512]$ の `k` として SBUF に読み込む。すると、`q` を stationary、`k` を moving にした行列積で、$d$ に沿った内積がそのまま計算され、PSUM に $[128, 512]$ のスコアができる。

![左に qT と kT を、ヘッドの次元 d を partition に置いて並べ、nc_matmul で PSUM に 128 クエリ × 512 キーのスコアを作る。右で、キーの方向である free に沿って最大値を取り、クエリごとに 1 つの値にする](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch14-contraction-layout.png)

もし $Q$ を $[S, d]$ の形で HBM に置いていたら、SBUF に読み込んだときの partition は $S$ になり、縮約したい $d$ は free に回る。そのまま行列積にはできないので、前に transpose を挟む必要がある。

前の章の `matmul_tiled` が $A$ を転置した `at` で受け取ったのも、同じ理由である。縮約の次元 $K$ を partition に置くために、$A$ を $[K, M]$ の形で渡している。expert のカーネルも、入力の $T$ 個のトークンを $[H, T]$ の形で受け取り、次の [`_rows_to_partitions`](https://github.com/littlemex/awsome-aws-neuron/blob/b74215bd4f77743adde2d654abc226f82e643bdf/micro-benchmarks/nki-workshop/kernels/models.py#L8-L14) で隠れ次元 $H$ を partition に並べ直してから使う。docstring は除いて示す。

```python
def _rows_to_partitions(xt):
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s
```

この関数の $K$ は縮約する次元の大きさである。$K$ が 128 より大きいときは、128 ずつのブロックを free の方向の 2 番目の次元に並べる。`s[:, k, :]` が $k$ 番目のブロックで、行列積ではこれを 1 つずつ stationary に渡し、PSUM に積み上げる。

# 集計する次元を free に置く

レイアウトを決めるときに効くもう 1 つの制約は、合計や最大値を取る集計の向きである。`tensor_reduce` は [free の次元に沿った集計だけに対応し](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_reduce.html)、partition の次元である 0 番目の軸は集計できない。したがって、あとで集計したい次元は free に置いておく。

attention の softmax は、この制約に合うようにレイアウトが選ばれている。前の節の行列積で、PSUM のスコアは partition がクエリ、free がキーになっている。softmax で必要なのは、クエリごとに、すべてのキーにわたる最大値と合計である。集計する次元はキーで、それがちょうど free に来ているので、[最大値の集計](https://github.com/littlemex/awsome-aws-neuron/blob/b74215bd4f77743adde2d654abc226f82e643bdf/micro-benchmarks/nki-workshop/kernels/models.py#L128)は次の 1 行で書ける。

```python
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ps, axis=1)
```

`data=ps` は PSUM の $[128, 512]$ のスコアで、`axis=1` が free の次元を指す。結果の `mx` は $[128, 1]$ で、クエリごとのこのブロックの中の最大値である。VectorE は PSUM を直接読めるので、スコアを SBUF に写さずに集計できる。

これで、レイアウトを決める基準が 2 つそろった。後の行列積が縮約する次元は partition に置き、後の集計がまとめたい次元は free に置く。attention のスコアでは、行列積の縮約が $d$、集計がキーなので、2 つの基準を同時に満たせる。

同じカーネルの続きでは、2 つの基準がぶつかる。スコアの指数関数を取った `p` は、集計のためにキーを free に置いた $[128, 512]$ である。ところが、次の $V$ との行列積はキーで縮約するので、キーを partition に置きたい。カーネルは `p` を 128 列ずつ `nc_transpose` で転置し、キーを partition に移してから $V$ と掛ける。このように 2 つの基準が同じテンソルの中でぶつかるときは、片方の基準に合わせて置き、もう片方のために transpose を入れる。どちらに transpose を入れるかは、どちらが安く済むかを見て決める。

## partition の方向に集計したいとき

layernorm の分散のように、partition の方向にまとめた値が必要になることがある。その場合の代わりの手は [2 つある](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_reduce.html)。1 つは、入力のタイルを `nc_transpose` で転置してから `tensor_reduce` で集計する方法である。もう 1 つは、すべての要素が 1 の $[128, 1]$ のタイルを stationary にして、入力のタイルを moving にした `nc_matmul` を使う方法である。

後者が成り立つ理由は、行列積が partition の方向に沿った内積だからである。stationary の列がすべて 1 なら、その内積は、moving の各列について 128 本の partition の値を足し合わせたものになる。moving の列の数を $F$ とすると、結果は $1 \times F$ の行になり、partition の方向の合計が free の方向に並ぶ。この書き方は集計を行列積に置き換えるので、TensorE を本来の行列積と分け合う。

# stationary と moving の割り当て

行列積の 2 つの入力のどちらを stationary にし、どちらを moving にするかも、レイアウトの選択の 1 つである。stationary は TensorE に先に読み込んでおく入力で、moving はそこへ流して掛ける入力である。プロファイラの上では、1 回の `nc_matmul` は stationary を読み込む命令と、moving を流して掛ける命令の [2 つに分かれる](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。

この章の実測は、特に断らない限り、trn2.48xlarge の 1 つの物理コアで 20 回実行したデバイスの時計の平均で、実行 1 回の起動にかかる固定の約 16 µs を含む。stationary を $[1024, 128]$ と $[1024, 1]$ の 2 通りにし、moving を $[1024, 512]$ にした行列積は、どちらも 28.0 µs だった。ただし、この 28.0 µs は固定の約 16 µs と入力の読み込みを含み、行列積は $1024 / 128 = 8$ 回だけである。そのため、この測定から言えるのは、stationary の列の数による差が 0.1 µs の桁より小さいという範囲までである。同じリポジトリの nki-roofline のカーネルでも、[moving の列を 128 から 512 に増やすと 1 列あたり TensorE の 1 サイクルずつ時間が伸び、stationary の列を 1 から 128 に変えても時間は同じだった](https://github.com/littlemex/awsome-aws-neuron/blob/b74215bd4f77743adde2d654abc226f82e643bdf/micro-benchmarks/nki-roofline/README.md)。moving の列が多い行列積では、時間は moving の列の数でほぼ決まる。

LLM の decode のように、トークンが 1 つで重みの列が多い形では、どちらを stationary にするかで時間が変わる。1 つのトークン $x$ と重み $W$ の積 $y = x W$ を、[`matvec`](https://github.com/littlemex/awsome-aws-neuron/blob/b74215bd4f77743adde2d654abc226f82e643bdf/micro-benchmarks/nki-workshop/kernels/extras.py#L122-L139) の 2 つの分岐で 2 通りに書いて測った。$W$ は $[1024, 4096]$ の bf16 で、最初に 1 回だけ SBUF に読み込み、同じ積を 16 回繰り返す。重みの読み込みではなく行列積の時間で差が決まるようにするためである。以下では、$y = x W$ の全体を 1 回と数えるときは「積」、`nc_matmul` の命令 1 つを数えるときは「行列積」と書き分ける。コードの `xs` は SBUF に読み込んだトークンの $[128, 8, 1]$、`ws` は SBUF に読み込んだ重みの $[128, 8, 4096]$ である。`KT` は縮約する 1024 を 128 ずつに分けたブロックの数の 8 で、`reps` は積を繰り返す回数の 16 である。

```python
    if stationary == "token":
        y = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
        for r in range(reps):
            for ni in range(N // 512):
                ps = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.psum)
                for k in range(KT):
                    nisa.nc_matmul(dst=ps, stationary=xs[:, k, :], moving=ws[:, k, ni * 512:(ni + 1) * 512], accumulate=k > 0)
                nisa.tensor_copy(dst=y[:, ni * 512:(ni + 1) * 512], src=ps, engine=nisa.engine.vector)
```

```python
    y = nl.ndarray((P, N // P), dtype=nl.float32, buffer=nl.sbuf)
    for r in range(reps):
        for ni in range(N // P):
            ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
            for k in range(KT):
                nisa.nc_matmul(dst=ps, stationary=ws[:, k, ni * P:(ni + 1) * P], moving=xs[:, k, :], accumulate=k > 0)
            nisa.tensor_copy(dst=y[:, ni:ni + 1], src=ps, engine=nisa.engine.vector)
```

1 つ目は、トークンを stationary にする書き方である。stationary は `xs[:, k, :]` で、$[128, 1]$ のトークンの一部である。moving は重みの $[128, 512]$ の小片で、1 回の行列積で 512 列を流す。結果は PSUM の $[1, 512]$ の行に出る。1 回の積で、$4096 / 512 = 8$ 個の列のタイルについて、$1024 / 128 = 8$ 回ずつ、合わせて 64 回の行列積をする。

2 つ目は、重みを stationary にする書き方である。stationary は重みの $[128, 128]$ のブロックで、moving はトークンの $[128, 1]$、つまり 1 列だけである。結果は PSUM の $[128, 1]$ の列に出て、出力のうち 128 個の値になる。1 回の積で、$4096 / 128 = 32$ 個のブロックについて 8 回ずつ、合わせて 256 回の行列積をする。出力は $[128, 32]$ の形に並ぶので、後の計算がこの並びを受け取れるように、レイアウトを合わせる必要がある。

| 書き方 | 積 1 回あたりの行列積の回数 | 行列積 1 回に流す moving の列 | 積 16 回の実測 |
|---|---:|---:|---:|
| トークンを stationary | 64 | 512 | 247.8 µs |
| 重みを stationary | 256 | 1 | 145.9 µs |

トークンを stationary にした書き方は、moving の 1 列を TensorE の 1 サイクルで流すと置いたモデルで読める。TensorE は [2.4 GHz で動く](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)ので、このモデルでは 512 列の行列積 1 回が $512 / (2.4 \times 10^9) \approx 0.213$ µs になる。積 16 回で行列積は $16 \times 64 = 1024$ 回なので、合わせて約 218 µs である。固定の約 16 µs を足すと約 234 µs で、実測の 247.8 µs はそれより約 14 µs 長い。この約 14 µs には、$W$ を SBUF に読み込む時間と、PSUM からのコピーの時間が入る。このモデルでは、この書き方の時間の大半は、TensorE が重みの列を 1 列ずつ流す時間である。

重みを stationary にした書き方は、行列積の回数が $16 \times 256 = 4096$ 回で、トークンを stationary にした書き方の 4 倍である。それでも実測は 145.9 µs で、トークンを stationary にした書き方の 247.8 µs より短かった。固定の約 16 µs を引いて 4096 で割ると、行列積 1 回あたり約 0.032 µs で、2.4 GHz の TensorE の約 76 サイクルにあたる。この値は $W$ の読み込みと $16 \times 32 = 512$ 回の PSUM からのコピーも含むので、行列積 1 回の時間の上限である。moving は 1 列なので、moving の列の数だけで時間が決まるなら、行列積 1 回は 1 サイクルで済む。実測はそれより長いので、行列積 1 回には、moving の列の数に比例しない固定の時間があると読める。この測定は、その固定の時間を stationary の読み込みとそれ以外に分けていない。

固定の約 16 µs を引いた時間で比べると、同じ $W$ との積 16 回が、トークンを stationary にした書き方で約 232 µs、重みを stationary にした書き方で約 130 µs である。トークンを stationary にした書き方は、重みを stationary にした書き方の約 1.8 倍の時間がかかった。

この比較は、$[1024, 4096]$ の $W$ を 1 回だけ SBUF に読み込み、トークン 1 つとの積を 16 回繰り返す条件での結果である。どちらの実測も $W$ の読み込みを 1 回分だけ含む。この $W$ は $1024 \times 4096 \times 2$ バイトで 8 MiB あり、1 つの物理コアの DMA の実測である 407 GB/s を上限に置くと、1 回の読み込みは少なくとも約 21 µs かかる。この下限は、トークンを stationary にした書き方でモデルと実測の差として残った約 14 µs より大きい。したがって、読み込みと行列積の一部が重なって進んでいるか、どちらかの見積もりが実際より大きい。固定を引いて 16 で割った積 1 回あたりの時間は、トークンを stationary にした書き方で約 14 µs、重みを stationary にした書き方で約 8 µs である。どちらも読み込みの下限の約 21 µs より短いので、積のたびに重みを HBM から読む decode では、読み込みの時間のほうが大きくなる。

また、重みを stationary にした書き方では、moving の列の数がトークンの数になるので、トークンが増えると行列積 1 回の時間も伸びる。測ったのはトークンが 1 つの場合で、その場合は重みを stationary にした書き方が短かった。トークンが増える形では、2 つの書き方を測って選んでほしい。

# transpose のコスト

レイアウトの選択で避けられなかった transpose には、時間がかかる。Trainium には transpose 専用のエンジンはなく、方法は [TensorE の transpose のモード、DMA の transpose、GpSimd のソフトウェアによる方法の 3 つ](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)である。この本の [`transpose`](https://github.com/littlemex/awsome-aws-neuron/blob/b74215bd4f77743adde2d654abc226f82e643bdf/micro-benchmarks/nki-workshop/kernels/shapes.py#L35-L47) のカーネルは、TensorE の方法を使う。docstring は除いて示す。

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

入力は $T$ 行 $F$ 列の $[T, F]$ で、3 行目と 4 行目でこれを SBUF に読み込む。partition が $T$ である。6 行目のループで、free の方向を 128 列ずつ切り出す。7 行目と 8 行目で、`nc_transpose` に $[T, 128]$ の小片を渡すと、TensorE が転置し、PSUM に $[128, T]$ を書く。`engine=nisa.engine.tensor` が、TensorE で転置する指定である。`nc_transpose` の `dst` は PSUM に取った `pt` で、TensorE の transpose の結果は行列積と同じく PSUM に出る。9 行目と 10 行目で、PSUM の結果を VectorE で SBUF に写し、11 行目で HBM の正しい位置に書く。

$[128, 4096]$ の bf16 をこのカーネルで転置すると、42.2 µs だった。転置の回数は $4096 / 128 = 32$ 回である。読み込むデータは $128 \times 4096 \times 2$ バイトで 1 MiB、書き出すデータも同じ 1 MiB で、合わせて 2 MiB である。1 つの物理コアの DMA の実測である 407 GB/s を上限に置くと、転送は少なくとも約 5 µs かかる。固定の約 16 µs と転送の約 5 µs を引くと、最大で約 21 µs が残る。この約 21 µs には、32 回の転置、32 回の PSUM からのコピー、32 回に分けた書き出しの DMA の命令ごとの固定の時間が含まれ、この測定は内訳を分けていない。書き出しは 1 回が 32 KiB と小さく、この本の測定では DMA の命令 1 つあたりの固定の時間が約 0.8〜0.9 µs あった。どの内訳であっても、この約 21 µs は、レイアウトが合っていれば要らなかった時間である。しかも TensorE で行うと、本来の行列積と同じエンジンを取り合う。

transpose への対策には優先順位がある。1 番目は、レイアウトの設計で transpose そのものを無くすことである。2 番目は、無くせない transpose を安くすることである。転置する前に fp32 から bf16 へ型を落としておくと、PSUM に出る結果も、それを SBUF に写す量も半分になる。PSUM で積み上げる行列積の結果そのものは fp32 のままなので、精度が要る積み上げには影響しない。この本のカーネルは、bf16 のデータを bf16 のまま転置している。3 番目は、転置を DMA の transpose に任せることで、この方法はこの本では測っていない。

# 要素ごとの演算はレイアウトで時間が変わる

レイアウトの差が最もはっきり出るのは、要素ごとの演算である。行列積と違い、要素ごとの演算には縮約がないので、どの次元を partition に置いても答えは同じになる。しかし、エンジンは 128 本の partition を並列に処理するので、partition を何本使うかで時間が大きく変わる。

例として、2 つの入力をそれぞれの重みで混ぜる $a \cdot x + b \cdot h$ を要素ごとに計算する [`elementwise_gate`](https://github.com/littlemex/awsome-aws-neuron/blob/b74215bd4f77743adde2d654abc226f82e643bdf/micro-benchmarks/nki-workshop/kernels/shapes.py#L50-L69) を使う。docstring は除いて示す。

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

4 つの入力を SBUF に読み込み、VectorE の `tensor_tensor` で掛け算を 2 回、足し算を 1 回して、HBM に書き戻す。入力の形 $[R, F]$ の $R$ が partition の数になる。このカーネルを 3 つの形の fp32 で動かした。

![同じ a · x + b · h を、3 つの形で SBUF に置いた図。[1, 8192] は 128 本の partition のうち 1 本だけを使い 44.1 µs、[128, 64] は 128 本すべてを使い 17.2 µs、[128, 8192] は 128 本すべてを長く使い 81.2 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch14-layouts.png)

| 形 | 要素の数 | 使う partition | 実測 | 固定の 16 µs を引いた時間 |
|---|---:|---:|---:|---:|
| $[1, 8192]$ | 8,192 | 1 本 | 44.1 µs | 約 28 µs |
| $[128, 64]$ | 8,192 | 128 本 | 17.2 µs | 約 1 µs |
| $[128, 8192]$ | 1,048,576 | 128 本 | 81.2 µs | 約 65 µs |

最初の 2 行は、要素の数が同じで、置き方だけが違う。$[1, 8192]$ は 1 本の partition に 8192 個を並べ、$[128, 64]$ は 128 本に 64 個ずつを並べる。固定の時間を引くと、前者は約 28 µs、後者は約 1 µs である。後者の約 1 µs は、実測の 17.2 µs から固定の約 16 µs を引いて残る小さな値で、固定の時間の見積もりが少し違うだけで大きく変わる。そのため、2 つの時間を何倍という 1 つの比にはせず、約 28 µs と約 1 µs という 2 つの値として読む。

この差は、VectorE が 1 サイクルに partition あたり 1 要素を処理すると置いた簡単なモデルで説明できる。VectorE は [0.96 GHz で動く](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)ので、1 本の partition に 8192 個を並べた 3 回の演算は、$3 \times 8192 / (0.96 \times 10^9) \approx 25.6$ µs かかる。128 本に 64 個ずつなら、$3 \times 64 / (0.96 \times 10^9) \approx 0.2$ µs で済む。前者の 25.6 µs は、測った約 28 µs に近い。このモデルでは、1 本の partition だけを使うレイアウトは、VectorE が 1 サイクルに処理できる 128 要素のうち 1 要素を使う。

3 行目の $[128, 8192]$ は、要素の数が 128 倍である。それでも時間は約 65 µs で、128 倍にはならない。このモデルでは VectorE の時間は約 25.6 µs で、1 行目の $[1, 8192]$ と同じになる。partition あたりの要素の数が同じだからである。代わりに効いてくるのは DMA である。4 つの入力と 1 つの出力は、合わせて $5 \times 128 \times 8192 \times 4$ バイトで 20 MiB ある。1 つの物理コアの DMA の実測である 407 GB/s を上限に置くと、この転送は少なくとも約 52 µs かかる。この下限と VectorE のモデルの約 25.6 µs を足すと約 77 µs で、固定を引いた実測の約 65 µs を超える。したがって、読み込みと演算の一部が重なって進んでいるか、どちらかの見積もりが実際より大きい。このケースの時間の最も大きい項は、VectorE ではなく DMA である。

同じ現象は、LLM の 1 トークンの decode でも起きる。以下では、隠れ次元の要素が並ぶ方向をチャネルと呼ぶ。1 トークンでトークンを partition に置くと、128 本のうち 1 本しか使わない。同じリポジトリの nki-roofline のカーネルでは、隠れ次元 8192 の要素ごとの演算が、[トークンを partition に置くと 1 トークンでも 453.8 µs かかり、チャネルを partition に置くと 13.9 µs で済んだ](https://github.com/littlemex/awsome-aws-neuron/blob/b74215bd4f77743adde2d654abc226f82e643bdf/micro-benchmarks/nki-roofline/README.md)。この 2 つの値は nki-roofline のカーネルと測り方での値で、上の表の `elementwise_gate` の値とは直接比べられない。要素ごとの演算では、トークンが少ない形のときにチャネルの次元を partition に置く。

# access pattern は表現のための API

ふつうの NumPy 風のスライスでは書けない読み方を表すのが、access pattern である。access pattern は、テンソルの要素を 1 次元に並べたアドレスの上で、どの順に、どの間隔で要素を読むかを、入れ子のループとして書く。各次元は、何要素進むかと何回繰り返すかの組で表す。

この本のカーネルでは、疎な行の章の [`gather_rows`](https://github.com/littlemex/awsome-aws-neuron/blob/b74215bd4f77743adde2d654abc226f82e643bdf/micro-benchmarks/nki-workshop/kernels/models.py#L78-L79) が、次の `dma_copy` で access pattern を使う。

```python
    nisa.dma_copy(dst=t, src=table.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=ix, indirect_dim=0),
                  dge_mode=nisa.dge_mode.swdge)
```

`pattern=[[D, P], [1, D]]` の $D$ は、表の 1 行の要素の数である。最初の組は partition の方向で、HBM の上で $D$ 要素ずつ進みながら 128 回繰り返す。2 つ目の組は free の方向で、1 要素ずつ進みながら $D$ 回繰り返す。これだけなら、$[128, D]$ の連続した行を読むのと同じである。`vector_offset=ix` と `indirect_dim=0` が、partition ごとに読み始める行を、実行時にデータとして渡す行番号 `ix` で決める指定である。詳しくは疎な行の章で扱う。

access pattern は、時間を縮めるための API ではなく、表現のための API である。正しく書けても速くなるとは限らない。たとえば transpose を access pattern で書くと、連続した塊が 1 要素まで小さくなる。次の段落の測定のとおり、DMA は連続した塊が小さいほど同じバイト数に長い時間がかかるので、この書き方は遅くなると見込まれる。連続した読み方ならふつうのスライスで足りる。間隔を空けた読み方、何個かおきの読み方、型を変えた読み直しのように、スライスで書けない読み方が要るときに access pattern を使う。

間隔を空けた読み方そのものが遅いとは限らない点も、測って確かめた。合わせて 16 MiB の fp32 を、128 本の partition に 512 列ずつのタイルで読んだ。1 つのタイルの 256 KiB が HBM の上でひと続きのケースは 65.0 µs、partition ごとの 2 KiB が離れた 128 か所に分かれるケースは 65.9 µs で、差は 0.9 µs だった。遅くなるのは、1 回に運ぶ連続した塊が小さくなるときである。同じ 16 MiB を partition あたり 256 B ずつ読むと、ひと続きのケースも離れたケースも 261.9 µs だった。

# レイアウトの考え方はコアの外へ延びる

どの次元をどこに置くかという問いは、コアをまたいだ並列化にも延びる。1 つのコアの中では、128 本の partition にどの次元を割り当てるかが問題だった。複数のコアに広がると、どの次元をどのコアに分けるかが問題になる。Trainium2 では、2 つの物理コアを 1 つの論理コアにまとめる LNC の設定も、この分け方に関わる。具体的な分け方と、そのときの通信の量は、コアを増やす章と集団通信の章で扱う。

# まとめ

Trainium の上では、どのテンソルも partition × free の 2 次元に置かれる。後の行列積が縮約する次元を partition に、後の集計がまとめる次元を free に置けば、その行列積と集計は transpose なしで書ける。2 つの基準が同じテンソルでぶつかるときは、片方に transpose を入れる。要素ごとの演算では、同じ 8,192 要素の fp32 でも、固定の約 16 µs を除いた時間が、partition を 1 本使う置き方で約 28 µs、128 本使う置き方で約 1 µs だった。要素ごとの演算では、トークンが少ない形のときにチャネルの次元を partition に置く。トークン 1 つと重みの積では、重みを SBUF に置いたまま繰り返す条件で、重みを stationary にした書き方がトークンを stationary にした書き方より短かった。
