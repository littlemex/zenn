---
title: "レイアウト: どの次元を partition に置くか"
---

# はじめに

前の章では、大きな行列を 128 × 512 のタイルに刻んだ。この章では、もう 1 歩踏み込み、テンソルのどの次元を partition に置き、どの次元を free に残すかという選択そのものを扱う。この選択をレイアウトと呼ぶ。同じ計算でも、レイアウトの選び方 1 つで、transpose が要るかどうか、集計が素直に書けるかどうか、エンジンの 128 本の列を使い切れるかどうかが決まる。

この章を読み終えると、読者は次のことができるようになる。行列積の前に、縮約する次元を partition に置くレイアウトを選ぶこと。集計したい次元を free に置くこと。どうしても必要な transpose を、TensorE と PSUM で書くこと。そして、要素ごとの演算で、partition を 1 本しか使わないレイアウトと 128 本使うレイアウトの差を、測った時間から説明することである。

# すべては partition × free の 2 次元になる

SBUF と PSUM は、128 個の partition と、それぞれの partition に続く free の方向からなる 2 次元のメモリである。3 次元や 4 次元のテンソルを扱うときも、最後にはどの次元を 128 個の partition に割り当て、残りをどう free の方向に並べるかという選択になる。

NKI では、SBUF のテンソルの最初の次元が partition になる。この本のカーネルは、`nl.ndarray((P, ...), buffer=nl.sbuf)` のように、最初の次元を 128 以下にして SBUF のテンソルを作る。HBM のテンソルを `dma_copy` で SBUF に写すと、写し先の最初の次元が partition になる。HBM 側のどの次元をそこに対応させるかは、写すときのスライスと、HBM に置くときの形で決まる。

たとえば、attention のクエリ $Q$ を、ヘッドの次元 $d = 128$ と系列の長さ $S$ の 2 次元で持つとする。置き方は 2 通りある。$d$ を partition に置いて $[d, S]$ とするか、$S$ を partition に置いて $[S, d]$ とするかである。どちらも数学的には同じ行列を表す。しかし、次の計算がどの次元を縮約し、どの次元を集計するかによって、片方は素直に計算でき、もう片方は余計な transpose が要る。レイアウトの設計とは、この選択を計算の直前に慌てて決めるのではなく、テンソルを HBM に置く時点から決めておくことである。

# 縮約する次元を partition に置く

TensorE の行列積は、partition の方向に沿って内積を取る。[nc_matmul の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)によると、stationary と moving の partition の大きさは同じでなければならず、128 を超えてはならない。2 つの入力が共有する partition の次元が、縮約の次元になる。したがって、縮約したい次元が最初から partition に来ていれば、TensorE は SBUF に読み込んだ形のまま行列積ができる。

attention のスコア $Q K^\top$ は、ヘッドの次元 $d$ で縮約する。この本の attention のカーネルは、クエリとキーを最初から $[d, S]$ の形で受け取る。

```python
    d, S = qt.shape
    scale = 1.0 / float(d) ** 0.5
    out = nl.ndarray((S, d), dtype=nl.float32, buffer=nl.shared_hbm)
    for qi in range(S // P):
        q = nl.ndarray((d, P), dtype=qt.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q, src=qt[:, qi * P:(qi + 1) * P])
```

[kernels/models.py の attention](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L113-L118) の冒頭である。

1 行目で、入力 `qt` の形から $d$ と $S$ を取り出す。`qt` は $Q$ を転置した $[d, S]$ である。5 行目と 6 行目で、128 個のクエリの分を SBUF に読み込む。SBUF の `q` は $[d, 128]$ で、最初の次元、つまり partition が $d$ になる。キーの `kt` も同じ $[d, S]$ の形で受け取り、512 個ずつ $[d, 512]$ として読み込む。すると、`q` を stationary、`k` を moving にした行列積で、$d$ に沿った内積がそのまま計算され、PSUM に $[128, 512]$ のスコアができる。

![左に qT と kT を、ヘッドの次元 d を partition に置いて並べ、nc_matmul で PSUM に 128 クエリ × 512 キーのスコアを作る。右で、キーの方向である free に沿って最大値を取り、クエリごとに 1 つの値にする](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch14-contraction-layout.png)

もし $Q$ を $[S, d]$ の形で HBM に置いていたら、SBUF に読み込んだときの partition は $S$ になり、縮約したい $d$ は free に回る。そのまま行列積にはできないので、前に transpose を挟む必要がある。同じ答えでも、レイアウトの選び方 1 つで transpose の有無が変わる。

前の章の `matmul_tiled` が $A$ を転置した `at` で受け取ったのも、同じ理由である。縮約の次元 $K$ を partition に置くために、$A$ を $[K, M]$ の形で渡している。Expert のカーネルも、入力のトークンを $[H, T]$ の形で受け取り、次の小さな関数で隠れ次元 $H$ を partition に並べ直してから使う。

```python
def _rows_to_partitions(xt):
    K, T = xt.shape
    s = nl.ndarray((P, K // P, T), dtype=xt.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=s[:, k, :], src=xt[k * P:(k + 1) * P, :])
    return s
```

[kernels/models.py の _rows_to_partitions](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L8-L14) から docstring を除いて引用した。$K$ が 128 より大きいときは、128 ずつのブロックを free の方向の 2 番目の次元に並べる。`s[:, k, :]` が $k$ 番目のブロックで、行列積ではこれを 1 つずつ stationary に渡し、PSUM に積み上げる。

# 集計する次元を free に置く

レイアウトを決めるときに効くもう 1 つの制約は、合計や最大値を取る集計の向きである。[tensor_reduce の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.tensor_reduce.html)には、`tensor_reduce` は free の次元に沿った集計だけに対応し、partition の次元である 0 番目の軸は集計できないと書かれている。したがって、あとで集計したい次元は free に置いておく。

attention の softmax は、この制約に合うようにレイアウトが選ばれている。前の節の行列積で、PSUM のスコアは partition がクエリ、free がキーになっている。softmax で必要なのは、クエリごとに、すべてのキーにわたる最大値と合計である。集計する次元はキーで、それがちょうど free に来ているので、次の 1 行で書ける。

```python
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ps, axis=1)
```

[kernels/models.py の attention](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L128-L128) の 1 行である。`data=ps` は PSUM の $[128, 512]$ のスコアで、`axis=1` が free の次元を指す。結果の `mx` は $[128, 1]$ で、クエリごとのこのブロックの中の最大値である。VectorE は PSUM を直接読めるので、スコアを SBUF に写さずに集計できる。

ここまでで、レイアウトを決める 2 つの基準がそろった。1 つ目は、後の行列積が縮約する次元を partition に置くことである。2 つ目は、後の集計がまとめたい次元を free に置くことである。attention のスコアでは、行列積の縮約が $d$、集計がキーなので、2 つの基準は競合しない。2 つの基準が同じテンソルの中でぶつかることもある。そのときは、どちらの代わりの手のほうが安いかを見て、片方で transpose を払う。

## partition の方向に集計したいとき

layernorm の分散のように、partition の方向にまとめた値が必要になることがある。`tensor_reduce` の文書は、その場合の代わりの手を 2 つ挙げている。1 つは、入力のタイルを `nc_transpose` で転置してから `tensor_reduce` で集計する方法である。もう 1 つは、すべての要素が 1 の $[128, 1]$ のタイルを stationary にして、入力のタイルを moving にした `nc_matmul` を使う方法である。

後者が成り立つ理由は、行列積が partition の方向に沿った内積だからである。stationary の列がすべて 1 なら、その内積は、moving の各列について 128 個の partition の値を足し合わせたものになる。結果は $1 \times F$ の行になり、partition の方向の合計が free の方向に並ぶ。集計を行列積に置き換える、という定石である。

# stationary と moving の割り当て

行列積の 2 つの入力のどちらを stationary にし、どちらを moving にするかも、レイアウトの選択の 1 つである。nc_matmul の文書によると、プロファイラの上では、1 回の `nc_matmul` は stationary を読み込む命令と、moving を流して掛ける命令の 2 つに分かれる。

この本の測定では、行列積の時間は moving の列の数で決まり、stationary の列の数では変わらなかった。stationary を $[1024, 128]$ と $[1024, 1]$ の 2 通りにし、moving を $[1024, 512]$ にした行列積は、1 つの物理コアでどちらも 28.0 µs だった。同じリポジトリの [nki-roofline の測定](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-roofline/README.md)でも、moving の列を 128 から 512 に増やすと 1 列あたり TensorE の 1 サイクルずつ時間が伸び、stationary の列を 1 から 128 に変えても時間は同じだった。

LLM の decode のように、トークンの数が少なく重みの列が多い形では、この性質が効く。トークンを stationary に、重みを moving に置くと、TensorE の時間は重みの列の数で決まり、トークンの数にはほとんどよらない。逆に、重みを stationary に、トークンを moving に置くと、1 回あたりに流す列は少なくなるが、重みの 128 × 128 のブロックごとに stationary を読み込み直すことになる。どちらが速いかは、stationary を読み込む命令の時間で決まるが、この本ではまだその時間を測っていない。

<!-- NEED-CASE: 同じ [4096, 1] x [4096, 2048] の行列ベクトル積を、(a) トークンを stationary [128, 1]、重みを moving [128, 512] で 4 × 32 回、(b) 重みを stationary [128, 128]、トークンを moving [128, 1] で 32 × 16 回、の 2 通りで書き、1 つの物理コアで時間を比べる。 -->

# transpose の代金

レイアウトの選択を誤ると transpose が要る、と述べた。Trainium には transpose 専用のエンジンはない。[Trainium2 のアーキテクチャの文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)は、transpose の方法として、TensorE の transpose のモード、DMA の transpose、GpSimd のソフトウェアによる方法の 3 つを挙げている。この本のカーネルは、TensorE の方法を使う。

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

[kernels/shapes.py の transpose](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/shapes.py#L35-L47) から docstring を除いて引用した。

3 行目と 4 行目で、入力 $[T, F]$ を SBUF に読み込む。partition が $T$ である。6 行目のループで、free の方向を 128 列ずつ切り出す。7 行目と 8 行目で、`nc_transpose` に $[T, 128]$ の小片を渡すと、TensorE が転置し、PSUM に $[128, T]$ を書く。`engine=nisa.engine.tensor` が、TensorE で転置する指定である。TensorE の transpose は、単位行列との行列積と同じ経路を通るので、結果は PSUM に出る。9 行目と 10 行目で、PSUM の結果を VectorE で SBUF に写し、11 行目で HBM の正しい位置に書く。

$[128, 4096]$ の bf16 をこのカーネルで転置すると、1 つの物理コアで 42.2 µs だった。転置の回数は $4096 / 128 = 32$ 回である。読み書きするデータは合わせて 2 MiB で、407 GB/s なら約 5 µs で運べる。固定の 16 µs と転送の 5 µs を引いても約 21 µs が残り、これは 32 回の転置と PSUM からのコピーが連なる時間である。transpose は、正しいレイアウトを得るために必要だが、答えには直接寄与しない仕事である。しかも TensorE で行うと、本来の行列積と同じエンジンを取り合う。

transpose への対策には優先順位がある。1 番目は、レイアウトの設計で transpose そのものを無くすことである。2 番目は、無くせない transpose を安くすることである。転置する前に fp32 から bf16 へ型を落としておくと、PSUM に出る結果も、それを SBUF に写す量も半分になる。PSUM で積み上げる行列積の結果そのものは fp32 のままなので、精度が要る積み上げには影響しない。この本のカーネルは、bf16 のデータを bf16 のまま転置している。3 番目は、大きく連続した転置を、DMA の transpose に任せることである。

# 要素ごとの演算はレイアウトで速さが変わる

レイアウトの差が最もはっきり出るのは、要素ごとの演算である。行列積と違い、要素ごとの演算には縮約がないので、どの次元を partition に置いても答えは同じになる。しかし、エンジンは 128 個の partition を並列に処理するので、partition を何本使うかで時間が大きく変わる。

例として、2 つの入力をそれぞれの重みで混ぜる $a \cdot x + b \cdot h$ を、要素ごとに計算するカーネルを使う。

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

[kernels/shapes.py の elementwise_gate](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/shapes.py#L50-L69) から docstring を除いて引用した。4 つの入力を SBUF に読み込み、VectorE の `tensor_tensor` で掛け算を 2 回、足し算を 1 回して、HBM に書き戻す。入力の形 $[R, F]$ の $R$ が partition の数になる。このカーネルを 3 つの形の fp32 で動かした。

![同じ a · x + b · h を、3 つの形で SBUF に置いた図。[1, 8192] は 128 本の partition のうち 1 本だけを使い 44.1 µs、[128, 64] は 128 本すべてを使い 17.2 µs、[128, 8192] は 128 本すべてを長く使い 81.2 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch14-layouts.png)

| 形 | 要素の数 | 使う partition | 実測 | 固定の 16 µs を引いた時間 |
|---|---:|---:|---:|---:|
| $[1, 8192]$ | 8,192 | 1 本 | 44.1 µs | 約 28 µs |
| $[128, 64]$ | 8,192 | 128 本 | 17.2 µs | 約 1 µs |
| $[128, 8192]$ | 1,048,576 | 128 本 | 81.2 µs | 約 65 µs |

最初の 2 行は、要素の数が同じで、置き方だけが違う。$[1, 8192]$ は 1 本の partition に 8192 個を並べ、$[128, 64]$ は 128 本に 64 個ずつを並べる。固定の時間を引くと、前者は約 28 µs、後者は約 1 µs で、20 倍以上の差がある。

この差は、VectorE が 1 サイクルに partition あたり 1 要素を処理すると置いた簡単なモデルで説明できる。VectorE は 0.96 GHz で動くので、1 本の partition に 8192 個を並べた 3 回の演算は、$3 \times 8192 / (0.96 \times 10^9) \approx 25.6$ µs かかる。128 本に 64 個ずつなら、$3 \times 64 / (0.96 \times 10^9) \approx 0.2$ µs で済む。前者の 25.6 µs は、測った約 28 µs に近い。1 本の partition しか使わないレイアウトは、残りの 127 本を遊ばせ、VectorE の速さの 128 分の 1 しか使わない。

3 行目の $[128, 8192]$ は、要素の数が 128 倍である。それでも時間は約 65 µs で、128 倍にはならない。このモデルでは VectorE の時間は約 25.6 µs で、1 行目の $[1, 8192]$ と同じになる。partition あたりの要素の数が同じだからである。代わりに効いてくるのは DMA で、4 つの入力と 1 つの出力を合わせた 20 MiB を 407 GB/s で運ぶと約 52 µs かかる。このケースは、VectorE ではなく DMA の側で律速されていると読める。

同じ現象は、LLM の 1 トークンの decode でも起きる。[nki-roofline の測定](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-roofline/README.md)では、隠れ次元 8192 の同じ要素ごとの演算を、トークンを partition に置くと 1 トークンでも 453.8 µs かかり、チャネルを partition に置くと 13.9 µs で済んだ。1 トークンでトークンを partition に置くと、128 本のうち 1 本しか使わないからである。トークンが少ない形では、チャネルの次元を partition に置く。

# access pattern は表現のための API

ふつうの NumPy 風のスライスでは書けない読み方を表すのが、access pattern である。SBUF の partition は、それぞれが独立した 1 次元のアドレスの空間を持つ。access pattern は、この空間の中で、どの順に、どの間隔で要素を読むかを、入れ子のループとして書く。各次元は、何要素進むかと何回繰り返すかの組で表す。

この本のカーネルでは、疎な行の章の `gather_rows` が access pattern を使う。

```python
    nisa.dma_copy(dst=t, src=table.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=ix, indirect_dim=0),
                  dge_mode=nisa.dge_mode.swdge)
```

[kernels/models.py の gather_rows](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/models.py#L78-L79) の 1 行である。`pattern=[[D, P], [1, D]]` の最初の組は partition の方向で、HBM の上で $D$ 要素ずつ進みながら 128 回繰り返す。2 つ目の組は free の方向で、1 要素ずつ進みながら $D$ 回繰り返す。これだけなら、$[128, D]$ の連続した行を読むのと同じである。`vector_offset=ix` と `indirect_dim=0` が、partition ごとに読み始める行を、実行時にデータとして渡す行番号 `ix` で決める指定である。詳しくは疎な行の章で扱う。

access pattern について大事なのは、これが速さのための API ではなく、表現のための API だということである。正しく書けても速くなるとは限らない。たとえば transpose を access pattern で書くと、1 要素ずつの小さな転送が大量に生まれて遅くなりがちで、DMA の transpose のほうが向いている。連続した読み方ならふつうのスライスで足りる。間隔を空けた読み方、何個かおきの読み方、型を変えた読み直しのように、スライスで書けない読み方が要るときに access pattern を使う。

間隔を空けた読み方そのものが遅いとは限らない点も、測って確かめた。128 個の partition に 2048 列の fp32 を読むとき、各 partition の 2 KiB が HBM の上で連続しているケースは 65.0 µs、partition ごとに離れた場所から読むケースは 65.9 µs で、差はほとんどなかった。DMA の章で見たとおり、遅くなるのは 1 回に運ぶ連続した塊が小さくなるときである。

# レイアウトの考え方はコアの外へ延びる

ここまでは 1 つのコアの中の話だった。どの次元をどこに置くかという同じ問いは、コアをまたいだ並列化にも延びる。1 つのコアの中では、128 本の partition にどの次元を割り当てるかが問題だった。複数のコアに広がると、どの次元をどのコアの群れに分けるかが問題になる。

並列に使うコアの数は、いくつかの分け方の積で決まる。データを分ける data parallel、層を分ける pipeline parallel、重みと計算を分ける tensor parallel、系列を分ける context parallel の 4 つを掛けたものが、使う数になる。Trainium2 では、2 つの物理コアを 1 つの論理コアにまとめる LNC の設定もこの数え方に関わる。具体的な分け方と、そのときの通信の量は、コアを増やす章と集団通信の章で扱う。

# まとめ

Trainium の上では、どのテンソルも partition × free の 2 次元に置かれる。後の行列積が縮約する次元を partition に、後の集計がまとめる次元を free に置けば、transpose なしで素直に書ける。要素ごとの演算では、partition を何本使うかで時間が桁で変わるので、トークンが少ない形ではチャネルの次元を partition に置く。
