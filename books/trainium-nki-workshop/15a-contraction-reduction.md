---
title: "縮約は partition、集計は free に置くレイアウトの基本"
---

# はじめに

128 人のレジ係が横に並んだ店を考える。各レジ係の手元には、自分の担当分のレシートが積まれている。自分のレシートを合計するのは、1 人でできる。しかし、ほかのレジ係の手元には手が届かないので、全員の金額をまとめるには別の仕組みが要る。

この店には、そのための伝票がある。伝票は列の端から端へ流れ、各レジ係は手元の 2 つの数を掛けた値を、伝票の合計に足して次のレジ係へ送る。端に着いた伝票には、全員分の掛け算の合計が書かれている。

Trainium では、レジ係が partition、手元に積まれたレシートの方向が free にあたる。伝票を流す仕組みが、行列積を計算する TensorE である。掛けて足し合わせ、消えていく次元を縮約の次元と呼ぶ。TensorE は partition をまたいで足すので、縮約の次元は partition に置く。一方、合計や最大値のような集計は、1 人の手元で終わるように free に置く。この章では、前者の縮約の置き方を扱う。

# すべては partition × free の 2 次元になる

SBUF と PSUM は、128 本の partition と、それぞれの partition に続く free の方向からなる 2 次元のメモリである。3 次元や 4 次元のテンソルを扱うときも、最後にはどの次元を 128 本の partition に割り当て、残りをどう free の方向に並べるかという選択になる。

NKI では、SBUF のテンソルの最初の次元が partition になる。この本のカーネルは、`nl.ndarray((d, P), buffer=nl.sbuf)` のように、最初の次元を 128 以下にして SBUF のテンソルを作る。この例では $d$ が partition、`P` 個のクエリが free に並ぶ。HBM のテンソルを `dma_copy` で SBUF に写すと、写し先の最初の次元が partition になる。HBM 側のどの次元をそこに対応させるかは、写すときのスライスと HBM に置くときの形で決まる。レイアウトは途中で転置して変えられるが、その分の命令と時間が要るので、後の計算に合う形をあらかじめ HBM に置く時点で決めておくとよい。

# 縮約する次元を partition に置く

TensorE の行列積は、partition の方向に沿って内積を取る。stationary と moving の partition の大きさは[同じでなければならず、128 を超えてはならない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。2 つの入力が共有するこの partition の次元が、第 34 章 で見た縮約の次元である。縮約したい次元が最初から partition に来ていれば、TensorE は SBUF に読み込んだ形のまま、転置を挟まずに `nc_matmul` で縮約できる。

attention のスコア $Q K^\top$ は、ヘッドの次元 $d$ で縮約する。この本の [attention のカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L113-L118)は、クエリとキーを最初から $[d, S]$ の形で受け取る。次はその冒頭である。

```python
    d, S = qt.shape
    scale = 1.0 / float(d) ** 0.5
    out = nl.ndarray((S, d), dtype=nl.float32, buffer=nl.shared_hbm)
    for qi in range(S // P):
        q = nl.ndarray((d, P), dtype=qt.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q, src=qt[:, qi * P:(qi + 1) * P])
```

入力 `qt` は $Q$ を転置した $[d, S]$ である。SBUF の `q` は $[d, 128]$ で、最初の次元、つまり partition が $d$ になる。キーの `kt` も同じ $[d, S]$ の形で受け取る。`q` を stationary、`k` を moving にした行列積が計算するのは次の式である。

$$\mathrm{score}_{m,n} = \sum_{i=1}^{d} q_{i,m}\, k_{i,n}$$

$i$ は 2 つの入力に共通する partition の番号で、足し合わされて消える。残るのは、stationary の free である $m$ と、moving の free である $n$ である。`q` が $[d, 128]$、引用の続きで読み込む `k` が $[d, 512]$ なので、PSUM には $[128, 512]$ のスコアができる。出力の partition はクエリ、free はキーになる。

1 回で縮約が終わるのは $d$ が 128 以下のときである。それより大きければ、第 34 章 のように $d$ を分け、結果を PSUM で足し込む。

![左に qT と kT を、ヘッドの次元 d を partition に置いて並べ、nc_matmul で PSUM に 128 クエリ × 512 キーのスコアを作る。右で、キーの方向である free に沿って最大値を取り、クエリごとに 1 つの値にする](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/layout-contraction-ja.png)
*図 37-1: QK^T のスコア計算で d を partition に置く*

図の左が、この章で扱う縮約である。右は、できたスコアからクエリごとの最大値を求める集計を表す。キーが free に並んでいるので、各 partition は自分の中の値だけを見て最大値を出せる。集計する次元は free に置くのが基本であり、第 38 章 で扱う。

もし $Q$ を $[S, d]$ の形で HBM に置き、そのまま読み込むと、partition はクエリになり、縮約したい $d$ は free に回る。正しいスコアを得るには、行列積の前に転置して $d$ を partition に移す必要がある。第 34 章 の `matmul_tiled` が $A$ を転置した `at` で受け取ったのも、縮約の次元 $K$ を partition に置くための同じ理由からである。

注意したいのは $d = 128$ の場合である。クエリを 128 個ずつ読むと、`q` はどちらの向きでも $[128, 128]$ になり、大きさだけでは間違いに気付けない。各次元が何を表すかまで確かめよう。

# ワークショップ: 行列積の前に転置が要る関数をコードから数える

:::message alert
**目標**: 入力の形から、最初の行列積の前に転置が要るかどうかを予想し、コードの中の命令の順番と比べる。
:::

:::message
**問い**: `rmsnorm_qkv` は $x$ を $[T, H]$ で受け取り、$H$ で縮約する。`attention` は `qt` と `kt` を $[d, S]$ で受け取り、最初の行列積で $d$ を縮約する。最初の行列積の前に転置が要るのはどちらだろうか。理由も答えよう。
:::

:::details 答えの一例
転置が要るのは `rmsnorm_qkv` である。$[T, H]$ のまま読み込むと partition は $T$ になり、縮約したい $H$ が free にあるからである。`attention` は $d$ が最初から partition にあるので、最初の行列積の前には要らない。コードでは、関数ごとに `nisa.nc_transpose(` と `nisa.nc_matmul(` の行番号を調べ、どちらが先にあるかを比べればよい。
:::

:::details テストコマンド
手元の端末にそのまま貼って流す。ソースコードを読むだけなので、クラスタには接続しない。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop
python3 - <<'EOF'
import re, glob

print(f"{'file':20} {'function':20} {'nc_transpose':>12} {'nc_matmul':>9} {'transpose_before_matmul':>24}")
for path in sorted(glob.glob("kernels/*.py")):
    lines = open(path).readlines()
    defs = [i for i, l in enumerate(lines) if re.match(r"^def \w+\(", l)] + [len(lines)]
    for idx in range(len(defs) - 1):
        start, end = defs[idx], defs[idx + 1]
        name = re.match(r"^def (\w+)\(", lines[start]).group(1)
        body = lines[start:end]
        t = [start + j for j, l in enumerate(body) if "nisa.nc_transpose(" in l]
        m = [start + j for j, l in enumerate(body) if "nisa.nc_matmul(" in l]
        if not t and not m:
            continue
        before = bool(m) and any(x < m[0] for x in t)
        print(f"{path:20} {name:20} {len(t):12} {len(m):9} {str(before):>24}")
EOF
```
:::

コマンドの結果の一例を示す。`nc_transpose`、`nc_matmul` は、その命令が関数の中に書かれている箇所の数である。ループの中にあれば、1 か所でも実行時には何度も呼ばれる。`transpose_before_matmul` は、最初の `nc_matmul` より前の行に `nc_transpose` があるかどうかである。

```text
file                 function             nc_transpose nc_matmul transpose_before_matmul
kernels/basics.py    matmul                          0         1                    False
kernels/combine.py   mm_relu                         0         1                    False
kernels/combine.py   two_engines                     0         1                    False
kernels/combine.py   rmsnorm_qkv                     1         1                     True
kernels/extras.py    matmul_resident                 0         1                    False
kernels/extras.py    matvec                          0         2                    False
kernels/models.py    _project                        0         1                    False
kernels/models.py    expert                          1         0                    False
kernels/models.py    attention                       1         2                    False
kernels/shapes.py    matmul_tiled                    0         1                    False
kernels/shapes.py    transpose                       1         0                    False
kernels/shapes.py    matmul_rate                     0         1                    False
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

行列積を直接呼ぶ関数は表の中に［ア］個あり、そのうち最初の行列積より前に転置があるのは［イ］だけである。`attention` には転置が［ウ］か所あり、最初の行列積より［エ］にある。`matmul_tiled`、`matmul_resident`、`mm_relu` には、転置がどれも［オ］か所ある。
:::

:::details 答えと解説
［ア］は 10、［イ］は `rmsnorm_qkv`、［ウ］は 1、［エ］は後ろ、［オ］は 0 である。表の 12 行のうち、`nc_matmul` が 0 の `expert` と `transpose` を除いた 10 個が、行列積を直接呼ぶ関数である。

`attention` の最初の行列積は、`qt` と `kt` が $[d, S]$ の形で渡されるので、転置なしで $d$ を縮約できる。一方、2 つ目の行列積はスコアと値を掛け、キーの次元で縮約する。スコアは $[クエリ, キー]$ の形でできるので、キーを partition に移す転置がここで要る。第 38 章 で詳しく見る。

この表で分かるのは、関数の中の最初の行列積より前に転置があるかどうかだけである。`expert` の `nc_matmul` が 0 なのも、行列積を直接は呼んでいないという意味にすぎない。`matmul_tiled`、`matmul_resident`、`mm_relu`、`matvec`、`matmul_rate` は、縮約したい次元をすでに partition に置いた引数を受け取る関数で、転置を 1 回も呼ばない。
:::

# 結果の考察

TensorE は、partition をまたいで掛け算の結果を足し合わせる。だから、行列積で縮約する次元は partition に置く。入力が最初からその向きなら、すぐに行列積を始められる。違う向きなら、先に転置が要る。

ワークショップでは、多くの関数が、最初の行列積に合う形で入力を受け取っていた。転置を減らす工夫は、カーネルの中だけでなく、入力をどの形で渡すかという約束から始まっている。

それでも、転置をいつも無くせるわけではない。第 26 章 の `rmsnorm_qkv` は、同じ次元をまず集計し、次に縮約する。集計には free、縮約には partition が向いているので、1 つの置き方では両方に合わない。`attention` でも、1 つ目の行列積の結果を次の行列積に渡す前に、向きを変える必要がある。第 38 章 では、このように 2 つの基準がぶつかったとき、どこで転置するかを考える。
