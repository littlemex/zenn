---
title: "縮約は partition、集計は free に置くレイアウトの基本"
---

# はじめに

128 人のレジ係が横に並んだ店を考える。各レジ係の手元には、自分の担当分のレシートが縦に積み上がっていく。レジ係どうしは手元を伸ばして助け合えないので、1 人のレジ係の中でレシートを足し合わせる計算はすぐにできるが、複数のレジ係の売上をまとめて 1 つの数字にするには、誰かがレジ係の間を歩いて金額を集めて回らなければならない。

Trainium のエンジンも同じ形をしている。128 本並んだ partition は 128 人のレジ係にあたり、各 partition の中で奥に伸びる free の方向が、1 人のレジ係が積み上げるレシートにあたる。この章では、どちらの計算をどちらの向きに置けば歩き回らずに済むかを決める基準のうち、縮約する次元を partition に置くという基準を扱う。

# すべては partition × free の 2 次元になる

SBUF と PSUM は、128 本の partition と、それぞれの partition に続く free の方向からなる 2 次元のメモリである。3 次元や 4 次元のテンソルを扱うときも、最後にはどの次元を 128 本の partition に割り当て、残りをどう free の方向に並べるかという選択になる。

NKI では、SBUF のテンソルの最初の次元が partition になる。この本のカーネルは `nl.ndarray((P, ...), buffer=nl.sbuf)` のように、最初の次元を 128 以下にして SBUF のテンソルを作る。HBM のテンソルを `dma_copy` で SBUF に写すと、写し先の最初の次元が partition になる。HBM 側のどの次元をそこに対応させるかは、写すときのスライスと HBM に置くときの形で決まる。レイアウトは、計算の直前ではなく、テンソルを HBM に置く時点で決めておく値である。

# 縮約する次元を partition に置く

TensorE の行列積は、partition の方向に沿って内積を取る。stationary と moving の partition の大きさは[同じでなければならず、128 を超えてはならない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。2 つの入力が共有するこの partition の次元が、第 34 章 で見た縮約の次元である。縮約したい次元が最初から partition に来ていれば、TensorE は SBUF に読み込んだ形のまま、歩き回らずに 1 回の `nc_matmul` で縮約を終えられる。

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
*図 37-1: QK^T のスコア計算で d を partition に置く*

もし $Q$ を $[S, d]$ の形で HBM に置いていたら、SBUF に読み込んだ partition は $S$ になり、縮約したい $d$ は free に回ってしまい、そのまま行列積にはできず、前に transpose を挟む必要がある。第 34 章 の `matmul_tiled` が $A$ を転置した `at` で受け取ったのも、縮約の次元 $K$ を partition に置くための同じ理由からである。

# ワークショップ: 行列積の前に転置が要る関数をコードから数える

:::message alert
**目標**: 縮約する次元を最初から partition に置けていれば行列積の前に転置が要らず、置けていなければ要るという基準が、この本のカーネル全体の実際のコードと一致することを確かめる。
:::

:::message
**問い**: `kernels/` の中で行列積 `nisa.nc_matmul` を呼ぶ関数ごとに、最初の `nc_matmul` より前に転置 `nisa.nc_transpose` が呼ばれているかどうかを調べるには、何を grep すればよいだろうか。
:::

:::details 答えの一例
`kernels/*.py` の関数定義ごとに本体を切り出し、`nisa.nc_transpose(` と `nisa.nc_matmul(` が現れる行番号を数える。最初の `nc_matmul` より前に `nc_transpose` がある関数だけが、行列積の前に転置を挟んでいる。第 26 章 の `rmsnorm_qkv` は $x$ を $[T, H]$ で受け取るのでこれに当てはまり、この章で読んだ attention のスコア計算は `qt`、`kt` を最初から $[d, S]$ で受け取るので当てはまらないはずである。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。カーネルは動かさず、ソースコードだけを読む。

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

コマンドの結果の一例を示す。`nc_transpose`、`nc_matmul` はそれぞれの命令を呼ぶ回数、`transpose_before_matmul` は最初の `nc_matmul` より前に `nc_transpose` があるかどうかである。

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

行列積を呼ぶ関数は表の中に［ア］個あり、そのうち最初の行列積より前に転置があるのは［イ］だけである。`attention` は転置を［ウ］回使うが、最初の行列積の［エ］にある。`matmul_tiled`、`matmul_resident`、`mm_relu` はどれも転置を［オ］回使っている。
:::

:::details 答えと解説
［ア］は 9、［イ］は `rmsnorm_qkv`、［ウ］は 1、［エ］は後ろ、［オ］は 0 である。

`attention` のスコアを計算する最初の行列積は、`qt` と `kt` が HBM に置かれた時点ですでに $[d, S]$ の形で、縮約したい $d$ が partition に来ている。`attention` が使う唯一の転置は、キーを partition に移すためのもので、第 38 章 で見るとおりスコアの行列積のあとに置かれている。`matmul_tiled`、`matmul_resident`、`mm_relu`、`matvec`、`matmul_rate` は、縮約したい次元をすでに partition に置いた引数を受け取る関数で、転置を 1 回も呼ばない。この本のカーネル全体で、受け取った形のままでは縮約の次元が合わず、行列積の前に転置を挟んでいるのは `rmsnorm_qkv` だけである。
:::

# 結果の考察

行列積が縮約する次元を、あらかじめ partition の向きに置いておけば、TensorE は読み込んだ形のまま 1 回の命令で縮約を終えられる。逆の向きに置いてしまうと、計算の前に置き直す手間が要る。ワークショップで確かめたとおり、この本のカーネルの中で、受け取った形のままでは縮約の次元が合わない関数は 第 26 章 の 1 つだけで、残りはどれも転置を挟まずに縮約を終えている。レイアウトを決めるもう 1 つの基準は、合計や最大値をまとめる集計の向きである。第 38 章 では、この集計の基準と縮約の基準が同じテンソルの中でぶつかったときに何が起きるかを見る。
