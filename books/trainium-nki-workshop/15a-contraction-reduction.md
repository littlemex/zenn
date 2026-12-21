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

# 結果の考察

行列積が縮約する次元を、あらかじめ partition の向きに置いておけば、TensorE は読み込んだ形のまま 1 回の命令で縮約を終えられる。逆の向きに置いてしまうと、計算の前に置き直す手間が要る。レイアウトを決めるもう 1 つの基準は、合計や最大値をまとめる集計の向きである。第 38 章 では、この集計の基準と縮約の基準が同じテンソルの中でぶつかったときに何が起きるかを見る。
