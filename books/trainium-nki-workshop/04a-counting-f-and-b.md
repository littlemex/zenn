---
title: "roofline を実際のカーネルに当てはめる"
---

# はじめに

第 2 章 では、roofline モデルが演算器の性能とメモリの帯域から出せる性能の上限を見積もるモデルであり、この本ではそれを時間の下限として読むことを見た。この式を使うには、演算の回数 $F$ と転送のバイト数 $B$ を、実際のカーネルのコードから数えられる必要がある。この章では、$B$ をどの置き場の間で数えるかを決め、同じ下限の式の中に隠れている、まだ超えられない低い天井を説明する。最後に、NKI の行列積のカーネルのコードから $F$ と $B$ を数え、下限を実測と比べる。

# B をどの階層で数えるか

メモリは、演算器に近くて小さいものから、遠くて大きいものまで、いくつかの層に分かれている。転送のバイト数 $B$ をどの層の間の転送量で数えるかは、上限を出す前に決めておく必要がある。roofline モデルの元の定義は、[キャッシュを通り抜けたあとの、キャッシュと DRAM の間の転送量](https://doi.org/10.1145/1498765.1498785)で $B$ を数える。同じカーネルでも、キャッシュがよく効けば $B$ は小さくなり、演算強度はその分だけ上がる。

この本のカーネルでは、HBM と、演算器が直接読み書きするチップ上のメモリである SBUF の間でデータを運ぶのは、カーネルのコードに書いた DMA の命令 `nisa.dma_copy` である。だから、この本では、$B$ を HBM と SBUF の間で DMA が運ぶバイト数として数える。カーネルのコードの `nisa.dma_copy` の転送量を足せば、$B$ が出る。元の定義の場合と違い、キャッシュに当たったかどうかを推測しなくてよい。

$B$ には 2 つの値がある。1 つは、入力をすべて 1 回ずつ読み、出力を 1 回ずつ書く場合の最小のバイト数である。もう 1 つは、実際のカーネルが運ぶバイト数である。SBUF に入りきらないデータを何度も読み直すカーネルでは、後者のほうが大きい。この本では、上限をどちらの $B$ で出したのかを、そのつど書く。

# 屋根の下の低い天井

roofline モデルの元の定義には、屋根の下に引く[もう 1 本低い線](https://doi.org/10.1145/1498765.1498785)がある。英語で ceiling と呼ぶ天井である。演算の側の天井は、たとえば、複数のデータを 1 つの命令でまとめて計算する SIMD の命令を使わないと超えられない線である。メモリの側の天井は、たとえばデータの置き方を工夫したり、先読みをしたりしないと超えられない線である。天井は、どの最適化をすればどこまで上がるかを示す目印になる。

Trainium2 にも、同じような天井がある。演算の側の例は、FP8 の行列積である。第 4 章 で測ったとおり、通常の FP8 の行列積は BF16 と同じ約 72 TFLOPS に留まり、double_row というモードを使ったときだけ約 2 倍の約 143 TFLOPS に上がった。このモードを使わない FP8 は、BF16 と同じ高さの天井に留まる。メモリの側の例は、DMA の 1 回の転送の大きさである。第 5 章 で見たとおり、転送が小さいと、1 回ごとの固定の費用のせいで帯域が出ず、帯域の線より下の天井に留まる。

# 階層ごとの屋根

メモリの階層ごとに転送量と帯域の線を引き、演算性能の線は共通にする拡張は、hierarchical roofline と呼ばれ、深層学習の GPU のカーネルに[当てはめた例](https://arxiv.org/abs/2009.05257)がある。L1 のキャッシュ、L2 のキャッシュ、HBM のそれぞれで演算強度を出して同じ図に並べると、どの階層の帯域が効いているかが見える。

Trainium では、階層は HBM、SBUF、PSUM になる。ただし、演算器は SBUF と PSUM を直接読み書きする。そこでこの本では、SBUF と PSUM から演算器が読む帯域を、演算器の性能に含めて扱う。階層を増やす代わりに、第 8 章 で、演算器と DMA という部品ごとに上限を出す。この部品ごとの上限は、この本での拡張である。

# コードから F と B を数える

NKI の行列積のカーネルのコードから演算の回数 $F$ と転送のバイト数 $B$ を数え、下限を出して実測と比べる。次は、第 32 章 で詳しく扱う大きな行列積のカーネル [`matmul_tiled`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L32) である。

```python
def matmul_tiled(at, b):
    K, M = at.shape
    N = b.shape[1]
    G = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(M // P):
        s = nl.ndarray((P, K // P, P), dtype=at.dtype, buffer=nl.sbuf)
        for k in range(K // P):
            nisa.dma_copy(dst=s[:, k, :], src=at[k * P:(k + 1) * P, mi * P:(mi + 1) * P])
        for ni in range(p, N // 512, G):
            ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for k in range(K // P):
                m = nl.ndarray((P, 512), dtype=b.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=m, src=b[k * P:(k + 1) * P, ni * 512:(ni + 1) * 512])
                nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=m, accumulate=k > 0)
            c = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)
            nisa.dma_copy(dst=out[mi * P:(mi + 1) * P, ni * 512:(ni + 1) * 512], src=c)
    return out
```

このカーネルは $\mathrm{at}^{\top} \times b$ を計算する。`at` の形は `[K, M]`、`b` の形は `[K, N]` で、どちらも BF16 である。出力 `out` は `[M, N]` の FP32 である。`G` と `p` は、複数の物理コアへの仕事の分け方で、第 53 章 で扱う。ここでは物理コア 1 個の $G = 1$、$p = 0$ として読む。外側のループ `mi` は、出力の行を 128 行ずつ進む。各 `mi` の最初に、`at` の 128 列分を SBUF の `s` に読み込む。内側のループ `ni` は、出力の列を 512 列ずつ進む。各 `ni` では、`b` の `[K, 512]` を 128 行ずつ読み、`nc_matmul` で `s` と掛けて PSUM の `ps` に足し込む。終わったら、結果を VectorE で PSUM から SBUF へ写し、DMA で `out` へ書く。

$M = N = K = 2048$ のときの $F$ を出す。出力の $M \times N$ 個の要素のそれぞれで、掛け算と足し算を $K$ 回ずつするので、$F$ は次の値になる。

$$
F = 2MNK = 2 \times 2048^3 \approx 1.72 \times 10^{10}\ \text{FLOP}
$$

$B$ は 3 か所の `dma_copy` が運ぶバイト数を足して出す。`at` を読む `dma_copy` は、`mi` ごとに別の 128 列を 1 回だけ読み、合計で `at` の全体を 1 回読む。`b` を読む `dma_copy` は `mi` のループの内側にあるので、`mi` が 1 つ進むたびに `b` の全体を読み直す。`mi` は $M/128 = 16$ 回まわるので、`b` は 16 回読まれる。`out` を書く `dma_copy` は、出力の全体を 1 回書く。

$$
B = \underbrace{2048^2 \times 2}_{\text{at}} + \underbrace{16 \times 2048^2 \times 2}_{\text{b を 16 回}} + \underbrace{2048^2 \times 4}_{\text{out}} \approx 1.59 \times 10^{8}\ \text{バイト}
$$

このカーネルの実際の演算強度は $F/B \approx 108$ FLOP/バイトになる。入力と出力を 1 回ずつ運ぶ理想の場合の転送量は $2048^2 \times (2 + 2 + 4) \approx 3.36 \times 10^{7}$ バイトで、演算強度は $N/4 = 512$ である。108 がそれよりずっと小さいのは、`b` を 16 回読み直しているからである。

物理コア 1 個の下限を出す。演算性能には BF16 の公開値の 79 TFLOPS を、帯域には 第 6 章 の実測から出した約 407 GB/s を、最大の帯域とみなして使う。407 GB/s は保証された最大値ではなく実測値なので、ここから出す時間は厳密な下限ではなく、下限の見積もりである。

$$
\frac{F}{P} = \frac{1.72 \times 10^{10}}{79 \times 10^{12}} \approx 217\ \mu\text{s}, \qquad
\frac{B}{BW} = \frac{1.59 \times 10^{8}}{407 \times 10^{9}} \approx 392\ \mu\text{s}
$$

長い方の約 392 µs が、このカーネルの下限の見積もりである。実際の演算強度の約 108 は、物理コア 1 個の分かれ目の約 194 FLOP/バイトより小さいので、このカーネルは `b` の読み直しのせいで memory-bound になっている。

# ワークショップ: 2 つのケースのコードを読む

:::message alert
**目標**: `matmul_tiled` が `b` を 16 回読み直すという $B$ の数え方を、推測ではなくコードのループの構造から確かめ、第 2 章 の実測と矛盾しないことを見る。
:::

:::message
**問い**: `b` が本当に 16 回読み直されているかを、憶測ではなくコードから確かめるには、どこを見ればよいだろうか。
:::

:::details 答えの一例
`b` を読む `nisa.dma_copy` が、外側のどのループの中にあるかを数える。ループが $n$ 回まわる位置にあれば、そこにある `dma_copy` は $n$ 回実行される。`matmul_tiled` では、`b` を読む `dma_copy` は外側の `mi` ループの内側にあり、`mi` は $M / 128 = 16$ 回まわる。`matmul_resident` では、`b` を読む `dma_copy` がどのループの中にもないので 1 回で済む。別のやり方として、実機でプロファイラを使い DMA の転送回数を直接数える方法もあるが、この章ではコードを読むだけで答えが出る。

第 2 章 ですでに `matmul_tiled_2048x2048x2048_grid1` と `matmul_resident_2048x2048x2048` を流し、結果を `/tmp/nkiw-ch02.jsonl` に書いてある。この章の workshop は、新しくケースを流すのではなく、コードから数えた $B$ を、その JSON の `device_us_mean` と突き合わせる。
:::

:::details テストコマンド
新しい測定は要らない。付録の章の準備が終わった trn2.48xlarge の上で、`matmul_tiled` と `matmul_resident` のコードを読み、`b` を読む `dma_copy` がどのループの中にあるかを確かめる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop
grep -n "def matmul_tiled\|for mi\|for ni\|for k\|dma_copy" kernels/shapes.py | sed -n '1,12p'
grep -n "def matmul_resident\|dma_copy" kernels/extras.py
```

`matmul_tiled` の出力で、`b` を読む `dma_copy` の行が `for mi` より後ろ、`for ni` より後ろにあることを確かめる。`matmul_resident` の出力で、`dma_copy` がループの外にあることを確かめる。そのうえで、コードから数えた $B$ を 第 2 章 の JSON と突き合わせる。

```bash
python3 - <<'EOF'
import json
N = 2048
P, BW = 79e12, 407e9
F = 2 * N ** 3
B_FROM_CODE = {
    "matmul_tiled_2048x2048x2048_grid1": N * N * 2 + 16 * N * N * 2 + N * N * 4,
    "matmul_resident_2048x2048x2048": N * N * (2 + 2 + 4),
}
print(f"F = {F / 1e9:.2f} GFLOP")
print(f"{'case':36} {'B from code[MB]':>16} {'OI':>5} {'bound[us]':>10} {'measured[us]':>13} {'measured/bound':>15}")
for line in open("/tmp/nkiw-ch02.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    b = B_FROM_CODE[r["case"]]
    bound = max(F / P, b / BW) * 1e6
    t = r["device_us_mean"]
    print(f"{r['case']:36} {b / 1e6:16.1f} {F / b:5.0f} {bound:10.1f} {t:13.1f} {t / bound:15.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`B from code` は、ループの回数だけから数えた、推測を含まないバイト数である。`bound` は $\max(F/P,\ B/BW)$ で、`measured` は 第 2 章 の JSON から読んだ値である。

```text
F = 17.18 GFLOP
case                                  B from code[MB]    OI  bound[us]  measured[us]  measured/bound
matmul_tiled_2048x2048x2048_grid1               159.4   108      391.6         616.3            1.57
matmul_resident_2048x2048x2048                   33.6   512      217.5         249.0            1.14
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

コードから数えた `matmul_tiled` の $B$ は約［ア］MB で、これは `b` を読む `dma_copy` が `mi` ループの中にあり、`mi` が［イ］回まわることから出てくる。この $B$ を使って出した bound と measured/bound の比は、第 2 章 ですでに見た値と［ウ］。
:::

:::details 答えと解説
［ア］は 159.4、［イ］は 16、［ウ］は変わらない、である。

コードを読んで数えた $B$ は、第 2 章 の python スクリプトがすでに使っていた値と同じ式になる。これは偶然ではなく、どちらも同じ `nisa.dma_copy` の呼び出しをループの構造から数えているからである。`matmul_tiled` では `b` を読む `dma_copy` が `mi` ループの内側にあり、`mi` が $M / 128 = 16$ 回まわる分だけ `b` の全体が読み直される。`matmul_resident` では、`b` を読む `dma_copy` がどのループの中にもなく、SBUF に置いたまま使い回すので 1 回で済む。
:::

# 結果の考察

この章の本質は、カーネルが運ぶバイト数を、憶測ではなくコードのループが何回まわるかという、確かめられる事実から数えられることである。同じ演算の回数でも、入力を何度も読み直す書き方と、1 回だけ読んで使い回す書き方とでは、運ぶバイト数が変わり、性能の上限も実測との離れ方も変わる。読み直しの多いカーネルで実測が上限からより遠かったのは、1 回ごとの転送の大きさや、転送と演算がどれだけ重なっているかが、まだ候補として残っているからである。この章では、演算器と DMA をまとめて 1 つの帯域として扱ったが、実際のコアには TensorE、VectorE、ScalarE、DMA という別々の部品がある。次の章では、部品ごとに性能の上限を見積もる方法に広げる。
