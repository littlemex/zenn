---
title: "roofline を実際のカーネルに当てはめる"
---

# はじめに

第 2 章 では、roofline モデルが演算器の性能とメモリの帯域から出せる性能の上限を、この本では時間の下限として読むことを見た。この式を使うには演算の回数 $F$ と転送のバイト数 $B$ を実際のカーネルのコードから数える必要がある。この章では $B$ をどの置き場の間で数えるかを決め、下限の式に隠れたまだ超えられない低い天井を説明したうえで、NKI の行列積のカーネルのコードから $F$ と $B$ を数え、下限を実測と比べる。

# B をどの階層で数えるか

メモリはいくつかの層に分かれており、転送のバイト数 $B$ をどの層の間の転送量で数えるかは上限を出す前に決めておく必要がある。roofline モデルの元の定義は [キャッシュと DRAM の間の転送量](https://doi.org/10.1145/1498765.1498785)で $B$ を数え、キャッシュがよく効けば $B$ は小さくなり演算強度はその分だけ上がる。

この本のカーネルでは、HBM と SBUF の間のデータはコードに書いた DMA の命令 `nisa.dma_copy` が運ぶ。だから $B$ を HBM と SBUF の間で DMA が運ぶバイト数として数え、`nisa.dma_copy` の転送量を足せば出る。元の定義と違い、キャッシュに当たったかどうかを推測しなくてよい。

$B$ には、入力を 1 回ずつ読み出力を 1 回ずつ書く最小のバイト数と、実際のカーネルが運ぶバイト数の 2 つの値があり、SBUF に入りきらず読み直すカーネルでは後者が大きい。この本では上限をどちらの $B$ で出したのかをそのつど書く。

# 屋根の下の低い天井

roofline モデルの元の定義には、屋根の下に引く[もう 1 本低い線](https://doi.org/10.1145/1498765.1498785)、英語で ceiling と呼ぶ天井があり、特定の最適化をしないと超えられない線で、どこまで上がるかの目印になる。Trainium2 では、FP8 の行列積が double_row というモードを使わない限り BF16 と同じ高さの天井に留まることを 第 55 章 で測り、DMA は 1 回の転送が小さいと固定の費用のせいで帯域の線より下の天井に留まることを 第 5 章 で見た。

# 階層ごとの屋根

メモリの階層ごとに転送量と帯域の線を引く拡張は hierarchical roofline と呼ばれる。Trainium の階層は HBM、SBUF、PSUM になるが、演算器は SBUF と PSUM を直接読み書きするため、この本ではその帯域を演算器の性能に含めて扱い、階層を増やす代わりに 第 8 章 で部品ごとに上限を出す拡張を使う。

# コードから F と B を数える

NKI の行列積のカーネルのコードから演算の回数 $F$ と転送のバイト数 $B$ を数え、下限を出して実測と比べる。次は、第 34 章 で詳しく扱う大きな行列積のカーネル [`matmul_tiled`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L32) である。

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

このカーネルは $\mathrm{at}^{\top} \times b$ を計算する。`at` は `[K, M]`、`b` は `[K, N]` でどちらも BF16、出力 `out` は `[M, N]` の FP32 である。`G` と `p` は複数の物理コアへの仕事の分け方で 第 57 章 で扱い、物理コア 1 個では $G = 1$、$p = 0$ である。外側のループ `mi` は出力の行を 128 行ずつ進み、最初に `at` の 128 列分を SBUF の `s` に読み込む。内側のループ `ni` は出力の列を 512 列ずつ進み、`b` の `[K, 512]` を 128 行ずつ読んで `nc_matmul` で `s` と掛け PSUM の `ps` に足し込む。終われば結果を VectorE で PSUM から SBUF へ写し、DMA で `out` へ書く。

$M = N = K = 2048$ のときの $F$ を出す。出力の $M \times N$ 個の要素のそれぞれで、掛け算と足し算を $K$ 回ずつするので、$F$ は次の値になる。

$$
F = 2MNK = 2 \times 2048^3 \approx 1.72 \times 10^{10}\ \text{FLOP}
$$

$B$ は 3 か所の `dma_copy` が運ぶバイト数を足して出す。`at` を読む `dma_copy` は `mi` ごとに別の 128 列を読み、合計で全体を 1 回読む。`b` を読む `dma_copy` は `mi` ループの内側にあるので `mi` が 1 つ進むたびに `b` の全体を読み直し、$M/128 = 16$ 回読まれる。`out` を書く `dma_copy` は出力の全体を 1 回書く。

$$
B = \underbrace{2048^2 \times 2}_{\text{at}} + \underbrace{16 \times 2048^2 \times 2}_{\text{b を 16 回}} + \underbrace{2048^2 \times 4}_{\text{out}} \approx 1.59 \times 10^{8}\ \text{バイト}
$$

このカーネルの実際の演算強度は $F/B \approx 108$ FLOP/バイトになる。入力と出力を 1 回ずつ運ぶ理想の場合の転送量は $2048^2 \times (2 + 2 + 4) \approx 3.36 \times 10^{7}$ バイト、演算強度は $N/4 = 512$ である。108 がそれより小さいのは `b` を 16 回読み直しているからである。

物理コア 1 個の下限を出す。演算性能は BF16 の公開値 79 TFLOPS、帯域は 第 6 章 の実測の約 407 GB/s を最大とみなして使う。407 GB/s は保証された最大値ではなく実測値なので、ここから出す時間は厳密な下限ではなく下限の見積もりである。

$$
\frac{F}{P} = \frac{1.72 \times 10^{10}}{79 \times 10^{12}} \approx 217\ \mu\text{s}, \qquad
\frac{B}{BW} = \frac{1.59 \times 10^{8}}{407 \times 10^{9}} \approx 392\ \mu\text{s}
$$

長い方の約 392 µs がこのカーネルの下限の見積もりである。実際の演算強度の約 108 は物理コア 1 個の分かれ目の約 194 FLOP/バイトより小さく、`b` の読み直しのせいで memory-bound になっている。

# ワークショップ: 2 つのケースのコードを読む

:::message alert
**目標**: `matmul_tiled` が `b` を 16 回読み直すという $B$ の数え方を、推測ではなくコードのループの構造から確かめ、第 2 章 の実測と矛盾しないことを見る。
:::

:::message
**問い**: `b` が本当に 16 回読み直されているかを、憶測ではなくコードから確かめるには、どこを見ればよいだろうか。
:::

:::details 答えの一例
`b` を読む `nisa.dma_copy` が外側のどのループの中にあるかを数える。$n$ 回まわる位置にあれば、その `dma_copy` は $n$ 回実行される。`matmul_tiled` では `mi` ループの内側にあり、`mi` は $M / 128 = 16$ 回まわる。`matmul_resident` ではどのループの中にもないので 1 回で済む。実機のプロファイラで転送回数を直接数える方法もあるが、この章はコードを読むだけで答えが出る。

第 2 章 ですでに `matmul_tiled_2048x2048x2048_grid1` と `matmul_resident_2048x2048x2048` を流し、結果を `/tmp/nkiw-ch02.jsonl` に書いてある。この workshop は新規実行せず、コードから数えた $B$ をその JSON の `device_us_mean` と突き合わせる。
:::

:::details テストコマンド
新しい測定は要らない。付録の準備が終わった trn2.48xlarge で `matmul_tiled` と `matmul_resident` のコードを読み、`b` を読む `dma_copy` がどのループの中にあるかを確かめる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop
grep -n "def matmul_tiled\|for mi\|for ni\|for k\|dma_copy" kernels/shapes.py | sed -n '1,12p'
grep -n "def matmul_resident\|dma_copy" kernels/extras.py
```

`matmul_tiled` の出力で `b` を読む `dma_copy` の行が `for mi` と `for ni` より後ろにあることを確かめ、`matmul_resident` の出力で `dma_copy` がループの外にあることを確かめる。そのうえでコードから数えた $B$ を 第 2 章 の JSON と突き合わせる。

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

コマンドの結果の一例を示す。`B from code` はループの回数だけから数えた推測を含まないバイト数、`bound` は $\max(F/P,\ B/BW)$、`measured` は 第 2 章 の JSON から読んだ値である。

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

コードを読んで数えた $B$ は、第 2 章 の python スクリプトがすでに使っていた値と同じ式になる。どちらも同じ `nisa.dma_copy` をループの構造から数えているからで、偶然ではない。`matmul_tiled` は `mi` ループの内側で $M / 128 = 16$ 回読み直し、`matmul_resident` はどのループの中にもなく SBUF に置いたまま使い回すので 1 回で済む。
:::

# 結果の考察

この章の本質は、カーネルが運ぶバイト数を、憶測ではなくコードのループが何回まわるかという確かめられる事実から数えられることである。入力を何度も読み直す書き方と 1 回だけ読んで使い回す書き方とでは運ぶバイト数が変わり、性能の上限も実測との離れ方も変わる。読み直しの多いカーネルで実測が上限からより遠かった理由は、1 回ごとの転送の大きさや転送と演算の重なりがまだ候補として残っている。この章では演算器と DMA をまとめて 1 つの帯域として扱ったが、実際のコアには TensorE、VectorE、ScalarE、DMA という別々の部品がある。次の章では部品ごとに性能の上限を見積もる方法に広げる。
