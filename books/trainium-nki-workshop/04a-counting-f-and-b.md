---
title: "roofline を実際のカーネルに当てはめる"
---

# はじめに

図書館の本を、狭い机で読み比べる場面を考える。A の山と B の山があり、すべての組を見比べたい。机が狭いので A は 16 束に分けて 1 束だけ置き、B は少しずつ借りては机から下ろす。A の束を替えるたびに B を全部借り直すことになり、A は 1 回分で済むのに B は 16 回分になる。

図書館が HBM、机が SBUF、本を運ぶ係が DMA に当たる。見比べる組の数は同じでも、運ぶ量は手順で変わる。第 2 章 の roofline で時間の下限を出すには演算の回数 $F$ と運ぶバイト数 $B$ が要る。この章では実際の行列積のカーネルのコードから $F$ と $B$ を数え、下限を実測と比べる。

# B をどの階層で数えるか

転送のバイト数 $B$ は、どの層の間の転送量で数えるかを下限を出す前に決めておく必要がある。roofline モデルの元の定義は[キャッシュと DRAM の間の転送量](https://doi.org/10.1145/1498765.1498785)で数えるが、この本のカーネルでは HBM と SBUF の間をコードの DMA 命令 `nisa.dma_copy` が運ぶので、その転送量を足して数える。$B$ には、入出力を 1 回ずつ運ぶ最小のバイト数と、実際にカーネルが運ぶバイト数の 2 つの値があり、SBUF に入りきらず読み直すカーネルでは後者が大きい。この本では、時間の下限をどちらの $B$ で出したのかをそのつど書く。

# コードから F と B を数える

次に扱うのは、第 34 章 で詳しく扱う大きな行列積のカーネル [`matmul_tiled`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L32) である。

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

このカーネルは $\mathrm{at}^{\top} \times b$ を計算する。`at` は `[K, M]`、`b` は `[K, N]` でどちらも BF16、出力 `out` は `[M, N]` の FP32 である。`G` と `p` は複数コアでの分担に使う値で 第 57 章 で扱い、物理コア 1 個では $G=1$、$p=0$ である。外側のループ `mi` は出力の行を 128 行ずつ進み `at` の 128 列分を SBUF の `s` に読み込む。内側のループ `ni` は出力の列を 512 列ずつ進み、`b` の `[K, 512]` を 128 行ずつ読んで `s` と掛け PSUM の `ps` に足し込み、終われば VectorE で `out` へ書く。コードの `P` は SBUF のパーティション数 128 で、下限の式の演算性能 $P$ とは別である。

$M = N = K = 2048$ のときの $F$ を出す。出力の $M \times N$ 個の要素のそれぞれで、掛け算と足し算を $K$ 回ずつするので、$F$ は次の値になる。

$$
F = 2MNK = 2 \times 2048^3 \approx 1.72 \times 10^{10}\ \text{FLOP}
$$

$B$ は 3 か所の `dma_copy` が運ぶバイト数の和である。`at` を読む `dma_copy` は `mi` ごとに別の 128 列を読み、全体を 1 回読む。`b` を読む `dma_copy` は `mi` ループの内側にあるので、`mi` が進むたびに全体を読み直し、$M/128 = 16$ 回読まれる。`out` を書く `dma_copy` は出力の全体を 1 回書く。

$$
B = \underbrace{2048^2 \times 2}_{\text{at}} + \underbrace{16 \times 2048^2 \times 2}_{\text{b を 16 回}} + \underbrace{2048^2 \times 4}_{\text{out}} \approx 1.59 \times 10^{8}\ \text{バイト}
$$

このカーネルの実際の演算強度は $F/B \approx 108$ FLOP/バイトになる。入出力を 1 回ずつ運ぶ理想の転送量は $2048^2 \times (2 + 2 + 4) \approx 3.36 \times 10^{7}$ バイトで、演算強度は $N/4 = 512$ である。108 がそれより小さいのは `b` を 16 回読み直しているからである。

物理コア 1 個の下限を出す。演算性能は 第 4 章 で見た TensorE の公開値 79 TFLOPS、帯域は 第 6 章 の実測の約 407 GB/s を使う。407 GB/s は実測値であり保証された最大値ではないので、ここから出す時間は必ず守られる下限ではなく下限の見積もりである。

$$
\frac{F}{P} = \frac{1.72 \times 10^{10}}{79 \times 10^{12}} \approx 217\ \mu\text{s}, \quad
\frac{B}{BW} = \frac{1.59 \times 10^{8}}{407 \times 10^{9}} \approx 392\ \mu\text{s}
$$

長い方の約 392 µs がこのカーネルの下限の見積もりである。演算強度の約 108 は物理コア 1 個の分かれ目の約 194 FLOP/バイトより小さく、`b` の読み直しのせいで memory-bound になっている。

# ワークショップ: 2 つのケースのコードを読む

:::message alert
**目標**: `b` の全体を 16 回読むことを、ループと `src` の添字から説明できるようになる。そのうえで、数えた $B$ から出した時間の下限を実測と比べる。
:::

:::message
**問い**: `b` が本当に 16 回読み直されているかを、憶測ではなくコードから確かめるには、どこを見ればよいだろうか。

実測の時間だけでは `b` の読み直し回数は分からず、回数の根拠はコードから確かめ、実測は下限との差を見るために使う。
:::

:::details 答えの一例
見るのは、`b` を読む `nisa.dma_copy` を囲むループと `src` の添字の 2 つである。この `dma_copy` は `mi`、`ni`、`k` の 3 重ループの中にあり、全部で $16 \times 4 \times 16 = 1024$ 回実行される。添字には `k` と `ni` が現れるので、この 2 つが進むと別の場所を読み、$16 \times 4 = 64$ 個の断片で `b` の全体を 1 回読む。一方 `mi` は添字に現れず、`mi` が進むと同じ 64 個の断片を読み直すので、全体を読む回数は `mi` の回数の 16 回になる。添字に現れるループは読む場所を変え、現れないループは読み直しの回数を増やす。

`matmul_resident` は `b` の全体を先に SBUF へ読み込み、出力の行を進めるループの中では読み直さない。断片に分けて読んでも断片ごとに別の場所を読むので、読む回数は 1 回である。

第 2 章 ですでに `matmul_tiled_2048x2048x2048_grid1` と `matmul_resident_2048x2048x2048` を流し、`/tmp/nkiw-ch02.jsonl` に結果がある。このワークショップでは新しい測定をせず、コードから数えた $B$ をその `device_us_mean` と突き合わせる。
:::

:::details テストコマンド
新しい測定は要らない。付録で取得済みのリポジトリで `matmul_tiled` と `matmul_resident` を読み、`b` を読む `dma_copy` のループを確かめる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop
grep -n "def matmul_tiled\|for mi\|for ni\|for k\|dma_copy" kernels/shapes.py | sed -n '1,12p'
sed -n '/^def matmul_resident/,/^def /p' kernels/extras.py
```

`matmul_tiled` では字下げを見て `b` を読む `dma_copy` がどのループの内側にあるかを確かめる。行が後ろにあるだけでは内側とは言えない。`matmul_resident` ではループの変数がすべて `src` の添字に現れることを確かめ、$B$ を 第 2 章 の JSON と突き合わせる。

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

結果の一例を示す。`B from code` はループの回数から数えたバイト数、`bound` は $\max(F/P,\ B/BW)$、`measured` は 第 2 章 の JSON の値である。

```text
F = 17.18 GFLOP
case                                  B from code[MB]    OI  bound[us]  measured[us]  measured/bound
matmul_tiled_2048x2048x2048_grid1               159.4   108      391.6         543.2            1.39
matmul_resident_2048x2048x2048                   33.6   512      217.5         247.6            1.14
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

2 つのカーネルの $B$ の差は約［ア］MB である。`b` の全体を 1 回読むと約 8.4 MB なので、この差は `b` を余分に［イ］回読んだ量に当たる。$B$ は約 4.7 倍違うのに、bound は約［ウ］倍しか違わない。それは、`matmul_tiled` の bound は［エ］の時間で決まり、`matmul_resident` の bound は［オ］の時間で決まるからである。
:::

:::details 答えと解説
［ア］は 125.8、［イ］は 15、［ウ］は 1.8、［エ］は転送、［オ］は演算である。

`matmul_tiled` は `b` を 16 回、`matmul_resident` は 1 回読むので差は 15 回分になる。$B$ を減らせば転送の時間は短くなるが、演算の時間を下回ると bound は演算の時間で止まる。`matmul_resident` の転送時間は約 82 µs で演算の約 217 µs より短く、これ以上 $B$ を減らしても bound は下がらない。
:::

# 下限に届かない理由の探し方

実測が下限より長いことには、[roofline の元の論文](https://doi.org/10.1145/1498765.1498785)が ceiling と呼ぶもう 1 本の天井が関わる可能性がある。第 5 章 の DMA の固定の費用や、第 55 章 の演算器側の制約がその例である。この本では 第 8 章 で部品ごとに下限を出す。

# 結果の考察

この章の本質は、カーネルが運ぶバイト数が行列の大きさだけでなくループの書き方で決まり、それをコードから数えられることである。見分け方は、転送を囲むループの変数が読む場所の添字に現れるかどうかで、現れれば別の場所を読み、現れなければ同じデータを読み直す。

同じ行列積でも、読み直しの多い書き方では転送が時間の下限を決め、SBUF に置いて使い回す書き方では演算が下限を決めた。転送が決めているなら読み直しを減らせば縮むが、演算が決めているなら、それ以上転送を減らしても下限は下がらない。どちらの実測も下限より長く、読み直しの多い方がより離れていた。下限は、演算と転送が完全に重なり、どちらも最大のスループットで動くと仮定した時間だからである。

この章では時間を演算と転送の 2 つに分けた。実際のコアでは TensorE、VectorE、ScalarE、DMA という別々の部品が仕事を分け合う。次の章では部品ごとに時間の下限を見積もり、どの部品が全体を待たせているかを探す。
