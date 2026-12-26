---
title: "行列積が大きくなるほど転送の読み直しが効いてくる"
---

# はじめに

小さな机で、何章もある報告書を書くとする。どの章を書くにも、棚にある参考書の全巻が要る。しかし机には全巻を置けないので、1 章書くたびに、全巻を少しずつ棚から運び直す。章が 2 倍になれば同じ本を運ぶ回数も 2 倍になり、参考書も厚くなれば運ぶ量はさらに増える。

`matmul_tiled` でも同じことが起きる。机が SBUF、棚が HBM、参考書が入力の行列 $B$、報告書の 1 章が出力の 128 行のまとまりである。第 34 章 で測った大きさでは、まとまりが 1 つだけなので読み直しは起きなかった。

本来の行列積は、大きくするほど運んだデータ 1 バイトあたりの演算が増え、転送の負担は軽くなる。では、読み直しがあるとどうなるだろうか。この章では、転送量を式で予想し、2 つの大きさを実機で測って確かめる。

TensorE が休まず動いたときにかかる時間を TensorE の最短時間、DMA が帯域いっぱいで運び続けたときにかかる時間を DMA の最短時間と呼ぶ。両方が完全に重なって動いても実行時間は長い方より短くならないので、長い方に起動の固定費を足した値を実行時間の下限とする。

入力 $A$、$B$ の 1 要素は 2 バイト、出力 $C$ の 1 要素は 4 バイトである。`matmul_tiled` は出力を 128 行ずつのまとまりに分け、まとまりごとに $B$ を全部読むので、HBM の転送量は次の式になる。

$$
D = \underbrace{2MK}_{A} + \underbrace{\frac{M}{128} \times 2NK}_{B} + \underbrace{4MN}_{C}
$$

$B$ を 1 回だけ読めば済むなら $M/128$ は 1 になる。$M = N = K = 1024$ では $2 + 8 \times 2 + 4 = 22$ MiB で、最小の量は $2 + 2 + 4 = 8$ MiB である。

# ワークショップ: 2 つの大きさで転送量の膨らみ方を比べる

:::message alert
**目標**: `matmul_tiled` を大きくすると、転送量が必要最小の量の何倍に膨らむかを式で予想し、そのために実行時間の下限が DMA で決まり続けることを実機で確かめる。
:::

:::message
**問い**: $M$、$N$、$K$ をすべて 2 倍にすると、行列積の回数、$A$ と $C$ の転送量、$B$ の転送量はそれぞれ何倍になるだろうか。その予想は、どの 2 つの大きさを測れば確かめられるだろうか。
:::

:::details 答えの一例
行列積の回数は 8 倍、$A$ と $C$ の転送量は 4 倍になる。$B$ は大きさが 4 倍、読む回数が 2 倍なので 8 倍になる。$1024 \times 1024 \times 1024$ と $2048 \times 2048 \times 2048$ を測れば確かめられる。別の確かめ方として、$B$ を 1 回だけ読む場合の転送量でも下限を計算し、今の下限と比べる方法がある。$2048^3$ では DMA の時間が約 392 µs から約 82 µs に縮み、TensorE の約 218 µs より短くなる。どちらも起動の固定費を除いた値で、読み直しを無くせば下限を決める側が DMA から TensorE に入れ替わる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて端末からそのまま貼って流す。1 つ目のコマンドで 2 つの大きさを実行し JSON を `/tmp/nkiw-tiled-scaling.jsonl` に書く。2 つ目は固定費の目安として `copy_f512` を測り `/tmp/nkiw-launch.jsonl` に書き、表のスクリプトはこの値を 2 つの最短時間のそれぞれに足す。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_tiled_1024x1024x1024 matmul_tiled_2048x2048x2048 2>/dev/null" | tee /tmp/nkiw-tiled-scaling.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
import re
STARTUP = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
CLOCK = 2.4e9
BW = 407e9
B_BYTES = {
    "matmul_tiled_1024x1024x1024": 22 * 2**20,
    "matmul_tiled_2048x2048x2048": 152 * 2**20,
}
def mmcount(case):
    M, N, K = map(int, re.search(r"(\d+)x(\d+)x(\d+)$", case).groups())
    return (M // 128) * (N // 512) * (K // 128)

print(f"{'case':32} {'correct':>7} {'TE_bound[us]':>12} {'DMA_bound[us]':>13} {'bound[us]':>9} {'boundby':>8} {'measured[us]':>12} {'measured/bound':>14}")
for line in open("/tmp/nkiw-tiled-scaling.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    n = mmcount(r["case"])
    te_bound = n * 512 / CLOCK * 1e6 + STARTUP
    dma_bound = B_BYTES[r["case"]] / BW * 1e6 + STARTUP
    bound = max(te_bound, dma_bound)
    side = "TensorE" if te_bound >= dma_bound else "DMA"
    t = r["device_us_mean"]
    print(f"{r['case']:32} {str(r['correct']):>7} {te_bound:12.1f} {dma_bound:13.1f} {bound:9.1f} {side:>8} {t:12.1f} {t / bound:14.2f}")
EOF
```
:::

手元の表に出るのは下の 2 行である。1 行目は、比べるために 第 34 章 の結果を書き足したものである。`TE_bound`/`DMA_bound` は最短時間に固定費を足した値、`bound` は大きい方、`boundby` はどちらで決まったかで、最後の列は実測が `bound` の何倍かを表す。

```text
case                             correct TE_bound[us] DMA_bound[us] bound[us]  boundby measured[us] measured/bound
matmul_tiled_128x512x1024           True         16.2          18.3      18.3      DMA         25.1           1.37
matmul_tiled_1024x1024x1024         True         41.7          71.1      71.1      DMA         84.8           1.19
matmul_tiled_2048x2048x2048         True        232.8         406.0     406.0      DMA        543.0           1.34
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$2048^3$ の下限を決めているのは［ア］である。出力は 128 行ずつ［イ］個のまとまりに分かれ、まとまりごとに $B$ の 8 MiB を全部読むので、$B$ だけで［ウ］MiB を運ぶ。$A$、$B$、$C$ を合わせた全体の転送量は、必要最小の 32 MiB の約［エ］倍である。`measured/bound` は約［オ］倍だが、この比の原因を読み直しだけに求めることは［カ: できる・できない］。
:::

:::details 答えと解説
［ア］は DMA、［イ］は 16、［ウ］は 128、［エ］は 4.75、［オ］は 1.34、［カ］は「できない」である。下限の計算に、読み直しの分がもう入っているからである。

3 つのケースとも、下限は DMA の側で決まる。ここで 2 つの差を分けて考える。1 つ目は、必要最小の転送量と実際の転送量の差で、これは読み直しから生まれ、下限そのものを長くする。2 つ目は、下限と実測の差である。下限の計算には読み直しの分がもう入っているので、この差は読み直しの量だけでは説明できない。実際、読み直しが 1 度も無い 128 × 512 × 1024 でも、実測は下限の 1.37 倍である。2 つ目の差の候補には、DMA を小さく分けて出す手間や、DMA と計算が重なりきらない待ちがあるが、どれが効いているかはこの表だけでは決められない。

`measured/bound` は 1.37、1.19、1.34 で、大きさの順には並ばない。いちばん小さいケースは起動の固定費が実測の半分以上を占めており、比の意味がほかの 2 つと違うためである。この 3 点から「大きいほど比が増える」という規則は読み取れない。大きさとともにはっきり増えるのは、必要最小の量に対する転送量の倍率である。

| ケース $M \times N \times K$ | 最小の転送量 | 実際の転送量 | 倍率 | TensorE 最短時間 | DMA 最短時間 |
|---|---:|---:|---:|---:|---:|
| 128 × 512 × 1024 | 1.5 MiB | 1.5 MiB | 1.00 | 約 2 µs | 約 4 µs |
| 1024³ | 8 MiB | 22 MiB | 2.75 | 約 27 µs | 約 57 µs |
| 2048³ | 32 MiB | 152 MiB | 4.75 | 約 218 µs | 約 392 µs |

![matmul_tiled の 3 つのケースについて、TensorE の最短時間、DMA の最短時間、実測を棒で並べたもの。どのケースも DMA の最短時間の方が TensorE の最短時間より長く、実測は DMA の最短時間よりさらに長い](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/tiled-bounds-ja.png)
*図 35-1: matmul_tiled の最短時間と実測*

$2048^3$ で最小の転送量は、$A$ の 8 MiB、$B$ の 8 MiB、$C$ の 16 MiB を合わせた 32 MiB である。一方、`matmul_tiled` は 152 MiB を運ぶ。このカーネルは $A$ の 128 行分を SBUF に置いたまま使い回し、その間に $B$ の全体を小さく分けて順に読む。次の 128 行に進むと $B$ をまた最初から読み、これを 16 回繰り返すので $B$ だけで 128 MiB になる。1 回で足りる 8 MiB との差の 120 MiB が読み直しの分である。次の章で、読み直しを無くしたカーネルを測り、下限を決める側が転送から演算に入れ替わるかを確かめる。
:::

# 結果の考察

この章の本質は、同じ答えを出す行列積でも、ループの回し方によって運ぶデータの量が変わり、実行時間の下限そのものが動くことである。

行列積は本来、大きくするほど転送に対して演算が増え、演算器を活かしやすくなる。ところがこの章のカーネルは、出力のまとまりを 1 つ進めるたびに入力の行列の一方を全部読み直す。そのため転送も演算とほぼ同じ勢いで増え、大きくしても転送が下限を決める状態から抜け出せなかった。

遅さには 2 つの種類がある。1 つは、余分に運ぶことで下限が長くなる遅さで、ループの順番やデータの置き方を変えれば減らせる。もう 1 つは、実測が下限に届かない遅さで、転送と計算の進み方を詳しく見なければ原因を決められない。下限と比べるだけでなく、その下限が本当に必要な転送量から来ているかも疑う必要がある。

次の章では 1 つ目の遅さに取り組む。入力の行列を 1 回だけ読んで使い回すカーネルを測り、下限を決める側が転送から演算に入れ替わるか、実測がそれに合わせて縮むかを確かめる。第 36 章
