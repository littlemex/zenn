---
title: "行列積が大きくなるほど転送の読み直しが効いてくる"
---

# はじめに

第 32 章 で、いちばん小さな `matmul_tiled` では DMA の上限が TensorE の上限より長く、実測がその下限の近くに乗ることを確かめた。行列積を大きくすると、演算の回数も転送量もどちらも増えるが、増え方は同じではない。この章の目的は、大きさを上げたときに TensorE の上限と DMA の上限の差がどう開いていくか、そして実測が下限からどれだけ離れていくかを、2 つの大きさで実機で確かめることである。

結論を先に書く。$1024 \times 1024 \times 1024$ では実測 96.5 µs が下限 72.7 µs の約 1.33 倍、$2048 \times 2048 \times 2048$ では実測 616.3 µs が下限 407.6 µs の約 1.51 倍だった。大きくなるほど、実測は下限から離れていく。原因は、`matmul_tiled` が入力の行列の一方を何度も読み直す書き方になっていることにある。

# ワークショップ: 2 つの大きさで下限からの離れ方を比べる

:::message alert
**目標**: `matmul_tiled` を大きくすると DMA の上限が TensorE の上限よりも大きく離れ、実測も下限からより離れていくことを実機で確かめる。
:::

:::message
**問い**: 大きさを上げたときに下限からの離れ方がどう変わるかを確かめるには、`matmul_tiled` のどの大きさを測り、何と比べればよいだろうか。
:::

:::details 答えの一例
第 32 章 で測った $128 \times 512 \times 1024$ より大きい $1024 \times 1024 \times 1024$ と $2048 \times 2048 \times 2048$ の 2 つを測る。それぞれの TensorE の上限と DMA の上限を、前の章と同じ式で計算し、実測との比を 3 つの大きさで並べて比べる。別の確かめ方として、同じ $K$ のまま $N$ だけを増やし、演算強度が roofline の分かれ目をまたぐ大きさを探す方法もある。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つの大きさを実行し、結果の JSON を `/tmp/nkiw-tiled-scaling.jsonl` に書く。2 つ目のコマンドで、その JSON から 2 つの上限を計算し、実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-tiled-scaling && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-tiled-scaling:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_tiled_1024x1024x1024 matmul_tiled_2048x2048x2048 2>/dev/null" | tee /tmp/nkiw-tiled-scaling.jsonl
```

```bash
python3 - <<'EOF'
import json
import re
STARTUP = 16.0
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

コマンドの結果の一例を示す。第 32 章 で測った $128 \times 512 \times 1024$ の行も合わせて並べる。`TE_bound` と `DMA_bound` はそれぞれの上限に固定の 16 µs を足した値、`bound` は大きい方、`boundby` はどちらで決まったかである。`measured` はデバイスの時計で 20 回測った平均で、最後の列は実測が `bound` の何倍かを表す。

```text
case                             correct TE_bound[us] DMA_bound[us] bound[us]  boundby measured[us] measured/bound
matmul_tiled_128x512x1024           True         17.7          19.9      19.9      DMA         27.9           1.40
matmul_tiled_1024x1024x1024         True         43.3          72.7      72.7      DMA         96.5           1.33
matmul_tiled_2048x2048x2048         True        234.5         407.6     407.6      DMA        616.3           1.51
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

3 つのケースのどれでも、下限を決めているのは［ア］の上限である。2048 × 2048 × 2048 では、TensorE の上限は約［イ］µs だが DMA の上限は約［ウ］µs で、実測はその DMA の上限の約［エ］倍である。3 つのうち、実測が自分の下限からいちばん離れているのは［オ］のケースである。
:::

:::details 答えと解説
［ア］は DMA、［イ］は約 234.5、［ウ］は約 407.6、［エ］は約 1.51、［オ］は 2048 × 2048 × 2048、である。

3 つのケースとも DMA の上限が TensorE の上限より長く、下限は常に DMA の側で決まる。`measured/bound` は 1.40、1.33、1.51 の順で、いちばん大きい 2048³ がいちばん下限から離れている。これは、`b` の同じ小片を読み直す回数が大きさとともに増え、DMA の出し方による追加の遅れも一緒に積み重なるためである。

| ケース $M \times N \times K$ | 行列積の回数 | HBM の転送量 | TensorE の上限 | DMA の上限 | 実測 |
|---|---:|---:|---:|---:|---:|
| 128 × 512 × 1024 | 8 | 1.5 MiB | 約 18 µs | 約 20 µs | 27.9 µs |
| 1024 × 1024 × 1024 | 128 | 22 MiB | 約 43 µs | 約 73 µs | 96.5 µs |
| 2048 × 2048 × 2048 | 1024 | 152 MiB | 約 234 µs | 約 408 µs | 616.3 µs |

![matmul_tiled の 3 つのケースについて、TensorE の上限、DMA の上限、実測を棒で並べたもの。どのケースも DMA の上限の方が TensorE の上限より長く、実測は DMA の上限よりさらに長い](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/tiled-bounds-ja.png)
*図 33-1: matmul_tiled の上限と実測*

2048 × 2048 × 2048 の場合、答えに必要なデータは、入力の $A$ と $B$ をそれぞれ 1 回ずつ読み、出力の $C$ を 1 回書く分だけで、合わせて $8 + 8 + 16 = 32$ MiB、407 GB/s なら約 82 µs である。`matmul_tiled` は 152 MiB を運んでおり、差の 120 MiB は `b` の同じ小片を読み直している分である。外側のループは出力の 128 行のまとまりを 16 個進め、このまとまりが変わるたびに `b` の全体を読むので、8 MiB を 16 回、合わせて 128 MiB 読む。1 回で足りる 8 MiB との差が 120 MiB にあたる。この読み直しは、`at` の帯を SBUF に置いたまま使い回し、`b` を毎回読み直すループの順番の選び方から来ている。次の章で、読み直しを無くしたカーネルを測り、転送量が最小の量まで下がったときに実測がどこまで下がるかを確かめる。
:::

# 結果の考察

この章の本質は、同じ答えを出す行列積でも、ループの回し方によってメモリから運ぶデータの量が変わり、その量の違いが実行時間の下限を動かすことである。ワークショップでは、大きさの違う行列積を測り、どの大きさでも、演算にかかる時間よりもデータを運ぶ時間の方が長く、実行時間の下限を決めていることを確かめた。大きさを上げるほど、実測は下限からより離れていった。

この章のカーネルは、出力の行列を小さなまとまりに分けて計算を進める中で、もう一方の入力の行列の同じ部分を何度も読み直す書き方になっている。読み直す回数は、出力をいくつのまとまりに分けるかで決まり、行列が大きくなるほど増える。読み直しをすればするほど、答えに本当に必要な最小の転送量との差が開き、実行時間の下限はその分だけ長くなる。

次の章では、この読み直しそのものを無くし、入力の行列を 1 回だけ読んで使い回すカーネルを測る。転送量が答えに必要な最小の量まで下がったとき、実行時間の下限と実測がどこまで縮むかを確かめる。第 34 章
