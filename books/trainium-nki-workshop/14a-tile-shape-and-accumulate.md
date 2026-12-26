---
title: "大きな行列を 128 × 512 のタイルに刻むタイリング"
---

# はじめに

倉庫にある大量の伝票の金額を、机の上の電卓で合計する場面を考える。机は狭いので伝票は一束ずつ運んでくる。最初の束の前に電卓の表示を消し、あとの束は表示に出ている小計へ足していく。帳簿に書くのは最後の合計の 1 回だけでよい。

NeuronCore の行列積も同じように進む。倉庫が HBM、机が SBUF、電卓が TensorE、小計の表示が PSUM にあたる。4096 × 4096 の bf16 の行列は 1 枚で 32 MiB あり、それだけで SBUF の容量を使い切るので小さく分けて運ぶしかない。分けた小片をタイルと呼び、タイリングと呼ぶ。

タイルはどんな大きさにすればよいだろうか。机に載るだけでなく、電卓が一度に受け取れる量にも合わせる必要がある。この章では、カーネル `matmul_tiled` を例に、タイルの形がどの制約から決まるか、PSUM にどう積み上げるかを学び、時間を予想して実機と比べる。

# タイルの形はハードウェアから決まる

タイリングの基本の形は、第 11 章 で書いた「読む、計算する、書く」の型をタイルごとに繰り返すことである。

行列積の出力のタイルは 128 × 512 にする。128 は TensorE の演算器の並びから来ている。TensorE は 128 行 128 列の演算器で、行の側で縮約の次元を、列の側で出力の行を 128 まで受け持ち、SBUF/PSUM の partition が 128 個なのもこれに合わせた形である。512 は PSUM の 1 バンクに入る fp32 の数で、PSUM は 2 MiB、partition あたり 16 KiB を 8 バンクに分け、1 バンクあたり 2 KiB なので fp32 なら 512 個入る。[nc_matmul](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html) は partition/free をどちらも 128、moving の free を 512 までに制限するので、1 回で作れる出力は最大 128 × 512 で、ちょうど PSUM の 1 バンクに入る。

$M \times N$ の出力を 128 × 512 のタイルに分けると、タイルの数は $\lceil M/128 \rceil \times \lceil N/512 \rceil$ になる。この章のカーネルは $M$/$K$ を 128 の倍数、$N$ を 512 の倍数に限る。

# 縮約の次元は PSUM に積み上げる

行列積 $C = A B$ で $A$ が $M \times K$、$B$ が $K \times N$ のとき、内側の $K$ が縮約の次元である。$K$ は TensorE の partition の方向にあたり、通常のモードでは 1 回で扱えるのは 128 までであり、大きければ 128 ずつのブロックに分ける。ブロックごとの結果は別の場所ではなく PSUM の同じ 1 タイルに足し込む。`nc_matmul` の `accumulate` がこの動きを決め、最初に書く行列積は必ず上書きの `accumulate=False`、以降は結果を足す `accumulate=True` にする。$K$ のブロックを $k=0,1,\dots$ の順に流すなら $k=0$ だけ上書きし、以降は足せばよい。行列積の回数は次の式になり、$K$ のブロックは同じタイルに足し込まれるので HBM への書き戻し数は変わらない。

$$
\text{行列積の回数} = \left\lceil \frac{M}{128} \right\rceil \times \left\lceil \frac{N}{512} \right\rceil \times \left\lceil \frac{K}{128} \right\rceil
$$

たとえば $M = N = K = 4096$ なら、出力のタイルは $32 \times 8 = 256$ 枚、$K$ のブロックは 32 個で、行列積は $256 \times 32 = 8192$ 回になる。

$K$ のブロックごとに別の PSUM タイルを確保し、あとで VectorE で足し合わせる書き方は避ける。PSUM を余分に使い、タイル 1 枚ごとに $K$ のブロック数より 1 少ない足し算が VectorE に増える。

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

[matmul_tiled](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L32) から docstring を除いて引用。`at` は $A$ を転置した $[K, M]$、`b` は $[K, N]$ である。`G`/`p` は複数プログラムの数と番号で、1 コアでは `G = 1`、`p = 0` になる。外側のループは出力の行を 128 ずつ進め、$A^\top$ の 128 列分を $K/128$ ブロックに分けて SBUF に読み込み、内側の全列タイルで stationary として使い回す。内側のループは出力の列を 512 ずつ進め、`b` の小片を `s` の $k$ 番目のブロックと掛け PSUM に足し込み、結果は VectorE で SBUF に写してから HBM に書き戻す。

![左は出力を 128 × 512 のタイルに分けた格子、右は K のブロックの stationary と moving の組を PSUM の同じバンクに積み上げる流れ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/tiling-diagram-ja.png)
*図 34-1: 出力のタイルと K ブロックの積み上げ*

# ワークショップ: matmul_tiled の小さな大きさで下限と実測を比べる

この章では、時間を 2 つ見積もる。TensorE が最高のスループットで動き続けたときの時間を TensorE の最短時間、DMA が実測の帯域で運び続けたときの時間を DMA の最短時間と呼ぶ。2 つは同時に動けるので、完全に重なっても全体は長い方より短くならない。長い方に固定費を足した値を全体の下限とするが、帯域に実測値を使うので絶対に破れない値ではなく目安である。

:::message alert
**目標**: `matmul_tiled` の時間の下限を TensorE と DMA の長い方として予想し、固定費を除いて実測と比べ、下限で説明できる部分とできない部分がどれだけあるかを確かめる。
:::

測るのは $M = 128$、$N = 512$、$K = 1024$ である。出力はタイル 1 枚で $K$ だけが 8 ブロックに分かれ、図 34-1 右側の積み上げる流れだけを測る。タイルが 1 枚なので stationary の使い回しはまだ起きない。

:::message
**問い**: $M = 128$、$N = 512$、$K = 1024$ で入力 bf16、出力 fp32 のとき、行列積は何回で HBM との間で何バイト運ぶだろうか。そこから TensorE と DMA のどちらの最短時間が長いかを予想しよう。
:::

:::details 答えの一例
行列積は $1 \times 1 \times 8 = 8$ 回、1 回 $512 / 2.4\,\text{GHz} \approx 0.213$ µs で TensorE の最短時間は約 1.7 µs になる。運ぶ量は次の表の合計 1.5 MiB、帯域の実測値 407 GB/s で割ると DMA の最短時間は約 3.9 µs になる。長いのは DMA なので、固定費を足した値が下限の予想になる。

| 行列 | 形 | 1 要素 | 量 |
|---|---|---|---|
| `at` | 1024 × 128 | 2 バイト | 256 KiB |
| `b` | 1024 × 512 | 2 バイト | 1 MiB |
| `out` | 128 × 512 | 4 バイト | 256 KiB |
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて端末からそのまま貼って流す。2 つ目は固定費の目安として `copy_f512` を測り `/tmp/nkiw-launch.jsonl` に書き、スクリプトがこの値を 2 つの最短時間に足す。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_tiled_128x512x1024 2>/dev/null" | tee /tmp/nkiw-tiled-small.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
STARTUP = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
CLOCK = 2.4e9
BW = 407e9
MM_COUNT = 8
B_BYTES = 1.5 * 2**20

te_bound = MM_COUNT * 512 / CLOCK * 1e6 + STARTUP
dma_bound = B_BYTES / BW * 1e6 + STARTUP
bound = max(te_bound, dma_bound)
side = "TensorE" if te_bound >= dma_bound else "DMA"
print(f"STARTUP = {STARTUP:.1f} us")
print(f"{'case':32} {'correct':>7} {'TE_bound[us]':>12} {'DMA_bound[us]':>13} {'bound[us]':>9} {'boundby':>8} {'measured[us]':>12} {'measured/bound':>14}")
for line in open("/tmp/nkiw-tiled-small.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    print(f"{r['case']:32} {str(r['correct']):>7} {te_bound:12.1f} {dma_bound:13.1f} {bound:9.1f} {side:>8} {t:12.1f} {t / bound:14.2f}")
EOF
```
:::

結果の一例を示す。`STARTUP` は固定費の実測、`TE_bound`/`DMA_bound` は最短時間に `STARTUP` を足した値、`bound` は大きい方、`boundby` はどちらで決まったか、`correct` は正解一致である。

```text
STARTUP = 14.4 us
case                             correct TE_bound[us] DMA_bound[us] bound[us]  boundby measured[us] measured/bound
matmul_tiled_128x512x1024           True         16.2          18.3      18.3      DMA         25.1           1.37
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

下限を決めているのは［ア］である。固定費 14.4 µs を引くと下限は約［イ］µs、実測は約［ウ］µs で下限の約［エ］倍になる。`measured/bound` の 1.37 より大きいのは、［オ］が両方に入り差を小さく見せていたからである。
:::

:::details 答えと解説
［ア］は DMA の最短時間、［イ］は 3.9、［ウ］は 10.7、［エ］は約 2.7、［オ］は起動の固定費、である。

実測は下限の 1.37 倍で近く見えるが、どちらにも固定費 14.4 µs が入っている。引くと下限は約 3.9 µs、実測は約 10.7 µs で約 2.7 倍の開きがある。全く重ならず順番に動いても 1.7 + 3.9 = 5.6 µs で、残り約 5 µs は式に入っていない時間である。DMA は `at`/`b` が各 8 回、`out` が 1 回の計 17 回発行され、候補は開始の待ち時間、命令の待ち合わせ、PSUM→SBUF の写しだが決められない。

DMA の方が長い理由は演算強度で説明できる。計算量 $2 \times 128 \times 512 \times 1024 \approx 134$ MFLOP、転送量 1.5 MiB で演算強度は約 85 FLOP/バイト、TensorE のスループット 78.6 TFLOPS を帯域 407 GB/s で割った分かれ目は約 193 FLOP/バイトである。85 は 193 より小さく DMA 側で決まり、193 / 85 ≈ 2.3 は比 3.9 / 1.7 とも合う。
:::

# 結果の考察

この章の本質は、タイルの形は好みでなくハードウェアが一度に扱える大きさで決まるということである。出力のタイルは TensorE が 1 回で作れて PSUM の 1 バンクに収まる形にし、長い縮約の次元は同じ場所に足し込むので、分けて計算しても HBM への書き戻しは増えない。

タイルに分けると行列積の回数と運ぶデータの量を数えられ、時間の下限を測る前に予想できる。ワークショップの大きさでは計算よりデータを運ぶ時間の方が長いと予想できたが、固定費を除くと実測は下限から大きく離れていた。下限はエンジンが休まず互いに待たない理想の時間で、実測との差は式にない待ち時間を教える手がかりになる。

小さな行列積では固定費がこの差を見えにくくする。第 35 章 ではもっと大きな行列積で測り、実測と下限の差がどう変わるかを確かめる。
