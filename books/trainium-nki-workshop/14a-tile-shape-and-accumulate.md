---
title: "大きな行列を 128 × 512 のタイルに刻むタイリング"
---

# はじめに

まな板は面積が限られている。大きな魚を一度に乗せようとすると、まな板からはみ出て切れない。載る大きさに切り分けて、切っては皿に移すのを繰り返せば、まな板の大きさに関係なく魚全体をさばける。

SBUF にも同じ関係がある。SBUF は読み書きのレイテンシが短い代わりに容量が小さく、4096 × 4096 の bf16 の重みの行列は 1 枚で 32 MiB になり、SBUF に丸ごとは載らない。載らないなら、載る大きさに切り分けて少しずつ処理すればよい。この小片をタイルと呼び、タイルに刻んで処理することをタイリングと呼ぶ。この章の目的は、行列積のカーネル `matmul_tiled` を例に、タイルの形がハードウェアのどの制約から決まり、縮約の次元をどう PSUM に積み上げるかを身につけることである。

# タイルの形はハードウェアから決まる

タイリングの基本の形は、タイルごとに load、compute、store の 3 つを繰り返すことである。load では HBM からそのタイルの分だけを SBUF に読み込み、compute では SBUF の上でそのタイルを計算し、store では結果を HBM に書き戻すか次のタイルの計算に渡す。第 10 章 で書いた「読む、計算する、書く」の型を、大きなデータに対して繰り返しているだけである。

行列積の出力のタイルは 128 × 512 にする。この 2 つの数字は、それぞれ別のハードウェアの制約から来ている。128 は partition の数である。SBUF と PSUM は 128 個の partition を持つ 2 次元のメモリで、計算のエンジンは 128 個の partition に並列につながっている。512 は、PSUM の 1 つのバンクに入る fp32 の数である。PSUM は 2 MiB で、partition あたり 16 KiB を 8 つのバンクに分けて持ち、1 つのバンクは partition あたり 2 KiB なので fp32 なら 512 個が入る。[nc_matmul](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html) は、stationary の partition と free の方向をどちらも 128 まで、moving の partition を stationary と同じ 128 まで、moving の free を NeuronCore-v3 では 512 までに制限する。出力は PSUM に書かれ、その形は partition の方向が stationary の free の大きさ、free の方向が moving の free の大きさになるので、1 回の行列積で作れる出力は最大で 128 × 512 であり、これがちょうど PSUM の 1 つのバンクに入る。これらの数字は [nki.language.tile_size](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/nki.language.tile_size.html) が `pmax`、`psum_bank_fmax` などの定数として持っているので、資料から写さなくてよい。512 という制約は行列積の出力が PSUM を通ることに固有で、DMA のタイルや要素ごとの演算のタイルは free の方向を partition あたり 224 KiB の範囲で自由に取れる。

$M \times N$ の出力を 128 × 512 のタイルに分けると、タイルの数は $\lceil M/128 \rceil \times \lceil N/512 \rceil$ になる。この章のカーネルは $M$ と $K$ を 128 の倍数、$N$ を 512 の倍数に限る。

# 縮約の次元は PSUM に積み上げる

行列積 $C = A B$ で、$A$ が $M \times K$、$B$ が $K \times N$ のとき、内側の $K$ が縮約の次元である。$K$ は TensorE の partition の方向にあたるので、この章で使う通常のモードでは、1 回の行列積で扱えるのは 128 までである。$K$ が 128 より大きければ、128 ずつのブロックに分ける。ブロックごとの行列積の結果は、ブロックごとに別の場所に置くのではなく、PSUM の同じ 1 つのタイルに足し込む。`nc_matmul` の `accumulate` が、この動きを決める。`accumulate=False` は PSUM の中身を上書きし、ある場所に最初に書く行列積は[必ずこのモードでなければならない](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。`accumulate=True` は中身に結果を足す。$K$ のブロックを $k = 0, 1, 2, \dots$ の順に流すなら、$k = 0$ だけ上書きし、それ以降は足せばよい。$K$ も分けると、行列積の回数は次の式になる。$K$ のブロックは同じ出力のタイルに足し込まれるので、HBM に書き戻すタイルの数は変わらない。

$$
\text{行列積の回数} = \left\lceil \frac{M}{128} \right\rceil \times \left\lceil \frac{N}{512} \right\rceil \times \left\lceil \frac{K}{128} \right\rceil
$$

やってはいけない書き方は、$K$ のブロックごとに別の PSUM のタイルを確保し、あとで VectorE で全部を足し合わせることである。TensorE が PSUM に直接足し込む経路を使わず、PSUM を余分に使い、$K$ のブロックの数だけ VectorE の命令が増える。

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

[matmul_tiled](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L32) から docstring を除いて引用した。入力の `at` は $A$ を転置して $[K, M]$ の形にしたもの、`b` は $[K, N]$ である。`P` は 128、`G` と `p` はカーネルを複数のプログラムで動かすときのプログラムの数と自分の番号で、1 つの物理コアで動かすときは `G = 1`、`p = 0` になる。外側のループは出力の行を 128 ずつ進め、その 128 行に必要な $A^\top$ の列の帯を $K/128$ 個のブロックに分けて SBUF に読み込む。この帯は、内側のループのすべての列のタイルで使い回す stationary である。内側のループは出力の列を 512 ずつ進め、$K$ のブロックのループで `b` の 128 × 512 の小片を読み込み、`s` の $k$ 番目のブロックと掛けて PSUM に足し込む。積み上がった PSUM の結果は VectorE で SBUF に写してから HBM に書き戻す。

![左は M × N の出力を 128 × 512 のタイルに分けた格子で、1 枚のタイルを強調している。右は、そのタイルを作るために、K のブロック k = 0 から 3 の stationary と moving の組を順に PSUM の同じバンクに積み上げる流れ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/tiling-diagram-ja.png)
*図 31-1: 出力のタイルと K ブロックの積み上げ*

# ワークショップ: matmul_tiled を 3 つの大きさで測る

:::message alert
**目標**: `matmul_tiled` では、演算の回数が増えるほど DMA の上限が TensorE の上限よりも長くなり、実測が DMA の上限の側に引っ張られることを実機で確かめる。
:::

:::message
**問い**: どちらの上限が実測を決めているかを確かめるには、`matmul_tiled` のどの大きさを測り、何と比べればよいだろうか。
:::

:::details 答えの一例
出力の行の数 $M$、列の数 $N$、縮約の次元 $K$ を変えた 3 つの大きさを測る。入力は bf16、出力は fp32 である。測る前に、それぞれの TensorE の上限と DMA の上限を計算しておく。TensorE の上限は行列積の回数に $512 / 2.4\,\text{GHz} \approx 0.213$ µs を掛けたもの、DMA の上限は HBM の転送量を帯域の実測値 407 GB/s で割ったもので、どちらにも固定の 16 µs を足す。大きさが上がるにつれて DMA の上限が TensorE の上限よりどれだけ離れていくか、実測がどちらに近いかを見る。別の確かめ方として、同じ $K$ のまま $N$ だけを増やし、演算強度が roofline の分かれ目をまたぐ大きさを探す方法もある。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 3 つの大きさを実行し、結果の JSON を `/tmp/nkiw-tiled.jsonl` に書く。2 つ目のコマンドで、その JSON から 2 つの上限を計算し、実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-tiled && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-tiled:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_tiled_128x512x1024 matmul_tiled_1024x1024x1024 matmul_tiled_2048x2048x2048 2>/dev/null" | tee /tmp/nkiw-tiled.jsonl
```

```bash
python3 - <<'EOF'
import json
import re
STARTUP = 16.0
CLOCK = 2.4e9
BW = 407e9
B_BYTES = {
    "matmul_tiled_128x512x1024": 1.5 * 2**20,
    "matmul_tiled_1024x1024x1024": 22 * 2**20,
    "matmul_tiled_2048x2048x2048": 152 * 2**20,
}
def mmcount(case):
    M, N, K = map(int, re.search(r"(\d+)x(\d+)x(\d+)$", case).groups())
    return (M // 128) * (N // 512) * (K // 128)

print(f"{'case':32} {'correct':>7} {'TE_bound[us]':>12} {'DMA_bound[us]':>13} {'bound[us]':>9} {'boundby':>8} {'measured[us]':>12} {'measured/bound':>14}")
for line in open("/tmp/nkiw-tiled.jsonl"):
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

コマンドの結果の一例を示す。`TE_bound` と `DMA_bound` はそれぞれの上限に固定の 16 µs を足した値、`bound` は大きい方、`boundby` はどちらで決まったかである。`measured` はデバイスの時計で 20 回測った平均で、最後の列は実測が `bound` の何倍かを表す。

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
*図 31-2: matmul_tiled の上限と実測*

どの大きさでも、DMA の側の上限が TensorE の側の上限より長い理由は演算強度で説明できる。`b` の小片 1 枚 128 KiB は、1 回の行列積 $2 \times 128 \times 128 \times 512 \approx 16.8$ MFLOP にしか使われない。小片あたりの演算強度は $16.8 \times 10^6 / 131072 = 128$ FLOP/バイトである。roofline の分かれ目は、演算のスループットを帯域で割った演算強度である。1 つの物理コアでは、`matmul_rate_bf16` の実測から出した約 72 TFLOPS と帯域の約 407 GB/s から、$72 \times 10^{12} / (407 \times 10^9) \approx 177$ FLOP/バイトになる。128 は 177 より小さいので、小片あたりの計算は帯域で決まる側にある。

2048 × 2048 × 2048 の場合、答えに必要なデータは、入力の $A$ と $B$ をそれぞれ 1 回ずつ読み、出力の $C$ を 1 回書く分だけで、合わせて $8 + 8 + 16 = 32$ MiB、407 GB/s なら約 82 µs である。`matmul_tiled` は 152 MiB を運んでおり、差の 120 MiB は `b` の同じ小片を読み直している分である。外側のループは出力の 128 行のまとまりを 16 個進め、このまとまりが変わるたびに `b` の全体を読むので、8 MiB を 16 回、合わせて 128 MiB 読む。1 回で足りる 8 MiB との差が 120 MiB にあたる。この読み直しは、`at` の帯を SBUF に置いたまま使い回し、`b` を毎回読み直すループの順番の選び方から来ている。次の節で、読み直しを無くしたカーネルを測り、転送量が最小の量まで下がったときに実測がどこまで下がるかを確かめる。
:::

# 結果の考察

この章の本質は、同じ答えを出す行列積でも、ループの回し方によってメモリから運ぶデータの量が変わり、その量の違いが実行時間の下限を動かすことである。ワークショップでは、大きさの違う 3 つの行列積を測り、どの大きさでも、演算にかかる時間よりもデータを運ぶ時間の方が長く、実行時間の下限を決めていることを確かめた。

この章のカーネルは、出力の行列を小さなまとまりに分けて計算を進める中で、もう一方の入力の行列の同じ部分を何度も読み直す書き方になっている。読み直す回数は、出力をいくつのまとまりに分けるかで決まり、行列が大きくなるほど増える。読み直しをすればするほど、答えに本当に必要な最小の転送量との差が開き、実行時間の下限はその分だけ長くなる。

演算にかかる時間とデータを運ぶ時間のどちらが長いかは、演算の回数をデータの量で割った値と、ハードウェアが持つ演算のスループットと転送の帯域の比を比べれば分かる。この章で見たカーネルは、1 回に読み込む入力の小片に対して行う演算の量が少なく、転送の帯域の方が先に効く側に入っていた。

次の章では、この読み直しそのものを無くし、入力の行列を 1 回だけ読んで使い回すカーネルを測る。転送量が答えに必要な最小の量まで下がったとき、実行時間の下限と実測がどこまで縮むかを確かめる。第 32 章
