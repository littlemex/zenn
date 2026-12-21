---
title: "大きな行列を 128 × 512 のタイルに刻むタイリング"
---

# はじめに

まな板は面積が限られている。大きな魚を一度に乗せようとすると、まな板からはみ出て切れない。載る大きさに切り分けて、切っては皿に移すのを繰り返せば、まな板の大きさに関係なく魚全体をさばける。

SBUF にも同じ関係がある。SBUF は読み書きのレイテンシが短い代わりに容量が小さく、4096 × 4096 の bf16 の重みの行列は 1 枚で 32 MiB になり、SBUF に丸ごとは載らない。載らないなら、載る大きさに切り分けて少しずつ処理すればよい。この小片をタイルと呼び、タイルに刻んで処理することをタイリングと呼ぶ。この章の目的は、行列積のカーネル `matmul_tiled` を例に、タイルの形がハードウェアのどの制約から決まり、縮約の次元をどう PSUM に積み上げるかを身につけることである。

# タイルの形はハードウェアから決まる

タイリングの基本の形は、タイルごとに load、compute、store の 3 つを繰り返すことである。load では HBM からそのタイルの分だけを SBUF に読み込み、compute では SBUF の上でそのタイルを計算し、store では結果を HBM に書き戻すか次のタイルの計算に渡す。第 11 章 で書いた「読む、計算する、書く」の型を、大きなデータに対して繰り返しているだけである。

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
*図 32-1: 出力のタイルと K ブロックの積み上げ*

# ワークショップ: matmul_tiled の小さな大きさで上限と実測を比べる

:::message alert
**目標**: `matmul_tiled` の下限が TensorE の上限と DMA の上限の大きい方で決まり、実測がその下限の近くに乗ることを、いちばん小さな大きさで実機で確かめる。
:::

:::message
**問い**: この大きさで TensorE と DMA のどちらの上限が長いかを確かめるには、何を計算し、何と比べればよいだろうか。
:::

:::details 答えの一例
出力の行の数 $M$、列の数 $N$、縮約の次元 $K$ を $128 \times 512 \times 1024$ に決め、測る前に TensorE の上限と DMA の上限を計算しておく。TensorE の上限は行列積の回数に $512 / 2.4\,\text{GHz} \approx 0.213$ µs を掛けたもの、DMA の上限は HBM の転送量を帯域の実測値 407 GB/s で割ったもので、どちらにも固定の 16 µs を足す。2 つの上限のうち長い方を下限とし、実測がその近くに乗るかを見る。別の確かめ方として、$K$ だけを増やして TensorE の上限を伸ばし、どこかで TensorE の上限の方が長くなる大きさを探す方法もある。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドでこの大きさを実行し、結果の JSON を `/tmp/nkiw-tiled-small.jsonl` に書く。2 つ目のコマンドで、その JSON から 2 つの上限を計算し、実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-tiled-small && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-tiled-small:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_tiled_128x512x1024 2>/dev/null" | tee /tmp/nkiw-tiled-small.jsonl
```

```bash
python3 - <<'EOF'
import json
STARTUP = 16.0
CLOCK = 2.4e9
BW = 407e9
MM_COUNT = 8
B_BYTES = 1.5 * 2**20

te_bound = MM_COUNT * 512 / CLOCK * 1e6 + STARTUP
dma_bound = B_BYTES / BW * 1e6 + STARTUP
bound = max(te_bound, dma_bound)
side = "TensorE" if te_bound >= dma_bound else "DMA"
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

コマンドの結果の一例を示す。`TE_bound` と `DMA_bound` はそれぞれの上限に固定の 16 µs を足した値、`bound` は大きい方、`boundby` はどちらで決まったかである。`measured` はデバイスの時計で 20 回測った平均で、最後の列は実測が `bound` の何倍かを表す。

```text
case                             correct TE_bound[us] DMA_bound[us] bound[us]  boundby measured[us] measured/bound
matmul_tiled_128x512x1024           True         17.7          19.9      19.9      DMA         27.9           1.40
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

この大きさでは、TensorE の上限は約［ア］µs、DMA の上限は約［イ］µs で、下限を決めているのは［ウ］の上限である。実測は約 27.9 µs で、下限の約［エ］倍である。
:::

:::details 答えと解説
［ア］は約 17.7、［イ］は約 19.9、［ウ］は DMA、［エ］は約 1.40、である。

TensorE の上限は行列積 8 回に 1 回あたりの時間を掛けて求め、DMA の上限は転送量 1.5 MiB を帯域で割って求める。この大きさでは DMA の上限の方が長く、下限はその 19.9 µs になる。実測の 27.9 µs は下限の 1.40 倍で、下限より長いものの、同じ桁に収まっている。

![左は M × N の出力を 128 × 512 のタイルに分けた格子で、1 枚のタイルを強調している。右は、そのタイルを作るために、K のブロック k = 0 から 3 の stationary と moving の組を順に PSUM の同じバンクに積み上げる流れ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/tiling-diagram-ja.png)
*図 32-1: 出力のタイルと K ブロックの積み上げ*

DMA の上限が TensorE の上限より長い理由は演算強度で説明できる。`b` の小片 1 枚 128 KiB は、1 回の行列積 $2 \times 128 \times 128 \times 512 \approx 16.8$ MFLOP にしか使われない。小片あたりの演算強度は $16.8 \times 10^6 / 131072 = 128$ FLOP/バイトである。roofline の分かれ目は、演算のスループットを帯域で割った演算強度である。1 つの物理コアでは、`matmul_rate_bf16` の実測から出した約 72 TFLOPS と帯域の約 407 GB/s から、$72 \times 10^{12} / (407 \times 10^9) \approx 177$ FLOP/バイトになる。128 は 177 より小さいので、小片あたりの計算は帯域で決まる側にある。この章で使った $M \times N \times K$ の 3 つの数字のうち、$N$ と $K$ を増やすと演算の回数も転送量もどちらも増えるので、大きさを上げたときに 2 つの上限の差がどう動くかは、次の章で大きな大きさを測って確かめる。
:::

# 結果の考察

この章の本質は、同じ行列積でも、演算にかかる時間を見積もる式と、データを運ぶ時間を見積もる式の 2 つを別々に立てられ、下限はその長い方で決まることである。ワークショップでは、いちばん小さな大きさの行列積を測り、データを運ぶ時間の見積もりの方が演算にかかる時間の見積もりより長く、実測はその長い方の見積もりに近い値になることを確かめた。

この章のカーネルは、出力を小さなまとまりに分けて計算を進める。1 回に読み込む入力の小片に対して行う演算の量が少ないカーネルでは、演算にかかる時間よりもデータを運ぶ時間の方が長くなりやすい。

次の章では、同じカーネルをもっと大きな行列積で測り、大きさを上げたときにこの 2 つの見積もりの差がどう動くか、そして実測が下限からどれだけ離れていくかを確かめる。第 33 章
