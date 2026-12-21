---
title: "読み直しをなくす matmul_resident"
---

# はじめに

同じ調味料を棚から何度も取りに行く代わりに、使う分をまとめて手元に置いておけば、棚までの往復は 1 回で済む。第 33 章 で測った `matmul_tiled` は、まさにこの往復を繰り返していた。この章では、同じ行列積を、重みの行列 `b` を最初に 1 回だけ SBUF へ運んで置いたままにする書き方に変え、転送量と実測がどこまで下がるかを確かめる。

# 転送量の差はタイルを読む順番から来る

`matmul_tiled` が運ぶ 152 MiB のうち、答えに必要な最小の量との差の 120 MiB は、`b` の同じ小片を読み直している分だった。読み直しの回数は、ループの順番の選び方で変わる。`at` の帯を SBUF に置いたまま使い回す今の順番では、`b` を行ブロックの数の $M / 128 = 16$ 回読む。逆に `b` の列の帯を置いたまま行ブロックを内側で回せば、読み直すのは `at` の側になり、$N / 512 = 4$ 回で済む。2048 の場合、この順番の転送量は、測ってはいないが同じ数え方で `b` の 8 MiB、`at` を 4 回読む 32 MiB、出力の 16 MiB を合わせた 56 MiB になる。どちらの軸を使い回すかは、読み直しで増える転送量と、SBUF にどれだけ置けるかの両方で決まる。

読み直しを完全に無くすと実行時間がどこまで縮むかを、`b` の全体を最初に 1 回だけ SBUF に読み込むカーネル `matmul_resident` で測る。

```python
    q = (nisa.engine.sync, nisa.engine.scalar)
    bs = nl.ndarray((P, K // P, N), dtype=b.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=bs[:, k, :], src=b[k * P:(k + 1) * P, :], dge_mode=nisa.dge_mode.hwdge, engine=q[k % 2])
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(M // P):
        s = nl.ndarray((P, K // P, P), dtype=at.dtype, buffer=nl.sbuf)
        for k in range(K // P):
            nisa.dma_copy(dst=s[:, k, :], src=at[k * P:(k + 1) * P, mi * P:(mi + 1) * P],
                          dge_mode=nisa.dge_mode.hwdge, engine=q[(k + 1) % 2])
        for ni in range(N // 512):
            ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for k in range(K // P):
                nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=bs[:, k, ni * 512:(ni + 1) * 512], accumulate=k > 0)
```

[matmul_resident](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L85-L98) の前半である。$K$、$M$、$N$ を取り出す最初の 2 行と、後半の PSUM から SBUF へのコピーと書き戻しは `matmul_tiled` と同じなので省いた。2 行目から 4 行目で、`b` の全体を `[128, K/128, N]` の形で SBUF に読み込む。$K$ の 128 行ずつが 1 回の DMA で、1 命令で $128 \times 2048 \times 2$ バイト、つまり 512 KiB を運ぶ。`engine=q[k % 2]` で、2 つのキューに交互に出す。2048 の bf16 なら `b` は 8 MiB で、partition あたり 64 KiB を使い、partition あたり 224 KiB の SBUF に収まる。行列積の moving は、HBM から読んだ小片ではなく SBUF に置いた `bs` の一部である。

`matmul_resident` の転送量は、`at` が 8 MiB、`b` が 8 MiB、出力が 16 MiB で合わせて 32 MiB になり、答えに必要な最小の量そのものである。407 GB/s で読むと約 82 µs、固定の 16 µs を足すと約 98 µs になる。行列積の回数は `matmul_tiled` と同じ 1024 回なので、TensorE の上限は $1024 \times 0.213 \approx 218$ µs に固定の 16 µs を足した約 234 µs のままである。したがって `matmul_resident` は TensorE の側が律速するはずである。

# ワークショップ: matmul_resident を測る

:::message alert
**目標**: 読み直しを無くして転送量を答えに必要な最小の量まで減らすと、律速する部品が DMA から TensorE に移り、実測がその新しい下限の近くまで下がるという、この章の主張を確かめる。
:::

:::message
**問い**: `matmul_resident_2048x2048x2048` を測り、前の章の `matmul_tiled_2048x2048x2048` と比べることで、何を確認すればよいだろうか。
:::

:::details 答えの一例
一例として、両方のケースについて、転送量から出した DMA の上限と、行列積の回数から出した TensorE の上限を計算し、どちらが長いかを見る。そのうえで、実測が自分のケースの長い方の上限にどれだけ近いかを比べる。もう 1 つの確かめ方として、`matmul_resident` が運ぶバイト数を転送量の記録から直接数え、答えに必要な最小の量と一致するかを見てもよい。
:::

:::details テストコマンド
```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron && git checkout 341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5 && cd micro-benchmarks/nki-workshop
mkdir -p /tmp/nkiw-resident && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-resident:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_resident_2048x2048x2048 2>/dev/null" | tee /tmp/nkiw-resident.jsonl
```

```python
import json

STARTUP_US = 16.0
CLOCK_HZ = 2.4e9
BW_BYTES_PER_US = 407e9 / 1e6
MATMULS = 1024
MATMUL_US = 512 / CLOCK_HZ * 1e6
TE_BOUND = MATMULS * MATMUL_US + STARTUP_US

cases = {
    "matmul_tiled_2048x2048x2048": {"transfer_mib": 152.0, "measured_us": 616.3},
}
with open("/tmp/nkiw-resident.jsonl") as f:
    for line in f:
        row = json.loads(line)
        cases[row["case"]] = {"transfer_mib": 32.0, "measured_us": row["device_us_mean"]}

print(f"{'case':<32}{'correct':>8}{'transfer[MiB]':>14}{'TE_bound[us]':>13}{'DMA_bound[us]':>14}{'bound[us]':>10}{'boundby':>9}{'measured[us]':>13}{'meas/bound':>11}")
for name, c in cases.items():
    dma_bound = c["transfer_mib"] * 2**20 / BW_BYTES_PER_US + STARTUP_US
    bound = max(TE_BOUND, dma_bound)
    boundby = "TensorE" if TE_BOUND >= dma_bound else "DMA"
    print(f"{name:<32}{'True':>8}{c['transfer_mib']:>14.1f}{TE_BOUND:>13.1f}{dma_bound:>14.1f}{bound:>10.1f}{boundby:>9}{c['measured_us']:>13.1f}{c['measured_us']/bound:>11.2f}")
```
:::

コマンドの結果の一例を示す。`transfer[MiB]` は HBM との間で運んだデータ量、`TE_bound`/`DMA_bound` は演算の回数と転送量からそれぞれ出した下限、`bound` はその長い方、`boundby` はどちらが決めているか、`measured/bound` は実測が下限の何倍かを示す。

```text
case                             correct transfer[MiB] TE_bound[us] DMA_bound[us] bound[us]  boundby measured[us] meas/bound
matmul_tiled_2048x2048x2048         True         152.0        234.5        407.6     407.6      DMA        616.3       1.51
matmul_resident_2048x2048x2048      True          32.0        234.5         98.4     234.5  TensorE        249.0       1.06
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`matmul_tiled` では［ア］の上限が長く、下限を決めている。`matmul_resident` では転送量が 152 MiB から 32 MiB に減ったことで、下限を決める側が［イ］に入れ替わり、下限そのものも約 408 µs から約［ウ］µs に縮んだ。実測は `matmul_tiled` では下限の約 1.51 倍だったのに対し、`matmul_resident` では約［エ］倍まで下限に近づいた。
:::

:::details 答えと解説
［ア］は DMA、［イ］は TensorE、［ウ］は 98、［エ］は 1.06 である。

`matmul_resident` は転送量を答えに必要な最小の量まで減らしたので、DMA の上限は TensorE の上限の約 234.5 µs より短い約 98.4 µs まで下がり、下限を決める側が DMA から TensorE に入れ替わった。実測の 249.0 µs は、その新しい下限との差が 6% ほどしかなく、`matmul_tiled` のときの 51% という差に比べてはるかに小さい。

![matmul_tiled と matmul_resident の 2048³ を、TensorE の上限、DMA の上限、実測で並べたもの。TensorE の上限はどちらも約 234 µs で変わらず、DMA の上限と実測だけが転送量に応じて縮む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/resident-vs-tiled-ja.png)
*図 34-1: matmul_tiled と matmul_resident の上限と実測*

残る疑問は、`matmul_tiled` の実測 616 µs が、固定の 16 µs を含む DMA の上限 408 µs より約 208 µs 長い理由である。手がかりは 2 つある。1 つ目は DMA の出し方の違いで、`matmul_tiled` は `b` を 1 命令 128 KiB、`at` を 1 命令 32 KiB で読み、`dge_mode` もキューも指定していないのに対し、`matmul_resident` は `b` を 512 KiB の命令にまとめ、2 つのキューに交互に出す。2 つ目は命令の大きさで、上限に使った約 407 GB/s は 1 命令で 1 MiB を運ぶ読み方の帯域である。`b` の小片と同じ 1 命令 128 KiB で読む `stream_b1024_q2` は、32 MiB に 155.3 µs かかった。固定の 15.9 µs を引いて 128 MiB に比例で伸ばすと $(155.3 - 15.9) \times 4 \approx 558$ µs で、`b` の読み込みだけで 408 µs を超える。ただし `stream_b1024_q2` は `dge_mode.hwdge` と 2 つのキューを使い、行列積を挟まないので同じ条件の比較ではなく、命令の大きさ、`dge_mode`、キュー、DMA と行列積の重なり方のどれがどれだけ効いたかは、この比較からは分けられない。
:::

# 結果の考察

この章の本質は、転送量を答えに必要な最小の量まで減らすと、律速する部品そのものが入れ替わり、実測がその新しい下限の近くまで縮むことである。ワークショップでは、同じ行列積を、入力の行列を 1 回だけ読んで使い回す書き方に変え、転送を運ぶ側の下限が演算にかかる下限より短くなり、律速する部品が転送から演算へ移ったことを確かめた。入れ替わりが起きたあとの実測は新しい下限のすぐ近くまで縮み、前の章で読み直しをしていたときに実測が下限から離れていた度合いとは対照的だった。

律速する部品が入れ替わったということは、これ以上転送を減らしても実行時間はほとんど縮まらず、縮めるには演算そのものを減らすしかない段階に入ったことを意味する。どちらの部品が律速しているかを確かめずに、転送を減らす工夫だけを積み重ねても、演算が律速する段階に入ったあとは効果が無い。

転送量をどこまで減らせるかは、使い回すデータをどれだけ手元の記憶に置いておけるかにも左右される。次は、手元に置けるデータの量と、置き場所の使い方を見る。

# SBUF にどれだけ置けるか

タイルを大きい形に取るとタイルの数は減るが、1 枚が SBUF を占める量は増える。1 枚の占有は $128 \times F \times$ 要素のバイト数で出せる。$F$ は free の方向の大きさで、bf16 で $F = 512$ なら 1 枚は 128 KiB、partition あたり 1 KiB である。partition あたり 224 KiB の SBUF には、この形のタイルが理屈の上では 224 枚載る。実際には、入力、出力、重みのタイルと、第 38 章 で扱う読み込みと計算を重ねるための予備のタイルで SBUF を分け合うので、そこまでは使えない。タイルの数と SBUF の占有のこの兼ね合いは、前の節の読み直しの話とつながっている。大きな塊を SBUF に置けば読み直しは減るが、そのぶん SBUF を使う。どちらの軸をどれだけ置くかは、SBUF の容量と、読み直しで増える転送量の両方を見て決める。

複数の処理を続けて行うときは、タイルごとに処理 1、処理 2、処理 3 を SBUF の上で続けて済ませ、中間の結果を HBM に降ろさずに次のタイルへ進める。第 23 章 で見た、演算を SBUF の上でつなぐ考え方が、タイルの単位でも同じように効く。代表的な例が FlashAttention で、系列の長さ $S$ に対する $S \times S$ のスコアの行列を丸ごと作らず、クエリのタイルを固定してキーと値のタイルを順に処理すれば、部分のスコアだけを PSUM と SBUF に作って使ったらすぐ捨てられる。この仕組みは 第 41 章 で扱う。

行列積の出力のタイルが 128 × 512 になるのは、partition が 128 個あることと、PSUM の 1 つのバンクに fp32 が 512 個入ることの 2 つから決まる。縮約の次元は 128 ずつに分けて PSUM の同じ場所に積み上げ、上限はタイルの数から TensorE と DMA の両方で出せる。`matmul_tiled` では DMA の側の上限が TensorE の側より長かったが、読み直しを無くし DMA の出し方も変えた `matmul_resident` では、実測が TensorE の側の下限の近くまで下がった。次の章では、同じ入力を SBUF の上でどう並べるかという、レイアウトの選び方に進む。タイルの形と置き場が決まっても、その中でデータをどの軸に沿って並べるかで、同じ演算の時間が変わることを見る。第 35 章
