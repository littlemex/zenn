---
title: "nc_matmul を積み重ねる行列積と PSUM"
---

# はじめに

1,024 個の品物の代金を合計したいが、かごには 128 個しか入らないとする。このとき、かごごとの小計を 8 枚の紙に書き、あとで足し直す必要はない。レジの合計欄を消さずに次のかごを通せば、8 回目が終わったとき、合計欄には全部の合計が出ている。

TensorE の行列積も同じである。1 回の命令で縮約できるのは 128 行までなので、それより長い行列積は 128 行ずつのタイルに分け、結果を同じ置き場に足し込んでいく。この合計欄にあたる置き場が PSUM である。違うのは、合計欄が 1 つではなく、結果の行列の要素の数だけ並んでいることである。この章では、足し込みで 1 つの行列積を仕上げるカーネルを読み、その時間が何に使われているかを実機で調べる。

# nc_matmul の結果を足し込む matmul カーネル

$c$ の 1 つの要素は、$K$ 個の積の和である。和は途中で区切っても答えが変わらないので、128 行ずつの組に分けられる。$a$ と $b$ の $t$ 番目の 128 行を $a_t$、$b_t$ と書くと、次のようになる。

$$
c = a^{\top} b = \sum_{t=0}^{K/128-1} a_t^{\top} b_t
$$

右辺の $a_t^{\top} b_t$ は、どれも $c$ と同じ $[M, N]$ の形をしている。だから、同じ大きさの置き場を 1 つ用意し、そこに順に足していけばよい。この途中の和を部分和、英語で partial sum と呼び、PSUM の名前はここから来ている。NKI では次のカーネルになる。$K$ が 128 の倍数の場合に 128 行ずつに分けて計算し、docstring は省いて示す。

```python
def matmul(at, b):
    K, M = at.shape
    N = b.shape[1]
    ps = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(K // P):
        s = nl.ndarray((P, M), dtype=at.dtype, buffer=nl.sbuf)
        m = nl.ndarray((P, N), dtype=b.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=s, src=at[k * P:(k + 1) * P, :])
        nisa.dma_copy(dst=m, src=b[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=k > 0)
    c = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=c)
    return out
```

[kernels/basics.py の matmul](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L76-L95)

このカーネルが分けるのは $K$ だけである。そのため、$K$ は 128 の倍数、$M$ は 128 以下、$N$ は 512 以下という条件で使う。これは `nc_matmul` の 1 命令が受け取れる大きさの上限から来ている。この章の測定では、入力は 1 個 2 B、結果は 1 個 4 B の FP32 である。

コードの中の `P` は、ファイルの先頭で 128 と定義した定数で、パーティションの数であり、TensorE の格子の行の数でもある。入力の `at` は $[K, M]$ で、計算したい $a$ を転置した形で渡している。`b` は $[K, N]$ である。ループは $K$ を 128 行ずつに分ける。各回で、`at` と `b` の 128 行分を DMA で SBUF の `s` と `m` に運び、`nc_matmul` で掛けて `ps` に書く。1 回目の `k = 0` では `accumulate=k > 0` が `False` なので結果が `ps` に上書きされ、2 回目からは `True` になって結果がすでにある値に足し込まれる。足し込みまでを `nc_matmul` の 1 命令がするので、足し算の命令を別に出す必要はない。ループが終わったら、`tensor_copy` で PSUM の結果を SBUF の `c` に写す。`engine=nisa.engine.vector` は、この写す作業を TensorE ではなく VectorE に任せる指定である。最後に DMA で HBM に書く。PSUM から SBUF へ写すこの操作を、PSUM から追い出すという意味で eviction と呼ぶ。

![nc_matmul の 3 つのタイル。stationary は SBUF の [K ≤ 128, M ≤ 128]、moving は SBUF の [K ≤ 128, N ≤ 512]、結果は PSUM の [M, N] で、PSUM のパーティションは 8 個の bank に分かれる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/matmul-shapes-ja.png)
*図 18-1: nc_matmul の 3 つのタイル*

PSUM は、NeuronCore-v3 の 1 個あたり [2 MiB の置き場](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)である。128 個のパーティションがそれぞれ 16 KiB を持ち、その 16 KiB がさらに 2 KiB ずつの 8 個の bank に分かれる。FP32 の値は 1 個 4 B なので、1 つのパーティションの bank 1 個には $2{,}048 \div 4 = 512$ 個入る。moving の列の上限の 512 は、結果の 1 行が FP32 で 512 個になり、ちょうど bank 1 個に入る大きさと対応している。$N$ を 512 以下に限っているので、`ps` の 1 行は bank 1 個に収まる。bank が 8 個あるので、1 行が 512 個の結果なら、PSUM には足し込みの途中の結果を 8 組まで同時に置ける。この使い方は 第 34 章 と 第 41 章 で扱う。

# ワークショップ: K を 8 枚のタイルに分けて測る

:::message alert
**目標**: 縮約の次元 $K$ を 8 枚のタイルに分けて足し込む行列積で、stationary の列数 $M$ を 128 から 1 に減らし、掛け算の回数を 128 分の 1 にしても、カーネル全体の時間がほとんど減らないことを実機で確かめる。さらに、その時間が何に使われているかを見積もる。
:::

:::message
**問い**: $M$ を 128 から 1 に減らすと、掛け算の回数は 128 分の 1 になる。カーネル全体の時間も短くなるだろうか。TensorE の時間の下限を計算して予想し、確かめるためのケースを 2 つ用意しよう。
:::

:::details 答えの一例
$K = 1{,}024$、$N = 512$ にそろえ、$M$ だけを変えた 2 つのケースを用意する。$K = 1{,}024$ は 128 行のタイル 8 枚分なので、どちらのケースも先ほどの `matmul` と同じ形で `nc_matmul` を 8 回積み重ねる。

| $K$ | $M$ | $N$ | 命令の数 | TensorE の時間の下限 | ケース名 |
|---|---|---|---|---|---|
| 1,024 | 128 | 512 | 8 | 1.7 µs | `matmul_k1024_m128_n512` |
| 1,024 | 1 | 512 | 8 | 1.7 µs | `matmul_k1024_m1_n512` |

下限だけを見れば、置きっぱなしにする側を 128 列もつ `matmul_k1024_m128_n512` と、1 列しかもたない `matmul_k1024_m1_n512` は、どちらも同じ 1.7 µs になるはずである。第 17 章 で測った命令 1 回だけのケースと同様、どちらの実測もこの下限よりずっと長くなると予想できる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドで 2 つのケースをコンテナの中で実行し、結果の JSON を `/tmp/nkiw-08b.jsonl` に書く。2 つ目のコマンドで、その JSON から下限を計算し、実測と並べて表にする。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_k1024_m128_n512 matmul_k1024_m1_n512 2>/dev/null" | tee /tmp/nkiw-08b.jsonl
```

```bash
python3 - <<'EOF'
import json
CLOCK = 2.4e9
N = 512
INSTR = 8
print(f"{'case':28} {'correct':>7} {'instr':>5} {'bound[us]':>9} {'measured[us]':>13} {'measured-bound[us]':>18}")
for line in open("/tmp/nkiw-08b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    bound = INSTR * max(N, 64) / CLOCK * 1e6
    t = r["device_us_mean"]
    print(f"{r['case']:28} {str(r['correct']):>7} {INSTR:5} {bound:9.1f} {t:13.1f} {t - bound:18.1f}")
EOF
```
:::

コマンドの結果の一例を示す。`instr` が `nc_matmul` の命令の数、`bound` が $\max(N, 64)$ サイクルから出した下限である。この式に $M$ は入っていないので、2 つのケースの下限は計算の時点で必ず同じになる。`measured` がデバイスの時計で 20 回測った平均で、カーネルの起動の固定費も含む。最後の列は、TensorE の下限だけでは説明できない時間である。

```text
case                         correct instr bound[us]  measured[us]  measured-bound[us]
matmul_k1024_m128_n512          True     8       1.7          25.2                23.5
matmul_k1024_m1_n512            True     8       1.7          25.0                23.3
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。カーネルを 1 回起動するだけでかかる固定費は 14.4 µs とする。

$M$ を 128 から 1 に減らすと掛け算の回数は 128 分の 1 になるが、実測の差はわずか［ア］µs である。TensorE の下限が実測に占める割合は約［イ］% しかない。実測から下限と起動の固定費を引くと約［ウ］µs が残り、ここに DMA と eviction の時間が入る。
:::

:::details 答えと解説
［ア］は 0.2、［イ］は 7、［ウ］は 9.1 である。$M = 1$ では格子の 128 列のうち 1 列しか使わないが、残りの列が空いていても、moving の 512 列を流し込む時間は縮まない。だから下限はどちらも同じ 1.7 µs になる。実測もこの予想とほぼ一致しており、わずかな差は測定のばらつきの範囲である。ただし、TensorE の時間は全体の約 7 % なので、これだけで命令 1 回の時間を測ったことにはならない。

![8枚のKタイルを足し込む行列積。M=128とM=1で下限1.7µs、実測がほぼ一致する](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/matmul-ktile-workshop-ja.png)
*図 18-2: K を 8 枚のタイルに分けた行列積の下限と実測*

実測の 25.2 µs を 3 つに分けて考える。まず、カーネルを 1 回起動するだけでかかる固定費が約 14.4 µs ある。次に、TensorE の下限が 1.7 µs である。残りは $25.2 - 14.4 - 1.7 = 9.1$ µs で、ここに DMA と eviction の時間が入る。

DMA は $8 + 8 + 1 = 17$ 回出ている。stationary の 8 回は、$M = 128$ で 1 回 32 KiB、$M = 1$ で 1 回 256 B である。moving の 8 回は、どちらのケースも 1 回 128 KiB である。最後の 1 回は結果を HBM に書く DMA で、$M = 128$ で 256 KiB、$M = 1$ で 2 KiB である。

9.1 µs を 17 回で割ると、1 回あたり約 0.5 µs になる。これは 第 13 章 で測った DMA 1 命令の固定の時間、約 0.95 µs より短い。1 つずつ順番に終わるのを待っていたら、こうはならない。`s` と `m` を運ぶ DMA のように互いを待たなくてよい命令が、時間を重ねて進んでいると考えると説明が付く。ただし、この測定だけでは重なり方までは分からない。
:::

# 結果の考察

この章の本質は、大きな行列積を小さな行列積の和に分け、同じ置き場に足し込めば 1 つの答えになることである。足し込みは行列積の命令の中で済むので、足し算の命令を別に出す必要はない。PSUM は、この途中の和を置くための場所である。

実機では、stationary を 128 列から 1 列に減らしても、カーネル全体の時間はほとんど変わらなかった。計算の量が減れば速くなる、とは限らないのである。TensorE の時間は流し込む側の列数で決まり、格子の列が空いていても縮まない。そのうえ、この大きさの行列積では、時間の大半はカーネルの起動とデータの運搬に使われていて、TensorE が計算する時間はわずかである。

これは、この測定では TensorE そのもののスループットがほとんど見えていない、ということでもある。TensorE のスループットを知るには、一度運んだ入力を何度も使い、起動と運搬の時間を相対的に小さくすればよい。次の章では、入力を SBUF に置いたまま行列積だけを繰り返し、TensorE のスループットを測る。
