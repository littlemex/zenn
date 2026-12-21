---
title: "nc_matmul を積み重ねる行列積と PSUM"
---

# はじめに

本を 1 冊書き写すとき、1 ページを写し終えるたびに新しい紙を使っていては、紙の枚数が増えるだけで何も変わらない。実際には、同じ原稿用紙に続きを書き足していき、最後にまとめて綴じる。TensorE も同じで、縮約の次元が 128 行を超える行列積は、128 行ずつのタイルに分けて複数回の命令を出し、その結果を同じ置き場に書き足していく。第 15 章 で見た TensorE の命令 1 回の時間は、この書き足しの仕組みの上に成り立っている。この章では、複数回の命令を書き足しながら 1 つの行列積にまとめる NKI のカーネルと、書き足し先になる PSUM の仕組みを見ていく。

# nc_matmul を書き足す matmul カーネル

NKI で行列積を書くと、次のようになる。$c = a^{\top} b$ を、$K$ が 128 の倍数の場合に 128 行ずつに分けて計算するカーネルで、docstring は省いて示す。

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

コードの中の `P` は、ファイルの先頭で 128 と定義した定数で、パーティションの数であり、TensorE の格子の行の数でもある。入力の `at` は $[K, M]$ で、計算したい $a$ を転置した形で渡している。TensorE は最初の次元で縮約するので、$a^{\top} b$ の縮約の次元 $K$ を、両方の入力の最初の次元にそろえておく必要がある。`b` は $[K, N]$ である。`ps` は PSUM の上の $[M, N]$ の FP32 の配列で、`nc_matmul` の結果は PSUM に書く。

ループは $K$ を 128 行ずつに分ける。各回で、`at` と `b` の 128 行分を DMA で SBUF の `s` と `m` に運び、`nc_matmul` で掛けて `ps` に書く。1 回目の `k = 0` では `accumulate=k > 0` が `False` なので、結果が `ps` に上書きされる。2 回目からは `True` になり、結果が `ps` にすでにある値に足し込まれる。こうして、$K/128$ 枚の部分の積の和が PSUM の上で積み上がる。足し込みまでを `nc_matmul` の 1 命令がするので、足し算の命令を別に出す必要はない。ループが終わったら、`tensor_copy` で PSUM の結果を SBUF の `c` に写し、最後に DMA で HBM に書く。PSUM から SBUF へ写すこの操作を、PSUM から追い出すという意味で eviction と呼ぶ。

![nc_matmul の 3 つのタイル。stationary は SBUF の [K ≤ 128, M ≤ 128]、moving は SBUF の [K ≤ 128, N ≤ 512]、結果は PSUM の [M, N] で、PSUM のパーティションは 8 個の bank に分かれる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/matmul-shapes-ja.png)
*図 16-1: nc_matmul の 3 つのタイル*

PSUM は、NeuronCore-v3 の 1 個あたり [2 MiB の置き場](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)である。128 個のパーティションがそれぞれ 16 KiB を持ち、その 16 KiB がさらに 2 KiB ずつの 8 個の bank に分かれる。FP32 の値は 1 個 4 B なので、1 つのパーティションの bank 1 個には $2{,}048 \div 4 = 512$ 個入る。moving の列の上限の 512 は、結果の 1 行が FP32 で 512 個になり、ちょうど bank 1 個に入る大きさと対応している。上のカーネルの `ps` は、$N \le 512$ なので bank 1 個に収まる。bank が 8 個あるので、PSUM には足し込みの途中の結果を 8 組まで同時に置ける。この使い方は 第 31 章 と 第 36 章 で扱う。

# ワークショップ: K を 8 枚のタイルに分けて測る

:::message alert
**目標**: 縮約の次元 $K$ を 8 枚のタイルに分けて足し込む行列積でも、命令 1 回の時間が stationary の列数 $M$ によらず、moving の列数 $N$ だけで決まることを実機で確かめる。
:::

:::message
**問い**: $M$ を変えても命令 1 回の時間が変わらないことを確かめるには、どんなケースを用意して、何を比べればよいだろうか。
:::

:::details 答えの一例
$K = 1{,}024$、$N = 512$ にそろえ、$M$ だけを変えた 2 つのケースを用意する。$K = 1{,}024$ は 128 行のタイル 8 枚分なので、どちらのケースも先ほどの `matmul` と同じ形で `nc_matmul` を 8 回積み重ねる。

| $K$ | $M$ | $N$ | 命令の数 | TensorE の時間の下限 | ケース名 |
|---|---|---|---|---|---|
| 1,024 | 128 | 512 | 8 | 1.7 µs | `matmul_k1024_m128_n512` |
| 1,024 | 1 | 512 | 8 | 1.7 µs | `matmul_k1024_m1_n512` |

下限だけを見れば、置きっぱなしにする側を 128 列もつ `matmul_k1024_m128_n512` と、トークン 1 個分の 1 列しかもたない `matmul_k1024_m1_n512` は、どちらも同じ 1.7 µs になるはずである。第 15 章 で測った命令 1 回だけのケースと同様、どちらの実測もこの下限よりずっと長くなると予想できる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つのケースをコンテナの中で実行し、結果の JSON を `/tmp/nkiw-08b.jsonl` に書く。2 つ目のコマンドで、その JSON から下限を計算し、実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-08b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-08b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_k1024_m128_n512 matmul_k1024_m1_n512 2>/dev/null" | tee /tmp/nkiw-08b.jsonl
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

コマンドの結果の一例を示す。`correct` が `true` なら、デバイスの結果が NumPy の答えと決めた誤差の範囲で一致している。`instr` が命令の数、`bound` が $\max(N, 64)$ サイクルから出した下限、`measured` がデバイスの時計で 20 回測った平均、最後の列が実測から下限を引いた残りの時間である。

```text
case                         correct instr bound[us]  measured[us]  measured-bound[us]
matmul_k1024_m128_n512          true     8       1.7          28.0                26.3
matmul_k1024_m1_n512            true     8       1.7          28.0                26.3
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$M = 128$ と $M = 1$ の下限も実測も［ア］である。これは、命令 1 回の時間が moving の列数 $N$ の数だけで決まり、stationary の列数 $M$ には［イ］という式のとおりである。一方、実測の 28.0 µs から下限の 1.7 µs を引いた約 26.3 µs は、このカーネルが行列積のほかに出している［ウ］の時間がほとんどを占めている。
:::

:::details 答えと解説
［ア］は同じ値、［イ］はよらない、［ウ］は DMA である。

![8枚のKタイルを足し込む行列積。M=128とM=1で下限1.7µs、実測28.0µsが一致する](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/matmul-ktile-workshop-ja.png)
*図 16-2: K を 8 枚のタイルに分けた行列積の下限と実測*

このカーネルは $K = 1{,}024$ のとき DMA を $8 + 8 + 1 = 17$ 回出す。stationary の 8 回は、$M = 128$ で 1 回あたり 32 KiB、$M = 1$ で 1 回あたり 256 B である。moving の 8 回は 1 回あたり 128 KiB である。残りの 1 回は結果を HBM へ書く DMA である。第 12 章 の測定では、DGE を使う DMA は 1 命令が 512 KiB 以上で帯域が頭打ちになった。stationary と moving の 16 回は、どれもそれより小さな DMA である。約 26.3 µs のうち eviction 1 回を除いた分をすべて DMA の時間とみなして 17 回で割ると 1 回あたり約 1.5 µs で、第 12 章 で測った、DGE を使う DMA 1 命令の固定の時間の約 0.8〜0.9 µs よりも長い。この測定では内訳を分けていないが、少なくとも残りの大半は TensorE 以外で使われている。
:::

# 結果の考察

この章の本質は、縮約の次元を複数のタイルに分けて PSUM の上で足し込んでも、命令 1 回の時間を決める規則は変わらないことである。置きっぱなしにする側の行列をトークン 1 個分まで小さくしても、下限も実測もそろった。これは、PSUM への足し込みという仕組み自体が、流し込む側の列の本数だけで時間が決まるという規則の上に素直に積み重なっていることを意味する。

もう 1 つ分かったのは、このような複数回の命令を出すカーネルでも、DMA の時間が TensorE 自身の計算時間よりずっと長く残ることである。入力をタイルごとに運ぶ代わりに一度だけ運んでおけば、この DMA の繰り返しを減らせるはずである。次の章では、入力を SBUF に置いたまま行列積だけを繰り返すカーネルで、TensorE そのもののスループットを測る。
