---
title: "HBM の帯域とコードの中の 3 つのメモリ"
---

# はじめに

第 5 章 では、HBM、SBUF、PSUM の容量と、DMA の転送のバイト数を増やすことの効果を見た。容量の次に要るのは、1 秒にどれだけ運べるかという帯域の値である。この章では、HBM の帯域を公開文書の値と何通りかの実測で比べ、行列積のカーネルのコードの中で 3 つのメモリがどう現れるかを確かめる。最後に、GPU の設計と比べて何が違うかを整理する。

# メモリごとの帯域

HBM の帯域の公開文書の値と、trn2.48xlarge で HBM から SBUF へ DMA で読んだときの実測のスループットを並べる。公開文書の 2.9 TB/s が上限の側の値で、実測の行は特定の設定で届いた値である。

| 範囲 | 帯域 | 出どころ |
|---|---|---|
| チップ全体 | 2.9 TB/s | [Trainium2 の公開文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) |
| 物理コア 1 個が、ほかのコアが止まっている間に読む | 約 407 GB/s | `stream_256m_grid1` で、1 回 1 MiB の転送を 2 本のキューに交互に出し、256 MiB を 659.7 µs |
| 論理コア 1 個の 2 個の物理コアが分けて読む | 約 666 GB/s | `stream_256m_grid2` で 256 MiB を 403.2 µs |
| 64 個の論理コアが同時に読む | チップあたり約 2.5 から 2.6 TB/s | 論理コアごとに 1 GiB を読み、ホストの時計で、1 個だけのときの 1.61 ms が 1.66 ms になった。別の実行では 1.618 ms が 1.710 ms になった |

TB/s は 1 秒あたり $10^{12}$ バイトで、GB/s は 1 秒あたり $10^{9}$ バイトである。一方、GiB、MiB、KiB はそれぞれ $2^{30}$、$2^{20}$、$2^{10}$ バイトである。表の実測の帯域は、運んだバイト数を起動の費用を含む時間で割った値である。物理コア 1 個の行は、$256 \times 2^{20}$ バイト $\div 659.7$ µs $\approx 407$ GB/s である。時間が起動の費用を含むので、実測の値は DMA が運んだ帯域を低めに見積もった値である。

表から 3 つのことが読める。1 つ目に、物理コア 1 個でも、チップの 2.9 TB/s を 8 等分した 362.5 GB/s より多く読める。この約 407 GB/s は、ほかのコアが止まっている間に測った値である。そのため、物理コア 1 個の帯域の上限を 2.9 TB/s の 8 等分で置くと、上限を低く見積もることになる。2 つ目に、2 個の物理コアで分けて読むと、帯域は 1 個のときの約 1.6 倍になる。3 つ目に、64 個の論理コアが同時に読んでも、論理コア 1 個あたりの時間の延びは、1 個だけで読むときと比べて約 3 から 6% に収まる。このとき、1 チップの 4 個の論理コアが合わせて約 2.5 から 2.6 TB/s を読んでいて、これは公開文書の 2.9 TB/s の約 87 から 89% である。帯域の測り方の詳細は 第 13 章 と 第 53 章 で扱う。

SBUF と PSUM の帯域は、公開文書に HBM と並べて比べられる形の値がない。この本では、SBUF と PSUM を読み書きする帯域を別の上限としては置かず、演算器の性能に含めて扱う。演算器は SBUF と PSUM に直接つながっていて、演算器が SBUF と PSUM のデータを処理する量は、演算器の性能を超えないからである。これはこの本のモデルの置き方で、SBUF と PSUM そのものの帯域を測った値ではない。

# コードで見る 3 つのメモリ

ここまでのハードウェアの作りが、NKI のコードでどう見えるかを確かめる。次は、第 16 章 で測る行列積のカーネルである。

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

引数の `at` と `b` は HBM にある入力である。`at` は形が `[K, M]` の行列で、計算したいのは $\mathrm{at}^{\top} \times b$ である。`at` を転置した形で渡すのは、TensorE が、足し合わせる軸の $K$ をパーティションの側に並べた入力を必要とするからである。`b` は形が `[K, N]` で、$K$ は 128 の倍数、$M$ は 128 以下、$N$ は 512 以下、入力は BF16 で出力は FP32 という前提である。

`nl.ndarray` は、どのメモリに置くかを `buffer=` で指定して配列を作る関数である。ループの前の `ps` は `buffer=nl.psum` なので PSUM に置かれ、行列積の結果を足し込む場所になる。ループの中の `s` と `m` は `buffer=nl.sbuf` なので SBUF に置かれる。`P` はファイルの先頭で 128 と決めてあり、パーティションの数である。

ループは、行列積で足し合わせる軸の $K$ を 128 行ずつに切って進む。`nisa.dma_copy` は DMA の命令で、HBM の 128 行分を SBUF の `s` と `m` に運ぶ。`nisa.nc_matmul` は TensorE の命令で、`s` を格子に置き、`m` を流し込み、結果を `ps` に書く。`accumulate=k > 0` は、1 回目は上書きし、2 回目からは足し込むという指定で、これが PSUM の足し込みを TensorE が制御するということの、コードでの姿である。

ループが終わったら、`nisa.tensor_copy` で PSUM の `ps` を SBUF の `c` へ移す。`engine=nisa.engine.vector` は、この退避を VectorE にさせる指定である。最後に `buffer=nl.shared_hbm` で HBM に出力の `out` を作り、DMA で `c` を書き戻す。このように、NKI のコードでは、どのデータをどのメモリに置き、どの部品で運び、どの部品で計算するかを、1 行ずつ自分で書く。

# GPU との違い

GPU のカーネルを書いてきた人は、ここで考え方を切り替える必要がある。最大の違いは、チップの上の SRAM がキャッシュなのか、スクラッチパッドなのかである。キャッシュは、ハードウェアが中身を自動で出し入れするメモリで、どのデータが載っているかはプログラムからは見えない。スクラッチパッドは、番地を持つ普通のメモリで、何をいつ載せていつ降ろすかを、すべてソフトウェアが命令する。

SBUF はスクラッチパッドである。SBUF と PSUM は、[データの置き場と移動をプログラマが明示的に管理する 2 次元のメモリ](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)である。GPU にも、プログラムが管理する shared memory というスクラッチパッドがある。違いは、GPU の一般的な設計ではハードウェアが管理するキャッシュも同時に働くのに対し、Trainium ではメモリの間の移動がすべて DMA か演算器の命令として明示されることである。

| 観点 | GPU の一般的な設計 | Trainium |
|---|---|---|
| チップの上のメモリ | ハードウェアが管理するキャッシュと、プログラムが管理する shared memory | ソフトウェアが管理するスクラッチパッドの SBUF と PSUM |
| データの移動 | キャッシュに載ったデータの出し入れはハードウェアが決める | どのデータをいつ運ぶかを DMA と演算器の命令で書く |

この設計には、SBUF と PSUM の中身を自動で出し入れする仕組みがない。その代わりに、カーネルを書く人が、データをどのメモリに置くかを命令で決められる。そのため、SBUF の上で処理をつないで HBM の往復を減らす融合を、自分で設計できる。

# ワークショップ: 物理コア 1 個の帯域を測る

:::message alert
**目標**: 物理コア 1 個の HBM の帯域を、チップ全体の公開値を物理コアの数で単純に 8 等分した値と比べ、単純な等分が低すぎる見積もりであることを確かめる。
:::

:::message
**問い**: 物理コア 1 個が単独で読むときの帯域を測るには、何を測って、チップ全体の公開値とどう比べればよいだろうか。
:::

:::details 答えの一例
ほかの物理コアを使わずに 1 個だけで大きなデータを HBM から読み、運んだバイト数を時間で割って帯域を出す。それを、チップ全体の公開値の 2.9 TB/s をチップに載る物理コア 8 個で割った値と比べる。

この章では `stream_256m_grid1` を使う。1 回 1 MiB の転送を 2 本のキューに交互に出しながら、256 MiB を読む。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-03c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-03c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r stream_256m_grid1 2>/dev/null" | tee /tmp/nkiw-03c.jsonl
```

```bash
python3 - <<'EOF'
import json
CHIP_BW = 2.9e12
CORES_PER_CHIP = 8
EQUAL_SHARE = CHIP_BW / CORES_PER_CHIP
BYTES = 256 * 2 ** 20
print(f"chip BW = {CHIP_BW / 1e12:.1f} TB/s, 8-way equal share = {EQUAL_SHARE / 1e9:.1f} GB/s")
print(f"{'case':20} {'correct':>7} {'measured[us]':>13} {'BW[GB/s]':>9} {'BW/equal-share':>15}")
for line in open("/tmp/nkiw-03c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    bw = BYTES / (t * 1e-6)
    print(f"{r['case']:20} {str(r['correct']):>7} {t:13.1f} {bw / 1e9:9.1f} {bw / EQUAL_SHARE:15.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`BW[GB/s]` は運んだ 256 MiB を `measured[us]` で割った実測の帯域で、`BW/equal-share` はそれをチップ全体の 2.9 TB/s を物理コア 8 個で等分した値と比べた比である。

```text
chip BW = 2.9 TB/s, 8-way equal share = 362.5 GB/s
case                 correct  measured[us]  BW[GB/s]  BW/equal-share
stream_256m_grid1       True         659.7     406.9            1.12
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

物理コア 1 個が単独で読んだ実測の帯域は約［ア］GB/s で、チップ全体の公開値を物理コアの数で単純に 8 等分した約 362.5 GB/s の約［イ］倍である。つまり、物理コア 1 個の帯域の上限を単純な 8 等分で見積もると、実際より［ウ］。
:::

:::details 答えと解説
［ア］は 406.9、［イ］は 1.12、［ウ］は低すぎる、である。

物理コア 1 個が、ほかのコアが止まっている間に読んだ帯域は、8 等分の見積もりより 12% 多い。この実測はほかのコアが止まっている条件でのものなので、8 個の物理コアが同時に読むときの 1 個あたりの帯域はこれより下がるはずだが、少なくとも静止条件での上限を単純な等分だけで決めるのは低すぎる見積もりになることが、この測定から確かめられた。
:::

# 結果の考察

この章と前の章で、演算器の性能と HBM の帯域という、性能の上限を見積もる roofline モデルの 2 つの入力の出どころがそろった。ワークショップで確かめたのは、物理コア 1 個の帯域の上限を、チップ全体の値を物理コアの数で単純に割っただけで見積もると、実際より低すぎる値になることである。しかし、物理コア 1 個の中には TensorE、VectorE、ScalarE、DMA という別々の部品があり、どの部品の仕事が時間を決めるかは、まだ 1 つの式にまとめていない。次の章では、実際の行列積のカーネルのコードから演算の回数とバイト数を数え、この章までの値で性能の上限を見積もり、それを時間の下限として実測と比べる。
