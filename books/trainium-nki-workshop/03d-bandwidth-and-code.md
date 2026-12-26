---
title: "HBM の帯域とコードの中の 3 つのメモリ"
---

# はじめに

大きな倉庫から、8 台のトラックで荷物を運び出すところを思い浮かべよう。倉庫の出口は全員で共有していて、1 秒に通れる量に限りがある。1 台だけなら出口は空いていて、運べる量はトラックの性能で決まる。8 台が一斉に走ると出口が混み、1 台あたりの量は減る。

倉庫が HBM、トラックが物理コアごとの DMA、1 秒に運べる量が帯域である。第 5 章 では容量を見た。この章では帯域を測り、行列積のカーネルのコードの中で荷物を運ぶ命令がどこにあるかを確かめ、最後に GPU の設計と比べる。

# メモリごとの帯域

HBM の帯域の公開文書の値と、trn2.48xlarge で HBM から SBUF へ DMA で読んだ実測のスループットを並べる。公開文書の 2.9 TB/s が上限の側の値で、実測の行は特定の設定で届いた値である。

| 範囲 | 帯域 | 出どころ |
|---|---|---|
| チップ全体 | 2.9 TB/s | [Trainium2 の公開文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) |
| 物理コア 1 個が、ほかのコアが止まっている間に読む | 約 407 GB/s | `stream_256m_grid1` で 256 MiB を 659.0 µs |
| 論理コア 1 個の 2 個の物理コアが分けて読む | 約 666 GB/s | `stream_256m_grid2` で 256 MiB を 403.2 µs |
| 64 個の論理コアが同時に読む | チップあたり約 2.5 から 2.6 TB/s | 論理コアごとに 1 GiB を読み、ホストの時計で、1 個だけのときの 1.61 ms が 1.66 ms になった |

TB/s は 1 秒あたり $10^{12}$ バイト、GB/s は 1 秒あたり $10^{9}$ バイトであり、GiB、MiB、KiB はそれぞれ $2^{30}$、$2^{20}$、$2^{10}$ バイトである。表の実測の帯域は、運んだバイト数を起動の費用を含む時間で割った値である。時間が起動の費用を含むので、実測の値は DMA が運んだ帯域を低めに見積もった値である。最後の行だけはホストの時計で測ったので、ほかの行との数 % の差は、測り方の違いを含むかもしれない。

表は、物理コア 1 個あたりに直すと読みやすい。1 個だけで読むと約 407 GB/s だが、2 個で分けて読むと 1 個あたり約 333 GB/s に下がり、64 個の論理コアが同時に読むと 1 個あたり約 323 GB/s まで下がる。コアを 2 倍にしても、帯域は約 1.6 倍にしかならない。下がる原因は、この測定だけでは分からない。測り方の詳細は 第 13 章 と 第 57 章 で扱う。

SBUF と PSUM の帯域は、公開文書に HBM と並べて比べられる形の値がない。この本ではこれを別の上限としては置かない。演算器は SBUF や PSUM を読み書きしながら計算するので、演算器のスループットを実測すれば読み書きの時間も含まれるからである。これは見積もりを簡単にするための約束であり、帯域が無限だという意味ではない。

# コードで見る 3 つのメモリ

ここまでのハードウェアの作りが、NKI のコードでどう見えるかを確かめる。第 17 章 で測る行列積のカーネルである。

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

引数の `at` と `b` は HBM にある入力である。`at` は形が `[K, M]` の行列で、計算したいのは $\mathrm{at}^{\top} \times b$ である。`at` を転置した形で渡すのは、TensorE が足し合わせる軸の $K$ をパーティションの側に並べた入力を必要とするからである。`b` は形が `[K, N]` で、$K$ は 128 の倍数、$M$ は 128 以下、$N$ は 512 以下、入力は BF16、出力は FP32 である。

`nl.ndarray` は `buffer=` でどのメモリに置くかを指定して配列を作る関数である。ループの前の `ps` は `buffer=nl.psum` で PSUM に置かれ、行列積の結果を足し込む場所になる。ループの中の `s` と `m` は `buffer=nl.sbuf` で SBUF に置かれる。`P` はファイルの先頭で 128 と決めたパーティションの数である。

ループは、行列積で足し合わせる軸の $K$ を 128 行ずつに切って進む。`nisa.dma_copy` は DMA の命令で、HBM の 128 行分を SBUF の `s` と `m` に運ぶ。`nisa.nc_matmul` は TensorE の命令で、`s` を格子に置き、`m` を流し込み、結果を `ps` に書く。`accumulate=k > 0` は 1 回目は上書きし 2 回目からは足し込むという指定で、PSUM の足し込みを TensorE が制御するということの、コードでの姿である。

$M = 128$、$N = 512$ のとき BF16 は 1 要素が 2 バイトなので、1 回の `dma_copy` が HBM から運ぶ量は $128 \times (128 + 512) \times 2 = 163{,}840$ バイトであり、約 407 GB/s なら約 0.40 µs かかる。407 GB/s は 1 MiB の大きな転送で得た値なので、小さい転送のこのループでは実際にはこれより長くかかる。帯域の値は、このように `dma_copy` の行 1 つの時間を見積もるために使う。

ループが終わったら、`nisa.tensor_copy` で PSUM の `ps` を SBUF の `c` へ移す。`engine=nisa.engine.vector` はこの退避を VectorE にさせる指定である。最後に `buffer=nl.shared_hbm` で HBM に `out` を作り、DMA で `c` を書き戻す。

# GPU との違い

普通の Python や C のプログラムは、CPU のキャッシュがデータを自動で手元に置くので、どのメモリに置くかを書かない。キャッシュはハードウェアが中身を自動で出し入れするメモリで、スクラッチパッドは逆に、何をいつ載せ降ろすかをソフトウェアがすべて決めるメモリである。GPU は、プログラムが管理する shared memory と、ハードウェアが管理するキャッシュの両方を持つ。一方 SBUF と PSUM は、[データの置き場と移動をプログラマが明示的に管理する 2 次元のメモリ](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)である。先ほどのコードで `dma_copy` を 1 行消すと、代わりに運ぶ仕組みはなく計算結果は正しくならない。

この設計には SBUF と PSUM を自動で出し入れする仕組みがなく、カーネルを書く人がデータの置き場を命令で決める。融合は GPU でも使われる工夫だが、Trainium では中間結果を SBUF に残すか HBM に戻すかをすべて書く人が決め、残すと決めれば往復を確実に減らせる。

# ワークショップ: 物理コア 1 個の帯域を測る

:::message alert
**目標**: 物理コア 1 個が単独で読むときの HBM の帯域を測り、チップ全体の公開値の 8 等分と比べる。8 個が同時に読むときの 1 個あたりの帯域も表から求め、見積もりの値が同時に読むコアの数で変わることを確かめる。
:::

:::message
**問い**: 物理コア 1 個が単独で読むときの帯域を測るには、何を測り、チップ全体の公開値とどう比べればよいだろうか。
:::

:::details 答えの一例
ほかの物理コアを使わずに 1 個だけで HBM から大きなデータを読み、バイト数を時間で割って帯域を出す。それを、チップ全体の公開値 2.9 TB/s を物理コア 8 個で割った値と比べる。

この章では `stream_256m_grid1` を使う。キューは DMA への転送の依頼を並べる列で、2 本に交互に出すのは 1 つを待つ間にもう 1 つを進めるためである。256 MiB という大きな量にするのは、起動の費用の割合を約 2% まで小さくするためである。`NEURON_RT_VISIBLE_CORES=0` は 0 番の論理コアを使う指定で、名前の末尾 `grid1` はその論理コアの物理コア 2 個のうち 1 個だけを使う。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに貼って流す。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r stream_256m_grid1 2>/dev/null" | tee /tmp/nkiw-03c.jsonl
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

コマンドの結果の一例を示す。`BW[GB/s]` は 256 MiB を `measured[us]` で割った実測の帯域、`BW/equal-share` はそれを 2.9 TB/s の 8 等分と比べた比である。

```text
chip BW = 2.9 TB/s, 8-way equal share = 362.5 GB/s
case                 correct  measured[us]  BW[GB/s]  BW/equal-share
stream_256m_grid1       True         659.0     407.4            1.12
```

:::message
**穴埋め問題**: 結果の表と、この章の帯域の表を使って、空欄を埋めよう。

物理コア 1 個が単独で読んだ帯域は、8 等分の値の約［ア］倍である。8 個すべてがこの帯域で読めたら合計は約［イ］TB/s になり、チップ全体の公開値 2.9 TB/s を［ウ］。実際に全部のコアが同時に読むと、チップあたり約 2.5 から 2.6 TB/s なので、物理コア 1 個あたりは約［エ］GB/s で、8 等分の値より［オ］。
:::

:::details 答えと解説
［ア］は 1.12、［イ］は 3.3、［ウ］は超える、［エ］は 313 から 325、［オ］は低い、である。

1 個だけで読むときは、ほかのコアが使っていない分の帯域も使えるので 8 等分より速い。しかし 8 個すべてが 407 GB/s で読めば合計が公開値を超えるので、全部が読むときの 1 個あたりの帯域は単独のときより必ず下がる。見積もりには、1 個で動くカーネルなら単独の実測を、全部で動くカーネルなら同時に読んだときの実測を使う。
:::

# 結果の考察

HBM の帯域は、チップの 8 個の物理コアが分け合う資源である。1 個だけが読むときは等分の見積もりより速く読め、全部が同時に読むときは 1 個あたりの帯域が等分の値より下がる。帯域の値を使うときは、何個のコアが同時に読んでいる値かを必ず確かめる。

もう 1 つ確かめたのは、データの移動がコードに 1 行ずつ現れることである。Trainium にはデータを自動で SBUF に載せるキャッシュがなく、コードの `dma_copy` を数えれば、HBM と何バイトやり取りするかを動かす前に計算できる。

ここまでの章で、演算器の性能と HBM の帯域という roofline モデルの 2 つの入力がそろった。次の章では、カーネルのコードから演算の回数とバイト数を数え、時間の下限を予想して実測と比べる。
