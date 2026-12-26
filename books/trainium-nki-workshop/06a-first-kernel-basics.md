---
title: "最初のカーネルを書く"
---

# はじめに

倉庫から作業台に荷物を 1 つ運び、何もせずに倉庫へ戻してみる。荷物が無事に戻れば、通路も運搬係も正しく働いていると分かる。次に、荷物を 2 つ運び、作業台の上で中身を合わせて 1 つにしてから戻す。

この章では、同じことを Trainium の上で行う。倉庫が HBM、作業台が SBUF、運搬係が DMA である。配列を 1 枚写す `tile_copy` と、2 枚の配列を足す `add` という 2 つのカーネルを書き、コンパイルして実行し、NumPy の答えと一致することを確かめる。最後に実行時間を測り、運ぶ量と時間の関係を調べる。

NKI のカーネルは Python の関数として書く。この本のカーネルでは、配列の引数は HBM に置かれた入力で、戻り値は HBM に置かれた出力の配列である。関数の中では、第 4 章 で見た SBUF や PSUM に配列を作り、DMA でデータを運び、TensorE や VectorE などの演算器に命令を出す。

NKI のコードでは、2 つのモジュールを使い分ける。`nki.language` は `nl` と略して読み込み、配列の作成やデータ型など、言語としての部品を持つ。`nki.isa` は `nisa` と略して読み込み、`dma_copy` や `nc_matmul` のように、ハードウェアの命令 1 つにほぼ対応する関数を持つ。この本のカーネルは、どの部品にどの仕事をさせるかをコードから直接読み取れるように、ほとんどを `nisa` の命令で書く。

# 配列を写す、足す

最初のカーネルは、HBM の配列を SBUF に運び、そのまま HBM に書き戻すだけである。

```python
P = 128


def tile_copy(a):
    """HBM -> SBUF -> HBM for one tile a[128, F]: the smallest complete kernel."""
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    t = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=t, src=a)
    nisa.dma_copy(dst=out, src=t)
    return out
```

[kernels/basics.py の tile_copy](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L9-L18)

引数の `a` は、HBM に置かれた形 `[128, F]` の配列である。SBUF は 128 個のパーティションに分かれているので、SBUF に置く配列の 1 個目の軸をパーティションに対応させ、行 0 をパーティション 0、行 1 をパーティション 1 というように置く。残りの軸を free 軸と呼び、その長さが `F` である。この章では `F` を 512 とする。先頭の `P` はこのパーティションの数で、同じファイルのほかのカーネルが使う。1 つ目の `nl.ndarray` は出力の `out` を `buffer=nl.shared_hbm` で HBM に作り、2 つ目は作業用の `t` を `buffer=nl.sbuf` で SBUF に作る。1 つ目の `nisa.dma_copy` が HBM の `a` を SBUF の `t` へ運び、2 つ目が逆向きに `t` を `out` へ運ぶ。2 つ目は 1 つ目が書いた `t` を読むため、前の命令が終わるのを待ってから動き、コードに待ち合わせを書く必要はない。演算器には計算をさせず、以降のカーネルに共通する出入りの道だけを通る。

次のカーネルは、2 枚の配列を VectorE で足す。

```python
def add(a, b):
    """out = a + b for a[128, F], b[128, F] on VectorE."""
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    y = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    nisa.dma_copy(dst=y, src=b)
    z = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=z, data1=x, data2=y, op=nl.add, engine=nisa.engine.vector)
    nisa.dma_copy(dst=out, src=z)
    return out
```

[kernels/basics.py の add](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L21-L31)

前半は `tile_copy` と同じ形で、HBM の `a` と `b` を SBUF の `x` と `y` に運ぶ。`nisa.tensor_tensor` は、2 つの配列の要素どうしで演算をする命令である。`data1` と `data2` が入力、`dst` が書き先で、`op=nl.add` で足し算を選び、`engine=nisa.engine.vector` で VectorE に実行させる。入力も出力も SBUF にあるので、この命令は HBM に触れない。最後に、結果の `z` を DMA で HBM の `out` に書き戻す。運ぶ、計算する、書き戻すという 3 つのステップが、この本の多くのカーネルの基本の形になる。後の章では、これを何度も繰り返したり、時間を重ねたりして速くする。

![tile_copy が HBM と SBUF の間を dma_copy で往復する様子と、Python の関数からコンパイルして実機で計測するまでの流れ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/first-kernel-ja.png)
*図 11-1: tile_copy のデータの道と、ビルドから実行まで*

# コンパイルから実行まで

NKI の関数は、そのままでは Python の関数にすぎない。デバイスで動かすには、コンパイラに渡して NEFF と呼ぶ実行用のファイルにする。NEFF は Neuron Executable File Format を略した名前である。

この本では、測定の 1 単位をケースと呼び、カーネル、入力、NumPy の正解、許容する誤差を 1 組にする。すべてのケースを `workshop.py` の `run` で組み立てる。図のとおり、[`nki.jit` でカーネルの関数をコンパイルし](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L234-L244)、次に、Neuron のランタイムを Python から呼ぶためのライブラリ nrtpy で、[NEFF をデバイスに載せて実行する](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L247-L253)。カーネルを何本のプログラムとして起動するかは `grid` で決め、この章の 2 つのケースはどちらも `grid=1` で物理コア 1 個を使う。

実行では、[close](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L212-L216)が出力と正解の最大絶対誤差を正解の最大絶対値で割った相対誤差を計算し、ケースごとに決めた許容の `tol` 以下なら一致とみなす。`tile_copy` と `add` の 2 ケースは、FP32 の丸めの相対誤差 $10^{-7}$ 程度より少しだけ緩い、既定の許容 $10^{-6}$ をそのまま使う。`m.benchmark` は、`warmup_iter=5` と `benchmark_iter=20` で測る前に 5 回実行してから 20 回測り、`mode="device"` によりホストの時計ではなくデバイスの時計で平均を取る。この本の表に載せる時間はこの 20 回の平均である。

ケースは [`workshop.py` の `_cases`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L55-L56)の中で、名前、章の名前、カーネルの関数、入力を作る関数、正解を作る関数の順に 1 行で登録する。この章のケースは `copy_f512` と `add_f512` で、入力は `[128, 512]` の FP32 の乱数の配列である。乱数のシードは固定してあるので、同じコマンドを流せば同じ入力になる。

# ワークショップ: copy_f512 と add_f512 を実機で確かめる

:::message alert
**目標**: `tile_copy` と `add` が物理コア 1 個の上で NumPy と一致する結果を返すことを確かめる。さらに、実行時間が運ぶバイト数に比例するかどうかを調べる。
:::

:::message
**問い**: `copy_f512` と `add_f512` は、HBM との間でそれぞれ何バイトを読み書きするだろうか。時間がバイト数に比例するなら、`add_f512` の時間は `copy_f512` の何倍になるだろうか。
:::

:::details 答えの一例
配列 1 枚は $128 \times 512 \times 4 = 262{,}144$ バイトである。`copy_f512` は 2 枚分、`add_f512` は 3 枚分を運ぶので、比例するなら時間は 1.5 倍になる。`correct` が両方とも `True` であることを確かめ、`device_us_mean` の比を 1.5 と比べる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 add_f512 2>/dev/null" | tee /tmp/nkiw-ch06a.jsonl
```

```bash
python3 - <<'EOF'
import json
BYTES = {"copy_f512": 262144 + 262144, "add_f512": 262144 * 2 + 262144}
print(f"{'case':12} {'correct':>7} {'bytes':>8} {'measured[us]':>13} {'seen_BW[GB/s]':>14}")
for line in open("/tmp/nkiw-ch06a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    b = BYTES[r["case"]]
    t = r["device_us_mean"]
    print(f"{r['case']:12} {str(r['correct']):>7} {b:8d} {t:13.1f} {b / t / 1e3:14.1f}")
EOF
```
:::

コマンドの結果の一例を示す。`correct` は NumPy との一致、`bytes` は読み書きのバイト数の合計、`measured` はデバイスの時計で 20 回測った平均、`seen_BW` はそのバイト数を `measured` で割った見かけの帯域である。

```text
case         correct    bytes  measured[us]  seen_BW[GB/s]
copy_f512       True   524288          14.4            36.4
add_f512        True   786432          15.9            49.5
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`add_f512` が運ぶバイト数は `copy_f512` の［ア］倍だが、時間は約［イ］倍にしかならない。増えた 262,144 バイトを、増えた時間で割ると約［ウ］ GB/s になる。これは `copy_f512` の見かけの帯域の約［エ］倍である。
:::

:::details 答えと解説
［ア］は 1.5、［イ］は 1.1、［ウ］は 175、［エ］は 4.8 である。つまり、`copy_f512` の `seen_BW` は、転送そのもののスループットを表していない。

もし見かけの帯域がそのまま転送の真のスループットなら、262,144 バイト増えた `add_f512` は約 7.2 µs 長くかかるはずだが、実際の増加は約 1.5 µs しかなく、しかもこの中には足し算の時間も入っている。一方、第 6 章 で見た物理コア 1 個の読みの帯域、約 407 GB/s を使うと、書き込みも同じ帯域で進むと仮定して、`copy_f512` の転送は $524{,}288 / 407 \times 10^9 \approx 1.3$ µs で、14.4 µs の 1 割にも満たない。どちらの見方でも、測った時間の大部分は転送そのものではない何かに占められている。第 12 章 で、その正体を起動の費用として見積もる。
:::

# 結果の考察

この章では、カーネルを Python の関数として書き、コンパイルし、実機で動かし、答えを確かめるまでを一通り行った。カーネルの中身は、配列をどのメモリに置くかを決め、DMA で運び、演算器に計算させ、また DMA で戻すという単純な組み立てである。この先のカーネルも、この形を大きくしたものである。

時間を測ると、意外なことが分かった。運ぶ量を増やしても、時間はわずかしか延びなかった。計算を何もしない写すだけのカーネルでも、転送だけでは説明できない長い時間がかかった。荷物を運ぶ時間より、実行を始める準備のほうが長いような状態である。このため、小さなカーネルの時間をバイト数で割っても、転送のスループットは分からない。

この準備に当たる時間は、本当に運ぶ量によらず一定なのだろうか。第 12 章 では、運ぶ量を変えて測り、その大きさを見積もる。
