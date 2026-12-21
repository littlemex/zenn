---
title: "最初のカーネルを書く"
---

# はじめに

最初に書くカーネルは、できるだけ小さいものがよい。配列を 1 枚そのまま写すだけのカーネルなら、仕事はほとんど無いが、コンパイルから実行までの道筋を丸ごと一度に試せる。この章では、配列を 1 枚写す `tile_copy` と、2 枚の配列を足す `add` という 2 つの小さな NKI のカーネルを書き、コンパイルして trn2.48xlarge の上で実行し、NumPy の答えと一致することを確かめる。

NKI のカーネルは Python の関数として書く。この本のカーネルでは、配列の引数は HBM に置かれた入力で、戻り値は HBM に置かれた出力の配列である。関数の中では、SBUF や PSUM に配列を作り、DMA でデータを運び、演算器に命令を出す。登場する部品の役割は次のとおりである。

| 名前 | この章での役割 |
|---|---|
| HBM | カーネルの入力と出力の配列を置くメモリ |
| SBUF | チップの中にある作業用のメモリ。128 本のパーティションに分かれている |
| PSUM | TensorE が行列積の結果を書くメモリ。128 本のパーティションに分かれている |
| DMA | HBM と SBUF の間でデータを運ぶ |
| 演算器 | TensorE、VectorE、ScalarE など。SBUF や PSUM のデータを計算する |

NKI のコードでは、2 つのモジュールを使い分ける。`nki.language` は `nl` と略して読み込み、配列の作成やデータ型など、言語としての部品を持つ。`nki.isa` は `nisa` と略して読み込み、`dma_copy` や `nc_matmul` のように、ハードウェアの命令 1 つにほぼ対応する関数を持つ。ISA は Instruction Set Architecture を略した名前である。この本のカーネルは、どの部品にどの仕事をさせるかをコードから直接読み取れるように、ほとんどを `nisa` の命令で書く。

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

`P = 128` は、SBUF と PSUM のパーティションの数であり、TensorE の格子の行の数でもある。`tile_copy` 自体は `P` を参照せず、配列の形を入力の `a.shape` から取る。引数の `a` は、形が `[128, F]` の配列で、HBM に置かれている。この本のカーネルでは、SBUF と PSUM の配列の 1 個目の軸がパーティションで、残りの軸を free 軸と呼ぶ。この章の測定では `F` は 512 である。1 つ目の `nl.ndarray` は出力の `out` を `buffer=nl.shared_hbm` で HBM に作り、2 つ目は作業用の `t` を `buffer=nl.sbuf` で SBUF に作る。1 つ目の `nisa.dma_copy` が HBM の `a` を SBUF の `t` へ運び、2 つ目が逆向きに `t` を `out` へ運ぶ。演算器には計算をさせず、以降のカーネルに共通する出入りの道だけを通る。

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

前半は `tile_copy` と同じ形で、HBM の `a` と `b` を SBUF の `x` と `y` に運ぶ。`nisa.tensor_tensor` は、2 つの配列の要素どうしで演算をする命令である。`data1` と `data2` が入力、`dst` が書き先で、`op=nl.add` で足し算を選び、`engine=nisa.engine.vector` で VectorE に実行させる。入力も出力も SBUF にあるので、この命令は HBM に触れない。最後に、結果の `z` を DMA で HBM の `out` に書き戻す。運ぶ、計算する、書き戻すという 3 つのステップの順番は、どのカーネルでも共通する。

![tile_copy のデータの道と、ビルドから実行まで。上は HBM の a から SBUF の t を経て HBM の out へ dma_copy が 2 回流れる様子、下は Python の関数から nki.jit と StandaloneKernel で kernel.neff を作り、nrtpy で論理コア 1 個に load して 1 回実行し NumPy と照合してから device clock で 20 回計測するまでの流れ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/first-kernel-ja.png)
*図 10-1: tile_copy のデータの道と、ビルドから実行まで*

# コンパイルから実行まで

NKI の関数は、そのままでは Python の関数にすぎない。デバイスで動かすには、コンパイラに渡して NEFF と呼ぶ実行用のファイルにする。NEFF は Neuron Executable File Format を略した名前で、コンパイル済みのカーネルを収める。

この本では、測定の 1 単位をケースと呼ぶ。ケースは、カーネル、入力、NumPy の正解、許容する誤差などを 1 組にしたものである。すべてのケースを `workshop.py` の `run` で組み立てる。コンパイルの部分は次のとおりである。

```python
            k = nki.jit(case["fn"])._to_subclass(StandaloneKernel, target="trn2", artifacts_dir=d)
            if case["grid"] is not None:
                k = k[case["grid"]]
            cwd = os.getcwd(); os.chdir(d)
            try:
                k(**inputs, **case["kw"])
            except ImportError:
                pass
            os.chdir(cwd)
            if not os.path.exists(os.path.join(d, "kernel.neff")):
                raise RuntimeError("the compiler wrote no kernel.neff")
```

[workshop.py の run のコンパイルの部分](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L234-L244)

`nki.jit` は、Python の関数を NKI のカーネルとして扱うための入口である。`case["fn"]` が `tile_copy` や `add` のようなカーネルの関数である。`_to_subclass(StandaloneKernel, target="trn2", artifacts_dir=d)` は、そのカーネルを、ほかのフレームワークを通さずに単独でコンパイルする形に変え、`target="trn2"` で Trainium2 向けにし、成果物をケースごとのディレクトリ `d` に置く。`k[case["grid"]]` は、カーネルを何本のプログラムとして起動するかを決める。この本の設定では、プログラム 1 本が物理コア 1 個で動き、この章の 2 つのケースはどちらも `grid=1` で物理コア 1 個を使う。`k(**inputs, **case["kw"])` でカーネルを呼ぶと、この呼び出しの中でコンパイルが走り、`d` の下に `kernel.neff` ができる。

NEFF ができたら、nrtpy でデバイスに載せて実行する。nrtpy は Neuron Runtime の Python バインディングで、NEFF を特定のコアに載せ、入力を渡して実行し、出力を受け取れる。

```python
            m = NrtpyModel.load_from_neff(os.path.join(d, "kernel.neff"))
            ins = {n: NrtpyTensor.from_numpy(np.ascontiguousarray(inputs[n])) for n in m.input_tensors_info}
            outs = {n: NrtpyTensor.from_numpy(_zeros(v)) for n, v in m.output_tensors_info.items()}
            m(ins, outs)
            got = next(iter(outs.values())).numpy()
            ok, err = close(got, case["ref"](**inputs), case["tol"])
            b = m.benchmark(ins, outs, warmup_iter=5, benchmark_iter=20, mode="device")
```

[workshop.py の run の実行の部分](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L247-L253)

`m(ins, outs)` でカーネルを 1 回実行すると、`outs` の中身がデバイスで計算された出力に置き換わるので、`.numpy()` で NumPy の配列に戻す。`close` が、出力と正解の誤差を次の式で計算する。

$$
\mathrm{err} = \frac{\max_i |\mathrm{got}_i - \mathrm{want}_i|}{\max_i |\mathrm{want}_i| + 10^{-30}}
$$

[workshop.py の close](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L212-L216)

`want` はケースごとに NumPy で書いた正解で、`tile_copy` なら入力そのもの、`add` なら `a + b` である。分母の $10^{-30}$ は、正解がすべて 0 のときに 0 で割らないための小さな数である。誤差がケースごとに決めた許容の `tol` 以下なら一致とみなす。`tile_copy` と `add` の 2 ケースは、既定の許容の $10^{-6}$ をそのまま使う。

`m.benchmark` は、同じ入力でカーネルを繰り返し実行して時間を測る。`warmup_iter=5` と `benchmark_iter=20` で、測る前に 5 回実行してから 20 回測り、平均と最小を出す。この本の表に載せる時間はこの 20 回の平均で、`mode="device"` によりホストの時計ではなくデバイスの時計で測る。

ケースは `workshop.py` の `_cases` の中で、名前、章の名前、カーネルの関数、入力を作る関数、正解を作る関数の順に 1 行で登録する。この章の 2 つのケースは次の 2 行である。

```python
    add("copy_f512", "first-kernel", b.tile_copy, lambda: dict(a=f32(128, 512)), lambda a: a)
    add("add_f512", "first-kernel", b.add, lambda: dict(a=f32(128, 512), b=f32(128, 512)), lambda a, b: a + b)
```

[workshop.py のこの章のケース](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L55-L56)

`f32(128, 512)` は、シードを 0 に固定した 1 つの乱数生成器から作る `[128, 512]` の FP32 の配列である。生成器はすべてのケースで共有するので、同じケースを同じ順に流せば同じ入力になる。

# ワークショップ: copy_f512 と add_f512 を実機で確かめる

:::message alert
**目標**: `tile_copy` と `add` が正しくコンパイルされ、物理コア 1 個の上で NumPy と一致する結果を返し、デバイスの時計で時間が測れることを実機で確かめる。
:::

:::message
**問い**: `add_f512` は `copy_f512` より運ぶバイト数が多いのに、時間の増え方は小さいはずである。それを確かめるには、何を流して何を比べればよいだろうか。
:::

:::details 答えの一例
`copy_f512` と `add_f512` を流し、`correct` が両方とも `true` であることと `device_us_mean` を見る。合わせて、配列の形から求めた読み書きのバイト数を時間で割り、見かけの帯域も計算しておく。この見かけの帯域が 第 3 章 で見た約 407 GB/s よりずっと低ければ、時間の大部分は転送そのものではない何かに占められている、という手がかりになる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch06a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch06a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r copy_f512 add_f512 2>/dev/null" | tee /tmp/nkiw-ch06a.jsonl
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
copy_f512       True   524288          15.9            33.0
add_f512        True   786432          17.5            44.9
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`add_f512` が運ぶバイト数は `copy_f512` の約［ア］倍なのに、時間は約［イ］µs しか増えていない。見かけの帯域はどちらも 第 3 章 の実測の帯域よりずっと低く、`copy_f512` では約［ウ］分の 1 である。
:::

:::details 答えと解説
［ア］は 1.5、［イ］は 1.6、［ウ］は約 12 である。

時間のほとんどが転送そのものにかかっているなら、見かけの帯域は約 407 GB/s に近づくはずである。実際には 33.0 GB/s と、12 分の 1 ほどしかない。これは、時間の大部分が転送のバイト数とは関係のない何かに占められていることを示している。第 11 章 で、この何かの正体を起動の費用として見積もる。
:::

# 結果の考察

この章の本質は、カーネルを書いて実機で動かすまでの道のりを 1 本通したことである。データをどのメモリに置くかだけを決める層と、その配列どうしの間でデータを運ぶ命令や演算を出す層とが分かれていて、その両方を Python のまま書き、コンパイルして実機の上で走らせ、答えが正しいことを確かめた。あわせて測った実行時間からは、運ぶデータの量を増やしても、時間はそれに比例しては伸びないという食い違いが見つかった。つまり、カーネルを 1 回実行するには、運ぶ量にも計算の量にもよらない一定の費用がかかっているとみられる。第 11 章 では、この一定の費用がどれくらいの大きさで、何にかかっているのかを見積もる。
