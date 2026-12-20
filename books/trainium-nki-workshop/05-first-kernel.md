---
title: "最初のカーネル"
---

# はじめに

この章では、いちばん小さな NKI のカーネルを書き、コンパイルし、trn2.48xlarge の上で実行して、NumPy の答えと一致することを確かめる。題材は、配列を 1 枚写すだけのカーネルと、2 枚の配列を足すカーネルである。仕事はほとんどないが、NKI のカーネルの形、メモリの置き場の指定、DMA と演算器の命令、コンパイルから実行までの流れが、すべてこの 2 つに入っている。

もう 1 つの目的は、どのカーネルにもかかる起動の費用を測ることである。この本の実測の時間には、この費用が含まれている。その大きさを最初に知っておけば、以降の章で時間の短いケースを正しく読める。

# NKI のカーネルの形

NKI のカーネルは、Python の関数として書く。関数の引数は HBM に置かれた入力の配列で、戻り値は HBM に置かれた出力の配列である。関数の中では、SBUF や PSUM に配列を作り、DMA でデータを運び、演算器に命令を出す。

NKI のコードでは、2 つのモジュールを使い分ける。`nki.language` は `nl` と略して読み込み、配列の作成やデータ型、関数の名前など、言語としての部品を持つ。`nki.isa` は `nisa` と略して読み込み、`dma_copy` や `nc_matmul` のように、ハードウェアの命令 1 つにほぼ対応する関数を持つ。ISA は Instruction Set Architecture を略した名前で、ハードウェアが受け付ける命令の一覧を指す。この本のカーネルは、ほとんどを `nisa` の命令で書く。どの部品にどの仕事をさせるかを、コードから直接読み取れるようにするためである。

# 配列を 1 枚写す

最初のカーネルは、HBM の配列を SBUF に運び、そのまま HBM に書き戻すだけである。

```python
P = 128  # partitions of SBUF and PSUM, and rows of the TensorE array


def tile_copy(a):
    """HBM -> SBUF -> HBM for one tile a[128, F]: the smallest complete kernel."""
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)  # the result lives in HBM
    t = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)          # a tile in on-chip SBUF
    nisa.dma_copy(dst=t, src=a)                                     # HBM -> SBUF
    nisa.dma_copy(dst=out, src=t)                                   # SBUF -> HBM
    return out
```

[kernels/basics.py の tile_copy](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/basics.py#L9-L18)

`P = 128` は、SBUF と PSUM のパーティションの数である。TensorE の格子の行の数でもあり、この本のすべてのカーネルがこの数を使う。

引数の `a` は、形が `[128, F]` の配列で、HBM に置かれている。`F` は free 軸の長さで、このケースでは 512 である。

1 行目の `nl.ndarray` は、出力の `out` を作る。`buffer=nl.shared_hbm` は、この配列を HBM に置くという指定である。カーネルが返す配列は、HBM に置かなければならない。

2 行目の `nl.ndarray` は、作業用の `t` を作る。`buffer=nl.sbuf` なので、`t` は SBUF に置かれる。形は `a` と同じ `[128, 512]` で、1 個目の軸の 128 がパーティションの方向、2 個目の軸の 512 が free 軸の方向になる。NKI の SBUF の配列では、いつも 1 個目の軸がパーティションである。

3 行目の `nisa.dma_copy` は、DMA に HBM の `a` を SBUF の `t` へ運ばせる命令である。4 行目は逆向きで、SBUF の `t` を HBM の `out` へ運ばせる。演算器は 1 つも使わない。第 2 章で見たとおり、演算器は HBM を直接読めないので、写すだけでも一度 SBUF を通る。

![tile_copy and how workshop.py runs it. Top: dma_copy moves a [128, 512] from HBM to t in SBUF, and another dma_copy moves it to out in HBM. Bottom: the Python function goes through nki.jit and StandaloneKernel to kernel.neff, which nrtpy loads on one core, runs once to compare with NumPy, and then benchmarks with the device clock. copy_f512 takes 15.9 microseconds and add_f512 17.5](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/first-kernel.png)

# 2 枚の配列を足す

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

[kernels/basics.py の add](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/basics.py#L21-L31)

前半は `tile_copy` と同じ形である。HBM の `a` と `b` を、DMA で SBUF の `x` と `y` に運ぶ。

`nisa.tensor_tensor` は、2 つの配列の要素どうしで演算をする命令である。`data1` と `data2` が入力、`dst` が書き先、`op=nl.add` が足し算の指定である。`engine=nisa.engine.vector` は、この命令を VectorE にさせるという指定である。要素どうしの演算は、VectorE のほかに GpSimd でもできるので、どちらの部品を使うかを明示している。入力も出力も SBUF にあるので、この命令は HBM に触れない。

最後に、結果の `z` を DMA で HBM の `out` に書き戻す。この順番が、第 2 章の図のデータの道の小さな姿である。運ぶ、計算する、書き戻す、の 3 段がそろっている。

# NEFF を作る

NKI の関数は、そのままでは Python の関数にすぎない。デバイスで動かすには、コンパイラに渡して、NEFF と呼ぶ実行用のファイルにする。NEFF は Neuron Executable File Format を略した名前で、命令の列とデータの配置を含む。

この本では、すべてのケースを `workshop.py` の `run` で組み立てる。コンパイルの部分は次のとおりである。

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

[workshop.py の run のコンパイルの部分](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L231-L241)

`nki.jit` は、Python の関数を NKI のカーネルとして扱うための入口である。`_to_subclass(StandaloneKernel, target="trn2", artifacts_dir=d)` は、そのカーネルを、ほかのフレームワークを通さずに単独でコンパイルする形に変える。`target="trn2"` で Trainium2 向けにし、`artifacts_dir=d` でコンパイルの成果物の置き場をケースごとのディレクトリにする。

`k[case["grid"]]` は、カーネルを何本のプログラムとして起動するかの指定である。第 1 章で書いたとおり、ほとんどのケースは 1 本で、物理コア 1 個で動く。複数本で起動する場合は第 20 章で扱う。

`k(**inputs, **case["kw"])` で、NumPy の入力を渡してカーネルを呼ぶ。この呼び出しで、NKI は関数を上から実行して命令の列を記録し、コンパイラがそれを NEFF にして `d` の下に `kernel.neff` として書く。このコンパイルには Neuron のデバイスが要らない。呼び出しは、コンパイルのあとにカーネルを実行しようとして、その段で `ImportError` を出す。単独のコンパイルの形には、実行の部品が付いていないからである。このコードは、その `ImportError` を想定どおりのものとして受け流し、NEFF ができたかどうかだけを確かめる。実行は、次の節の nrtpy で行う。

# nrtpy で実行する

NEFF ができたら、nrtpy でデバイスに載せて実行する。nrtpy は Neuron Runtime を Python から呼ぶための層で、NEFF を特定のコアに載せ、入力を渡して実行し、出力を受け取れる。

```python
            m = NrtpyModel.load_from_neff(os.path.join(d, "kernel.neff"))
            ins = {n: NrtpyTensor.from_numpy(np.ascontiguousarray(inputs[n])) for n in m.input_tensors_info}
            outs = {n: NrtpyTensor.from_numpy(_zeros(v)) for n, v in m.output_tensors_info.items()}
            m(ins, outs)
            got = next(iter(outs.values())).numpy()
            ok, err = close(got, case["ref"](**inputs), case["tol"])
            b = m.benchmark(ins, outs, warmup_iter=5, benchmark_iter=20, mode="device")
```

[workshop.py の run の実行の部分](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L244-L250)

`NrtpyModel.load_from_neff` は、NEFF をデバイスに載せる。どのコアに載せるかは、コンテナに渡す環境変数 `NEURON_RT_VISIBLE_CORES` で決まる。`run.sh` は論理コア 0 番を渡している。

`m.input_tensors_info` と `m.output_tensors_info` は、NEFF が持つ入力と出力の名前、形、データ型の一覧である。`NrtpyTensor.from_numpy` で、NumPy の配列をデバイスのメモリに写した入力を作る。出力は、同じ形のゼロの配列で場所だけ用意する。`_zeros` は、BF16 や FP8 のように NumPy が標準では知らない型の配列を作るための補助の関数である。

`m(ins, outs)` で、カーネルを 1 回実行する。`outs` の中身がデバイスで計算された出力に置き換わるので、`.numpy()` で NumPy の配列に戻す。

`m.benchmark` は、同じ入力でカーネルを繰り返し実行し、時間を測る。`warmup_iter=5` は、測る前に 5 回実行して捨てる指定で、最初の実行だけにかかる準備の時間を外すためにある。`benchmark_iter=20` は、20 回測って平均と最小を出す指定である。`mode="device"` は、ホストの時計ではなくデバイスの時計で測る指定で、カーネルの起動から終わりまでの時間になる。

# NumPy と照合する

時間を測る前に、出力が正しいかを確かめる。速くても答えが違えば意味がないからである。照合は `close` で行う。

```python
def close(got, want, tol):
    want = _np(want)
    got = _np(got).reshape(want.shape)
    err = float(np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-30))
    return err <= tol, err
```

[workshop.py の close](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L209-L213)

`want` は、ケースごとに NumPy で書いた正解である。`tile_copy` なら入力そのもの、`add` なら `a + b` である。`_np` で、どちらも FP32 の配列にそろえる。

誤差は、出力と正解の差の絶対値の最大を、正解の絶対値の最大で割った値で表す。式で書くと次のとおりである。

$$
\mathrm{err} = \frac{\max_i |\mathrm{got}_i - \mathrm{want}_i|}{\max_i |\mathrm{want}_i|}
$$

割る数に正解の大きさを使うので、値の大きさが違うケースでも同じ基準で比べられる。この誤差がケースごとに決めた許容の `tol` 以下なら、一致とみなす。`tile_copy` と `add` は FP32 のまま写すか足すだけなので、許容は $10^{-6}$ である。BF16 や FP8 を使う行列積のケースでは、丸めの誤差があるので、許容を $2 \times 10^{-2}$ のように大きくしている。

ケースは、`workshop.py` の `add` という関数で 1 行ずつ登録する。この章の 2 つのケースは次の 2 行である。

```python
    add("copy_f512", "first-kernel", b.tile_copy, lambda: dict(a=f32(128, 512)), lambda a: a)
    add("add_f512", "first-kernel", b.add, lambda: dict(a=f32(128, 512), b=f32(128, 512)), lambda a, b: a + b)
```

[workshop.py のこの章のケース](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L55-L56)

引数は、ケースの名前、章の名前、カーネルの関数、入力を作る関数、正解を作る関数の順である。入力は `f32(128, 512)` で、シードを固定した乱数で作る `[128, 512]` の FP32 の配列である。同じシードなので、何度流しても同じ入力になる。自分のカーネルを試したいときは、`kernels/` に関数を書き、この形の行を 1 行足せばよい。

この章の 2 つのケースだけを流すには、リポジトリの `micro-benchmarks/nki-workshop` で次を実行する。中身は `run.sh` がコンテナを起動するときと同じである。

```bash
mkdir -p /tmp/nkiw-first && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-first:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r copy_f512 add_f512 2>/dev/null"
```

1 ケースにつき 1 行の JSON が出る。`correct` が `true` で、`device_us_mean` に時間が入っていれば成功である。

# 起動の費用を測る

trn2.48xlarge で測ると、2 つのケースはどちらも NumPy と一致し、時間は次のとおりだった。

| ケース | 中身 | 運ぶバイト | 時間 |
|---|---|---|---|
| `copy_f512` | `[128, 512]` の FP32 を 1 枚読んで 1 枚書く | 読み 256 KiB、書き 256 KiB | 15.9 µs |
| `add_f512` | 2 枚読んで足し、1 枚書く | 読み 512 KiB、書き 256 KiB | 17.5 µs |

`copy_f512` が運ぶのは、読みと書きを合わせて 512 KiB である。第 2 章で見た物理コア 1 個の帯域の約 407 GB/s で運ぶと、約 1.3 µs で終わる。実測の 15.9 µs との差の約 14.6 µs は、転送の量では説明できない。これは、カーネルを起動し、命令の列を始め、終わりを知らせるまでの、どのカーネルにもかかる固定の費用である。この本では、これを起動の費用と呼び、約 16 µs として扱う。

`add_f512` は、`copy_f512` より 1.6 µs 長い。増えた仕事は、256 KiB の読みが 1 回と、65,536 個の要素の足し算が 1 回である。読みは約 0.6 µs、DMA の命令が 1 つ増えた固定の費用は第 6 章で測るとおり約 0.9 µs で、足し算そのものはさらに短い。合わせると、増えた 1.6 µs とおおむね合う。

この 2 つのケースから、時間の読み方の約束が出てくる。数十 µs より短いカーネルでは、時間の大半が起動の費用になる。仕事を半分にしても、時間はほとんど縮まない。だから、部品の速さを測りたいケースでは、測りたい仕事を 1 つのカーネルの中で十分な量にして、起動の費用の割合を小さくする。前の章の `matmul_rate` が行列積を 1,024 回繰り返していたのは、このためである。逆に、小さなカーネルを何度も起動すると、そのたびにこの費用を払う。

# まとめ

NKI のカーネルは、HBM の入力を受け取り、`nl.ndarray` で SBUF や PSUM に置き場を作り、`nisa` の命令で DMA と演算器に仕事をさせ、HBM の出力を返す Python の関数である。`workshop.py` は、`nki.jit` と `StandaloneKernel` で NEFF を作り、nrtpy で 1 つのコアに載せて実行し、NumPy と照合してからデバイスの時計で測る。配列を 1 枚写すだけの `copy_f512` が 15.9 µs かかり、その大半の約 15 µs はどのカーネルにもかかる起動の費用である。
