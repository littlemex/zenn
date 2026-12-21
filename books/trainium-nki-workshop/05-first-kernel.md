---
title: "最初のカーネル"
---

# はじめに

この章では、いちばん小さな NKI のカーネルを書き、コンパイルし、trn2.48xlarge の上で実行して、NumPy の答えと一致することを確かめる。題材は、配列を 1 枚写すだけのカーネルと、2 枚の配列を足すカーネルである。仕事はほとんどないが、NKI のカーネルの形、メモリの置き場の指定、DMA と演算器の命令、コンパイルから実行までの流れが、すべてこの 2 つに入っている。

もう 1 つの目的は、起動の費用を見積もることである。起動の費用は、カーネルを 1 回実行するたびに、仕事の量と関係なくかかる固定の時間である。この本の時間は、ホストではなくデバイスの側の時計で測っていて、その時間にはこの費用が含まれている。その大きさを最初に知っておけば、以降の章で時間の短いケースを正しく読める。

# NKI のカーネルの形

NKI のカーネルは、Python の関数として書く。この本のカーネルでは、配列の引数は HBM に置かれた入力で、戻り値は HBM に置かれた出力の配列である。関数の中では、SBUF や PSUM に配列を作り、DMA でデータを運び、演算器に命令を出す。

ここに出てきた名前は第 2 章で見た部品である。この章で使う範囲の役割を、もう一度並べておく。

| 名前 | この章での役割 |
|---|---|
| HBM | カーネルの入力と出力の配列を置くメモリ |
| SBUF | チップの中にある作業用のメモリ。128 本のパーティションに分かれている |
| PSUM | TensorE が行列積の結果を書くメモリ。128 本のパーティションに分かれている |
| DMA | HBM と SBUF の間でデータを運ぶ |
| 演算器 | TensorE、VectorE、ScalarE など。SBUF や PSUM のデータを計算する |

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

[kernels/basics.py の tile_copy](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L9-L18)

`P = 128` は、SBUF と PSUM のパーティションの数である。TensorE の格子の行の数でもあり、この本のカーネルのファイルはどれもこの定数を持つ。`tile_copy` 自体は `P` を参照せず、配列の形を入力の `a.shape` から取る。

引数の `a` は、形が `[128, F]` の配列で、HBM に置かれている。この本のカーネルでは、SBUF と PSUM の配列の 1 個目の軸がパーティションである。パーティションではない残りの軸を free 軸と呼ぶ。`a` の形では 128 がパーティションの方向、`F` が free 軸の長さで、この章の測定では `F` は 512 である。

1 つ目の `nl.ndarray` は、出力の `out` を作る。`buffer=nl.shared_hbm` で、この配列を HBM に置く。

2 つ目の `nl.ndarray` は、作業用の `t` を SBUF に作る。`buffer=nl.sbuf` が SBUF の指定である。形は `a` と同じ `[128, 512]` なので、128 本のパーティションのそれぞれに 512 個の要素が並ぶ。

1 つ目の `nisa.dma_copy` は、DMA に HBM の `a` を SBUF の `t` へ運ばせる命令である。2 つ目は逆向きで、SBUF の `t` を HBM の `out` へ運ばせる。演算器には計算をさせない。HBM から SBUF へ読み、SBUF から HBM へ書くという、以降のカーネルに共通する出入りの道だけを通る。

![tile_copy and how workshop.py runs it. Top: dma_copy moves a [128, 512] from HBM to t in SBUF, and another dma_copy moves it to out in HBM. Bottom: the Python function goes through nki.jit and StandaloneKernel to kernel.neff, which nrtpy loads on one core, runs once to compare with NumPy, and then benchmarks with the device clock. copy_f512 takes 15.9 microseconds and add_f512 17.5](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/first-kernel.png)

図の上半分が、いま読んだ `tile_copy` のデータの道である。下半分は、この関数を実行用のファイルにしてデバイスで実行し、NumPy と照合して時間を測るまでの流れで、「NEFF を作る」の節から順に説明する。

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

[kernels/basics.py の add](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L21-L31)

前半は `tile_copy` と同じ形である。HBM の `a` と `b` を、DMA で SBUF の `x` と `y` に運ぶ。

`nisa.tensor_tensor` は、2 つの配列の要素どうしで演算をする命令である。`data1` と `data2` が入力、`dst` が書き先で、`op=nl.add` で足し算を選び、`engine=nisa.engine.vector` で VectorE に実行させる。入力も出力も SBUF にあるので、この命令は HBM に触れない。

最後に、結果の `z` を DMA で HBM の `out` に書き戻す。運ぶ、計算する、書き戻すの 3 つのステップは、第 2 章の図のデータの道と同じ順である。

# NEFF を作る

NKI の関数は、そのままでは Python の関数にすぎない。デバイスで動かすには、コンパイラに渡して、NEFF と呼ぶ実行用のファイルにする。NEFF は Neuron Executable File Format を略した名前で、コンパイル済みのカーネルを収める。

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

`nki.jit` は、Python の関数を NKI のカーネルとして扱うための入口である。`case["fn"]` が、`tile_copy` や `add` のようなカーネルの関数である。`_to_subclass(StandaloneKernel, target="trn2", artifacts_dir=d)` は、そのカーネルを、ほかのフレームワークを通さずに単独でコンパイルする形に変える。`target="trn2"` で Trainium2 向けにし、`artifacts_dir=d` でコンパイルの成果物の置き場をケースごとのディレクトリ `d` にする。`_to_subclass` は、名前がアンダースコアで始まる内部の関数である。そのため、この書き方は、この本が固定したイメージに入っている NKI のバージョンでの書き方として読んでほしい。

`k[case["grid"]]` は、カーネルを何本のプログラムとして起動するかを決める。この本の設定では、プログラム 1 本が物理コア 1 個で動く。第 1 章で書いたとおり、ほとんどのケースは `grid=1` の 1 本で、物理コア 1 個で動く。

`grid` が `None` のケースでは、この指定を付けない。その場合の本数は、論理コアの設定で決まる。`run` は、環境変数 `NEURON_LOGICAL_NC_CONFIG` が無ければ 2 にする。これは論理コア 1 個が物理コア 2 個を持つ設定で、この本では LNC=2 と書く。LNC=2 の場合、`grid` の指定が無いカーネルは、物理コアごとに 1 本、合わせて 2 本のプログラムになる。複数本で起動する場合は第 20 章で扱う。

`k(**inputs, **case["kw"])` で、NumPy の入力を渡してカーネルを呼ぶ。`case["kw"]` はカーネルに渡す追加のキーワード引数で、この章の 2 つのケースでは空である。呼び出しの間だけ、作業ディレクトリを `d` に移している。この呼び出しでカーネルがコンパイルされ、`d` の下に `kernel.neff` ができる。呼び出しが `ImportError` を出した場合、このコードはそれを受け流し、`kernel.neff` ができたかどうかだけで成否を決める。`workshop.py build` はここまでだけを行い、Neuron のデバイスなしで流せる。

# nrtpy で実行する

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

`NrtpyModel.load_from_neff` は、NEFF を論理コア 1 個に載せる。`run.sh` は、環境変数 `NEURON_RT_VISIBLE_CORES` で、コンテナから見えるコアを既定で論理コア 0 番だけに絞るので、NEFF はそのコアに載る。LNC=2 の論理コアは物理コアを 2 個持つが、`grid=1` のケースが使うのはそのうちの 1 個である。

`m.input_tensors_info` と `m.output_tensors_info` は、NEFF が持つ入力と出力の名前、形、データ型の一覧である。`NrtpyTensor.from_numpy` で、NumPy の配列から nrtpy のテンソルを作る。出力は、同じ形のゼロの配列で場所だけ用意する。`_zeros` は、BF16 や FP8 のように NumPy が標準では知らない型の配列を作るための補助の関数である。

`m(ins, outs)` で、カーネルを 1 回実行する。`outs` の中身がデバイスで計算された出力に置き換わるので、`.numpy()` で NumPy の配列に戻す。

`m.benchmark` は、同じ入力でカーネルを繰り返し実行し、時間を測る。`warmup_iter=5` と `benchmark_iter=20` で、測る前に 5 回実行してから 20 回測り、平均と最小を出す。この本の表に載せる時間は、この 20 回の平均である。`mode="device"` で、ホストの時計ではなくデバイスの時計で測る。

# NumPy と照合する

時間を測る前に、出力が正しいかを `close` で確かめる。

```python
def close(got, want, tol):
    want = _np(want)
    got = _np(got).reshape(want.shape)
    err = float(np.max(np.abs(got - want)) / (np.max(np.abs(want)) + 1e-30))
    return err <= tol, err
```

[workshop.py の close](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L212-L216)

`want` は、ケースごとに NumPy で書いた正解である。`tile_copy` なら入力そのもの、`add` なら `a + b` である。`_np` で、どちらも FP32 の配列にそろえる。出力は `reshape` で正解の形にそろえるので、要素の数が同じなら、形の違いはこの関数では検出しない。

誤差は、出力と正解の差の絶対値の最大を、正解の絶対値の最大で割った値で表す。式で書くと次のとおりである。

$$
\mathrm{err} = \frac{\max_i |\mathrm{got}_i - \mathrm{want}_i|}{\max_i |\mathrm{want}_i| + 10^{-30}}
$$

分母の $10^{-30}$ は、正解がすべて 0 のときに 0 で割らないための小さな数である。

この誤差には、知っておくとよい性質が 2 つある。1 つ目に、割る数に正解の最大の絶対値を使うので、値の大きさが違うケースでも同じ許容で比べられる。2 つ目に、要素ごとの相対誤差ではないので、絶対値の小さな要素だけが外れても、この誤差は小さいままになる。

この誤差がケースごとに決めた許容の `tol` 以下なら、一致とみなす。`tile_copy` と `add` の 2 ケースは、`workshop.py` の既定の許容の $10^{-6}$ をそのまま使う。BF16 や FP8 の入力を掛ける `matmul` のケースでは、デバイスの中の計算が NumPy の FP32 の計算とビット単位では一致しないことを見込んで、許容を $2 \times 10^{-2}$ に広げている。

# ケースを登録して流す

ケースは、`workshop.py` の `_cases` の中にある登録用の関数 `add` で 1 行ずつ登録する。この `add` は、上で見たカーネルの `add` とは別の関数である。この章の 2 つのケースは次の 2 行である。

```python
    add("copy_f512", "first-kernel", b.tile_copy, lambda: dict(a=f32(128, 512)), lambda a: a)
    add("add_f512", "first-kernel", b.add, lambda: dict(a=f32(128, 512), b=f32(128, 512)), lambda a, b: a + b)
```

[workshop.py のこの章のケース](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L55-L56)

引数は、ケースの名前、章の名前、カーネルの関数、入力を作る関数、正解を作る関数の順である。入力は `f32(128, 512)` で、シードを 0 に固定した 1 つの乱数生成器から作る `[128, 512]` の FP32 の配列である。生成器はすべてのケースで共有するので、同じケースを同じ順に流せば同じ入力になる。自分のカーネルを試したいときは、`kernels/` のファイルに関数を書き、この形の行を 1 行足せばよい。

この章の 2 つのケースだけを流すには、trn2 のインスタンスの上で、リポジトリの `micro-benchmarks/nki-workshop` に移って次を実行する。このコマンドは、リポジトリを `/w` に、結果の置き場の `/tmp/nkiw-first` を `/r` に渡してコンテナを起動し、nrtpy を入れてから、`workshop.py run` に 2 つのケースの名前を渡す。イメージ、nrtpy のバージョン、デバイスとライブラリの渡し方は、`run.sh` がコンテナを起動するときと同じである。

```bash
mkdir -p /tmp/nkiw-first && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-first:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r copy_f512 add_f512 2>/dev/null"
```

1 ケースにつき 1 行の JSON が出る。`correct` が `true` で、`device_us_mean` に時間が入っていれば成功である。`device_us_mean` の単位は µs である。

# 起動の費用を見積もる

us-east-2 の trn2.48xlarge で、LNC=2 の論理コア 1 個を使い、上のコマンドのイメージと nrtpy 2.36.47 で、デバイスの時計で 20 回測った平均は次のとおりだった。2 つのケースはどちらも `grid=1` で物理コア 1 個で動き、NumPy と一致した。

| ケース | 中身 | 運ぶバイト | 時間 |
|---|---|---|---|
| `copy_f512` | `[128, 512]` の FP32 を 1 枚読んで 1 枚書く | 読み 256 KiB、書き 256 KiB | 15.9 µs |
| `add_f512` | 2 枚読んで足し、1 枚書く | 読み 512 KiB、書き 256 KiB | 17.5 µs |

表の「運ぶバイト」は配列の形から出している。FP32 は 1 個 4 バイトなので、`[128, 512]` の配列 1 枚は $128 \times 512 \times 4 = 262{,}144$ バイト、つまり 256 KiB である。

## 転送だけならどれだけかかるか

`copy_f512` が運ぶのは、読みと書きを合わせて 512 KiB、つまり 524,288 バイトである。第 2 章で見た約 407 GB/s は、物理コア 1 個が大きな転送を続けたときの実測の帯域である。256 KiB の転送 2 回がこの帯域で運べたとしても、転送には少なくとも次の時間がかかる。

$$
\frac{524{,}288\ \mathrm{B}}{407 \times 10^{9}\ \mathrm{B/s}} \approx 1.3\ \mu\mathrm{s}
$$

## 残りの時間は何か

実測の 15.9 µs からこの約 1.3 µs を引くと、約 14.6 µs が残る。この残りは、帯域の上限からは説明できない。

考えられる説明の 1 つは、小さな転送は約 407 GB/s よりずっと遅い、というものである。しかし、読みについては、この説明は測定と合わない。根拠は 2 つある。

1 つ目に、第 6 章の `stream_b2048_q1` は、同じ `[128, 512]` の FP32 の読みを、`dge_mode` に hwdge を指定して 128 回続け、全体で 139.2 µs で終える。読み 1 回は、ほかの仕事を含めても $139.2 \div 128 \approx 1.1$ µs を超えない。

2 つ目に、運ぶ量が `copy_f512` の 1.5 倍の `add_f512` でも、時間は `copy_f512` より 1.6 µs しか増えない。

そこでこの本では、残りの約 14.6 µs の大部分を、実行 1 回ごとにかかる固定の費用として扱い、起動の費用と呼ぶ。この残りには、起動のほかに、第 6 章で測る DMA の命令ごとの固定の費用も含まれうるが、この章では分けない。

## 起動の費用の値

起動の費用の値には、`copy_f512` の 15.9 µs を丸めた約 16 µs を使う。この値は、起動の費用だけを取り出したものではなく、小さな転送 2 回を含んだ最小のカーネルの実行時間である。したがって、起動の費用そのものは約 16 µs 以下である。

## add_f512 で増えた時間

`add_f512` は、`copy_f512` より 1.6 µs 長い。増えた仕事は、256 KiB の読みが 1 回と、$128 \times 512 = 65{,}536$ 個の要素の足し算が 1 回である。読みは、同じ帯域の上限での見積もりで、少なくとも $262{,}144 \div (407 \times 10^{9}) \approx 0.6$ µs かかる。

ただし、1.6 µs のうち読みがいくらで足し算がいくらか、という内訳は、この 2 つの測定からは言えない。2 枚の読みが重なって進むかどうかが分からず、比べているのが 0.1 µs 刻みの平均 2 つの差だからである。この章では、1.6 µs を実行の時間の増えた分とだけ読む。

## 時間の読み方

この 2 つのケースから、時間の読み方の約束が出てくる。`grid=1` のケースの起動の費用をどれも約 16 µs と置く。すると、デバイスの時計で約 32 µs、つまり起動の費用の 2 倍より短いカーネルでは、時間の半分以上が起動の費用になる。

このようなカーネルでは、仕事を減らしても時間はほとんど変わらない。たとえば `copy_f512` の転送を半分にしても、帯域の上限での見積もりでは、15.9 µs のうち約 0.6 µs しか縮まない。

だから、部品のスループットを測りたいケースでは、測りたい仕事を 1 つのカーネルの中で十分な量にして、起動の費用の割合を小さくする。第 4 章の `matmul_rate` は行列積を 1,024 回繰り返して約 240 µs かかるので、起動の費用の割合は $16 \div 240 \approx 0.07$、つまり約 7% に下がる。逆に、小さなカーネルを何度も実行すると、そのたびにこの費用を払う。

# まとめ

この本の NKI のカーネルは、HBM の入力を受け取り、`nl.ndarray` で SBUF や PSUM に置き場を作り、`nisa` の命令で DMA と演算器に仕事をさせ、HBM の出力を返す Python の関数である。`workshop.py` は、`nki.jit` と `StandaloneKernel` で NEFF を作り、nrtpy で論理コア 1 個に載せて実行し、NumPy と照合してからデバイスの時計で測る。配列を 1 枚写すだけの `copy_f512` は、trn2.48xlarge の `grid=1` の物理コア 1 個で 15.9 µs かかる。帯域の上限で見積もると転送の時間は少なくとも約 1.3 µs なので、この本では残りの大部分を、実行 1 回ごとにかかる起動の費用として扱う。起動の費用の値には `copy_f512` の時間を丸めた約 16 µs を使い、`grid=1` のケースで約 32 µs より短いものは、時間の半分以上が起動の費用だと読む。
