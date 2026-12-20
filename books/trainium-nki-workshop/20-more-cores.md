---
title: "コアを増やす LNC と grid と 64 個の論理コア"
---

# はじめに

ここまでの章は、ほとんどのカーネルを物理コア 1 個の上で測ってきた。この章では、同じカーネルを動かすコアの数を増やす。増やし方には 2 段ある。1 段目は、論理コア 1 個の中にある 2 個の物理コアに仕事を分けることで、NKI の grid と `program_id` で書く。2 段目は、trn2.48xlarge にある 64 個の論理コアで、別々のカーネルを同時に動かすことである。

この章を読み終えると、次の 3 つを説明できるようになる。grid を付けずに起動したカーネルがいくつのコアで動くか。仕事を 2 個の物理コアに分けると時間がどれだけ縮むか。64 個の論理コアを同時に動かすと、1 個あたりの時間がどれだけ延びるか。最後の問いの答えが、次の章の集団通信を考える出発点になる。

# 物理コアと論理コア

[Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) の 1 チップには NeuronCore-v3 が 8 個あり、trn2.48xlarge には 16 チップ、合わせて 128 個の物理コアがある。[Logical NeuronCore configuration](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-features/logical-neuroncore-config.html) を略した LNC は、いくつの物理コアを 1 つのコアとして見せるかを決めるコンパイラとランタイムの設定である。Trainium2 の既定は LNC=2 で、2 個の物理コアが 1 個の論理コアになり、trn2.48xlarge では 64 個の論理コアが見える。設定は環境変数 `NEURON_LOGICAL_NC_CONFIG` で変えられる。LNC=2 の論理コアの 2 個の物理コアは、HBM の同じアドレスの空間を共有する。

この本の `workshop.py` も、LNC=2 を前提に動く。ランタイムに見えるのは 64 個の論理コアで、カーネルは論理コアの番号を指定して載せる。

# grid と program_id で仕事を分ける

NKI のカーネルは、grid を付けて起動すると、同じコードが grid の数だけの program として動く。それぞれの program は `nl.program_id(0)` で自分の番号を、`nl.num_programs(0)` で program の総数を知り、それを使って自分の受け持ちを決める。LNC=2 では、grid が 2 なら 2 つの program が論理コアの 2 個の物理コアに 1 つずつ載る。

[行列積を 128 × 512 のタイルに分けるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L31)では、次の 3 行が仕事の分け方を決めている。

```python
    G = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    ...
        for ni in range(p, N // 512, G):
```

`nl.program_ndim()` は grid の次元の数で、grid が無ければ 0 になる。そのときは program が 1 つだけとみなして $G = 1$、$p = 0$ にする。出力の 512 列のタイルの番号 `ni` を $p$ から始めて $G$ ずつ進めるので、program $p$ は $p$ 番目、$p + G$ 番目、$p + 2G$ 番目のタイルを受け持つ。2 つの program が受け持つ列のタイルは重ならず、合わせると全部の列を覆う。出力の HBM の配列は 2 つの program で共有しているので、それぞれが自分の列だけを書けば、結果は 1 つの行列にそろう。

HBM から読むだけのカーネルでも同じ形で分けられる。[読み込みを program で分けるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/basics.py#L55-L73)は、8 KiB × 128 partition の塊のうち、program $p$ が $p$、$p+G$、$p+2G$ 番目を読む。

```python
    for j, i in enumerate(range(p, n, G)):
        nisa.dma_copy(dst=ring[:, j % 8, :], src=a[i].reshape((P, F)),
                      dge_mode=nisa.dge_mode.hwdge, engine=qs[j % 2])
        nisa.tensor_tensor(dst=acc, data1=acc, data2=ring[:, j % 8, 0:1], op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[:, p:p + 1], src=acc)
```

読んだ塊は 8 個の置き場を順に使い回し、2 つの DMA の起動の列に交互に載せる。読んだ証拠として、塊ごとに最初の列を VectorE で `acc` に足していき、最後に出力の $p$ 列目に書く。出力が $[128, G]$ なので、`workshop.py` は program ごとの和を NumPy の答えと列ごとに比べられる。2 つの program が自分の分を本当に読んだかを、この列で確かめている。

# grid を付けないと 2 つの program になる

ここで、grid を付けずに起動したらどうなるかを確かめておく。LNC=2 でトレースのときに `nl.program_ndim()` と `nl.num_programs(0)` を書き出すと、grid を付けない起動は `program_ndim = 1`、`num_programs = 2` になった。grid を 1 にしたときだけ `program_ndim = 0` になる。つまり LNC=2 では、grid を付けないカーネルは 2 つの program として、論理コアの 2 個の物理コアの両方で動く。

このことには 2 つの帰結がある。1 つは、`program_id` で仕事を分けるカーネルは、grid を付けなくても自動的に 2 個の物理コアに分かれることである。もう 1 つは、`program_id` を見ないカーネルは、grid を付けないと 2 個の物理コアが同じ仕事を 2 回ずつすることである。結果は同じ値を 2 回書くだけなので正しいが、時間は物理コア 1 個の仕事を測ったことにならない。

この本の `workshop.py` は、そのために既定の grid を 1 にしている。

```python
    # grid=1 runs a case on one physical core. Under NEURON_LOGICAL_NC_CONFIG=2 a kernel launched without a grid
    # gets two programs, one per physical core of the logical core (grid=None asks for exactly that default launch).
    def add(name, chapter, fn, inputs, ref, tol=1e-6, grid=1, **kw):
```

[ケースを登録する関数](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L50-L52)の `grid=1` が既定で、物理コア 1 個で測る。`grid=None` を渡したケースだけが grid を付けない既定の起動になり、[カーネルを起動する行](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L231-L233)は `case["grid"]` が `None` でないときだけ `k[grid]` で grid を付ける。前の章までの数字は、この既定のおかげで、どれも物理コア 1 個の時間になっている。

# 2 個の物理コアで時間はどれだけ縮むか

trn2.48xlarge で、同じ 2 つのカーネルを grid 1、grid 2、grid なしで測った。時間はデバイスの時計で 20 回の平均で、1 回の起動に約 16 µs の固定の費用を含む。出力はどれも NumPy と一致した。

| ケース | grid 1 | grid 2 | grid なし |
|---|---|---|---|
| `matmul_tiled_2048x2048x2048`、BF16 | 616.3 µs | 335.8 µs | 336.1 µs |
| `stream_256m`、256 MiB を読む | 659.7 µs | 403.2 µs | 403.1 µs |

![論理コア 1 個で program を 1 つにしたときと 2 つにしたときの時間。2048 の 3 乗の行列積は 616 µs から 336 µs、256 MiB の読み込みは 660 µs から 403 µs、grid なしは grid 2 と同じ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch20-grid.png)

grid なしの時間は grid 2 と同じで、前の節の 2 つの program の話と合っている。

行列積は、2 個の物理コアで 616.3 µs から 335.8 µs になり、約 1.84 倍速くなった。起動の固定の 16 µs を除くと $600 / 320 \approx 1.88$ 倍で、2 倍に近い。行列積のタイルは program どうしで共有するものが無く、TensorE も PSUM も物理コアごとに別々にあるので、ほぼ素直に 2 つに分かれる。

読み込みは、659.7 µs から 403.2 µs で、約 1.64 倍にとどまった。帯域にすると、物理コア 1 個で $256\ \text{MiB} / 644\ \text{µs} \approx 417$ GB/s、2 個で $256\ \text{MiB} / 387\ \text{µs} \approx 694$ GB/s である。ここで効いているのは HBM の帯域で、物理コアは 2 倍になっても、2 個の物理コアは同じ HBM の帯域を分け合う。1 チップの HBM の 2.9 TB/s を 4 個の論理コアで均等に分けると 725 GB/s なので、2 個の物理コアの 694 GB/s はその 96% にあたる。物理コア 1 個では HBM の帯域を使い切れず、2 個にすると論理コアの取り分にほぼ届く、という見方になる。

roofline の言葉で言い直すと、grid を 2 にすると演算の天井 $P$ は 2 倍になるが、メモリの天井 $BW$ は論理コアの取り分を超えて増えない。compute-bound のカーネルは 2 個の物理コアでほぼ 2 倍になり、memory-bound のカーネルは HBM の取り分で止まる。

# 64 個の論理コアを同時に動かす

次は 2 段目で、64 個の論理コアの全部で同時にカーネルを動かす。同じ NEFF を複数の論理コアに載せ、ホストのスレッドを 1 コアに 1 本ずつ立てて、一斉に繰り返し実行させる。そのための `cores` というサブコマンドを `workshop.py` に用意した。

```python
    nrtpy.configure(visible_cores=list(range(64)), logical_nc_config=2)
    neff = os.path.join(workdir, name, "kernel.neff")
    for text in sets:
        cs = _core_set(text)
        ms = [NrtpyModel.load_from_neff(neff, core_id=c) for c in cs]
        io = [({k: NrtpyTensor.from_numpy(_zeros(v), core_id=c) for k, v in m.input_tensors_info.items()},
               {k: NrtpyTensor.from_numpy(_zeros(v), core_id=c) for k, v in m.output_tensors_info.items()})
              for m, c in zip(ms, cs)]
        for m, (i, o) in zip(ms, io):
            for _ in range(3):
                m(i, o)
        bar, res = threading.Barrier(len(ms)), [0.0] * len(ms)

        def one(j):
            bar.wait()
            t = time.perf_counter()
            for _ in range(iters):
                ms[j](*io[j])
            res[j] = (time.perf_counter() - t) / iters * 1e3
```

[同時に動かすサブコマンド](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L285-L303)は、まず nrtpy に 64 個の論理コアを見せる。コアの集まりの指定は `0-63:4` のような文字列で、[集まりを読む関数](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L266-L271)が「0 から 63 まで 4 つおき」のような番号の一覧に直す。論理コアの番号は 4 個ずつが 1 チップなので、`0-63:4` は 16 チップに 1 個ずつ、`0-3` は 1 チップの 4 個全部になる。

一覧の論理コアのそれぞれに NEFF を載せ、入力と出力の置き場をそのコアの HBM に作り、3 回ずつ空回しする。そのあと `threading.Barrier` で全部のスレッドの足並みをそろえてから、各スレッドが自分のコアで同じ回数だけ実行し、ホストの時計で 1 回あたりの時間を出す。時間にはホストから起動する費用も入るので、絶対値ではなく、1 コアのときとの比で読む。

この比を、HBM から 1 GiB を読むカーネルと、行列積を続けるカーネルで測った。

| 同時に動かす論理コア | 1 GiB 読む、2 programs | 1 GiB 読む、1 program | 行列積、2 programs |
|---|---|---|---|
| 1 | 1.613 ms | 2.629 ms | 10.564 ms |
| 2、同じチップ | 1.620 ms | 2.634 ms | 10.628 ms |
| 4、同じチップ | 1.634 ms | 2.647 ms | 10.585 ms |
| 16、各チップに 1 個 | 1.634 ms | 2.649 ms | 10.572 ms |
| 64、全部 | 1.661 ms | 2.665 ms | 10.601 ms |

![1 個から 64 個の論理コアを同時に動かしたときの、1 回あたりの時間の 1 コアに対する比。どのカーネルも 64 コアで 1.00 から 1.03 に収まる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch20-scaling.png)

<!-- NEED-CASE: these per-core numbers come from the earlier cc_nrt.py run (run19.jsonl) with the same structure; replace them with `workshop.py cores` results for stream_1g_grid1 / stream_1g_griddefault / matmul_rate_bf16_long_* from run.sh once they are in. -->

64 個の論理コアを同時に動かしても、1 回あたりの時間は 1 コアのときの 1.00 倍から 1.03 倍に収まった。最も延びたのは 2 programs で 1 GiB を読むカーネルで、1.613 ms から 1.661 ms、3% の延びである。このカーネルは論理コア 1 個で約 666 GB/s を出しており、1 チップの 4 個の論理コアが同時に動くと $4 \times 1\ \text{GiB} / 1.634\ \text{ms} \approx 2.63$ TB/s になる。公開されている 1 チップの HBM の 2.9 TB/s の約 91% で、チップの HBM の帯域をほぼ使い切ったところで、延びが 1% ほど出始めている。

行列積は、64 コアでも 1.003 倍で、ほとんど延びない。TensorE も SBUF も PSUM もコアごとに別々にあり、HBM もほとんど使わないので、コアどうしが取り合うものが無い。

この 2 つの結果から、trn2.48xlarge の 64 個の論理コアは、互いに通信しないかぎり、ほぼ独立した 64 個の計算機として扱えると言える。足し合わせると、HBM の帯域は 16 チップで約 42 TB/s、BF16 の行列積は 128 個の物理コアで、物理コア 1 個の約 72 TFLOPS の 128 倍の約 9.2 PFLOPS が、この測定の範囲で取り出せる。

# 分けた仕事はどこかで合わせる

コアを増やす話は、ここで終わらない。この章のカーネルは、どれもコアごとに独立した仕事をしていた。実際のモデルでは、1 つの行列積を複数のコアに分けたら、どこかで部分和を足し合わせたり、分けて持っている結果を集めたりする必要がある。64 個のコアがほぼ独立に速く動く以上、全体の時間を決めるのは、その合わせる部分の時間になる。

次の章では、コアのあいだで値を合わせる集団通信を、nccom-test で測る。

# まとめ

LNC=2 では論理コア 1 個が 2 個の物理コアで、grid を付けないカーネルは 2 つの program として両方で動く。仕事を `program_id` で分けると、compute-bound の行列積は約 1.84 倍、memory-bound の読み込みは HBM の取り分で止まって約 1.64 倍になった。64 個の論理コアを同時に動かしても 1 回あたりの時間は 1 コアの 1.03 倍以内で、コアどうしが通信しないかぎり、ほぼ独立に動かせる。
