---
title: "コアを増やす LNC と grid と 64 個の論理コア"
---

# はじめに

ここまでの章は、ほとんどのカーネルを物理コア 1 個の上で測ってきた。この章では、同じカーネルを動かすコアの数を増やす。増やし方には 2 つのステップがある。一つ目のステップは、論理コア 1 個の中にある 2 個の物理コアに仕事を分けることで、NKI の grid と `program_id` で書く。grid は、同じカーネルを何個の program として起動するかの指定で、`program_id` はそれぞれの program の番号である。二つ目のステップは、trn2.48xlarge にある 64 個の論理コアのそれぞれで、カーネルを同時に動かすことである。

この章を読み終えると、次の 3 つを説明できるようになる。1 つ目は、grid を付けずに起動したカーネルがいくつのコアで動くかである。2 つ目は、仕事を 2 個の物理コアに分けると時間がどれだけ縮むかである。3 つ目は、64 個の論理コアを同時に動かすと、1 個あたりの時間がどれだけ延びるかである。3 つ目の答えが、次の章で扱う集団通信、つまりコアのあいだで値をやり取りして合わせる通信を考える出発点になる。

# 物理コアと論理コア

物理コアはチップに載っている NeuronCore そのもので、論理コアは、いくつかの物理コアをまとめて 1 つのコアとして見せた単位である。[Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) の 1 チップには NeuronCore-v3 が 8 個あり、trn2.48xlarge には 16 チップあるので、物理コアは $8 \times 16 = 128$ 個である。[Logical NeuronCore configuration](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-features/logical-neuroncore-config.html) を略した LNC は、いくつの物理コアを 1 つの論理コアとして見せるかを決めるコンパイラとランタイムの設定である。Trainium2 の既定は LNC=2 で、2 個の物理コアが 1 個の論理コアになる。trn2.48xlarge では $128 \div 2 = 64$ 個の論理コアが見え、1 チップあたりでは $8 \div 2 = 4$ 個である。設定は環境変数 `NEURON_LOGICAL_NC_CONFIG` で変えられる。この本の `workshop.py` も LNC=2 を前提に動き、カーネルは論理コアの番号を指定して載せる。

# grid と program_id で仕事を分ける

grid は、カーネルを起動するときに付ける、program の数の指定である。NKI のカーネルは、grid を付けて起動すると、同じコードが grid の数だけの program として動く。それぞれの program は `nl.program_id(0)` で自分の番号を、`nl.num_programs(0)` で program の総数を知り、それを使って自分の受け持ちを決める。引数の 0 は、program が並ぶ次元のうち最初の次元を指し、この章の grid はどれも 1 次元である。LNC=2 では、grid が 2 なら 2 つの program が論理コアの 2 個の物理コアに 1 つずつ載る。

[行列積を 128 × 512 のタイルに分けるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L31)では、`G` と `p` を決める 2 行と、出力の列のタイルを回すループの 1 行が仕事の分け方を決めている。`G` と `p` を決める 2 行は次のとおりである。

```python
    G = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
```

列のタイルを回すループは次の 1 行である。

```python
        for ni in range(p, N // 512, G):
```

`nl.program_ndim()` は program が並ぶ次元の数である。これが 0 のときは program が 1 つだけとみなして $G = 1$、$p = 0$ にする。出力の 512 列のタイルの番号 `ni` を $p$ から始めて $G$ ずつ進めるので、program $p$ は $p$ 番目、$p + G$ 番目、$p + 2G$ 番目と、$G$ 個おきのタイルを受け持つ。たとえば $N = 2048$ で $G = 2$ なら、列のタイルは $2048 \div 512 = 4$ 個で、program 0 が 0 番目と 2 番目、program 1 が 1 番目と 3 番目を受け持つ。2 つの program が受け持つ列のタイルは重ならず、合わせると全部の列を覆う。出力を置く `nl.shared_hbm` の配列は、2 つの program が同じ 1 つの配列として書けるので、それぞれが自分の列だけを書けば、結果は 1 つの行列にそろう。

HBM から読むだけのカーネルでも同じ形で分けられる。[読み込みを program で分けるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/basics.py#L55-L73)は、入力を 1 partition あたり 8 KiB、128 partition で $128 \times 8\ \text{KiB} = 1$ MiB の塊に区切り、program $p$ が $p$、$p + G$、$p + 2G$ 番目の塊を読む。

```python
    for j, i in enumerate(range(p, n, G)):
        nisa.dma_copy(dst=ring[:, j % 8, :], src=a[i].reshape((P, F)),
                      dge_mode=nisa.dge_mode.hwdge, engine=qs[j % 2])
        nisa.tensor_tensor(dst=acc, data1=acc, data2=ring[:, j % 8, 0:1], op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, G), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[:, p:p + 1], src=acc)
```

`qs` は DMA を起動する 2 つのキュー `nisa.engine.sync` と `nisa.engine.scalar` の組で、塊を読む DMA をこの 2 つに交互に載せる。読んだ塊は、SBUF に用意した 8 個ぶんの領域 `ring` に順に入れて使い回す。塊が本当に届いたことを確かめるために、塊ごとに最初の列を VectorE で `acc` に足していき、最後に出力の $p$ 列目に書く。出力が $[128, G]$ なので、`workshop.py` は program ごとの和を NumPy の答えと列ごとに比べられる。2 つの program が自分の分を本当に読んだかを、この列で確かめている。

# grid を付けないと 2 つの program になる

LNC=2 では、grid を付けないカーネルは 2 つの program として、論理コアの 2 個の物理コアに 1 つずつ載って動く。LNC=2 で、カーネルをコンパイルする途中のトレースのときに `nl.num_programs(0)` の値を書き出すと、grid を付けない起動では 2 になった。grid を 1 にすると、program は 1 つになり、物理コア 1 個だけが動く。

ここから 2 つのことが言える。1 つは、`program_id` で仕事を分けるカーネルは、grid を付けなくても自動的に 2 個の物理コアに分かれることである。もう 1 つは、`program_id` を見ないカーネルは、grid を付けないと 2 個の物理コアが同じ仕事を 1 回ずつ、合わせて 2 回することである。結果は同じ値を 2 回書くだけなので正しいが、測った時間は 2 個の物理コアが同時に動いたときの時間になる。たとえば `program_id` を見ない `matmul_rate` の BF16 のケースは、次の節と同じ条件のデバイスの時計で、grid 1 が 239.9 µs、grid なしが 241.7 µs で、grid を付けなくても時間は縮まない。

物理コア 1 個の時間を測るために、この本の `workshop.py` は既定の grid を 1 にしている。

```python
    # grid=1 runs a case on one physical core. Under NEURON_LOGICAL_NC_CONFIG=2 a kernel launched without a grid
    # gets two programs, one per physical core of the logical core (grid=None asks for exactly that default launch).
    def add(name, chapter, fn, inputs, ref, tol=1e-6, grid=1, **kw):
```

[ケースを登録する関数](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L50-L52)は `grid=1` で物理コア 1 個で測り、`grid=None` を渡したケースだけが grid を付けない既定の起動になる。[カーネルを起動する行](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L235-L236)は `case["grid"]` が `None` でないときだけ `k[grid]` で grid を付ける。前の章までの数字は、この既定のおかげで、どれも物理コア 1 個の時間になっている。

# 2 個の物理コアで時間はどれだけ縮むか

前の節までの 2 つのカーネル、行列積の `matmul_tiled` と読み込みの `stream_split` を、trn2.48xlarge の LNC=2 で、固定したイメージと nrtpy 2.36.47 を使って grid 1、grid 2、grid なしで測った。時間はデバイスの時計で 20 回の平均で、1 回の起動に約 16 µs の固定の費用を含む。出力はどれも NumPy と一致した。

| ケース | grid 1 | grid 2 | grid なし |
|---|---|---|---|
| `matmul_tiled_2048x2048x2048`、BF16 | 616.3 µs | 335.8 µs | 336.1 µs |
| `stream_256m`、256 MiB を読む | 659.7 µs | 403.2 µs | 403.1 µs |

![論理コア 1 個で program を 1 つにしたときと 2 つにしたときの時間。2048 の 3 乗の行列積は 616 µs から 336 µs、256 MiB の読み込みは 660 µs から 403 µs、grid なしは grid 2 とほぼ同じ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch20-grid.png)

grid なしの時間は grid 2 とほぼ同じで、前の節の 2 つの program の話と合っている。

行列積は、2 個の物理コアで 616.3 µs から 335.8 µs になり、grid 1 と比べて $616.3 \div 335.8 \approx 1.84$ 倍速くなった。起動の固定の費用が grid 2 でも同じ 16 µs だと仮定して両方から除くと、grid 1 と比べて $(616.3 - 16) / (335.8 - 16) \approx 1.88$ 倍で、2 倍に近い。

grid 1 に対するこの 1.84 倍は、行列積と DMA の両方が 2 つの program に分かれた結果である。grid 1 の 616.3 µs は TensorE だけの時間ではない。`b` を SBUF に 1 回だけ読み、DMA を `hwdge` で 2 つのキューに交互に載せる `matmul_resident` は、`matmul_tiled` と同じ $16 \times 4 \times 16 = 1024$ 個の行列積の命令を物理コア 1 個で 249.0 µs で終えるので、差の $616.3 - 249.0 \approx 367$ µs は HBM からの読み方の違いによる。grid を 2 にすると、列のタイルごとの行列積も、そのタイルのための `b` の読み込みも、2 つの program に半分ずつ分かれる。TensorE と PSUM は物理コアごとに別々にある。分かれないのは `at` の読み込みである。`at` の読み込みは列のタイルのループの外にあるので、どちらの program も `at` の全部を読む。1.84 倍が 2 倍に届かない理由には、この `at` の重複のほかに、次に見るように HBM からの読み込みが 2 個の物理コアで 2 倍にならないことも候補になる。どちらがどれだけ効いたかは、この測定からは分けられない。

読み込みは、659.7 µs から 403.2 µs になり、grid 1 と比べて $659.7 \div 403.2 \approx 1.64$ 倍速くなった。帯域にすると、物理コア 1 個で $256\ \text{MiB} / 659.7\ \text{µs} \approx 407$ GB/s、2 個で $256\ \text{MiB} / 403.2\ \text{µs} \approx 666$ GB/s である。ここでは 1 GB を $10^9$ バイトとし、起動の固定の費用は除いていないので、この 2 つは帯域の下限の見積もりである。固定の費用の割合が小さい 1 GiB の読み込み (あとの節で使う `stream_1g`) では、同じ条件のデバイスの時計で grid 1 が 2581.7 µs、grid なしが 1555.7 µs で、$1\ \text{GiB} / 2581.7\ \text{µs} \approx 416$ GB/s と $1\ \text{GiB} / 1555.7\ \text{µs} \approx 690$ GB/s になり、grid 1 と比べて約 1.66 倍である。どちらの大きさでも物理コア 1 個の 2 倍には届いておらず、その理由はこの測定からは特定できない。

この帯域を、公開されている [1 チップの HBM の 2.9 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) と比べる。1 チップには論理コアが 4 個あるので、2.9 TB/s を均等に割ると論理コア 1 個あたり $2900 \div 4 = 725$ GB/s になる。725 GB/s は公開値を 4 で割った目安で、論理コア 1 個ごとの上限として公開された値ではない。この均等割りの値と比べると、物理コア 1 個の 407 GB/s は約 56%、2 個の 666 GB/s は約 92% にあたり、1 GiB の読み込みの 690 GB/s は約 95% にあたる。この測定では、論理コア 1 個の中の 2 個の物理コアで読むと、均等割りの値の近くまで帯域を使えている。

3 章の roofline の言葉で言えば、仕事を `program_id` で分けたカーネルでは、grid を 2 にすると、演算の天井は物理コア 2 個ぶん、つまり物理コア 1 個の 2 倍になる。メモリの側で測った 407 GB/s と 666 GB/s は、天井そのものではなく、このカーネルが届いた帯域で、天井の下限の見積もりである。論理コア 1 個に届いた帯域は、物理コア 1 個のときと比べて約 1.64 倍で、2 倍にはなっていない。grid を 2 にしたあとのメモリの天井を物理コア 1 個の 2 倍と置くと、天井を高く見積もりすぎる。

# 64 個の論理コアを同時に動かす

次は二つ目のステップで、64 個の論理コアの全部で同時にカーネルを動かす。コンパイルしたカーネルのファイルである NEFF を、同じものを複数の論理コアに載せる。ホストのスレッドを 1 コアに 1 本ずつ立てて、一斉に繰り返し実行させる。そのための `cores` というサブコマンドを `workshop.py` に用意した。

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

[同時に動かすサブコマンド](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L288-L306)は、まず nrtpy に 64 個の論理コアを見せる。動かす論理コアの組は `0-63:4` のような文字列で指定し、[組を読む関数](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L269-L274)が「0 から 63 まで 4 つおき」のような番号の一覧に直す。論理コアの番号は 4 個ずつが 1 チップなので、`0-63:4` は 16 チップに 1 個ずつ、`0-3` は 1 チップの 4 個全部になる。

一覧の論理コアのそれぞれに NEFF を載せ、ゼロで埋めた入力と出力を、そのコアを指定して作り、ウォームアップとして 3 回ずつ実行する。そのあと、全部のスレッドがそろうまで待たせて一斉に進める `threading.Barrier` で、開始をそろえる。各スレッドは自分のコアで同じ回数だけ実行し、ホストの時計で 1 回あたりの時間を出す。時間にはホストから起動する費用も入るので、絶対値ではなく、1 コアのときとの比で読む。

この比を、HBM から 1 GiB を読むカーネルと、行列積を続けるカーネルで測った。`stream_1g` は 1 GiB を `program_id` で分けて読み、`matmul_rate_bf16_long` は同じ行列積を 16,384 回繰り返す。それぞれを、grid を付けない 2 つの program と、`grid=1` の 1 つの program でビルドした。

[測るケース](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L135-L141)は、どちらも 1 回の実行が 1 ms より長くなるように作ってある。この測り方では、ホストのスレッドが 1 コアに 1 本ずつ実行を起動するので、64 本のスレッドの起動が順番に並ぶ。1 回の実行が短いカーネルでは、この順番待ちが 1 回あたりの時間を決めてしまう。実行を長くしたのは、順番待ちが時間を決めないようにするためである。

表の値は、trn2.48xlarge の LNC=2 で、前の節と同じイメージと nrtpy 2.36.47 を使い、1 コアあたり 100 回実行し、ホストの時計で測った 1 回あたりの時間のうち、最も遅かったコアの値である。表の「program 2 つ」は grid を付けない起動で、「program 1 つ」は `grid=1` の起動である。64 コアの行で 128 個の物理コアの全部が動くのは「program 2 つ」の列で、「program 1 つ」の列では半分の 64 個が動く。

| 同時に動かす論理コア | 1 GiB を読む、program 2 つ | 1 GiB を読む、program 1 つ | 行列積、program 2 つ | 行列積、program 1 つ |
|---|---|---|---|---|
| 1 | 1.618 ms | 2.636 ms | 10.570 ms | 10.558 ms |
| 2、同じチップ | 1.627 ms | 2.642 ms | 10.576 ms | 10.565 ms |
| 4、同じチップ | 1.627 ms | 2.642 ms | 10.578 ms | 10.566 ms |
| 16、各チップに 1 個 | 1.632 ms | 2.647 ms | 10.599 ms | 10.581 ms |
| 64、全部 | 1.710 ms | 2.687 ms | 10.648 ms | 10.606 ms |

![1 個から 64 個の論理コアを同時に動かしたときの、1 回あたりの時間の 1 コアに対する比。どのカーネルも 16 コアまでは 1.01 以内で、64 コアでは 2 つの program で 1 GiB を読むカーネルが 1.057、ほかは 1.02 以内に収まる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch20-scaling.png)

64 個の論理コアを同時に動かしても、1 回あたりの時間は 1 コアのときの 1.06 倍以内に収まった。16 コアまでは、どのカーネルも 1 コアのときの 1.01 倍以内である。

比で見て最も延びたのは 2 つの program で 1 GiB を読むカーネルで、64 コアで 1.618 ms から 1.710 ms、1 コアのときの $1.710 \div 1.618 \approx 1.057$ 倍になった。

このカーネルの時間を帯域に直す。ホストの時計の時間は起動の費用を含むので、ここからの帯域はどれも下限の見積もりで、デバイスの時計から出した 690 GB/s より約 4% 小さく出る。論理コア 1 個だけのときは $1\ \text{GiB} / 1.618\ \text{ms} \approx 664$ GB/s である。1 チップの 4 個の論理コアが同時に動くと、1 チップで $4 \times 1\ \text{GiB} / 1.627\ \text{ms} \approx 2.64$ TB/s になり、公開されている 1 チップの HBM の 2.9 TB/s の約 91% にあたる。このときの時間は 1 コアのときの 1.006 倍で、1 チップの中で 4 個を動かすだけではほとんど延びていない。

64 コアのときは、最も遅かったコアの時間から数えて、1 チップあたり少なくとも $4 \times 1\ \text{GiB} / 1.710\ \text{ms} \approx 2.51$ TB/s である。1.057 倍の延びは 16 チップの全部を同時に動かしたときに出ている。ただし 64 コアでの延びを 1 コアのときとの差で見ると、1 GiB の読み込みが program 2 つで $1.710 - 1.618 = 0.092$ ms、program 1 つで 0.051 ms、行列積が program 2 つで 0.078 ms、program 1 つで 0.048 ms で、HBM をほとんど使わない行列積も同じ程度に延びている。したがって、この延びが HBM の取り合いによるとは言えず、比が最も大きいのは 1 回の実行が最も短いためでもある。原因がデバイスの側かホストの側かは、ホストの時計で測ったこの値からは分けられない。1 つの program で読むカーネルは、1 コアのとき $1\ \text{GiB} / 2.636\ \text{ms} \approx 407$ GB/s で、64 コアでも 1 コアのときの 1.019 倍にとどまる。

行列積は、64 コアでも 1 つの program で 1 コアのときの 1.0045 倍、2 つの program で 1.0074 倍で、ほとんど延びない。TensorE も SBUF も PSUM もコアごとに別々にあり、HBM もほとんど使わないので、この測定で見える大きさの取り合いは起きていない。残る 0.05〜0.08 ms の差がデバイスの側かホストの側かは、ここでも分けられない。

なお `matmul_rate_bf16_long` は `program_id` で仕事を分けていない。そのため、2 つの program でも 2 個の物理コアが同じ仕事をして、時間は 1 つの program とほぼ同じになる。ここで見たいのは延びの比なので、この時間から TFLOPS は出さない。

HBM から読むだけのカーネルと、SBUF に置いたオペランドで行列積を続けるカーネルの 2 種類を、1 コアあたり 100 回実行して測った範囲では、trn2.48xlarge の 64 個の論理コアは、ほぼ独立した計算機として扱える。HBM からの読み込みは 1 チップあたり 2.5 TB/s 以上を 16 チップで同時に取り出せ、行列積は 64 コアを同時に動かしても 1 回あたりの時間が 1 コアのときの 1.01 倍以内である。

# 分けた仕事はどこかで合わせる

この章のカーネルは、どれもコアごとに独立した仕事をしていた。実際のモデルでは、1 つの行列積を複数のコアに分けたら、どこかで部分和を足し合わせたり、分けて持っている結果を集めたりする必要がある。合わせる通信を計算と重ねられない場合、全体の時間は、コアごとの計算の時間に、この合わせる部分の時間を足したものになる。重ねられる場合はこの和より短くなるので、和は全体の時間の上限の見積もりである。

次の章では、コアのあいだで値を合わせる集団通信を、Neuron のツールに含まれる集団通信のベンチマークである nccom-test で測る。

# まとめ

Trainium2 の既定の LNC=2 では、論理コア 1 個が 2 個の物理コアで、grid を付けないカーネルは 2 つの program として両方で動く。trn2.48xlarge で測ると、仕事を `program_id` で分けたとき、grid 1 と比べて、行列積と DMA を program ごとに分けた `matmul_tiled` は約 1.84 倍、HBM の読み込みだけのカーネルは約 1.64 倍速くなった。論理コア 1 個に届いた HBM の帯域の 666 GB/s は、起動の費用を含む下限の見積もりで、物理コア 1 個の 2 倍にはなっていない。64 個の論理コアを同時に動かしても、HBM から読むだけのカーネルと、SBUF に置いたオペランドの行列積の 2 種類では、ホストの時計で測った 1 回あたりの時間は 1 コアのときの 1.06 倍以内で、この 2 種類のカーネルは、ほぼ独立に動かせる。
