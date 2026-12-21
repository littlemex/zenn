---
title: "プロファイラで上限との差を読む"
---

# はじめに

ここまでの章では、部品ごとの上限を式で出し、カーネルを動かして時間を測ってきた。部品の性能の上限は、時間に直すと「これより短くはならない」という下限になる。測った時間がこの下限より長いとき、次に知りたいのは、その差がどこから来ているかである。差の原因が分からないまま手を動かすと、効かない変更を何度も試すことになる。この章の目的は、プロファイラという道具で「いま何が起きているか」を記録し、上限との差をどの部品のどの待ち時間に割り当てられるかを読めるようになることである。

この章を読み終えると、読者は次の 4 つができるようになる。1 つ目は、測った時間が本当にカーネルの仕事の時間かどうかを確かめることである。2 つ目は、neuron-explorer で 1 回の実行の記録を取り、要約の数字を読むことである。3 つ目は、エンジンごとの帯の並びから、どのエンジンが律速しているかを見分けることである。律速しているとは、そのエンジンの仕事が終わるのを全体が待っていて、そのエンジンが実行時間を決めていることを指す。4 つ目は、複数の上限から出した時間の下限を梯子のように並べ、実測との差の原因の候補を上限ごとに絞ることである。

# 測る前に確かめる 3 つのこと

プロファイラを開く前に、測っている数字そのものが正しいかを確かめる。ここを飛ばすと、もっともらしい間違った数字を元に最適化を始めてしまう。

## ホストの時計ではなく装置の時計で測る

Python の `time.perf_counter()` で実行の呼び出しを挟むと、測った時間には、NeuronCore が計算していた時間のほかに、ホストが実行を起動する手続きの時間が入る。この本の測定は、Neuron runtime の Python バインディングである nrtpy の `benchmark` を、装置の時計を使う `mode="device"` で呼んでいる。

```python
            m(ins, outs)
            got = next(iter(outs.values())).numpy()
            ok, err = close(got, case["ref"](**inputs), case["tol"])
            b = m.benchmark(ins, outs, warmup_iter=5, benchmark_iter=20, mode="device")
            rec.update(correct=ok, max_rel_err=err, device_us_mean=b.mean_ms * 1e3, device_us_min=b.min_ms * 1e3, iterations=b.iterations)
```

[workshop.py の run](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L250-L254)

1 行目は、NEFF を 1 回実行する。NEFF は、コンパイラが書き出す実行形式のファイルである。2 行目と 3 行目は、出力を NumPy の配列に戻し、NumPy で計算した参照の答えと比べる。4 行目は、最初の 5 回を慣らしとして捨て、続く 20 回を装置の時計で測る。最初の数回を捨てるのは、初回の実行にだけ乗る準備の時間を数字から外すためである。5 行目は、20 回の平均と最小をマイクロ秒に直して記録する。この本の表に載せる時間は、この平均である。

## 1 回の実行に必ず乗る固定の時間を知る

装置の時計で測っても、1 回の実行には、カーネルの中身と関係なく決まった時間が乗る。この本の環境で、128 × 512 の fp32 のタイルを 1 枚コピーするだけのカーネルは 15.9 µs かかった。コピーする量は $128 \times 512 \times 4$ B $= 256$ KiB で、HBM の帯域からすれば 1 µs もかからない量である。したがって、15.9 µs のほとんどは起動などの固定の時間であり、以下ではこれを約 16 µs と置く。

固定の時間があると、1 回の測定の「量 ÷ 時間」で出したスループットは、実際より小さく出る。仕事の量が小さいほど、時間に占める固定の時間の割合が大きいからである。固定の時間を除く方法は 2 つある。1 つは、仕事の量を変えて何回か測り、量を増やした分に対して時間がどれだけ増えたかという傾きを取る方法である。もう 1 つは、1 回の測定から固定の約 16 µs を引く方法で、ここではこちらを使う。stationary 側が 128 × 128、moving 側が 128 × 512 の行列積を 1024 回繰り返すカーネルは、1 つの物理コアで 240.1 µs だった。固定の約 16 µs を引いて 1024 で割ると、行列積 1 回は $(240.1 - 16) / 1024 \approx 0.219$ µs になる。TensorE は 2.4 GHz で動き、moving 側の列を 1 サイクルに 1 列ずつ流すので、512 列なら $512 / (2.4 \times 10^9) \approx 0.213$ µs である。固定の時間を引いて出した 0.219 µs は、この見積もりと 3% の範囲で合う。

## 仕事が消えていないかを確かめる

3 つ目は、仕事が本当に行われたかの確認である。コンパイラは、結果に影響しない命令を省くことがある。同じ値を何度も足すだけのような測定用のカーネルを書くと、繰り返しが畳まれて、時間が仕事の量に比例しなくなることがある。そこから出した FLOPS が仕様の何倍にもなれば気づけるが、もっともらしい範囲に収まると気づけない。

この本の [workshop.py](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py) は、すべてのケースで出力を NumPy の答えと比べてから時間を測る。答えが合わないケースは、時間と一緒に `correct=False` と記録され、summarize.py がその名前を出して終了コード 1 で終わる。繰り返しの回数が答えに掛かる `matmul_rate` のようなケースは、繰り返しが省かれれば答えが合わなくなる。同じ結果を書き直すだけの繰り返しは、省かれても答えが変わらないので、答えの比較だけでは確かめられない。答えを比べられない純粋な測定用のカーネルでは、別の確かめ方を使う。同じリポジトリの別の測定である [nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md) は、プロファイラの記録から行列積の命令の数と HBM から読んだバイト数を数え、期待した値と一致することを確かめてから時間を使う。もう 1 つの強い確かめ方は、仕事を 2 倍、4 倍にしたときに、固定の約 16 µs を除いた時間も 2 倍、4 倍に伸びるかを見ることである。

# プロファイラの 2 つの階層

プロファイラには、システムの側とデバイスの側の 2 つの階層がある。

システムの側のプロファイラは、時間がどこへ行ったかを、ホストの CPU から見た視点で教える。記録されるのは主にホストが演算を送り出す手続きであり、NeuronCore の中のエンジンの動きまでは見えない。

デバイスの側のプロファイラは、NeuronCore の中でハードウェアが何をしていたかを、エンジンごとに教える。Trainium では [neuron-explorer](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-explorer/index.html) がこの役割を持つ。命令の 1 つずつが、どのエンジンで、いつ始まり、どれだけかかったかが記録される。この本で扱うのは、デバイスの側の記録である。














# neuron-explorer で 1 回の実行を記録する

デバイスの側の記録は、NEFF を 1 つ指定して取る。この本のリポジトリでは、[nki-roofline の run.sh](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/run.sh#L64-L76) が、全部のケースについて記録を取る手順をそのまま持っている。

```bash
    ( cd "$d" \
      && NEURON_RT_VISIBLE_CORES=$core timeout 600 "$NEURON_BIN/neuron-explorer" capture -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff > capture.log 2>&1 \
      && timeout 600 "$NEURON_BIN/neuron-explorer" view -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff --output-format summary-json 2> view-summary.log > s.json \
      && timeout 900 "$NEURON_BIN/neuron-explorer" view -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff --output-format json --output-file t.json > view-trace.log 2>&1 \
      && python3 "$BENCH/bench.py" extract . && rm -f t.json p.ntff ) || echo "[ERROR] run $k of $n failed; see $d" >&2 &
```

`capture` は NEFF を 1 回実行し、命令ごとの記録を NTFF という形式のファイル `p.ntff` に書く。`NEURON_RT_VISIBLE_CORES` で、どの論理コアで動かすかを決める。run.sh は 1 つのチップで同時に 2 つの記録を取らないように、チップの最初の論理コアを順番に使う。同じチップの別のコアが HBM を使っていると、帯域を分け合って時間が変わるからである。

`view` は、同じ NEFF と NTFF から、2 種類の出力を作る。`--output-format summary-json` は、実行全体の要約の数字を 1 つの JSON にする。`--output-format json` は、命令と DMA の 1 つずつの記録を JSON にする。命令ごとの JSON は大きいので、[bench.py の extract](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/bench.py#L96-L126) が、エンジンごと、DMA のキューごとの忙しい区間だけを抜き出して `compact.json` に残す。

手元で記録を取るには、nki-roofline の run.sh を 1 回流す。全部のケースの NEFF と記録ができる。

```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron
micro-benchmarks/nki-roofline/run.sh
```

終わると、ケースごとの忙しい区間が `/tmp/nki-roofline-$USER/run1/<ケース名>/compact.json` に、要約の数字の中央値が `~/awsome-aws-neuron-results/nki-roofline-result.json` に入る。

## 要約の数字を読む

要約の JSON には多くの項目があるが、最初に見るのは次の項目である。bench.py は、このうちの 7 つを `compact.json` に残している。

| 項目 | 意味 |
|---|---|
| `total_exec_time` | 1 回の実行の装置の時間で、単位は秒 |
| `hbm_read_bytes` と `hbm_write_bytes` | HBM から読んだバイト数と書いたバイト数 |
| `tensor_engine_active_time_percent` | 実行時間のうち TensorE が命令を処理していた割合 |
| `scalar_engine_active_time_percent` | 同じく ScalarE の割合 |
| `vector_engine_active_time_percent` | 同じく VectorE の割合 |
| `dma_active_time_percent` | 実行時間のうち DMA が転送していた割合 |
| `matmul_instruction_count` | 行列積の命令の数 |

`hbm_read_bytes` と `matmul_instruction_count` は、「仕事が消えていないかを確かめる」の節で述べた、命令の数とバイト数を期待した値と比べる確かめに使う。行列積の命令を数えるときは、1 回の `nc_matmul` が 2 つの命令になることに注意する。プロファイラの上では、stationary 側を読み込む命令と、moving 側を流して掛ける命令の [2 つに分かれて見える](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。

割合の項目は、どのエンジンがどれだけ働いていたかを示す。ただし、割合が高いエンジンが律速しているとは限らず、割合が低いエンジンに余地があるとも限らない。次の節で、帯の並びと組み合わせて読む。

# エンジンごとの帯を読む

1 つの例として、nki-roofline の Expert のケースの記録を見る。Expert は、LLM の Mixture of Experts の中に複数ある層の 1 個である。入力に重みの行列を掛け、活性化関数を通し、もう 1 つの重みの行列を掛ける。カーネルとしての組み立ては Expert の章で扱うので、ここでは記録の読み方だけを見る。このケースは、Expert 1 個を、隠れ次元 $H = 8192$、中間の次元 $I = 4096$、128 トークンで動かす。活性化関数は ReLU の 2 乗である。重みは FP8 の 2 つの行列で、合わせて $2 \times 8192 \times 4096$ B $= 64$ MiB を HBM から読み込む。

![ReLU² の Expert の 1 回の記録。TensorE、ScalarE、VectorE、DMA の 4 本の帯に、それぞれの忙しい区間を並べた。TensorE と DMA の帯がほぼ全体を埋め、DMA には 100 µs 付近に途切れがある](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch12-expert-timeline.png)

図は、1 つの物理コアの記録から、エンジンごとに命令が動いていた区間を帯にしたものである。斜線の帯が TensorE、点の帯が ScalarE、格子の帯が VectorE、丸の帯がすべてのキューを合わせた DMA である。この記録の実行時間は 180.5 µs で、要約の数字では TensorE が 80%、DMA が 85% の時間を働いていた。

帯を読むときは、次の順に見る。まず、ほぼずっと埋まっている帯を探す。この図では TensorE と DMA の 2 本がそうである。次に、その帯の途切れを探す。DMA の帯には 100 µs から 113 µs のあたりに途切れがあり、TensorE の帯にも細かな途切れがある。最後に、途切れている間にほかのエンジンが何をしているかを見る。ScalarE と VectorE の帯は細かく、どちらも全体を埋めてはいない。

この 1 枚だけでは、TensorE と DMA のどちらが律速しているかを決めきれない。そこで、仕事の一部を取り除いた 2 つのケースを同じように記録して並べる。重みの DMA を取り除いたケースは `noload`、行列積を細くして DMA の側だけを残したケースは `thin` と呼ぶ。

| ケース | 実行時間 | TensorE の割合 | DMA の割合 |
|---|---:|---:|---:|
| 重みの DMA なし、noload | 145.8 µs | 82% | 26% |
| DMA の側だけ、thin | 156.8 µs | 39% | 92% |
| 全部、full | 180.5 µs | 80% | 85% |

3 つの時間は、どれも 1 回の記録の値である。nki-roofline の README の結果の表は 3 回の記録の中央値で、full が 175.2 µs、noload が 145.7 µs、thin が 153.8 µs と少しずつ違う。

この表から、重みの DMA を除いた計算の側だけでも 145.8 µs、DMA の側だけでも 156.8 µs かかり、両方を一緒に動かすと、そのどちらよりも長くなることが分かる。両方の仕事が完全に重なれば、時間は長い方の 156.8 µs に近づくはずである。実際の 180.5 µs との差の約 24 µs は、2 つの仕事が重なりきっていない分である。帯の図の DMA の途切れは、この重なりきらない部分の 1 つにあたる。つまり、このケースでは TensorE と DMA の片方だけが律速しているのではない。計算の側の 145.8 µs と DMA の側の 156.8 µs はほぼ同じ長さで、直す余地は 2 つの仕事の重なりにある。

# 上限を梯子のように並べる

上限は 1 本だけで終わらせなくてよい。いくつかの上限を、緩いものから厳しいものへ順に並べると、実測との差を原因ごとに切り分けられる。これを、この本では上限の梯子と呼ぶ。

![同じ Expert の上限と実測を横棒で並べた。簡単なモデルで出した DMA の上限 93 µs と TensorE の上限 109 µs、実測の重みの DMA なし 145.8 µs、DMA の側だけ 156.8 µs、全部 180.5 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch12-bound-ladder.png)

図の DMA の上限と TensorE の上限の 2 本は、簡単なモデルで出した値である。TensorE の上限は、1 つの物理コアが流す重みの列の数から出す。この Expert の行列積は、1 つの物理コアで合わせて 262,144 列を流すので、1 サイクルに 1 列なら $262144 / (2.4 \times 10^9) \approx 109$ µs である。DMA の上限は、64 MiB の重みを 725 GB/s で読むと置いて、$64 \times 2^{20} / (725 \times 10^9) \approx 93$ µs である。725 GB/s は、チップの HBM の帯域の公開値 2.9 TB/s を、1 つのチップにある 4 つの論理コアで均等に分けた値である。均等に分けるのはこのモデルの仮定である。残りの 3 本は、前の節の表の実測である。

梯子の上限どうしの差には、それぞれ別の原因が対応する。TensorE の上限 109 µs と noload の 145.8 µs の差の約 37 µs は、DMA が無くても残る TensorE の待ちと、ScalarE と VectorE の仕事の分である。noload と full の 180.5 µs の差の約 35 µs は、重みの読み込みを足して増えた分である。このうち約 11 µs は、DMA の側だけでも noload より長い 156.8 µs かかる分である。残りの約 24 µs が、前の節で見た、重みの読み込みと計算が重なりきらない分である。この重なりを良くするために DMA の出し方を変えた tuned という変種では、nki-roofline の README の中央値で、full の 175.2 µs が 158.2 µs になった。1 組の上限の差だけを狙って直すと、どの変更が何に効いたかが分かる。

梯子の上限は、メモリの側にも計算の側にも足せる。メモリの側では、まず「運ぶ必要のあるバイト数 ÷ 帯域」を上限にし、次に「同じデータを読み直さなかった場合のバイト数 ÷ 帯域」を、より厳しい上限として置く。2 つの差は、読み直しによる余計な転送である。計算の側では、まず「命令が実際にした演算の回数 ÷ 演算のスループット」を上限にし、次に「答えに必要な演算だけの回数 ÷ 演算のスループット」を置く。2 つの差は、transpose のような答えに直接寄与しない演算の分である。次の章のタイリングでは、メモリの側のこの 2 つの上限を、行列積で実際に出す。

roofline の分かれ目は、帯域が上限を決める範囲と、演算のスループットが上限を決める範囲の境である。この境は、演算のスループットの最大値を帯域の最大値で割ったハードウェアの定数であり、プロファイラが返す値ではない。プロファイラの役目は、実測の点を求め、その点が式で引いた線からどれだけ下にあるかを示すことである。

# DMA のキューと固定の時間を読む

エンジンの帯の裏側で、DMA の記録には転送の 1 件ずつが残る。DMA の命令が出されると、転送 1 件の内容を表す記述子が作られてキューに入り、DMA のエンジンがキューの記述子を順に実行する。Trainium2 のチップには [128 個の DMA エンジン](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)がある。

転送の件数が多いこと自体は悪くない。問題になるのは、1 件あたりの大きさが小さく、1 件ごとの固定の時間が、データを運ぶ時間に対して無視できなくなるときである。DMA の章で測ったとおり、この本の環境では DMA の命令 1 つに約 0.9 µs の固定の時間があり、1 命令で 512 KiB 以上を運ぶと帯域が飽和した。nki-roofline の測定では、1 つのキューで 1 回 512 B ずつ運ぶ `dma_s512_q1` が 483.1 µs、キューを 2 つにした `dma_s512_q2` が 248.9 µs だった。1 回 512 B のように転送が小さい場合は、キューを 2 つにすると固定の時間どうしが重なり、1 つのキューと比べて時間がほぼ半分になる。

記録から、実際に出た帯域を次の式で出せる。

$$
\text{achieved BW} = \frac{\text{DMA が運んだバイト数の合計}}{\text{DMA が動いていた時間}}
$$

この値を、HBM の帯域の最大値か、DMA の章で測った上限で割ると、上限に対する割合になる。割合が低いときは、転送が小さく分かれて 1 件ごとの固定の時間が積み重なっていないかを疑う。割合が高いのに時間が長いときは、運ぶ必要のないデータまで運んでいないかを疑う。

## 同期の命令とカーネルの境界

エンジンの間で待ち合わせをするたびに、同期の命令が入る。複数のカーネルに分けて呼ぶ構成では、境界ごとに同期が入る。境界を減らして 1 つのカーネルにまとめると、同期の命令の数、HBM を経由する受け渡しの数、小さな DMA の数がそろって減る。融合の章で測った、行列積の結果を PSUM から直接読む場合の 114.8 µs と HBM を往復させる場合の 121.7 µs の差は、この受け渡しの分である。

プロファイラの命令の名前から、元のモデルのどの層かを逆にたどれると、直す場所が早く見つかる。目安は 3 つある。PyTorch の `nn.Linear` のような重みを掛ける層は、TensorE の行列積の命令になる。softmax や合計は、VectorE や ScalarE の集計と活性化の命令になる。RMSNorm は、要素ごとの演算と集計の組み合わせになる。

# 測る、直す、もう一度測る

プロファイラは、測って、1 つ直して、もう一度測るという繰り返しで使う。1 回の記録で見つかった改善の余地が 2 つあっても、一度に 2 つは直さない。2 つを同時に変えると、どちらがどれだけ効いたのかが分からなくなるからである。

繰り返しの中で迷ったときは、問題を 2 つのどちらかに分けると整理しやすい。仕事が多すぎるなら、演算そのものを減らす。たとえば、使わない値を計算しない、低い精度の型を使う、といった手である。エンジンが遊んでいるなら、遊んでいる間に何を待っているかを見て、その待ちを埋める。続く章のタイリング、レイアウト、パイプラインは、どれもエンジンの待ちを埋めるための道具である。

モデル全体の演算の回数を、理論上の最大のスループットと時間の積で割った比を、Model FLOPs Utilization を略した MFU と呼ぶ。MFU と、エンジンが忙しかった時間の割合は、別の指標である。たとえば TensorE の章の行列積は、stationary 側が 128 列でも 1 列でも同じ 28.0 µs だった。moving 側を 1 サイクルに 1 列ずつ流す時間は、stationary 側の列の数によらないからである。一方で、1 列の場合の演算の回数は 128 列の場合の 128 分の 1 である。エンジンが同じだけ忙しくても、MFU は低くなりうる。MFU が低いことだけを見て「まだ余地がある」と決めず、どのエンジンが律速しているかを見て判断する。

# よく出るエラーと対処

測る前の段階で、コンパイルや実行が止まることもある。この本のケースを書く途中で実際に出たエラーを、原因と対処とともに並べる。

| 出たエラー | 原因 | 対処 |
|---|---|---|
| `dma_copy` に `engine=` を渡すと AssertionError | `engine=` で DMA を出すキューを選べるのは、ハードウェアが記述子を作るモードのときだけである | `dge_mode=nisa.dge_mode.hwdge` を一緒に渡す |
| `nc_matmul double FP8 mode requires stationary free dimension = 2` | FP8 の double row のモードは、タイルの最初の free の次元が 2 である形を要求する | stationary を `[128, 2, M]`、moving を `[128, 2, N]` の形にする |
| `float8_e4m3fn` の型が受け付けられない | この型は NeuronCore-v4 以降のものである | NeuronCore-v3 では `nl.float8_e4m3` を使う |
| `nki.runtime` が `not available on this platform` | NumPy の配列でカーネルを実行するための nrtpy が入っていない | Neuron の pip リポジトリから nrtpy を入れる |
| NRT の `Failed to initialize NRT runtime` | 別のプロセスが同じ NeuronCore を使っている | 使うコアを `NEURON_RT_VISIBLE_CORES` で分けるか、ほかの実行が終わるのを待つ |

出たエラーは、命令の引数とタイルの形の条件、型の対応、実行環境とコアの設定のどれにあたるかで分けると、見直す場所が決まる。型なら精度の章を、コアならコアを増やす章を見直す。

# まとめ

プロファイラは、当て推量を消すための道具である。装置の時計で測り、固定の時間を引き、仕事が消えていないことを確かめたうえで、neuron-explorer の帯と要約の数字を読み、上限の梯子の一つずつに差の原因を割り当てる。こうすると、「なんとなく遅い」が「上限は X、実測は Y、差のうち Z はこのエンジンの待ち」に変わる。
