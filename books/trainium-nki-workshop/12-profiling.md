---
title: "プロファイラで上限との差を読む"
---

# はじめに

ここまでの章では、部品ごとの上限を式で出し、カーネルを動かして時間を測ってきた。測った時間が上限より長いとき、次に知りたいのは、その差がどこから来ているかである。差の原因が分からないまま手を動かすと、効かない変更を何度も試すことになる。この章の目的は、プロファイラという道具で「いま何が起きているか」を記録し、上限との差をどの部品のどの待ち時間に割り当てられるかを読めるようになることである。

この章を読み終えると、読者は次の 4 つができるようになる。1 つ目は、測った時間が本当にカーネルの仕事の時間かどうかを確かめることである。2 つ目は、neuron-explorer で 1 回の実行の記録を取り、要約の数字を読むことである。3 つ目は、エンジンごとの帯の並びから、どのエンジンが律速しているかを見分けることである。4 つ目は、複数の上限を梯子のように並べ、差を原因ごとに切り分けることである。

# 測る前に確かめる 3 つのこと

プロファイラを開く前に、測っている数字そのものが正しいかを確かめる。ここを飛ばすと、もっともらしい間違った数字を元に最適化を始めてしまう。

## ホストの時計ではなく装置の時計で測る

Neuron の実行は、ホストの CPU から見ると非同期に進む。Python の `time.perf_counter()` で呼び出しを挟むと、測れるのは命令を送り出す時間であり、NeuronCore が計算していた時間ではない。この本の測定は、Neuron runtime の Python バインディングである nrtpy の `benchmark` を、装置の時計を使う `mode="device"` で呼んでいる。

```python
            m(ins, outs)
            got = next(iter(outs.values())).numpy()
            ok, err = close(got, case["ref"](**inputs), case["tol"])
            b = m.benchmark(ins, outs, warmup_iter=5, benchmark_iter=20, mode="device")
            rec.update(correct=ok, max_rel_err=err, device_us_mean=b.mean_ms * 1e3, device_us_min=b.min_ms * 1e3, iterations=b.iterations)
```

[workshop.py の run](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py#L247-L251)

1 行目は、NEFF を 1 回実行する。NEFF は、コンパイラが書き出す実行形式のファイルである。2 行目と 3 行目は、出力を NumPy の配列に戻し、NumPy で計算した参照の答えと比べる。4 行目は、最初の 5 回を慣らしとして捨て、続く 20 回を装置の時計で測る。最初の数回を捨てるのは、初回の実行にだけ乗る準備の時間を数字から外すためである。

## 1 回の実行に必ず乗る固定の時間を知る

装置の時計で測っても、1 回の実行には、カーネルの中身と関係なく決まった時間が乗る。この本の環境で、128 × 512 の fp32 のタイルを 1 枚コピーするだけのカーネルは 15.9 µs かかった。コピーする量は 256 KiB で、HBM の帯域からすれば 1 µs もかからない量である。したがって、15.9 µs のほとんどは起動などの固定の時間であり、以下ではこれを約 16 µs と置く。

固定の時間があると、1 回だけの「量 ÷ 時間」は、選んだ大きさによって小さく出る。正しい速さを出すには、仕事の量を変えて何回か測り、量と時間の傾きを取る。たとえば、同じ 128 × 128 と 128 × 512 の行列積を 1024 回繰り返すカーネルは、1 つの物理コアで 240.1 µs だった。固定の 16 µs を引いて 1024 で割ると、行列積 1 回は約 0.219 µs になる。TensorE は 2.4 GHz で動き、moving 側の列を 1 サイクルに 1 列ずつ流すので、512 列なら $512 / (2.4 \times 10^9) \approx 0.213$ µs である。測った傾きは、この見積もりと 3% の範囲で合う。

## 仕事が消えていないかを確かめる

3 つ目は、仕事が本当に行われたかの確認である。コンパイラは、結果に影響しない命令を省くことがある。同じ値を何度も足すだけのような測定用のカーネルを書くと、繰り返しが畳まれて、時間が仕事の量に比例しなくなることがある。そこから出した FLOPS が仕様の何倍にもなれば気づけるが、もっともらしい範囲に収まると気づけない。

この本の [workshop.py](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/workshop.py) は、すべてのケースで出力を NumPy の答えと比べてから時間を測る。仕事が省かれていれば答えが合わないので、測定の前に落ちる。答えを比べられない純粋な測定用のカーネルでは、別の確かめ方を使う。同じリポジトリの別の測定である [nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-roofline/README.md) は、プロファイラの記録から行列積の命令の数と HBM から読んだバイト数を数え、期待した値と一致することを確かめてから時間を使う。もう 1 つの強い確かめ方は、仕事を 2 倍、4 倍にしたときに時間がその割合で伸びるかを見ることである。

# プロファイラの 2 つの階層

プロファイラには 2 つの階層がある。どちらを見るかで、分かることが違う。

システムの側のプロファイラは、時間がどこへ行ったかを、ホストの CPU から見た視点で教える。PyTorch の `torch.profiler.profile` で記録を取り、`key_averages()` で、メモリの確保、コピー、カーネルの起動といった種類ごとに集計する。ただし、記録されるのは主にホストが演算を送り出す手続きであり、NeuronCore の中のエンジンの動きまでは見えない。

デバイスの側のプロファイラは、NeuronCore の中でハードウェアが何をしていたかを、エンジンごとに教える。Trainium では [neuron-explorer](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-explorer/index.html) がこの役割を持つ。命令の 1 つずつが、どのエンジンで、いつ始まり、どれだけかかったかが記録される。この本で扱うのは、主にこちらである。

## ホストの側で起きること

PyTorch のモデルを Trainium で動かすとき、ホストの側の時間は実装の書き方で大きく変わる。考え方の順番として、次の 3 段を比べると分かりやすい。

1 段目は Eager の実行である。演算を 1 つ呼ぶたびに、出力の確保、カーネルの起動、HBM への書き込み、ホストへの復帰が繰り返される。小さな演算が多いと、この手続きの時間が演算そのものより長くなりやすい。

2 段目は `torch.compile` で、グラフ全体をまとめてコンパイルしてから実行する。演算ごとにホストへ戻らなくなるので、手続きの時間の大部分が消える。残りやすいのは、コンパイルされたグラフの外で行われる処理である。たとえば、KV キャッシュの一部への代入がグラフの外に出ると、システムの側の記録に `aten::copy_` として現れる。こうした処理は、`scatter_` のようなグラフの中で書ける演算に置き換えると消える。RoPE の位置や attention のマスクのように、毎回値が変わるものをそのままコンパイル済みの関数に渡すと、値が変わるたびにコンパイルし直しが起きることもある。これらはあらかじめ形の決まったテンソルとして用意しておき、関数には形の変わらないテンソルだけを渡す。

3 段目は、NKI で書いたカーネルを使い、さらにカーネルの境界そのものを減らす段である。別々のカーネルを呼ぶたびに、エンジンの同期と HBM を経由した受け渡しが起きる。複数の演算を 1 つのカーネルにまとめると、この同期と往復が減る。どこまでを 1 つにまとめるかは設計の選択で、たとえば attention の部分を 1 つのカーネルにまとめ、MLP は別のカーネルに残すという分け方もある。

システムの側の記録の読み方の原則は単純である。`aten::copy_` のようなグラフの外の処理が大きければ、それをグラフの中に移す。NEFF を実行する項目だけが大きく、ほかがすべて小さければ、ホストの側はもう十分に速く、次はカーネルの中を見る番である。

<!-- NEED-CASE: Eager / torch.compile / compile + NKI の 3 段を、同じ小さな層で測る例。torch-neuronx が要るので workshop.py の外で、system profiler の key_averages() の表と合計時間を並べる。 -->

# neuron-explorer で 1 回の実行を記録する

デバイスの側の記録は、NEFF を 1 つ指定して取る。この本のリポジトリでは、[nki-roofline の run.sh](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-roofline/run.sh#L64-L76) が、全部のケースについて記録を取る手順をそのまま持っている。

```bash
    ( cd "$d" \
      && NEURON_RT_VISIBLE_CORES=$core timeout 600 "$NEURON_BIN/neuron-explorer" capture -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff > capture.log 2>&1 \
      && timeout 600 "$NEURON_BIN/neuron-explorer" view -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff --output-format summary-json 2> view-summary.log > s.json \
      && timeout 900 "$NEURON_BIN/neuron-explorer" view -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff --output-format json --output-file t.json > view-trace.log 2>&1 \
      && python3 "$BENCH/bench.py" extract . && rm -f t.json p.ntff ) || echo "[ERROR] run $k of $n failed; see $d" >&2 &
```

`capture` は NEFF を 1 回実行し、命令ごとの記録を NTFF という形式のファイル `p.ntff` に書く。`NEURON_RT_VISIBLE_CORES` で、どの論理コアで動かすかを決める。run.sh は 1 つのチップで同時に 2 つの記録を取らないように、チップの最初の論理コアを順番に使う。同じチップの別のコアが HBM を使っていると、帯域を分け合って時間が変わるからである。

`view` は、同じ NEFF と NTFF から、2 種類の出力を作る。`--output-format summary-json` は、実行全体の要約の数字を 1 つの JSON にする。`--output-format json` は、命令と DMA の 1 つずつの記録を JSON にする。後者は大きいので、[bench.py の extract](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-roofline/bench.py#L96-L126) が、エンジンごと、DMA のキューごとの忙しい区間だけを抜き出して `compact.json` に残す。

自分で 1 つのカーネルの記録を取るときは、まず run.sh を 1 回流して NEFF と記録を作る。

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

`hbm_read_bytes` と `matmul_instruction_count` は、前の節で述べた「仕事が消えていないか」の確かめに使う。行列積の命令を数えるときは、1 回の `nc_matmul` が 2 つの命令になることに注意する。[nc_matmul の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)によると、プロファイラの上では、stationary 側を読み込む命令と、moving 側を流して掛ける命令の 2 つに分かれて見える。

割合の項目は、どのエンジンがどれだけ働いていたかを示す。ただし、割合が高いエンジンが律速しているとは限らず、割合が低いエンジンに余地があるとも限らない。次の節で、帯の並びと組み合わせて読む。

# エンジンごとの帯を読む

1 つの例として、nki-roofline の Expert のケースの記録を見る。LLM の Mixture of Experts の Expert 1 個を、隠れ次元 $H = 8192$、中間の次元 $I = 4096$、128 トークンで動かすカーネルで、重みは FP8 で HBM から読み込む。活性化関数は ReLU の 2 乗である。

![ReLU² の Expert の 1 回の記録。TensorE、ScalarE、VectorE、DMA の 4 本の帯に、それぞれの忙しい区間を並べた。TensorE と DMA の帯がほぼ全体を埋め、DMA には 100 µs 付近に途切れがある](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch12-expert-timeline.png)

図は、1 つの物理コアの記録から、エンジンごとに命令が動いていた区間を帯にしたものである。斜線の帯が TensorE、点の帯が ScalarE、格子の帯が VectorE、丸の帯がすべてのキューを合わせた DMA である。この記録の実行時間は 180.5 µs で、要約の数字では TensorE が 80%、DMA が 85% の時間を働いていた。

帯を読むときは、次の順に見る。まず、ほぼずっと埋まっている帯を探す。この図では TensorE と DMA の 2 本がそうである。次に、その帯の途切れを探す。DMA の帯には 100 µs から 113 µs のあたりに途切れがあり、TensorE の帯にも細かな途切れがある。最後に、途切れている間にほかのエンジンが何をしているかを見る。ScalarE と VectorE の帯は細かく、どちらも全体を埋めてはいない。

この 1 枚だけでは、TensorE と DMA のどちらが律速しているかを決めきれない。そこで、仕事の一部を取り除いた 2 つのケースを同じように記録して並べる。重みの DMA を取り除いたケースは `noload`、行列積を細くして DMA の側だけを残したケースは `thin` と呼ぶ。

| ケース | 実行時間 | TensorE の割合 | DMA の割合 |
|---|---:|---:|---:|
| 重みの DMA なし、noload | 145.8 µs | 82% | 26% |
| DMA の側だけ、thin | 156.8 µs | 39% | 92% |
| 全部、full | 180.5 µs | 80% | 85% |

3 つの時間は、どれも 1 回の記録の値である。README の結果の表は 3 回の記録の中央値で、full が 175.2 µs、noload が 145.7 µs、thin が 153.8 µs と少しずつ違う。

この表から、TensorE だけでも 145.8 µs、DMA だけでも 156.8 µs かかり、両方を一緒に動かすと、そのどちらよりも長くなることが分かる。両方の仕事が完全に重なれば、時間は長い方の 156.8 µs に近づくはずである。実際の 180.5 µs との差の約 24 µs は、2 つの仕事が重なりきっていない分である。帯の図の DMA の途切れは、この重なりきらない部分の 1 つにあたる。

# 上限を梯子のように並べる

上限は 1 本だけで終わらせなくてよい。いくつかの上限を、緩いものから厳しいものへ順に並べると、実測との差を原因ごとに切り分けられる。これを、この本では上限の梯子と呼ぶ。

![同じ Expert の上限と実測を横棒で並べた。下から順に、DMA の上限 93 µs、TensorE の上限 109 µs、重みの DMA なしの 145.8 µs、DMA の側だけの 156.8 µs、全部の 180.5 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch12-bound-ladder.png)

図の上の 2 本は、簡単なモデルで出した上限である。TensorE の上限は、1 つの物理コアが流す重みの列の数から出す。この Expert の行列積は、1 つの物理コアで合わせて 262,144 列を流すので、1 サイクルに 1 列なら $262144 / (2.4 \times 10^9) \approx 109$ µs である。DMA の上限は、64 MiB の重みを、チップの 2.9 TB/s を 4 つの論理コアで均等に分けた 725 GB/s で読むと置いて、約 93 µs である。均等に分けるのはこのモデルの仮定である。下の 3 本は、前の節の表の実測である。

梯子の段の間の差には、それぞれ別の原因が対応する。TensorE の上限 109 µs と noload の 145.8 µs の差は、DMA が無くても残る TensorE の待ちと、ScalarE と VectorE の仕事の分である。noload と full の差は、重みの読み込みと計算が重なりきらない分である。後者を縮めるために DMA の出し方を変えた tuned という変種を作ると、README の中央値で 175.2 µs が 158.2 µs になった。1 つの段の差だけを狙って直すと、どの変更が何に効いたかが分かる。

梯子の段は、メモリの側にも計算の側にも足せる。メモリの側では、まず「運ぶ必要のあるバイト数 ÷ 帯域」を上限にし、次に「同じデータを読み直さなかった場合のバイト数 ÷ 帯域」を、より厳しい上限として置く。2 つの差は、読み直しによる余計な転送である。計算の側では、まず「命令が実際にした演算の回数 ÷ 演算の速さ」を上限にし、次に「答えに必要な演算だけの回数 ÷ 演算の速さ」を置く。2 つの差は、transpose のような答えに直接寄与しない演算の分である。次の章のタイリングでは、メモリの側のこの 2 段を、行列積で実際に出す。

梯子と roofline の関係も整理しておく。roofline の分かれ目は、演算の速さの最大値を帯域の最大値で割ったハードウェアの定数であり、プロファイラが返す値ではない。プロファイラの役目は、実測の点を求め、その点が式で引いた線からどれだけ下にあるかを示すことである。

# DMA のキューと固定の時間を読む

エンジンの帯の裏側で、DMA の記録には転送の 1 件ずつが残る。DMA は、命令が出されると、転送の記述子を作ってキューに入れ、DMA のエンジンが順に実行する。Trainium2 の [アーキテクチャの文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)によると、チップには 128 個の DMA エンジンがある。

転送の件数が多いこと自体は悪くない。問題になるのは、1 件あたりの大きさが小さく、1 件ごとの固定の時間が隠れなくなるときである。DMA の章で測ったとおり、この本の環境では DMA の命令 1 つに約 0.9 µs の固定の時間があり、1 命令で 512 KiB 以上を運ぶと帯域が飽和した。nki-roofline の測定では、1 つのキューで 1 回 512 B ずつ運ぶ `dma_s512_q1` が 483.1 µs、キューを 2 つにした `dma_s512_q2` が 248.9 µs だった。キューを増やすと、固定の時間どうしが重なって半分になる。

記録から、実際に出た帯域を次の式で出せる。

$$
\text{achieved BW} = \frac{\text{DMA が運んだバイト数の合計}}{\text{DMA が動いていた時間}}
$$

この値を、HBM の帯域の最大値か、DMA の章で測った上限で割ると、上限に対する割合になる。割合が低いときは、転送が小さく分かれて固定の時間が償却されていないか、運ぶ必要のないデータまで運んでいるかを疑う。

## 同期の命令とカーネルの境界

エンジンの間で待ち合わせをするたびに、同期の命令が入る。複数のカーネルに分けて呼ぶ構成では、境界ごとに同期が入り、すべてのエンジンが同時に止まる谷が周期的に現れる。境界を減らして 1 つのカーネルにまとめると、同期の命令の数、HBM を経由する受け渡しの数、小さな DMA の数がそろって減る。融合の章で測った、行列積の結果を PSUM から直接読む場合と HBM を往復させる場合の差は、この受け渡しの分である。

プロファイラの命令の名前から、元のモデルのどの層かを逆にたどれると、直す場所が早く見つかる。目安として、`nn.Linear` は TensorE の行列積の命令になり、softmax や合計は VectorE や ScalarE の集計と活性化の命令になり、RMSNorm は要素ごとの演算と集計の組み合わせになる。

# 測る、直す、もう一度測る

プロファイラは、1 回見て終わりではない。測って、1 つ直して、もう一度測るという繰り返しで使う。1 回の記録で見つかった改善の余地が 2 つあっても、一度に 2 つは直さない。2 つを同時に変えると、どちらがどれだけ効いたのかが分からなくなるからである。

繰り返しの中で迷ったときは、問題を 2 つのどちらかに分けると整理しやすい。仕事が多すぎるなら、演算そのものを減らす。たとえば、使わない値を計算しない、低い精度の型を使う、といった手である。エンジンが遊んでいるなら、遊んでいる間に何を待っているかを見て、その待ちを埋める。続く章のタイリング、レイアウト、パイプラインは、どれも後者のための道具である。

1 つ注意がある。モデル全体の演算の回数を、理論上の最大の速さと時間で割った比を MFU と呼ぶ。MFU と、エンジンが忙しかった時間の割合は、別の指標である。速くなった理由の大部分が、複数のエンジンを同時に働かせたことなら、TensorE の忙しい割合が上がっても MFU はあまり上がらない。MFU が低いことだけを見て「まだ余地がある」と決めず、どのエンジンが律速しているかを見て判断する。

# よく出るエラーと対処

測る前の段階で、コンパイルや実行が止まることもある。この本のケースを書く途中で実際に出たエラーを、原因と対処とともに並べる。

| 出たエラー | 原因 | 対処 |
|---|---|---|
| `dma_copy` に `engine=` を渡すと AssertionError | `engine=` で DMA を出すキューを選べるのは、ハードウェアが記述子を作るモードのときだけである | `dge_mode=nisa.dge_mode.hwdge` を一緒に渡す |
| `nc_matmul double FP8 mode requires stationary free dimension = 2` | FP8 の double row のモードは、タイルの最初の free の次元が 2 である形を要求する | stationary を `[128, 2, M]`、moving を `[128, 2, N]` の形にする |
| `float8_e4m3fn` の型が受け付けられない | この型は NeuronCore-v4 以降のものである | NeuronCore-v3 では `nl.float8_e4m3` を使う |
| `nki.runtime` が `not available on this platform` | NumPy の配列でカーネルを実行するための nrtpy が入っていない | Neuron の pip リポジトリから nrtpy を入れる |
| NRT の `Failed to initialize NRT runtime` | 別のプロセスが同じ NeuronCore を使っている | 使うコアを `NEURON_RT_VISIBLE_CORES` で分けるか、ほかの実行が終わるのを待つ |

エラーの文面を覚える必要はない。大事なのは、出たエラーが、容量を超えたのか、型や演算の組み合わせが対応していないのか、コアの設定が食い違っているのかを分けることである。容量ならタイルの大きさを、型なら精度の章を、コアならコアを増やす章を見直す。

# まとめ

プロファイラは、当て推量を消すための道具である。装置の時計で測り、固定の時間を引き、仕事が消えていないことを確かめたうえで、neuron-explorer の帯と要約の数字を読み、上限の梯子の段ごとに差の原因を割り当てる。こうすると、「なんとなく遅い」が「上限は X、実測は Y、差のうち Z はこのエンジンの待ち」に変わる。
