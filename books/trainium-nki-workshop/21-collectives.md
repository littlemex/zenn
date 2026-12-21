---
title: "コアのあいだで値を合わせる集団通信を nccom-test で測る"
---

# はじめに

前の章で、trn2.48xlarge の 64 個の論理コアは、互いに通信しないかぎりほぼ独立に動くことを確かめた。実際のモデルでは、そうはいかない。1 つのモデルを複数のコアに分けたら、各コアが自分の受け持ちを計算したあとで、ほかのコアの結果と足し合わせたり、分けて持っている部分を集めたりする必要がある。この、コアの集まり全体で値を合わせる操作を集団通信、英語で collective と呼ぶ。

この章は 3 つの部分からなる。最初に、集団通信の種類と、集団通信のデータの通り道が 1 チップの中のメモリの階層の先にあることを見る。次に、Neuron のツールに入っている [nccom-test](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html) を、リポジトリの `collectives.sh` で回す。trn2.48xlarge の 1 台の上で、all_reduce、all_gather、reduce_scatter、all_to_all の 4 種類の集団通信の帯域とレイテンシーを、通信に参加するコアの数とメッセージの大きさを変えて測る。最後に、計算と通信を重ねる考え方と、MoE の expert を複数のコアに分ける expert parallel を、測った数字と公開文書で位置づける。読み終えると、trn2.48xlarge の 1 台の中について、分けた計算を合わせる部分にどれだけの時間がかかり、どの集団通信を選ぶとどれだけ違うかを、nccom-test の数字から見積もれるようになる。

# メモリの階層がチップの外へ 1 段延びる

ハードウェアの章で見たメモリの階層は、PSUM、SBUF、HBM の 3 段だった。近いほど速くて小さく、遠いほど遅くて大きい。チップの外にも、この並びの続きがある。ただし、続きにあるのはデータの置き場ではなく、ほかのチップの HBM へデータを運ぶ通り道である。チップどうしを直接つなぐ NeuronLink と、インスタンスどうしをつなぐ [EFA](https://aws.amazon.com/hpc/efa/) である。EFA は Elastic Fabric Adapter の略である。この章で測るのは 1 台の trn2.48xlarge の中だけなので、扱うのは NeuronLink までの 1 段である。

| 段 | 範囲 | 役割 |
|---|---|---|
| PSUM | 物理コアの中 | 行列積の部分和を積む |
| SBUF | 物理コアの中 | エンジンが直接読み書きする作業の置き場 |
| HBM | 1 チップ | そのチップの大きな置き場 |
| NeuronLink | チップとチップ | 1 つのインスタンスの中、または UltraServer の中のチップを直接つなぐ |
| EFA | インスタンスとインスタンス | インスタンスのあいだのネットワーク |

trn2.48xlarge の 16 チップは、NeuronLink-v3 で [4 × 4 の 2 次元のトーラス](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn2-arch.html)につながっている。2 次元のトーラスは、チップを 4 × 4 の格子に並べ、各行と各列の端どうしもつないで輪にした形である。4 台のインスタンスをまとめた Trn2 UltraServer では、4 台の同じ位置のチップどうしが、さらに NeuronLink の輪でつながる。

NeuronLink-v3 の帯域は [1 チップあたり 1.28 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。HBM の公開値の 2.9 TB/s と比べると $1.28 / 2.9 \approx 0.44$ 倍で、半分弱である。インスタンスをまたぐ通信は EFA を通る。この章の測定は 1 台の中だけなので、データが通るのは HBM と NeuronLink までで、EFA は通らない。

集団通信で値を受け渡す単位を rank と呼ぶ。この章の測定では、1 つの論理コアが 1 つの rank になる。trn2.48xlarge は 16 チップに 64 個の論理コアを持つので、1 チップの論理コアは 4 個である。nccom-test が rank を論理コアの番号の小さい順に割り当てるとすると、4 rank は 1 チップの中に収まり、8 rank は 2 チップ、64 rank は 16 チップの全部にまたがる。この章ではこれを「番号順の割り当ての前提」と呼ぶ。チップの数に触れる読み取りは、すべてこの前提に立っている。この前提では、4 rank の測定はチップをまたがないので、NeuronLink ではなく 1 チップの中の転送を測っていることになる。

1 チップの中では、HBM との往復を減らすためにカーネル融合やタイリングを使った。チップのあいだでも理屈は同じで、通信の量を減らすことと、通信を計算の裏に隠すことが時間を縮める手になる。

# 集団通信の種類

集団通信は、何を合わせて、結果を誰がどれだけ持つかで種類が分かれる。$r$ 個の rank がそれぞれ $S$ バイトのデータを持つとする。

| 種類 | すること | 終わったあとに各 rank が持つもの |
|---|---|---|
| all_reduce | 全 rank のデータを要素ごとに足し合わせる | 足した結果の全体、$S$ バイト |
| reduce_scatter | 全 rank のデータを足し合わせ、結果を $r$ 個に分けて配る | 足した結果の $1/r$ |
| all_gather | 各 rank が持つ別々の部分を、全員に集める | 全 rank の部分を並べた全体 |
| all_to_all | 各 rank が自分のデータを $r$ 個に分け、$j$ 番目を rank $j$ に送る | 全 rank から 1 個ずつ受け取った部分 |

all_reduce は、テンソル並列で使う。テンソル並列は、1 つの層の行列積を複数の rank に分けて計算する方法で、分けたあとに各 rank の部分和を足し合わせる必要がある。all_gather は、分けて持っていた重みや activation (層の出力) を、次の計算のために全員が全体で持つ場面で使う。reduce_scatter は、足し合わせた結果を全員が全部持つ必要が無く、各自が自分の受け持ちの分だけ持てばよい場面で使う。4 rank なら、各 rank が持つのは全体の 4 分の 1 で済む。all_to_all は、各 rank が送る相手ごとに違うデータを持つ場面で使う。MoE でトークンをそれぞれの expert を持つ rank へ送る形が、その代表である。

これとは別に、各 rank が近くの rank とだけ境界の部分を交換する halo exchange という形もある。畳み込みや空間を分ける計算で、タイルの縁の部分だけを、そのタイルと接するタイルを持つ rank と交換する。上の 4 つのような集団通信そのものではなく、2 つの rank のあいだの送受信を組み合わせて作る。必要な範囲の、必要な相手とだけやり取りするほど通信は軽い、というのが、どの形にも共通する考え方である。

# ring all_reduce は reduce_scatter と all_gather の 2 周

all_reduce の作り方の 1 つが ring である。rank を輪に並べ、各 rank は輪の上で次の位置にある rank にだけデータを送る。

![ring all_reduce を 4 rank で表した図。前半の reduce_scatter は 3 ステップで各 rank が和の 4 分の 1 を持ち、後半の all_gather は 3 ステップで各 rank が和の全体を持つ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch21-ring.png)

各 rank は自分のデータを、rank の数と同じ $r$ 個の塊に分ける。前半の reduce_scatter では、各ステップで 1 個の塊を次の rank に送り、受け取った塊を自分の同じ番号の塊に足す。$r - 1$ ステップが終わると、各 rank はそれぞれ違う 1 個の塊について、全 rank の和を持つ。後半の all_gather では、その和の塊を同じ向きに回す。$r - 1$ ステップで、全 rank が全部の塊の和をそろえる。

1 つの rank が送るバイト数を数える。各 rank のデータの大きさを $S$ バイトとすると、1 個の塊は $S/r$ バイトである。前半も後半も、1 ステップに 1 個の塊を $r - 1$ ステップ送るので、送るバイト数はそれぞれ $(r-1)/r \cdot S$、合わせて $2(r-1)/r \cdot S$ になる。図の 4 rank では $1.5\,S$ である。$r$ が大きくなっても $2S$ を超えないので、rank あたりの通信量はほぼ一定に保たれる。

かわりにステップの数は $2(r-1)$ で、rank の数に比例して増える。図の 4 rank では 6 ステップである。ring のステップを 1 つずつ順に進める場合は、1 ステップごとに固定のレイテンシーがかかるので、小さなメッセージではステップの数が時間を決め、大きなメッセージでは通信量が時間を決める。rank の数が多いときや小さなメッセージに向けては、木の形や、距離を倍々に広げる recursive doubling のような別のアルゴリズムもある。どのアルゴリズムを使うかは通信のライブラリが決める。カーネルを書く側が決めるのは、どの rank の集まりで、どの集団通信を呼ぶかである。

# 帯域の 2 つの物差し

nccom-test は、測った時間から [2 つの帯域](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html)を出す。1 つ目は algorithm bandwidth を略した algbw で、メッセージの大きさを時間で割った値である。2 つ目は bus bandwidth を略した busbw で、rank の数が違っても比べられるように、algbw に係数を掛けた値である。rank の数を $r$ とすると、all_reduce では次の式になる。

$$
\text{busbw} = \frac{2(r-1)}{r} \cdot \text{algbw}
$$

係数の $2(r-1)/r$ は、前の節の ring で 1 rank が送るバイト数を、各 rank のデータの大きさ $S$ で割った値である。同じ数え方を all_gather、reduce_scatter、all_to_all に当てはめると、1 rank が送るのは全体の大きさの $(r-1)/r$ 倍である。この章では、nccom-test がこの 3 つに係数 $(r-1)/r$ を使っていると仮定して読む。all_reduce の係数は 4 rank で 1.5、64 rank で約 1.97 である。この仮定では、ほかの 3 つの係数は 4 rank で 0.75、64 rank で約 0.98 である。

nccom-test の値がこの係数どおりかは、JSON に残る値で確かめられる。大きさを平均の時間で割って algbw を出し、busbw を algbw で割った値を係数と比べればよい。

busbw は、ring で送るバイト数を仮定して時間を正規化した値である。集団通信の種類や rank の数が違っても同じ物差しで比べられる。ただし、実際に ring が使われたことや、NeuronLink の 1 本のリンクを流れた帯域そのものを表す値ではない。

# collectives.sh で nccom-test を回す

測定は、`collectives.sh` の次の [2 重のループ](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/collectives.sh#L16-L25)で回す。ループの中のコメントは、スクリプトのものをそのまま載せている。

```bash
for op in $OPS; do
  for r in $RANKS; do
    echo "[INFO] $op on $r ranks"
    # Sizes go up by 4x from MIN_BYTES; a size that the rank count does not divide is reported as a failure by
    # nccom-test and skipped by summarize.py. -n 20 timed iterations after -w 5 warm-up iterations per size.
    "$NEURON_BIN/nccom-test" "$op" -r "$r" -d "${DTYPE:-bf16}" -b "${MIN_BYTES:-8}" -e "${MAX_BYTES:-512M}" -f 4 \
      -n 20 -w 5 --non-interactive --report-to-json-file "$RESULT_DIR/${op}_r$r.json" > "$RESULT_DIR/${op}_r$r.log" 2>&1 \
      || echo "[WARN] $op on $r ranks reported failures; see $RESULT_DIR/${op}_r$r.log"
  done
done
```

外側のループが集団通信の種類、内側のループが rank の数である。`-r` が rank の数、`-d bf16` がデータの型である。`-b 8 -e 512M -f 4` は、メッセージの大きさを 8 バイトから 4 倍ずつ 512 MiB まで増やす指定である。`-n 20 -w 5` は、各大きさで 5 回の warm-up (測らない空回し) のあとに 20 回を測る指定である。`--report-to-json-file` で、大きさごとの結果を JSON に残す。

rank の数で割り切れない大きさは、nccom-test が失敗として報告する。測りたい範囲には影響しないので、[結果をまとめるスクリプト](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/summarize.py#L22-L26)は busbw の無い行を捨てる。残った行から、大きさ、平均の時間、busbw を読む。nccom-test は内部で neuron-bench を呼ぶので、スクリプトの先頭で Neuron のツールの置き場を `PATH` に足している。

この本の測定は、次のコマンドでほかのケースとまとめて流した。

```bash
cd awsome-aws-neuron/micro-benchmarks/nki-workshop
./run.sh
```

集団通信だけを流すときは、次のコマンドを使う。

```bash
cd awsome-aws-neuron/micro-benchmarks/nki-workshop
./collectives.sh
```

nccom-test は rank の数だけ論理コアを使い、64 rank では全部を使うので、ほかのジョブが NeuronCore を使っていないときに流してほしい。nccom-test が失敗を報告しても、スクリプトは警告を出して次の組へ進む。

# 測った帯域とレイテンシー

trn2.48xlarge の 1 台で `run.sh` の全体を流したときの値を、次の図と表に示す。データの型は BF16 で、各大きさで 5 回の warm-up のあとに 20 回を測っている。値は 1 回の実行の中の 20 回の平均で、実行をまたいだばらつきは載せていない。数十 GB/s の差や順位の入れ替わりを仕組みの違いとして読む前に、流し直して確かめてほしい。図は、8 MiB、128 MiB、512 MiB の大きさごとに、横軸を rank の数として busbw を描いたものである。

![nccom-test の bus bandwidth を、8 MiB、128 MiB、512 MiB の 3 つの大きさごとに rank の数に対して描いた図。4 rank では all_reduce と all_gather が 128 MiB で約 190 GB/s、512 MiB で約 110 GB/s から 120 GB/s に下がる。64 rank では 512 MiB で all_gather が 363 GB/s、all_reduce が 319 GB/s、reduce_scatter が 271 GB/s まで伸び、all_to_all は rank を増やすほど下がって約 21 GB/s になる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch21-busbw.png)

表では、busbw を 8 MiB、128 MiB、512 MiB の 3 つの大きさに絞って GB/s で並べる。最後の列は、busbw が報告された大きさのうち最小のものにかかった時間である。rank の数で割り切れない大きさを捨てているので、この最小の大きさは rank の数によって違いうる。

| 集団通信 | rank | 8 MiB | 128 MiB | 512 MiB | 最小の大きさの時間 |
|---|---:|---:|---:|---:|---:|
| all_reduce | 4 | 179 | 188 | 119 | 7.5 µs |
| all_reduce | 8 | 104 | 111 | 107 | 7.6 µs |
| all_reduce | 16 | 115 | 198 | 200 | 8.2 µs |
| all_reduce | 32 | 79 | 192 | 202 | 9.2 µs |
| all_reduce | 64 | 106 | 281 | 319 | 9.8 µs |
| all_gather | 4 | 176 | 189 | 107 | 5.8 µs |
| all_gather | 8 | 110 | 130 | 121 | 7.2 µs |
| all_gather | 16 | 115 | 170 | 175 | 10.9 µs |
| all_gather | 32 | 67 | 176 | 188 | 14.1 µs |
| all_gather | 64 | 122 | 275 | 363 | 20.6 µs |
| reduce_scatter | 4 | 140 | 124 | 85 | 8.2 µs |
| reduce_scatter | 8 | 85 | 94 | 95 | 11.4 µs |
| reduce_scatter | 16 | 93 | 184 | 189 | 11.4 µs |
| reduce_scatter | 32 | 68 | 184 | 195 | 12.0 µs |
| reduce_scatter | 64 | 92 | 252 | 271 | 14.6 µs |
| all_to_all | 4 | 86 | 86 | 88 | 5.8 µs |
| all_to_all | 8 | 37 | 42 | 40 | 7.2 µs |
| all_to_all | 16 | 26 | 24 | 24 | 13.3 µs |
| all_to_all | 32 | 25 | 23 | 23 | 18.8 µs |
| all_to_all | 64 | 22 | 21 | 21 | 30.9 µs |

この表から読み取れることを 4 つ挙げる。

1 つ目に、小さなメッセージの時間は、数 µs から数十 µs の固定のレイテンシーで決まる。最小の大きさでは運ぶバイト数がごくわずかなので、最後の列の時間はほぼレイテンシーそのものである。この時間は、4 rank から 64 rank で、all_reduce が 7.5 µs から 9.8 µs、all_gather が 5.8 µs から 20.6 µs、all_to_all が 5.8 µs から 30.9 µs だった。

decode で 1 トークンずつ進むときのように、1 回の集団通信がごく小さなメッセージしか運ばない場面では、帯域は効かない。この固定のレイテンシーを、集団通信を呼ぶ回数の分だけ払うことになる。カーネルの起動の約 16 µs と同じ桁なので、層ごとに何回の集団通信を呼ぶかが、そのまま時間に効く。

all_reduce のレイテンシーは、rank の数に比例しては増えなかった。64 rank の時間は 4 rank の $9.8 / 7.5 \approx 1.3$ 倍である。一方、rank の数を $r$ とした ring のステップの数 $2(r-1)$ は、4 rank の 6 から 64 rank の 126 へ 21 倍に増える。1 ステップごとに固定のレイテンシーを順に払う ring の見積もりは、最小の大きさの all_reduce の時間には合わない。ring 以外のアルゴリズムが選ばれているのか、ステップが重なって進むのかは、この測定だけでは決められない。all_gather と all_to_all の時間は、4 rank から 64 rank で $20.6 / 5.8 \approx 3.6$ 倍、$30.9 / 5.8 \approx 5.3$ 倍に増えたが、rank の数の 16 倍よりは小さい。

2 つ目に、大きなメッセージほど busbw が高い、とは限らない。4 rank は、番号順の割り当ての前提では 1 チップの中に収まる。この 4 rank で、all_reduce と all_gather の busbw は 128 MiB で約 190 GB/s ある。512 MiB では all_reduce が 119 GB/s、all_gather が 107 GB/s まで下がる。大きな転送を 1 回にまとめるか、いくつかに分けるかは、大きさごとの busbw を手がかりに、分けて送った場合の時間を測って決めることになる。nccom-test に [`--show-algorithm`](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html) を付けると、大きさごとにどのアルゴリズムが選ばれたかが出る。busbw が下がる大きさがアルゴリズムの切り替わりと重なるかを、確かめてほしい。

3 つ目に、64 rank では大きなメッセージの busbw が 4 rank より高い。512 MiB で、all_gather は 363 GB/s、all_reduce は 319 GB/s、reduce_scatter は 271 GB/s まで伸びる。番号順の割り当ての前提では、64 rank は 16 チップにまたがり、4 rank はチップをまたがない。16 チップ分の HBM と NeuronLink の経路を並べて使えることが理由の候補である。ただし、同じ大きさでも ring の 1 個の塊 $S/r$ は 64 rank のほうが小さく、選ばれるアルゴリズムも違いうるので、この測定だけでは決められない。

ただし、rank の数を増やせば busbw がいつも上がるわけではない。8 rank の all_reduce は 512 MiB で 107 GB/s で、4 rank の 119 GB/s や 16 rank の 200 GB/s より低い。128 MiB でも、all_reduce、all_gather、reduce_scatter のどれも、8 rank の busbw が 4 rank と 16 rank の両方より低かった。8 rank は、番号順の割り当ての前提では 2 チップにまたがる。2 チップのあいだの限られた経路が上限を決めていると考えられるが、この測定だけでは決められない。また 8 MiB では、どの集団通信も 32 rank の busbw が 16 rank より低い。使う rank の数と大きさの組で測ってから決めるとよい。

4 つ目に、all_to_all の busbw は rank の数を増やすほど下がる。512 MiB の busbw は 4 rank の 88 GB/s から、8 rank で 40 GB/s、16 rank で 24 GB/s、64 rank で 21 GB/s になる。8 MiB から 512 MiB まで大きさを増やしても、ほとんど変わらない。

この差を時間に直す。busbw は係数と algbw の積で、algbw は大きさを時間で割った値なので、時間は次の式で出る。

$$
\text{時間} = \frac{\text{係数} \times \text{大きさ}}{\text{busbw}}
$$

係数と大きさが同じなら、時間は busbw に反比例する。all_to_all と all_gather の係数がどちらも $(r-1)/r$ だとすると、64 rank の 512 MiB では $363 / 21 \approx 17$ で、all_to_all は all_gather の約 17 倍の時間がかかる。同じ仮定で、8 MiB では $122 / 22 \approx 5.5$ 倍である。all_to_all では、各 rank が 63 個の相手それぞれに違う塊を送るので、16 チップのトーラスの上で中継が増えることが理由の候補である。ただし、塊が小さいことによる固定のコストでは説明できない。all_to_all の busbw は、大きさを 8 MiB から 512 MiB へ 64 倍にしても 22 GB/s から 21 GB/s のままだからである。また、番号順の割り当ての前提でチップをまたがない 4 rank でも、128 MiB の all_to_all の busbw は 86 GB/s で、all_gather の 189 GB/s の半分に届かない。原因はこの測定だけでは決められない。

# 計算と通信を重ねる

素直に書くと、通信をしているあいだは計算が止まる。行列積を計算し、部分和を all_reduce で足し合わせ、終わるのを待ってから次の層の計算を始める。通信には NeuronLink の転送の時間がかかる。これを待つのは、パイプラインの章で見た、エンジンが仕事を待って止まっている状態と同じである。

そこで、通信を進めているあいだに、その結果を使わない別の計算を進める。重ねずに順に実行したときの時間は、計算の時間と通信の時間の和である。重ねると和より短くできるが、長い方より短くはならない。この本では計算と通信を重ねたカーネルを測っていないので、次の式は実測ではなく下限である。

$$
T \ge \max\left(T_\text{compute},\ T_\text{comm}\right)
$$

この式は、roofline の章の $T \ge \max(F/P, B/BW)$ と同じ形である。roofline の式は、計算にかかる時間 $F/P$ と、データを運ぶ時間 $B/BW$ の長い方が下限になることを表していた。上の式も同じく下限であり、重ねれば届く時間の見積もりではない。計算と通信が DMA やメモリの帯域を分け合えば、両方とも単独で動くときより遅くなりうる。また、通信の時間が計算の時間より長ければ、通信を隠しきることはできない。前の節の表の小さなメッセージのように、1 回の通信の固定のレイテンシーが大きいときは、まず通信の回数を減らすことが先になる。

この本のリポジトリのカーネルは、集団通信を出していない。集団通信を演算と演算のあいだで呼ぶ形では、計算と重ねる単位は演算になる。カーネルの中から通信を出せれば、重ねる単位をタイルまで細かくできる。あるタイルの部分和を送りながら次のタイルを計算する、という重ね方を書き手が組み立てられる。NKI がカーネルの中からの集団通信を提供するか、提供する場合にどの API かは、この本では確かめていない。使うときは手元の SDK のバージョンの NKI の文書で確かめてほしい。

# expert parallel と集団通信の選び方

MoE の expert を複数のコアに分ける方法を expert parallel と呼び、EP と略す。vLLM Neuron には、[Trn2 と Trn3 を制約つきで対象にした EP の設計](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/design/parallelism/expert_parallelism.html)がある。一方、訓練の側では、TorchTitan Neuron の [EP を使う訓練のチュートリアル](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/training/torchtitan/tutorials/tutorial-expert-parallelism-training.html)が対象にしているのは Trn3 だけである。EP をどのチップで使えるかは、使うフレームワークの文書でそのつど確かめる必要がある。この本では、EP を使ったモデルを動かしてはいない。この節で読むのは、EP が使う集団通信の時間である。

この設計では、MoE の層のときだけ、テンソル並列の rank のグループを EP のグループとして読み替える。attention などの層は、通常のテンソル並列のまま動く。expert は初期化のときに連続した塊で rank に割り当てられ、rank $k$ は $k$ 番目の塊の expert を持つ。トークンの受け渡しには、入力をまとめて処理する prefill で all_gather と reduce_scatter を、1 トークンずつ進む decode で all_reduce を使う。データ並列 (同じモデルを複数並べて別々の入力を処理する並列化) と組み合わせるときは、EP の数をテンソル並列の数とデータ並列の数の積にそろえる。

この設計の制約は、次の 4 つである。

- rank の総数と expert の数は、EP の数で割り切れる必要がある。
- データ並列をまたぐ EP は、全部の rank にまたがる。
- expert の割り当ては初期化のときに決まる静的なもので、負荷に応じた並べ替えや expert の複製は無い。
- 割り当ては連続した塊だけで、順番に配る形などは使えない。

この設計を、この章の測定と並べる。MoE でトークンを expert へ送る素直な形は all_to_all である。しかし 64 rank の all_to_all の busbw は、8 MiB から 512 MiB で約 21 GB/s から 22 GB/s だった。同じ範囲の all_gather の 122 GB/s から 363 GB/s や、reduce_scatter の 92 GB/s から 271 GB/s よりずっと低い。最小の大きさの時間も、64 rank では all_reduce の 9.8 µs に対して all_to_all は 30.9 µs だった。

all_gather と reduce_scatter でトークンを受け渡す設計は、この章の測定で busbw の高かった集団通信を使う形になっている。ただし、busbw が高いことは時間が短いことを意味しない。all_gather は全 rank の部分を全員に配るので、各 rank が受け取るバイト数は、自分あての分だけを受け取る all_to_all より多い。時間は送るバイト数を busbw で割った値なので、バイト数の増え方が busbw の比 (64 rank の all_gather で約 5.5 倍から約 17 倍) を超えれば、all_to_all のほうが短くなる。EP の経路でどちらの時間が短いかは、メッセージの大きさと rank の数で決まる。自分のモデルが 1 回に送るバイト数と rank の数に合わせて、`collectives.sh` の `MIN_BYTES`、`MAX_BYTES`、`RANKS` を指定して測ってほしい。

# まとめ

集団通信は、1 チップの中の PSUM、SBUF、HBM の階層の先にある NeuronLink を通って、コアのあいだで値を合わせる操作である。trn2.48xlarge の 1 台で測ると、小さなメッセージの時間は数 µs から数十 µs の固定のレイテンシーで決まり、512 MiB のメッセージでは 64 rank の all_gather が 363 GB/s、all_reduce が 319 GB/s の busbw を出した。この測定では、all_to_all の busbw は 64 rank の 512 MiB で約 21 GB/s まで下がった。この測定の範囲では、小さなメッセージでは通信の回数を減らすことが、大きなメッセージでは送るバイト数を busbw で割った時間の短い集団通信を選ぶことが効く。計算と通信を重ねたときの時間は、長い方が下限で、この本では測っていない。
