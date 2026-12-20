---
title: "コアのあいだで値を合わせる集団通信を nccom-test で測る"
---

# はじめに

前の章で、trn2.48xlarge の 64 個の論理コアは、互いに通信しないかぎりほぼ独立に動くことを確かめた。実際のモデルでは、そうはいかない。1 つのモデルを複数のコアに分けたら、各コアが自分の受け持ちを計算したあとで、ほかのコアの結果と足し合わせたり、分けて持っている部分を集めたりする必要がある。この、コアの集まり全体で値を合わせる操作を集団通信、英語で collective と呼ぶ。

この章では、集団通信の種類と、それが 1 チップの中のメモリの階層をチップの外へ延ばしたものであることを見る。次に、Neuron のツールに入っている nccom-test を `collectives.sh` で回し、trn2.48xlarge の上で all_reduce、all_gather、reduce_scatter、all_to_all の帯域とレイテンシーを、rank の数とメッセージの大きさを変えて測る。最後に、計算と通信を重ねる考え方と、MoE の expert を複数のコアに分ける expert parallel を、測った数字と公開文書で位置づける。読み終えると、分けた計算を合わせる部分にどれだけの時間がかかり、どの集団通信を選ぶとどれだけ違うかを、数字で見積もれるようになる。

# メモリの階層がチップの外へ 1 段延びる

この本の最初の章で見たメモリの階層は、PSUM、SBUF、HBM の 3 段だった。近いほど速くて小さく、遠いほど遅くて大きい。チップの外には、もう 1 段がある。

| 層 | 範囲 | 役割 |
|---|---|---|
| PSUM | 物理コアの中 | 行列積の部分和を積む |
| SBUF | 物理コアの中 | エンジンが直接読み書きする作業の置き場 |
| HBM | 1 チップ | そのチップの大きな置き場 |
| NeuronLink | チップとチップ | 1 つのインスタンスの中、または UltraServer の中のチップを直接つなぐ |
| EFA | インスタンスとインスタンス | インスタンスのあいだのネットワーク |

[trn2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn2-arch.html)によると、trn2.48xlarge の 16 チップは NeuronLink-v3 で 4 × 4 の 2 次元のトーラスにつながっている。2 次元のトーラスは、チップを 4 × 4 の格子に並べ、各行と各列の端どうしもつないで輪にした形である。Trn2 UltraServer では、4 台のインスタンスの同じ位置のチップどうしが、さらに NeuronLink の輪でつながる。[Trainium2 の仕様](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)では、NeuronLink-v3 の帯域は 1 チップあたり 1.28 TB/s で、HBM の 2.9 TB/s の半分弱である。インスタンスをまたぐ通信は [EFA](https://aws.amazon.com/hpc/efa/) を通る。この章で測るのは 1 台の trn2.48xlarge の中だけなので、通るのは HBM と NeuronLink までで、EFA は通らない。

集団通信で値を受け渡す単位は rank と呼ぶ。この章の測定では、1 つの論理コアが 1 つの rank になる。1 チップに論理コアが 4 個あるので、4 rank は 1 チップの中、64 rank は 16 チップの全部にまたがる。

1 チップの中で HBM との往復を減らすためにカーネル融合やタイリングを使ったのと同じ理屈で、チップのあいだでも、通信の量を減らすことと、通信を計算の裏に隠すことが時間を縮める手になる。戦い方の骨組みは、範囲が 1 段外に広がっても変わらない。

# 集団通信の種類

集団通信は、何を合わせて、結果を誰がどれだけ持つかで種類が分かれる。$r$ 個の rank がそれぞれ $S$ バイトのデータを持つとする。

| 種類 | すること | 終わったあとに各 rank が持つもの |
|---|---|---|
| all_reduce | 全 rank のデータを要素ごとに足し合わせる | 足した結果の全体、$S$ バイト |
| reduce_scatter | 全 rank のデータを足し合わせ、結果を $r$ 個に分けて配る | 足した結果の $1/r$ |
| all_gather | 各 rank が持つ別々の部分を、全員に集める | 全 rank の部分を並べた全体 |
| all_to_all | 各 rank が自分のデータを $r$ 個に分け、$j$ 番目を rank $j$ に送る | 全 rank から 1 個ずつ受け取った部分 |

all_reduce は、テンソル並列で行列積を分けたあとに部分和を足し合わせる場面で使う。all_gather は、分けて持っていた重みや活性を、次の計算のために全員が全体で持つ場面で使う。reduce_scatter は、足し合わせた結果を全員が全部持つ必要が無く、各自が自分の受け持ちの分だけ持てばよい場面で使う。4 rank なら、各 rank が持つのは全体の 4 分の 1 で済む。all_to_all は、各 rank が送る相手ごとに違うデータを持つ場面で使い、MoE でトークンをそれぞれの expert を持つ rank へ送る形がその代表である。

これとは別に、各 rank が近くの rank とだけ境界の部分を交換する halo exchange という形もある。畳み込みや空間を分ける計算で、タイルの縁の部分だけを、そのタイルと接するタイルを持つ rank と交換する。上の 4 つのような集団通信そのものではなく、2 つの rank のあいだの送受信を組み合わせて作る。必要な範囲の、必要な相手とだけやり取りするほど通信は軽い、というのが、どの形にも共通する考え方である。

# ring all_reduce は reduce_scatter と all_gather の 2 周

all_reduce の作り方の 1 つが ring である。rank を輪に並べ、各 rank は輪の上で次の位置にある rank にだけデータを送る。

![ring all_reduce を 4 rank で表した図。前半の reduce_scatter は 3 ステップで各 rank が和の 4 分の 1 を持ち、後半の all_gather は 3 ステップで各 rank が和の全体を持つ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch21-ring.png)

各 rank は自分のデータを $r$ 個の塊に分ける。前半の reduce_scatter では、各ステップで 1 個の塊を次の rank に送り、受け取った塊を自分の同じ番号の塊に足す。$r - 1$ ステップが終わると、各 rank はそれぞれ違う 1 個の塊について、全 rank の和を持つ。後半の all_gather では、その和の塊を同じ向きに回し、$r - 1$ ステップで全 rank が全部の塊の和をそろえる。

1 つの rank が送るバイト数は、前半と後半でそれぞれ $(r-1)/r \cdot S$、合わせて $2(r-1)/r \cdot S$ である。$r$ が大きくなっても $2S$ を超えないので、rank あたりの通信量はほぼ一定に保たれる。かわりにステップの数は $2(r-1)$ で、rank の数に比例して増える。1 ステップごとに固定の待ち時間があるので、小さなメッセージではステップの数が時間を決め、大きなメッセージでは通信量が時間を決める。rank の数が多いときや小さなメッセージでは、木の形や、距離を倍々に広げる recursive doubling のような別のアルゴリズムが使われる。どのアルゴリズムを使うかは通信のライブラリが決め、カーネルを書く側が決めるのは、どの rank の集まりで、どの集団通信を呼ぶかである。

# 帯域の 2 つの物差し

nccom-test は、測った時間から 2 つの帯域を出す。[nccom-test の説明](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html)のとおり、algbw はメッセージの大きさを時間で割った値で、busbw は rank の数によらずに比べられるよう、1 本の経路あたりに直した値である。all_reduce では次の式になる。

$$
\text{busbw} = \frac{2(r-1)}{r} \cdot \text{algbw}
$$

係数の $2(r-1)/r$ は、前の節の ring の 1 rank が送るバイト数そのものである。all_gather、reduce_scatter、all_to_all では、1 rank が送るのが $(r-1)/r \cdot S$ なので、係数は $(r-1)/r$ になる。この章の測定の JSON で busbw を algbw で割ると、4 rank の all_reduce で 1.5、64 rank で 1.97、ほかの 3 つで 0.75 と 0.98 になり、この係数と一致した。

busbw で比べると、集団通信の種類や rank の数が違っても、経路がどれだけ使えているかを同じ物差しで見られる。

# collectives.sh で nccom-test を回す

測定は、[collectives.sh](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/collectives.sh#L16-L25) の次の 2 重のループで回す。ループの中のコメントは、スクリプトのものをそのまま載せている。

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

外側のループが集団通信の種類、内側のループが rank の数である。`-r` が rank の数、`-d bf16` がデータの型、`-b 8 -e 512M -f 4` は、メッセージの大きさを 8 バイトから 4 倍ずつ 512 MiB まで増やす指定である。`-n 20 -w 5` は、各大きさで 5 回の空回しのあとに 20 回を測る。`--report-to-json-file` で、大きさごとの時間と algbw と busbw を JSON に残す。小さな大きさのうち rank の数で割り切れないものは nccom-test が失敗として報告するが、測りたい範囲には影響しないので、[結果をまとめるスクリプト](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/summarize.py#L22-L26)は busbw の無い行を捨てる。nccom-test は内部で neuron-bench を呼ぶので、スクリプトの先頭で Neuron のツールの置き場を `PATH` に足している。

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

nccom-test は rank の数だけ論理コアを使い、64 rank では全部を使うので、ほかのジョブが NeuronCore を使っていないときに流してほしい。ほかのジョブと重なると、大きなメッセージで neuron-bench の失敗として出ることがある。この本の測定でも、64 rank の all_reduce の 128 MiB と 512 MiB が、別の測定と重なったときに失敗し、重ならないように測り直して値を得た。

# 測った帯域とレイテンシー

trn2.48xlarge の上で、BF16 で測った結果が次の図と表である。

![nccom-test の bus bandwidth をメッセージの大きさごとに描いた図。4 rank では all_reduce と all_gather が 8 MiB 付近で約 200 GB/s の頂点を持ち 512 MiB で約 115 GB/s に下がる。64 rank では all_gather が 512 MiB で 362 GB/s、all_reduce が 320 GB/s、reduce_scatter が 271 GB/s まで伸び、all_to_all は 2 MiB から約 21 GB/s で平らになる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ch21-busbw.png)

大きさを 3 つに絞って、時間と busbw を並べる。値は「時間 µs / busbw GB/s」である。

| 集団通信 | rank | 8 KiB | 32 MiB | 512 MiB |
|---|---|---|---|---|
| all_reduce | 4 | 8 / 2 | 251 / 200 | 6,741 / 119 |
| all_reduce | 8 | 9 / 2 | 516 / 114 | 8,801 / 107 |
| all_reduce | 16 | 10 / 2 | 365 / 172 | 5,038 / 200 |
| all_reduce | 64 | 17 / 1 | 466 / 142 | 3,306 / 320 |
| all_gather | 4 | 6 / 1 | 117 / 215 | 3,639 / 111 |
| all_gather | 64 | 14 / 1 | 220 / 150 | 1,458 / 362 |
| reduce_scatter | 4 | 9 / 1 | 157 / 160 | 4,731 / 85 |
| reduce_scatter | 64 | 15 / 1 | 250 / 132 | 1,953 / 271 |
| all_to_all | 4 | 6 / 1 | 275 / 91 | 4,554 / 88 |
| all_to_all | 8 | 7 / 1 | 697 / 42 | 11,718 / 40 |
| all_to_all | 64 | 30 / 0 | 1,536 / 22 | 24,735 / 21 |

最も小さなメッセージの時間は、all_reduce で 4 rank の 7.5 µs から 64 rank の 9.9 µs、all_to_all で 5.8 µs から 30.9 µs だった。どれも 8 バイトから 128 KiB のあたりまでほとんど変わらず、この範囲の時間は運ぶバイト数ではなくレイテンシーで決まる。

この表から読み取れることを 4 つ挙げる。

1 つ目に、小さなメッセージは数 µs から数十 µs の固定の費用で決まる。decode で 1 トークンずつ進むときのように、1 回の集団通信が数 KiB しか運ばない場面では、帯域ではなくこの固定の費用を回数分払うことになる。カーネルの起動の約 16 µs と同じ大きさなので、層ごとに何回の集団通信を呼ぶかが、そのまま時間に効く。

2 つ目に、4 rank、つまり 1 チップの中では、all_reduce と all_gather の busbw は 8 MiB から 32 MiB で約 200 GB/s の頂点を持ち、512 MiB では約 115 GB/s まで下がる。大きなメッセージほど帯域が出る、とは限らない。大きな転送を 1 回にまとめるか、いくつかに分けるかは、この曲線を見て決めることになる。nccom-test に `--show-algorithm` を付けると、大きさごとにどのアルゴリズムが選ばれたかが出るので、曲線の折れ目がアルゴリズムの切り替わりと重なるかを確かめてほしい。

3 つ目に、64 rank では大きなメッセージの busbw が 1 チップより高い。all_gather は 512 MiB で 362 GB/s、all_reduce は 320 GB/s、reduce_scatter は 271 GB/s まで伸びる。16 チップの NeuronLink の経路を並べて使えるからである。一方で 8 rank の all_reduce は、512 MiB で 107 GB/s と、4 rank や 16 rank より低い。8 rank は 2 チップにまたがるので、2 チップのあいだの限られた経路が律速していると考えられるが、この測定だけでは決められない。rank の数を選べるなら、2 チップより 1 チップか 4 チップの方が、この測定ではどの集団通信も帯域が高かった。

4 つ目に、all_to_all は rank の数を増やすほど帯域が落ちる。busbw は 4 rank の 88 GB/s から、8 rank で 40 GB/s、64 rank で 21 GB/s になり、2 MiB から上では大きさを増やしても伸びない。64 rank の all_to_all は、同じ 512 MiB の all_gather の約 17 倍の時間がかかった。各 rank が 63 個の相手それぞれに違う小さな塊を送るので、1 個の塊が小さくなり、16 チップのトーラスの上で多くの経路を何回も中継することになるためと考えられる。

# 計算と通信を重ねる

素直に書くと、通信をしているあいだは計算が止まる。行列積を計算し、部分和を all_reduce で足し合わせ、終わるのを待ってから次の層の計算を始める。通信には NeuronLink の転送の時間がかかるので、これを待つのは、パイプラインの章で見た、エンジンが仕事を待って止まっている状態と同じである。

そこで、通信を進めているあいだに、その結果を使わない別の計算を進める。うまく重なれば、全体の時間は計算の時間と通信の時間の和ではなく、長い方に近づく。

$$
T \approx \max\left(T_\text{compute},\ T_\text{comm}\right)
$$

この式は、roofline の章の $T \ge \max(F/P, B/BW)$ と同じ形をしている。計算と通信が同じ DMA やメモリの帯域を一部分け合うので、実際には両方とも単独で動くときより少し遅くなる。また、通信の時間が計算の時間より長ければ、通信を隠しきることはできない。上の表の小さなメッセージのように、1 回の通信の固定の費用が大きいときは、まず通信の回数を減らすことが先になる。

通信をいつ出すかを細かく決める方法として、カーネルの中から集団通信を出す in-kernel collectives がある。PyTorch の `torch.distributed` から演算ごとに集団通信を呼ぶと、計算との重なりはコンパイラとランタイムが演算の単位で受け持つ。カーネルの中から通信を出せば、タイルの単位で、このタイルの部分和を送りながら次のタイルを計算する、という重ね方を書き手が組み立てられる。違いは、ホストが関わるかどうかではなく、重なりを制御する粒度と、それを誰が決めるかである。集団通信をする rank の集まりは replica group と呼ぶ単位で指定し、テンソル並列のグループやコンテキスト並列のグループのように、並列化の設計がグループの形を決める。in-kernel collectives の API の名前と指定の仕方は SDK のバージョンで変わるので、使うときは手元の SDK の NKI の文書で確かめてほしい。

# expert parallel と集団通信の選び方

MoE の expert を複数のコアに分ける方法を expert parallel と呼び、EP と略す。[vLLM Neuron の expert parallel の設計文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/design/parallelism/expert_parallelism.html)は、Trn2 と Trn3 を対象にしている。この文書では、EP は MoE の層のためにテンソル並列のグループを読み替えたもので、attention などの層は通常のテンソル並列のまま動く。expert は初期化のときに連続した塊で rank に割り当てられ、rank $k$ は $k$ 番目の塊の expert を持つ。トークンの受け渡しには、prefill で all-gather と reduce-scatter を、decode で all-reduce を使うと書かれている。データ並列と組み合わせるときは、EP の数をテンソル並列の数とデータ並列の数の積にそろえる。

同じ文書は、制約も挙げている。rank の総数と expert の数が EP の数で割り切れること、データ並列をまたぐ EP は全部の rank にまたがること、expert の割り当ては初期化のときに決まる静的なもので負荷に応じた並べ替えや expert の複製は無いこと、割り当ては連続した塊だけで順番に配る形などは使えないことである。

この設計を、この章の測定と並べると 1 つの見方ができる。MoE でトークンを expert へ送る素直な形は all_to_all だが、64 rank の all_to_all は busbw が約 21 GB/s で、all_gather の 362 GB/s や reduce_scatter の 271 GB/s よりずっと低かった。all-gather と reduce-scatter でトークンを受け渡す設計は、送るバイト数は all_to_all より多くなるが、trn2.48xlarge の中で帯域の出る集団通信を使う形になっている。どちらが速いかはメッセージの大きさと rank の数で決まるので、自分のモデルの大きさで collectives.sh の大きさを決めて測り、表の値で見積もるとよい。

# まとめ

集団通信は、1 チップの中の PSUM、SBUF、HBM の階層を、NeuronLink でチップの外へ延ばしたものである。trn2.48xlarge で測ると、小さなメッセージは数 µs から数十 µs の固定の費用で決まり、大きなメッセージでは 64 rank の all_gather が 362 GB/s、all_reduce が 320 GB/s の busbw を出した。all_to_all は rank を増やすと約 21 GB/s まで落ちるので、通信の回数を減らすこと、計算と重ねること、帯域の出る集団通信を選ぶことが、コアを増やしたあとの時間を決める。
