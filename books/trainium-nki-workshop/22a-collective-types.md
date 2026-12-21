---
title: "コアのあいだで値を合わせる集団通信の種類と ring のアルゴリズム"
---

# はじめに

学級で班ごとに計算した小計を、学級全体の合計にする場面を考える。1 人が全員の小計を集めて回って足すやり方も、各班が次の班へ順に少しずつ渡してリレーで合計を作るやり方もある。どのやり方でも、最後には全員が同じ答えを持つか、断片を交換し終えるかのどちらかになる。

trn2.48xlarge の 64 個の論理コアも、第 52 章 で見たとおり、互いに通信しないかぎりほぼ独立に動く。実際のモデルでは、そうはいかない。1 つのモデルを複数のコアに分けたら、各コアが自分の受け持ちを計算したあとで、ほかのコアの結果と足し合わせたり、分けて持っている部分を集めたりする必要がある。この、コアの集まり全体で値を合わせる操作を集団通信、英語で collective と呼ぶ。

この章では、集団通信の種類と、1 つの作り方である ring のアルゴリズムを見る。そのあと、Neuron のツールに入っている [nccom-test](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html) を、リポジトリの `collectives.sh` で実際に回す。

# メモリの階層がチップの外へ 1 層延びる

ハードウェアの章で見たメモリの階層は、PSUM、SBUF、HBM の 3 層だった。近いほど速くて小さく、遠いほど遅くて大きい。チップの外にも、この並びの続きがある。ただし、続きにあるのはデータの置き場ではなく、ほかのチップの HBM へデータを運ぶ通り道である。チップどうしを直接つなぐ NeuronLink と、インスタンスどうしをつなぐ [EFA](https://aws.amazon.com/hpc/efa/) である。この章で測るのは 1 台の trn2.48xlarge の中だけなので、扱うのは NeuronLink までの 1 層である。

| 層 | 範囲 | 役割 |
|---|---|---|
| PSUM | 物理コアの中 | 行列積の部分和を積む |
| SBUF | 物理コアの中 | エンジンが直接読み書きする作業の置き場 |
| HBM | 1 チップ | そのチップの大きな置き場 |
| NeuronLink | チップとチップ | 1 つのインスタンスの中のチップを直接つなぐ |
| EFA | インスタンスとインスタンス | インスタンスのあいだのネットワーク |

trn2.48xlarge の 16 チップは、NeuronLink-v3 で [4 × 4 の 2 次元のトーラス](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn2-arch.html)につながっている。トーラスは、チップを格子に並べ、各行と各列の端どうしもつないで輪にした形である。NeuronLink-v3 の帯域は [1 チップあたり 1.28 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) で、HBM の公開値の 2.9 TB/s の約 44 % にあたる。

集団通信で値を受け渡す単位を rank と呼ぶ。この章の測定では、1 つの論理コアが 1 つの rank になる。trn2.48xlarge は 16 チップに 64 個の論理コアを持つので、1 チップの論理コアは 4 個である。nccom-test が rank を論理コアの番号の小さい順に割り当てるとすると、4 rank は 1 チップの中に収まり、8 rank は 2 チップ、64 rank は 16 チップの全部にまたがる。この章の、チップの数に触れる読み取りはすべてこの割り当てを前提にしている。

# 集団通信の種類

集団通信は、何を合わせて、結果を誰がどれだけ持つかで種類が分かれる。$r$ 個の rank がそれぞれ $S$ バイトのデータを持つとする。

| 種類 | すること | 終わったあとに各 rank が持つもの |
|---|---|---|
| all_reduce | 全 rank のデータを要素ごとに足し合わせる | 足した結果の全体、$S$ バイト |
| reduce_scatter | 全 rank のデータを足し合わせ、結果を $r$ 個に分けて配る | 足した結果の $1/r$ |
| all_gather | 各 rank が持つ別々の部分を、全員に集める | 全 rank の部分を並べた全体 |
| all_to_all | 各 rank が自分のデータを $r$ 個に分け、$j$ 番目を rank $j$ に送る | 全 rank から 1 個ずつ受け取った部分 |

all_reduce は、1 つの層の行列積を複数の rank に分けて計算し、あとで部分和を足し合わせるテンソル並列で使う。all_gather は、分けて持っていた重みや activation を、次の計算のために全員が全体で持つ場面で使う。reduce_scatter は、足し合わせた結果を各自が自分の受け持ちの分だけ持てばよい場面で使い、4 rank なら各 rank が持つのは全体の 4 分の 1 で済む。all_to_all は、各 rank が送る相手ごとに違うデータを持つ場面で使う。第 43 章 の MoE でトークンをそれぞれの expert を持つ rank へ送る形が、その代表である。

# ring all_reduce は reduce_scatter と all_gather の 2 周

all_reduce の作り方の 1 つが ring である。rank を輪に並べ、各 rank は輪の上で次の位置にある rank にだけデータを送る。

![ring all_reduce を 4 rank で表した図。前半の reduce_scatter は 3 ステップで各 rank が和の 4 分の 1 を持ち、後半の all_gather は 3 ステップで各 rank が和の全体を持つ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ring-allreduce-ja.png)
*図 53-1: ring all_reduce を 4 rank で表した図*

各 rank は自分のデータを、rank の数と同じ $r$ 個の塊に分ける。前半の reduce_scatter では、各ステップで 1 個の塊を次の rank に送り、受け取った塊を自分の同じ番号の塊に足す。$r - 1$ ステップが終わると、各 rank はそれぞれ違う 1 個の塊について、全 rank の和を持つ。後半の all_gather では、その和の塊を同じ向きに回す。$r - 1$ ステップで、全 rank が全部の塊の和をそろえる。

1 つの rank が送るバイト数を数える。各 rank のデータの大きさを $S$ バイトとすると、1 個の塊は $S/r$ バイトである。前半も後半も、1 ステップに 1 個の塊を $r - 1$ ステップ送るので、送るバイト数は合わせて $2(r-1)/r \cdot S$ になり、図の 4 rank では $1.5\,S$ である。$r$ が大きくなっても $2S$ を超えないので、rank あたりの通信量はほぼ一定に保たれる。かわりにステップの数は $2(r-1)$ で rank の数に比例して増え、図の 4 rank では 6 ステップである。1 ステップごとに固定のレイテンシーがかかるので、小さなメッセージではステップの数が時間を決め、大きなメッセージでは通信量が時間を決める。どのアルゴリズムを使うかは通信のライブラリが決め、カーネルを書く側が決めるのは、どの rank の集まりで、どの集団通信を呼ぶかである。

# 帯域の 2 つの物差し

nccom-test は、測った時間から [2 つの帯域](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html)を出す。1 つ目は algorithm bandwidth を略した algbw で、メッセージの大きさを時間で割った値である。2 つ目は bus bandwidth を略した busbw で、rank の数が違っても比べられるように、algbw に係数を掛けた値である。rank の数を $r$ とすると、all_reduce では次の式になる。

$$
\text{busbw} = \frac{2(r-1)}{r} \cdot \text{algbw}
$$

係数の $2(r-1)/r$ は、前の節の ring で 1 rank が送るバイト数を、各 rank のデータの大きさ $S$ で割った値である。同じ数え方を all_gather、reduce_scatter、all_to_all に当てはめると、1 rank が送るのは全体の大きさの $(r-1)/r$ 倍になり、nccom-test はこの 3 つに係数 $(r-1)/r$ を使っていると仮定して読む。busbw は集団通信の種類や rank の数が違っても同じ物差しで比べられるが、実際に ring が使われたことや、NeuronLink の 1 本のリンクを流れた帯域そのものを表す値ではない。

# ワークショップ: collectives.sh で小さなメッセージのレイテンシーを読む

:::message alert
**目標**: 小さなメッセージの集団通信の時間が、rank の数に比例しては増えない固定のレイテンシーで決まることを実機で確かめる。
:::

:::message
**問い**: `collectives.sh` は、集団通信の種類と rank の数の組ごとに、メッセージの大きさを変えながら nccom-test の結果を JSON に残す。小さなメッセージのレイテンシーだけを取り出すには、JSON の何を読めばよいだろうか。
:::

:::details 答えの一例
各 JSON の `summary` から、busbw が報告された大きさの中でいちばん小さいものを選び、その `avg_time_usec` を読む。運ぶバイト数がごくわずかなので、この時間はほぼ固定のレイテンシーそのものになるはずである。測る前の予想は、all_reduce は ring なら rank の数に比例して増えるはずだが、all_gather や all_to_all は rank が増えるほど送受信する相手が増えるので、それより大きく増える、というものである。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。nccom-test は rank の数だけ論理コアを使い、64 rank では全部を使うので、ほかのジョブと同時に流さないでほしい。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch22a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch22a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0-63 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && RESULT_DIR=/r OPS='all_reduce all_gather reduce_scatter all_to_all' RANKS='4 8 16 32 64' bash /w/collectives.sh"
```

```bash
python3 - <<'EOF'
import json
import glob
rows = []
for path in sorted(glob.glob("/tmp/nkiw-ch22a/*.json")):
    d = json.load(open(path))
    entries = [e for e in d["summary"] if e["busbw_gbps"] is not None]
    if not entries:
        continue
    smallest = min(entries, key=lambda e: e["bytes"])
    rows.append((d["op"], d["ranks"], smallest["bytes"], smallest["avg_time_usec"]))
order = {"all_reduce": 0, "all_gather": 1, "all_to_all": 2}
rows = [r for r in rows if r[0] in order]
rows.sort(key=lambda r: (order[r[0]], r[1]))
print(f"{'op':14} {'rank':>5} {'min_bytes':>10} {'time[us]':>9}")
for op, r, b, t in rows:
    print(f"{op:14} {r:5d} {b:10d} {t:9.1f}")
EOF
```
:::

コマンドの結果の一例を示す。`min_bytes` が busbw の報告された大きさの中で最小のもの、`time` がそのときの `avg_time_usec` である。rank の数で割り切れない大きさを nccom-test が捨てているので、`min_bytes` は rank の数によって違いうる。

```text
op             rank  min_bytes  time[us]
all_reduce        4         32       7.5
all_reduce        8         32       7.6
all_reduce       16         32       8.2
all_reduce       32         32       9.2
all_reduce       64         32       9.8
all_gather        4         32       5.8
all_gather        8         32       7.2
all_gather       16         32      10.9
all_gather       32         32      14.1
all_gather       64         32      20.6
all_to_all        4         32       5.8
all_to_all        8         32       7.2
all_to_all       16         32      13.3
all_to_all       32         32      18.8
all_to_all       64         32      30.9
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

4 rank から 64 rank で、時間の伸びがいちばん大きいのは［ア］で、約［イ］倍に増えた。all_reduce の伸びは約［ウ］倍で、3 つの中でいちばん小さい。rank の数を $r$ とした ring のステップ数 $2(r-1)$ は、4 rank の 6 から 64 rank の［エ］へと 21 倍に増えるので、この伸び方は ring のステップ数の伸び方より［オ］。
:::

:::details 答えと解説
［ア］は all_to_all、［イ］は 5.3、［ウ］は 1.3、［エ］は 126、［オ］は小さい、である。

運ぶバイト数がごくわずかなので、この時間はほぼ固定のレイテンシーそのものである。decode で 1 トークンずつ進むときのように、1 回の集団通信がごく小さなメッセージしか運ばない場面では、帯域は効かない。この固定のレイテンシーを、集団通信を呼ぶ回数の分だけ払うことになる。カーネルの起動の約 16 µs と同じ桁なので、層ごとに何回の集団通信を呼ぶかが、そのまま時間に効く。

all_reduce のレイテンシーは、rank の数に比例しては増えなかった。1 ステップごとに固定のレイテンシーを順に払う ring の見積もりは、最小の大きさの all_reduce の時間には合わない。ring 以外のアルゴリズムが選ばれているのか、ステップが重なって進むのかは、この測定だけでは決められない。all_gather と all_to_all の時間は、4 rank から 64 rank でそれぞれ約 3.6 倍、約 5.3 倍に増えたが、rank の数の 16 倍よりは小さい。
:::

# 結果の考察

この章の本質は、集団通信の時間が、運ぶバイト数で決まる部分と、呼び出すたびに固定でかかるレイテンシーの部分の 2 つでできているということである。メッセージがごく小さいときは、運ぶバイト数の影響はほとんど消え、呼び出すたびに固定でかかるレイテンシーだけで時間が決まる。このレイテンシーは、チップの数を増やすほど増えるが、チップどうしで部分ごとの値を順番に渡し合って合計を作る方式から見積もった増え方ほどには増えなかった。見積もりより小さい増え方は、合計を作る方式が見積もりどおりに動いていないか、渡し合う手順の一部が重なって進んでいることを示している。大きなメッセージを運ぶときに、この帯域がチップの数と集団通信の種類でどう変わるかを、次の章で同じ測定データの別の大きさを読んで見る。
