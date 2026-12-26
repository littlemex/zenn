---
title: "コアのあいだで値を合わせる集団通信の種類と ring のアルゴリズム"
---

# はじめに

学級の 4 つの班が、国語・算数・理科・社会の合計点を出した。学級全体の合計を全部の班が知りたいとき、1 人が回って集めるとその人だけが忙しい。そこで 4 つの班が輪になり、違う科目の紙を同時に次の班へ渡して足し合わせる。3 回渡すとどの班も 1 科目の合計を持ち、もう 3 回まわして写せば全部の班が 4 科目の合計を知る。

trn2.48xlarge の 64 個の論理コアは、第 58 章 で見たとおり通信しないかぎりほぼ独立に動く。しかし 1 つのモデルを複数のコアに分けたら、各コアの計算のあとでほかのコアの結果と足し合わせたり、分けて持っている部分を集めたりする必要がある。この操作を集団通信、英語で collective と呼ぶ。この章では集団通信の種類と ring のアルゴリズムを見たあと、[nccom-test](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-sys-tools/nccom-test.html) を `collectives.sh` で実際に回す。

# メモリの階層がチップの外へ 1 層延びる

ハードウェアの章で見たメモリの階層は PSUM、SBUF、HBM の 3 層で、近いほど容量は小さく帯域は広い。チップの外にも、チップどうしを直接つなぐ NeuronLink と、インスタンスどうしをつなぐ [EFA](https://aws.amazon.com/hpc/efa/) が続く。この章で測るのは 1 台の trn2.48xlarge の中だけなので、通る可能性があるのは NeuronLink までである。

| 層 | 範囲 | 役割 |
|---|---|---|
| PSUM | 物理コアの中 | 行列積の部分和を積む |
| SBUF | 物理コアの中 | エンジンの作業の置き場 |
| HBM | 1 チップ | チップの大きな置き場 |
| NeuronLink | チップ間 | 1 インスタンス内のチップを直接つなぐ |
| EFA | インスタンス間 | インスタンスのあいだのネットワーク |

trn2.48xlarge の 16 チップは、チップを格子に並べ各行・各列の端もつないだ [4 × 4 の 2 次元トーラス](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn2-arch.html)の形で NeuronLink-v3 につながり、帯域は [1 チップあたり 1.28 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。

集団通信で値を受け渡す単位を rank と呼ぶ。この章の測定では 1 つの論理コアが 1 つの rank になる。64 個の論理コアは 16 チップに載るので 1 チップに 4 rank が入り、rank を番号順に置くなら 4 rank の通信は 1 チップで済み、8 rank からは NeuronLink をまたぐ。

# 集団通信の種類

集団通信は、何を合わせ結果を誰がどれだけ持つかで種類が分かれる。$r$ 個の rank がそれぞれ $S$ バイトのデータを持つとする。

| 種類 | すること | 終わったあとに各 rank が持つもの |
|---|---|---|
| all_reduce | 全 rank のデータを要素ごとに足し合わせる | 足した結果の全体、$S$ バイト |
| reduce_scatter | 全 rank のデータを足し合わせ、結果を $r$ 個に分けて配る | 足した結果の $1/r$ |
| all_gather | 各 rank が持つ別々の部分を、全員に集める | 全 rank の部分を並べた全体、$rS$ バイト |
| all_to_all | 各 rank が自分のデータを $r$ 個に分け、$j$ 番目を rank $j$ に送る | 全 rank から 1 個ずつ受け取った部分 |

all_reduce はテンソル並列の行列積の部分和を足し合わせるときに、all_gather は分けて持っていた重みを全員が持つときに使う。all_to_all は各 rank が送る相手ごとに違うデータを持つ場面で使い、第 49 章 の MoE が代表である。この先の表では alltoall と呼ぶ。

# ring all_reduce は reduce_scatter と all_gather の 2 周

all_reduce の作り方の 1 つが ring である。rank を輪に並べ、各 rank は輪の上の次の rank にだけデータを送る。

![ring all_reduce を 4 rank で表した図。前半の reduce_scatter は 3 ステップで各 rank が和の 4 分の 1 を持ち、後半の all_gather は 3 ステップで各 rank が和の全体を持つ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/ring-allreduce-ja.png)
*図 59-1: ring all_reduce を 4 rank で表した図*

班が rank、科目が塊、紙を次の班へ渡す 1 回が 1 ステップにあたる。一般の $r$ rank でも仕組みは同じで、各 rank は自分のデータを $r$ 個の塊に分け、前半の reduce_scatter で $r-1$ ステップかけて塊ごとの和を集め、後半の all_gather で同じ $r-1$ ステップで全 rank に全部の和をそろえる。

各 rank のデータを $S$ バイトとすると 1 個の塊は $S/r$ バイトで、前半も後半も $r-1$ ステップ送るので 1 rank が送る量は合わせて $2(r-1)/r \cdot S$ になる。$r$ が大きくなっても $2S$ を超えず通信量はほぼ一定だが、ステップの数は $2(r-1)$ で rank の数に比例して増える。

1 回の開始の費用を $T_0$、1 ステップのレイテンシーを $\alpha$、1 rank が送る帯域を $B$ とすると、ring の時間は次の式で見積もれる。

$$T \approx T_0 + 2(r-1)\,\alpha + \frac{2(r-1)}{r}\cdot\frac{S}{B}$$

$S$ が小さければ第 3 項は消え、開始の費用とステップの数だけが残る。

# ワークショップ: collectives.sh で小さなメッセージのレイテンシーを読む

:::message
このワークショップは trn2.48xlarge が要る。付録 A の「trn2.48xlarge を使う章の前に」の手順で、作業用の Pod を trn2.48xlarge のノードに立て直してから流す。ほかの章は trn2.3xlarge のクラスタのままでよい。
:::

:::message alert
**目標**: ごく小さなメッセージの集団通信の時間が rank の数とともにどう増えるかを測り、種類による違いと ring のステップ数からの見積もりを比べる。
:::

:::message
**問い**: 8 バイトの all_reduce を 4 rank と 64 rank で行う。ring なら、ステップの数は何倍になるだろうか。測った時間も同じ倍率で増えるだろうか。
:::

:::details 答えの一例
ステップの数は $2(r-1)$ で 6 から 126 へ 21 倍になる。時間には開始の費用も含まれるので倍率は 21 倍より小さくなりうる。all_gather も ring なら $r-1$ ステップで同じ 21 倍になる。all_to_all は rank が増えるほど送る相手が増え時間が伸びやすいと予想できる。この予想を、各 JSON の `results` でいちばん小さい大きさの `time:avg(us)` を読んで確かめる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて端末からそのまま貼って流す。nccom-test は rank の数だけ論理コアを使い、64 rank では全部を使うので同時に流さないでほしい。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0-63; cd /w/micro-benchmarks/nki-workshop && RESULT_DIR=/r/collectives OPS='all_reduce all_gather reduce_scatter alltoall' RANKS='4 8 16 32 64' bash collectives.sh"
mkdir -p /tmp/nkiw-ch22a
kubectl exec nkiw-bench -- tar -C /r/collectives -cf - . | tar -C /tmp/nkiw-ch22a -xf -
```

```bash
python3 - <<'EOF'
import json
import glob
import os
rows = []
for path in sorted(glob.glob("/tmp/nkiw-ch22a/*.json")):
    d = json.load(open(path))
    op, r = os.path.basename(path)[:-5].rsplit("_r", 1)
    r = int(r)
    entries = [e for e in d["results"] if "size(B)" in e]
    if not entries:
        continue
    smallest = min(entries, key=lambda e: e["size(B)"])
    rows.append((op, r, smallest["size(B)"], smallest["time:avg(us)"]))
order = {"all_reduce": 0, "all_gather": 1, "alltoall": 2}
rows = [r for r in rows if r[0] in order]
rows.sort(key=lambda r: (order[r[0]], r[1]))
print(f"{'op':14} {'rank':>5} {'min_bytes':>10} {'time[us]':>9}")
for op, r, b, t in rows:
    print(f"{op:14} {r:5d} {b:10d} {t:9.1f}")
EOF
```
:::

コマンドの結果の一例を示す。`min_bytes` は測定できた最小の大きさ、`time` はそのときの `time:avg(us)` である。all_gather と alltoall はデータを rank の数に等分できる大きさでしか測れない。既定の型 bf16 は 1 要素 2 バイトなので 8 バイトは 4 要素であり、4 rank には分けられるが 8 rank には分けられず `min_bytes` は rank の数とともに大きくなる。all_reduce にはこの制限がなく、どの rank の数でも 8 バイトである。

```text
op              rank  min_bytes  time[us]
all_reduce         4          8       7.4
all_reduce         8          8       7.5
all_reduce        16          8       8.2
all_reduce        32          8       9.2
all_reduce        64          8       9.8
all_gather         4          8       5.8
all_gather         8         32       7.2
all_gather        16         32      11.4
all_gather        32        128      14.9
all_gather        64        128      21.7
alltoall           4          8       5.7
alltoall           8         32       7.2
alltoall          16         32      13.3
alltoall          32        128      19.2
alltoall          64        128      33.8
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

4 rank から 64 rank で時間の伸びがいちばん大きいのは［ア］で、約［イ］倍に増えた。all_reduce の伸びは約［ウ］倍で 3 つの中でいちばん小さい。

all_reduce が ring で動いているかを増えた時間で確かめる。ring のステップ数 $2(r-1)$ は 16→32 rank で 32 増え、32→64 rank で［エ］増えるので、ring なら後の増分は前の 2 倍になるはずである。表の増分は前が［オ］ µs、後が［カ］ µs で、ring の見積もりと［キ］。
:::

:::details 答えと解説
［ア］は alltoall、［イ］は 5.9、［ウ］は 1.3、［エ］は 64、［オ］は 1.0、［カ］は 0.6、［キ］は合わない、である。

倍率でなく増分を比べたのは、ステップ数によらず 1 回だけかかる開始の費用が時間に含まれるからである。増分なら開始の費用は引き算で消え、ステップの増えた分だけが残る。

ring の見積もりが合わない理由ははっきりしている。ring はデータを rank の数の塊に分けるが、8 バイトは 64 個には分けられない。小さなメッセージには分けずに少ない回数で足す作り方が向き、2 つずつ組にすれば 64 rank でも 6 回で和ができる。どの作り方かはこの測定だけでは分からず、分かったのは最小の大きさの場合だけである。

decode で 1 トークンずつ進むときの集団通信は数 KB から数十 KB ほどで学習や prefill よりずっと小さく、小さいほど固定のレイテンシーの占める割合が大きい。reduce_scatter も測っているが、表では残り 3 つだけを比べる。
:::

# 結果の考察

集団通信の時間は、運ぶバイト数に応じて増える部分と、呼び出すたびにかかる部分からできている。ごく小さなメッセージでは後者だけが残り、コアが増えると待ち合わせる相手が増えて長くなる。

長くなり方は集団通信の種類で大きく違った。全員が同じ合計を持てばよい all_reduce はコアを増やしてもあまり遅くならないが、全員が全員に違うデータを送る all_to_all は大きく遅くなる。データを塊に分けて輪に回す ring の見積もりは小さな all_reduce には合わず、分けるほどのデータがないときに分けて回す作り方は向かない。

したがって、小さなデータを何度も送るより、まとめて 1 回で送るほうが有利になる。まとめたメッセージはどこまで速く運べるのか。次の章で大きなメッセージの帯域を測る。
