---
title: "素朴な attention の計算と転送の量"
---

# はじめに

大人数の会議で、発言者ごとに「ほかの全員の発言をどれだけ重視するか」という得点を付ける場面を考える。得点を付けるたびにいったん共有のノートに書き出し、全員分がそろってから読み返して重みに直すなら、書く手間と読み返す手間の両方がかかる。得点の一覧は参加者の数の 2 乗で膨らむので、人数が増えるほどこの往復は重くなる。

attention の計算も、同じ形の往復を抱えている。[FlashAttention](https://arxiv.org/abs/2205.14135) が登場する前の素朴な実装は、系列の長さを $S$ として $S \times S$ のスコアの行列を作り、HBM に書いては読み直す。この章では、このスコアの行列がどこで生まれ、なぜ膨らむのかを数字で確かめ、素朴な実装が必要とする計算と転送の量を実機のカーネルの入力から確かめる。

# スコアの行列はどこで生まれるか

ヘッドの次元を $d$ とすると、1 つのヘッドの attention は次の 3 つのステップで計算する。

$$
\mathbf{S} = \frac{Q K^\top}{\sqrt{d}}, \qquad A = \operatorname{softmax}(\mathbf{S}), \qquad O = A V
$$

太字の $\mathbf{S}$ はスコアの行列で、系列の長さの $S$ とは別の記号である。$Q$ はクエリ、$K$ はキー、$V$ はバリューを、1 行に 1 トークンずつ並べた行列である。$Q$、$K$、$V$ と出力 $O$ は、どれも $S \times d$ で、大きさは $S$ に比例する。途中のスコア $\mathbf{S}$ と重み $A$ だけが $S \times S$ で、$S$ の 2 乗で膨らむ。すべてのトークンがすべてのトークンを見るので、総当たりの $S \times S$ になる。

大きさを数えると、fp32 は 1 要素が 4 バイトなので、$S = 2048$ のとき $\mathbf{S}$ は 1 つのヘッドで $2048 \times 2048 \times 4$ バイト、つまり 16 MiB である。$S = 32768$ なら $32768 \times 32768 \times 4$ バイトで 4 GiB になる。第 3 章 で見た SBUF は物理コア 1 個あたり 28 MiB なので、4 GiB はその約 150 倍にあたり、長い系列では $\mathbf{S}$ は HBM に置くしかない。しかもこれは 1 つのヘッド、1 つの系列の分で、実際にはヘッドの数とバッチの数だけ増える。

# 書き出しがなぜ無駄なのか

素朴な attention は、3 つのステップを別々に実行し、そのたびに $S \times S$ の行列を HBM に書いて読み直す。$Q K^\top$ を計算して $\mathbf{S}$ を HBM に書き、$\mathbf{S}$ を読んで softmax を取って $A$ を書き、$A$ を読んで $V$ を掛けて出力を書く。この書き方には 2 つの損がある。1 つ目は容量の損で、$S \times S$ の行列を丸ごと確保する必要がある。2 つ目は帯域の損で、書いて読み直す往復が HBM の帯域を使う。attention の中間の行列は一度使えば捨てるので、HBM に置く意味がもともとない。最終的に欲しいのは $S \times d$ の出力 $O$ だけである。素朴な実装が書いて読み直す量は $S^2$ に比例し、出力だけを書く量は $S d$ に比例するので、比は $S/d$ になり、$S = 2048$、$d = 128$ なら 16 倍である。

# ワークショップ: 計算と転送の量が S でどう増えるかを測る

:::message alert
**目標**: attention の演算の回数 $F$ と転送のバイト数 $B$ が、系列の長さ $S$ に対してどちらも増えるものの、増え方の度合いが同じではないことを実機の 2 つのケースから確かめる。
:::

:::message
**問い**: $F(S, d) = 4 S^2 d$、$B(S, d) = S^2 d / 32 + 2 S d + 4 S d$ という式を $S = 512$ と $S = 2048$ の両方に当てはめ、$S$ が 4 倍になったときに $F$ と $B$ がそれぞれ何倍になるかを比べるには、何を用意すればよいだろうか。
:::

:::details 答えの一例
$S = 512$ と $S = 2048$ の 2 つのケースを実機で動かして `correct` を確認しつつ、同じ式から $F$ と $B$ を計算する。$S$ が 4 倍になったときの $F$ の比と $B$ の比を並べれば、どちらが $S$ の 2 乗にどれだけ忠実に増えるかが分かる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-17a.jsonl` に書く。2 つ目のコマンドで、$F$ と $B$ を計算し、$S$ による増え方を比べる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-17a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-17a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r attention_s512 attention_s2048 2>/dev/null" | tee /tmp/nkiw-17a.jsonl
```

```bash
python3 - <<'EOF'
import json
d = 128
S = {"attention_s512": 512, "attention_s2048": 2048}
rows = {}
for line in open("/tmp/nkiw-17a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r
print(f"{'case':18} {'correct':>7} {'S':>5} {'F[GFLOP]':>9} {'B[MB]':>7} {'OI[FLOP/B]':>11}")
vals = {}
for case, s in S.items():
    r = rows[case]
    F = 4 * s * s * d
    B = s * s * d / 32 + s * d * 2 + s * d * 4
    vals[case] = (F, B)
    print(f"{case:18} {str(r['correct']):>7} {s:5d} {F / 1e9:9.3f} {B / 1e6:7.2f} {F / B:11.1f}")
f512, b512 = vals["attention_s512"]
f2048, b2048 = vals["attention_s2048"]
print(f"F ratio (2048/512) = {f2048 / f512:.2f}, B ratio (2048/512) = {b2048 / b512:.2f}, S ratio squared = {(2048 / 512) ** 2:.0f}")
EOF
```
:::

コマンドの結果の一例を示す。`F[GFLOP]` と `B[MB]` が演算の回数と転送のバイト数、`OI[FLOP/B]` がその比である演算強度である。最後の行は、$S$ が 4 倍になったときの $F$ と $B$ それぞれの比と、$S$ の 2 乗そのものの値を並べたものである。

```text
case               correct     S  F[GFLOP]   B[MB]  OI[FLOP/B]
attention_s512        True   512     0.134    1.44        93.1
attention_s2048       True  2048     2.147   18.35       117.0
F ratio (2048/512) = 16.00, B ratio (2048/512) = 12.73, S ratio squared = 16
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$S$ を 4 倍にすると、$F$ の比は［ア］倍になり、これは $S$ の 2 乗の［イ］倍にちょうど一致する。一方、$B$ の比は［ウ］倍で、$S$ の 2 乗の倍率よりわずかに［エ］。
:::

:::details 答えと解説
［ア］は 16.00、［イ］は 16、［ウ］は 12.73、［エ］は小さい、である。

$F$ の比がちょうど 16 倍になるのは、$F(S, d) = 4 S^2 d$ が $S$ の 2 乗だけでできていて、$S$ に比例する項を含まないからである。$B(S, d) = S^2 d / 32 + 2 S d + 4 S d$ には、クエリの読み込みと出力の書き出しという $S$ に比例する項が混じっているので、$S$ が小さいうちはこの項の比重が相対的に残り、比は $S$ の 2 乗の倍率よりわずかに小さくなる。もし素朴な実装のように $S \times S$ の行列をまるごと HBM に書いて読み直すなら、この書き出しの分だけ $B$ に $S^2$ に比例する項がもう 1 つ増え、$S$ が伸びるほど $B$ の比は $F$ の比と同じ 16 倍に近づいていく。
:::

# 結果の考察

この章の本質は、attention の演算の回数と転送のバイト数が、どちらも系列の長さを伸ばすと増えるが、増え方の中身が同じではないことである。演算の回数はクエリとキーの内積や出力の内積にかかる計算だけでできていて、系列の長さの 2 乗にそのまま比例する。転送のバイト数には、系列の長さに比例する項と、2 乗に比例する項が混じっており、系列が短いうちは比例する項の比重が残る。素朴な実装のように $S \times S$ の行列をまるごと HBM に書いて読み直すなら、この 2 乗に比例する項がさらに増え、容量の面でも帯域の面でも無駄が膨らむ。

次の章では、この無駄を避けるために $Q$、$K$、$V$ をブロックに分け、online softmax で softmax の途中の結果を更新しながら計算する仕組みを見る。
