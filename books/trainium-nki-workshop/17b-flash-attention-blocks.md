---
title: "ブロックと online softmax で attention を計算する"
---

# はじめに

第 45 章 で、素朴な attention が $S \times S$ のスコアの行列を HBM に書いて読み直すことを見た。[FlashAttention](https://arxiv.org/abs/2205.14135) は、この行列を一度も作らず、クエリ、キー、バリューを小さなブロックに分けて、中間の結果をオンチップの SBUF と PSUM の上だけに置いて計算する。鍵になるのが online softmax で、キーのブロックを 1 つ見るたびに softmax の途中の結果を更新していく計算の仕方である。これは近似ではなく、最後まで見終えたときの答えは素朴な attention と丸めの誤差を除いて一致する。この章では、この仕組みを式で確かめ、実際のカーネルがスループットと帯域の上限から出した時間の下限とどれだけ離れているかを実機で確かめる。

# ブロックに分けて online softmax で更新する

FlashAttention は $Q$、$K$、$V$ をブロックに分ける。クエリのブロックを 1 つ固定し、キーとバリューのブロックを順に持ってきて、その分の attention を SBUF の上で済ませる。すべてのキーとバリューのブロックを見終わったら、そのクエリのブロックの出力ができあがり、HBM に書く。

![左は S × S のスコアの格子で、クエリのブロック 1 行のうち処理済みのブロックと処理中のブロックだけが色を持ち、残りは一度も作られない。右は、クエリのブロックごとに SBUF に持ち続ける 3 つの値、これまでの最大値 m、指数の和 l、正規化前の出力 o](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/flash-tiles-ja.png)
*図 46-1: クエリのブロック 1 つぶんの計算と、SBUF に持ち続ける 3 つの値*

図の左の格子が、本来の $S \times S$ のスコアの行列である。素朴な実装はこれを全部作るが、FlashAttention が触るのは、強調したブロックだけである。処理中のブロックのスコアは PSUM に出て、指数を取った重みが SBUF に置かれ、どちらも使ったらすぐ捨てられる。格子の残りの部分が、行列としてまとめて置かれることは一度もない。

ただし、ブロックに分けると 1 つの難所にぶつかる。長さ $n$ の行 $x$ の softmax は次のように計算する。

$$
m = \max_i x_i, \qquad \ell = \sum_i e^{x_i - m}, \qquad \operatorname{softmax}(x)_i = \frac{e^{x_i - m}}{\ell}
$$

最大値 $m$ を引くのは、指数関数の値が浮動小数点の表現範囲を超えるのを防ぐためである。問題は、最大値 $m$ も指数の和 $\ell$ も行のすべての要素を見ないと決まらないことである。1 つのブロックを処理した時点では、まだ見ていないブロックに、もっと大きな値があるかもしれない。行の一部だけを見て計算し、後から来るブロックで訂正する仕組みが要る。

online softmax は、これまで見た範囲の最大値 $m$ と指数の和 $\ell$、そして正規化する前の出力 $o$ を持ち歩き、新しいブロックを見るたびに更新する。新しいブロックの $j$ 番目のキーに対するスコアを $s_j$、対応するバリューの行を $v_j$ とする。$s_j$ は $1/\sqrt{d}$ を掛けた後のスコアである。1 つのブロックでの更新は次のとおりである。

$$
m' = \max\left(m,\ \max_j s_j\right), \qquad \alpha = e^{m - m'}
$$

$$
\ell' = \alpha\,\ell + \sum_j e^{s_j - m'}, \qquad o' = \alpha\,o + \sum_j e^{s_j - m'}\, v_j
$$

すべてのブロックを見終わったら、$o / \ell$ が出力になる。この更新が正しい理由は次のとおりである。それまでに積んだ項はどれも $e^{x - m}$ の形をしている。基準にする最大値が $m$ から $m'$ に変わったとき、これに $\alpha = e^{m - m'}$ を掛けると $e^{x - m} \cdot e^{m - m'} = e^{x - m'}$ となり、新しい最大値 $m'$ を基準にした形にそろう。$m' \ge m$ なので $\alpha$ は 1 以下で、過去の項を割り引く倍率になる。過去の項をすべて同じ倍率で割り引けば、最初から $m'$ で計算したのと数学的に同じになる。したがって FlashAttention は近似ではなく、丸めの誤差を除けば素朴な実装と同じ答えを出す。行ごとに追加で持ち歩くのは $m$ と $\ell$ という 2 つの小さな値だけである。

このループの順番は、クエリのブロックを外側に置き、正規化を最後に 1 回だけ行う [FlashAttention-2](https://arxiv.org/abs/2307.08691) の書き方である。最初の FlashAttention は、キーとバリューを外側、クエリを内側に置き、毎回正規化し直す書き方だった。causal mask がある場合は対角より右のブロックを飛ばせるが、この章のカーネルはマスクを実装しておらず、すべてのブロックを計算する。

FlashAttention が何を減らし、何を減らさないかを整理する。

| 観点 | 素朴な attention | FlashAttention |
|---|---|---|
| 作る中間の行列 | $S \times S$ のスコアと重み | ブロック同士の部分のスコアだけで、使ったら捨てる |
| 追加のメモリ | $S^2$ に比例 | $S$ に比例する、行ごとの $m$ と $\ell$ の分 |
| $S \times S$ の HBM への書き出し | あり | 一度もない |
| 演算の回数 | $S^2 d$ に比例 | $S^2 d$ に比例し、割り引きの分だけわずかに増える |

誤解しやすいのは、FlashAttention が演算の回数を減らしていないことである。$Q K^\top$ も $A V$ も、相変わらず $S^2$ に比例する回数だけ行う。減らすのは演算ではなく、$S \times S$ を HBM に置くことで生じる往復である。最初の FlashAttention を A100 で測った GPT-2 medium では、系列の長さ 1024、ヘッドの次元 64 の条件で、attention の [HBM の読み書きが 40.3 GB から 4.4 GB に減った](https://arxiv.org/abs/2205.14135)。Trainium での削減の割合は実装と形によって変わる。

# ワークショップ: 系列の長さを変えて測る

:::message alert
**目標**: online softmax のカーネルの実測が、演算とメモリの転送だけから出した時間の下限より、系列の長さが違っても一貫して離れていることを実機で確かめる。
:::

:::message
**問い**: 下限の式 $T \ge \max(F/P,\ B/BW)$ を、このカーネルの $S$ と $d$ の式に当てはめて $S = 512$ と $S = 2048$ のそれぞれで計算し、実測と比べるには何を用意すればよいだろうか。
:::

:::details 答えの一例
$Q K^\top$ と $A V$ を合わせた演算の回数は $F(S, d) = 4 S^2 d$ である。転送は、クエリのブロックごとにキーとバリューを読み直す分が $S^2 d / 32$ バイト、クエリの読み込みが $2 S d$ バイト、出力の書き出しが $4 S d$ バイトで、合わせて $B(S, d) = S^2 d / 32 + 2 S d + 4 S d$ バイトになる。これに $P = 72$ TFLOPS、$BW = 407$ GB/s を当てて下限を出し、$S = 512$ と $S = 2048$ の両方で実測と比べれば、系列の長さによらず同じ開き方をするかどうかが分かる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-17b.jsonl` に書く。2 つ目のコマンドで、その JSON から下限を計算し、実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-17b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-17b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r attention_s512 attention_s2048 2>/dev/null" | tee /tmp/nkiw-17b.jsonl
```

```bash
python3 - <<'EOF'
import json
P, BW, d = 72e12, 407e9, 128
S = {"attention_s512": 512, "attention_s2048": 2048}
print(f"P = {P / 1e12:.0f} TFLOPS, BW = {BW / 1e9:.0f} GB/s, d = {d}")
print(f"{'case':18} {'correct':>7} {'S':>5} {'F[GFLOP]':>9} {'B[MB]':>7} {'F/P[us]':>8} {'B/BW[us]':>9} {'bound[us]':>10} {'bound by':>9} {'measured[us]':>13} {'measured/bound':>15}")
for line in open("/tmp/nkiw-17b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    s = S[r["case"]]
    F = 4 * s * s * d
    B = s * s * d / 32 + s * d * 2 + s * d * 4
    tf, tb = F / P * 1e6, B / BW * 1e6
    bound = max(tf, tb)
    t = r["device_us_mean"]
    side = "compute" if tf >= tb else "memory"
    print(f"{r['case']:18} {str(r['correct']):>7} {s:5d} {F / 1e9:9.3f} {B / 1e6:7.2f} {tf:8.2f} {tb:9.2f} {bound:10.2f} {side:>9} {t:13.1f} {t / bound:15.2f}")
EOF
```
:::

コマンドの結果の一例を示す。1 行目は計算に使った値で、その下が 1 ケース 1 行の表である。`correct` が `True` なのは、デバイスの結果が NumPy で計算した素朴な attention の答えと許容の誤差の範囲で一致したことを表す。`F[GFLOP]` と `B[MB]` が演算の回数と転送のバイト数、`F/P` と `B/BW` が下限の 2 つの項で、大きい方が `bound`、どちらの項で決まったかが `bound by` である。`measured` はデバイスの時計で 20 回測った平均で、最後の列は実測が下限の何倍かを表す。

```text
P = 72 TFLOPS, BW = 407 GB/s, d = 128
case               correct     S  F[GFLOP]   B[MB]  F/P[us]  B/BW[us]  bound[us]  bound by  measured[us]  measured/bound
attention_s512        True   512     0.134    1.44     1.86      3.54       3.54    memory          31.4            8.86
attention_s2048       True  2048     2.147   18.35    29.83     45.09      45.09    memory         235.2            5.22
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$S = 512$ でも $S = 2048$ でも、下限を決めるのは［ア］の項である。実測は下限の、$S = 512$ で約［イ］倍、$S = 2048$ で約［ウ］倍である。系列が長くなると、下限との開きは［エ］。
:::

:::details 答えと解説
［ア］は転送の項 $B/BW$、［イ］は 8.86、［ウ］は 5.22、［エ］は縮む、である。

$S = 512$ も $S = 2048$ も `bound by` が `memory` なので、このカーネルは両方の系列の長さで転送が下限を決める側にある。実測が下限から離れる倍率は $S = 512$ の 8.86 倍から $S = 2048$ の 5.22 倍へ縮んでおり、系列が長くなるほど、転送や演算に重なる固定の費用の比重が相対的に下がることと向きが合う。それでも 5 倍を超える開きが残るので、演算とメモリの転送の量だけでは説明がつかない。
:::

# 結果の考察

この章の本質は、スコアの行列を一度も HBM に作らず、ブロックごとに softmax を更新しながら attention を計算しても、実測の時間が計算とメモリの転送それぞれから出した下限には届かないことである。下限は、クエリとキーの内積や出力の内積にかかる計算の量と、クエリ・キー・バリューを読み書きする量のうち多い方で決まる。ワークショップでは、系列の長さを変えた 2 つのケースで、実測がどちらもこの下限から遠いことを確かめた。系列が長くなると下限からの離れ方は縮むが、それでもなお計算とメモリを運ぶ量だけでは説明がつかない開きが残る。

次の章では、このカーネルが 1 ステップで出す命令のうち前半を 1 つずつ読み、どの命令がどのエンジンで動き、互いにどう依存しているかを確かめる。
