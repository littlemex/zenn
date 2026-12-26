---
title: "大きなメッセージの bus bandwidth は rank の数と集団通信の種類で動く"
---

# はじめに

引っ越しを思い浮かべてほしい。荷物が 1 個だけなら、かかる時間のほとんどは出発の準備である。家 1 軒ぶんなら、道が 1 時間に何台のトラックを通せるかで時間が決まる。参加する家が増えたらどうなるだろうか。使える道が増えて速くなることもあれば、全員が互いに違う荷物を送り合い、同じ道が混んで遅くなることもある。

集団通信も同じである。家が rank、荷物がメッセージ、道がチップの中やチップの間の経路にあたる。第 59 章 で見た小さなメッセージでは準備の時間が目立ったが、大きなメッセージでは 1 秒に運べるバイト数が時間を決める。この帯域を、種類の違う集団通信でも比べやすいようにそろえた値が bus bandwidth で、以下では busbw と書く。

この章では、第 59 章 で回した nccom-test の同じ JSON から、8 MiB、128 MiB、512 MiB という大きなメッセージの busbw を、rank の数を 4 から 64 まで変えて比べる。道が増える効果と混む効果のどちらが表に出るかを、予想してから実機で確かめる。

# ワークショップ: 大きなメッセージの実効帯域を rank の数で比べる

:::message
このワークショップは trn2.48xlarge が要る。付録 A の「trn2.48xlarge を使う章の前に」の手順で、作業用の Pod を trn2.48xlarge のノードに立て直してから流す。ほかの章は trn2.3xlarge のクラスタのままでよい。
:::

:::message alert
**目標**: 大きなメッセージを運ぶときの実効帯域が、一定の値ではなく、rank の数と集団通信の種類の組み合わせで大きく動くことを実機で確かめる。
:::

:::message
**問い**: 4 rank は 1 チップに収まり、64 rank は 16 チップにまたがる。512 MiB の all_reduce と all_to_all で、rank の数を 4 から 64 に増やすと、busbw はそれぞれ上がるだろうか、下がるだろうか。理由も付けて予想しよう。また、4 rank の all_reduce で大きさを 128 MiB から 512 MiB へ 4 倍にすると、時間は何倍になるだろうか。
:::

:::details 答えの一例
all_reduce は、使えるチップ間の経路が増えるので上がると予想する。all_to_all は、遠いチップへの塊が途中のチップを経由して経路が混むので下がると予想する。時間は、busbw が一定なら大きさに比例して 4 倍になる。4 倍からずれたら、busbw が一定という仮定が外れたことになる。確かめるには、同じ `collectives.sh` の JSON から 8 MiB、128 MiB、512 MiB の busbw を取り出し、種類と rank の数ごとに並べる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。nccom-test は rank の数だけ論理コアを使うので、ほかのジョブと同時に流さないでほしい。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0-63; cd /w/micro-benchmarks/nki-workshop && RESULT_DIR=/r/collectives OPS='all_reduce all_gather reduce_scatter alltoall' RANKS='4 8 16 32 64' bash collectives.sh"
mkdir -p /tmp/nkiw-ch22b
kubectl exec nkiw-bench -- tar -C /r/collectives -cf - . | tar -C /tmp/nkiw-ch22b -xf -
```

```bash
python3 - <<'EOF'
import json
import glob
import os
SIZES = {"8MiB": 8 * 2 ** 20, "128MiB": 128 * 2 ** 20, "512MiB": 512 * 2 ** 20}
rows = {}
for path in sorted(glob.glob("/tmp/nkiw-ch22b/*.json")):
    d = json.load(open(path))
    op, r = os.path.basename(path)[:-5].rsplit("_r", 1)
    r = int(r)
    entries = [e for e in d["results"] if "size(B)" in e]
    vals = {}
    for label, b in SIZES.items():
        entry = next((e for e in entries if e["size(B)"] == b), None)
        vals[label] = entry["busbw(GB/s)"] if entry else None
    rows[(op, r)] = vals
order = {"all_reduce": 0, "all_gather": 1, "reduce_scatter": 2, "alltoall": 3}
keys = sorted(rows.keys(), key=lambda k: (order[k[0]], k[1]))
print(f"{'op':16} {'rank':>5} {'8MiB':>6} {'128MiB':>7} {'512MiB':>7}")
for op, r in keys:
    v = rows[(op, r)]
    print(f"{op:16} {r:5d} {v['8MiB']:6.0f} {v['128MiB']:7.0f} {v['512MiB']:7.0f}")
EOF
```
:::

コマンドの結果の一例を示す。`8MiB`、`128MiB`、`512MiB` の列が、それぞれの大きさでの実効帯域である。データの型は BF16 で、各大きさで 5 回の warm-up のあとに 20 回を測った平均である。

```text
op                rank   8MiB  128MiB  512MiB
all_reduce           4    178     184     119
all_reduce           8    104     110     106
all_reduce          16    115     198     199
all_reduce          32     78     195     201
all_reduce          64    106     278     321
all_gather           4    175     181     103
all_gather           8    109     129     121
all_gather          16    115     170     175
all_gather          32     67     176     188
all_gather          64    121     274     364
reduce_scatter       4    139     118      85
reduce_scatter       8     85      94      95
reduce_scatter      16     93     184     189
reduce_scatter      32     68     189     195
reduce_scatter      64     92     249     272
alltoall             4     87      85      87
alltoall             8     37      42      40
alltoall            16     26      24      24
alltoall            32     25      23      23
alltoall            64     22      21      21
```

busbw は、集団通信の種類ごとに運ぶ量が違うことをならした実効帯域で、メッセージの大きさを $S$、時間を $T$、rank の数を $n$ とすると次の式になる。

$$\text{busbw} = c \cdot \frac{S}{T}, \qquad T = \frac{c \cdot S}{\text{busbw}}$$

係数 $c$ は、all_reduce が $2(n-1)/n$、ほかの 3 つが $(n-1)/n$ である。4 rank の 512 MiB で実際に JSON の `algbw(GB/s)` と `busbw(GB/s)` の比を取ると、all_reduce は 1.5、ほかの 3 つは 0.75 になり、この式のとおりである。all_reduce の係数が 2 倍なのは、足し合わせる動きと結果を配る動きの両方を含むからで、busbw と大きさが同じでも、all_reduce はほかの 3 つの 2 倍の時間がかかる。

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

4 rank の all_reduce は、128 MiB で約 184 GB/s あるが、512 MiB では約［ア］GB/s まで下がる。64 rank の all_reduce は、512 MiB で約［イ］GB/s まで伸びる。表で alltoall と書かれた all_to_all は、512 MiB で見ると、4 rank の約［ウ］GB/s から 64 rank の約［エ］GB/s まで下がる。4 rank の all_reduce で 512 MiB を 1 回で運ぶ時間は、busbw の式から約［オ］ms である。128 MiB ずつ 4 回に分け、1 回ごとの時間が表の測定と同じだと仮定すると、合計は約［カ］ms と予想できる。
:::

:::details 答えと解説
rank は集団通信に参加する 1 人ぶんの単位で、ここでは論理コア 1 個にあたる。1 チップに 4 rank が載るので、4、8、16、32、64 rank はそれぞれ 1、2、4、8、16 チップにあたり、8 rank がチップをまたぐ最初の行である。

［ア］は 119、［イ］は 321、［ウ］は 87、［エ］は 21、［オ］は 6.8、［カ］は 4.4 である。4 rank の all_reduce の係数は 1.5 なので、［オ］は 1.5 × 536.9 MB ÷ 119 GB/s、［カ］は 1.5 × 134.2 MB ÷ 184 GB/s × 4 で求まる。

![nccom-test の実効帯域を、8 MiB、128 MiB、512 MiB の 3 つの大きさごとに rank の数に対して描いた図。4 rank では all_reduce と all_gather が 128 MiB で約 180 GB/s、512 MiB で約 100 GB/s から 120 GB/s に下がる。64 rank では 512 MiB で all_gather が 364 GB/s、all_reduce が 321 GB/s、reduce_scatter が 272 GB/s まで伸び、all_to_all は rank を増やすほど下がって約 21 GB/s になる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/busbw-ranks-ja.png)
*図 60-1: nccom-test の実効帯域を rank の数に対して描いた図*

4 rank は 1 チップの中に収まる。この 4 rank では、all_reduce も all_gather も、128 MiB より 512 MiB のほうが busbw は低い。4 rank の all_reduce では、512 MiB を 1 回で運ぶ時間は約 6.8 ms で、128 MiB を 4 回に分け 1 回ごとの時間が変わらないと仮定すると合計は約 4.4 ms になり、分けたほうが速い可能性がある。ただしこれは仮定に基づく予想なので、実際に分けて測って確かめる必要がある。64 rank では 512 MiB のほうが busbw が高いので、同じ理由で分ける利点は見えない。

all_to_all を除く 3 つでは、128 MiB と 512 MiB の busbw は 64 rank のほうが 4 rank より高い。ところが 8 MiB では逆に、4 rank のほうが高い。rank の数が増えると、やり取りの回数や待ち合わせにかかる時間が増えやすく、8 MiB ではその時間がまだ無視できないことが理由の候補である。16 個ぶんのチップ間の経路を並べて使えることが、大きなメッセージで 64 rank のほうが高くなる理由の候補だが、rank の数や大きさによって通信の手順そのものが切り替わっている可能性もあり、この測定だけでは決められない。

all_to_all は、相手ごとに違う内容を送る集団通信である。8 rank 以上では、どの大きさでもほかの 3 つより busbw が低い。4 rank の 512 MiB だけは、reduce_scatter の 85 GB/s とほぼ並ぶ 87 GB/s だった。all_to_all の動きは 2 つに分けて考える。大きさを変えても busbw がほとんど変わらないのは、時間がバイト数にほぼ比例しているということで、8 MiB ですでに固定の時間が目立たなくなっていると読める。rank の数を増やすと下がる理由の候補は、直接つながっていないチップへの塊が途中のチップを経由し、同じ経路を何度も使うことである。どちらの経路が混んでいるかは、この測定だけでは決められない。
:::

# 結果の考察

この章の本質は、busbw はハードウェアに 1 つだけ決まった定数ではなく、メッセージの大きさ、rank の数、集団通信の種類の組み合わせで決まる測定値だということである。

rank を増やすと、使える経路は増えるが、やり取りの手間と経路の混雑も増える。all_reduce のような集団通信では、メッセージが十分に大きいとき、rank の多いほうが高い busbw を出した。一方、相手ごとに違う内容を送る all_to_all では、rank を増やすほど busbw が下がった。また、1 チップに収まる場合でも、メッセージを大きくしすぎると busbw が下がることがあった。大きいほど効率がよいとは限らない。

したがって、通信の時間を見積もるときは、カタログの帯域や別の条件で測った値を使い回さず、自分が使う組み合わせに近い条件で測った busbw を式に入れる。そうして求めた時間が計算の時間に比べて無視できないなら、次に考えるのは通信を隠すことである。次の章では、通信を計算と重ねて進める考え方と、それが複数のチップに仕事を分ける設計にどう関わるかを見る。
