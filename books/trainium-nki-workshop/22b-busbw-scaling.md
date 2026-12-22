---
title: "大きなメッセージの bus bandwidth は rank の数と集団通信の種類で動く"
---

# はじめに

第 59 章 では、小さなメッセージの集団通信の時間が、rank の数が増えてもほぼ一定のレイテンシーで決まることを見た。メッセージが大きくなると、話は変わる。運ぶバイト数そのものが時間を左右するようになり、rank の数と集団通信の種類の組み合わせによって、busbw は大きく動く。

この章では、第 59 章 で回した nccom-test の同じ JSON から、8 MiB、128 MiB、512 MiB という大きなメッセージの busbw を読み、rank の数を 4 から 64 まで変えたときにどう動くかを見る。大きなメッセージでは速い集団通信を選べばよいと決めつける前に、実際の動きを数字で確かめる。

# ワークショップ: 大きなメッセージの実効帯域を rank の数で比べる

:::message
このワークショップは trn2.48xlarge が要る。付録の最初の `export INSTANCE_TYPE=trn2.48xlarge` で作ったクラスタで流す。ほかの章は trn2.3xlarge のクラスタのままでよい。
:::

:::message alert
**目標**: 大きなメッセージを運ぶときの実効帯域が、一定の値ではなく、rank の数と集団通信の種類の組み合わせで大きく動くことを実機で確かめる。
:::

:::message
**問い**: 第 59 章 の `collectives.sh` は、メッセージの大きさを 8 バイトから 512 MiB まで変えながら測る。大きなメッセージだけに絞って rank の数ごとの実効帯域を比べるには、何を実行して何を読めばよいだろうか。
:::

:::details 答えの一例
同じ `collectives.sh` をもう一度流し、出力された JSON の `summary` から 8 MiB、128 MiB、512 MiB の 3 つの大きさだけを取り出して、集団通信の種類と rank の数ごとに並べる。測る前の予想は、rank の数が増えるほど、1 つの rank が受け持つ塊は小さくなるが、同時に使えるチップ間の経路は増えるので、実効帯域がどちらに動くかは集団通信の種類によって違う、というものである。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。nccom-test は rank の数だけ論理コアを使うので、ほかのジョブと同時に流さないでほしい。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch22b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch22b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0-63 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && RESULT_DIR=/r OPS='all_reduce all_gather reduce_scatter all_to_all' RANKS='4 8 16 32 64' bash /w/collectives.sh"
```

```bash
python3 - <<'EOF'
import json
import glob
SIZES = {"8MiB": 8 * 2 ** 20, "128MiB": 128 * 2 ** 20, "512MiB": 512 * 2 ** 20}
rows = {}
for path in sorted(glob.glob("/tmp/nkiw-ch22b/*.json")):
    d = json.load(open(path))
    op, r = d["op"], d["ranks"]
    vals = {}
    for label, b in SIZES.items():
        entry = next((e for e in d["summary"] if e["bytes"] == b), None)
        vals[label] = entry["busbw_gbps"] if entry else None
    rows[(op, r)] = vals
order = {"all_reduce": 0, "all_gather": 1, "reduce_scatter": 2, "all_to_all": 3}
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
all_reduce           4    179     188     119
all_reduce           8    104     111     107
all_reduce          16    115     198     200
all_reduce          32     79     192     202
all_reduce          64    106     281     319
all_gather           4    176     189     107
all_gather           8    110     130     121
all_gather          16    115     170     175
all_gather          32     67     176     188
all_gather          64    122     275     363
reduce_scatter       4    140     124      85
reduce_scatter       8     85      94      95
reduce_scatter      16     93     184     189
reduce_scatter      32     68     184     195
reduce_scatter      64     92     252     271
all_to_all           4     86      86      88
all_to_all           8     37      42      40
all_to_all          16     26      24      24
all_to_all          32     25      23      23
all_to_all          64     22      21      21
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

4 rank の all_reduce は、128 MiB で約 188 GB/s あるが、512 MiB では約［ア］GB/s まで下がる。64 rank の all_reduce は、512 MiB で約［イ］GB/s まで伸びる。all_to_all の実効帯域は、大きさを変えてもほとんど変わらず、512 MiB で見ると 4 rank の約［ウ］GB/s から、64 rank の約［エ］GB/s まで、rank の数を増やすほど下がり続けた。
:::

:::details 答えと解説
［ア］は 119、［イ］は 319、［ウ］は 86、［エ］は 21 である。

![nccom-test の実効帯域を、8 MiB、128 MiB、512 MiB の 3 つの大きさごとに rank の数に対して描いた図。4 rank では all_reduce と all_gather が 128 MiB で約 190 GB/s、512 MiB で約 110 GB/s から 120 GB/s に下がる。64 rank では 512 MiB で all_gather が 363 GB/s、all_reduce が 319 GB/s、reduce_scatter が 271 GB/s まで伸び、all_to_all は rank を増やすほど下がって約 21 GB/s になる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/busbw-ranks-ja.png)
*図 60-1: nccom-test の実効帯域を rank の数に対して描いた図*

4 rank は、第 59 章 の割り当てで 1 チップの中に収まる。この 4 rank では、all_reduce も all_gather も、128 MiB より 512 MiB のほうが実効帯域は低い。大きな転送を 1 回にまとめるか、いくつかに分けて送るかは、この実効帯域を手がかりに、分けて送った場合の時間を測って決めることになる。

64 rank では、大きなメッセージの実効帯域が 4 rank より高い。第 59 章 の割り当てでは、64 rank は 16 個のチップにまたがり、4 rank はチップをまたがない。16 個ぶんのチップ間の経路を並べて使えることが理由の候補だが、ring のように塊を順番に渡す方式では、rank の数が増えると 1 回に渡す塊も小さくなるので、選ばれる方式自体が違う可能性もあり、この測定だけでは決められない。rank の数を増やせば実効帯域がいつも上がるわけでもない。8 rank の all_reduce は、512 MiB で 4 rank や 16 rank よりも低い値になった。

all_to_all は、相手ごとに違う内容を送る集団通信で、どの大きさでもほかの 3 つより実効帯域が低く、rank の数を増やすほどさらに下がり続けた。相手の数が増えるほど、1 つの相手に送る塊は小さくなり、16 個のチップをまたいで中継する経路も増える。これが、大きさを変えてもほとんど実効帯域が動かない理由の候補である。ただし、原因をこの測定だけで決めることはできない。
:::

# 結果の考察

この章の本質は、大きなメッセージを運ぶときの実効帯域が、一定の値ではなく、チップの数と集団通信の種類の組み合わせによって大きく変わるということである。同じチップの中に収まるごく少ない数のチップでは、メッセージをさらに大きくしても実効帯域がかえって下がることがあり、逆にチップをまたぐ経路を多く使えるようになると実効帯域が上がることもある。一方で、相手ごとに違う内容を送る集団通信は、チップの数を増やすほど実効帯域が下がり続けた。大きなメッセージを運ぶ時間を見積もるには、運ぶバイト数だけでなく、チップの数と集団通信の種類の組み合わせで実効帯域がどう動くかを合わせて見る必要がある。次の章では、この通信にかかる時間を計算と重ねて隠す考え方と、それが複数のチップに仕事を分ける設計にどう関わるかを見る。
