---
title: "grid と program_id で論理コアの中の 2 個の物理コアに仕事を分ける"
---

# はじめに

2 人で使う作業台があるとする。仕事を半分ずつ渡せば 2 人は同時に別々の仕事を進められるが、分け方を伝えずに始めさせると、2 人は同じ仕事を同時に最初から最後までしてしまい少しも早く終わらない。うまく分けても、材料を運び込む通路が 1 本しかなければ、2 人が同時に材料を取りに行ったときに混み合い、ちょうど半分の時間では終わらない。

trn2.48xlarge の論理コアも同じ形をしている。2 人が 2 個の物理コア、分け方が NKI の grid と `program_id`、通路が HBM からデータを読む経路にあたる。この章では、仕事を 2 個の物理コアに分ける書き方を学び、何倍速くなるかを式で予想して実機で確かめる。

# 物理コアと論理コア

物理コアはチップに載っている NeuronCore そのもので、論理コアは、いくつかの物理コアをまとめて 1 つのコアとして見せた単位である。[Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) の 1 チップには NeuronCore-v3 が 8 個あり、trn2.48xlarge には 16 チップあるので、物理コアは $8 \times 16 = 128$ 個である。[Logical NeuronCore configuration](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-features/logical-neuroncore-config.html) を略した LNC は、いくつの物理コアを 1 つの論理コアとして見せるかを決める設定である。Trainium2 の既定は LNC=2 で、trn2.48xlarge では $128 \div 2 = 64$ 個の論理コアが見える。この本の `workshop.py` も LNC=2 を前提に動く。

# grid と program_id で仕事を分ける

grid は、カーネルを起動するときに付ける、program の数の指定である。NKI のカーネルは、grid を付けて起動すると、同じコードが grid の数だけの program として動く。それぞれの program は `nl.program_id(0)` で自分の番号を、`nl.num_programs(0)` で program の総数を知り、それを使って自分の受け持ちを決める。引数の 0 は program が並ぶ次元のうち最初の次元を指し、この章の grid はどれも 1 次元である。LNC=2 では、grid が 2 なら 2 つの program が 2 個の物理コアに 1 つずつ載る。

[行列積を 128 × 512 のタイルに分けるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L31)では、`G` と `p` を決める 2 行と、列のタイルを回すループの 1 行が仕事の分け方を決めている。

```python
    G = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    for ni in range(p, N // 512, G):
```

`nl.program_ndim()` は program が並ぶ次元の数である。これが 0 になる環境でも動くように、そのときは $G = 1$、$p = 0$ とする保険を入れてある。grid を付けない起動がいつも 0 になるわけではない。LNC=2 では、次の節で見るように、grid を付けなくても program は 2 つになり、この保険は使われない。

出力の 512 列のタイルの番号 `ni` を $p$ から始めて $G$ ずつ進める。$N = 2048$ なら列のタイルは 4 個で、受け持ちは次のようになる。

| 起動 | program 0 | program 1 |
|---|---|---|
| grid 1 | 0, 1, 2, 3 | なし |
| grid 2 | 0, 2 | 1, 3 |

出力の `nl.shared_hbm` の配列は 2 つの program が共有するので、互いに自分の列だけを書けば結果は 1 つの行列にそろう。

# grid を付けないと 2 つの program になる

この本の環境では、grid を付けないカーネルは 2 つの program として 2 個の物理コアに 1 つずつ載って動く。コンパイル途中のトレースで `nl.num_programs(0)` を書き出すと、grid を付けない起動では 2 になった。grid を 1 にすると program は 1 つになり、物理コア 1 個だけが動く。

ここから 2 つのことが言える。1 つは、`program_id` で仕事を分けるカーネルは grid を付けなくても自動的に 2 個の物理コアに分かれることである。もう 1 つは、`program_id` を見ないカーネルは、grid を付けないと 2 個の物理コアが同じ仕事を合わせて 2 回することである。結果は正しいが、2 個の物理コアが同じメモリを同時に読み書きするので、測った時間は物理コア 1 個だけで動かした時間より長くなりうる。

物理コア 1 個の時間を測るために、この本の [`workshop.py` のケースを登録する関数](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L50-L52)は既定の `grid=1` で測り、`grid=None` のケースだけ grid を付けない起動になる。前の章までの数字は、この既定のおかげでどれも物理コア 1 個の時間になっている。

# ワークショップ: grid 1、grid 2、grid なしで同じカーネルを測る

:::message alert
**目標**: 行列積と読み込みのカーネルを 2 個の物理コアに分けると、物理コア 1 個のときの何倍速くなるかを式で予想し、実機で確かめる。
:::

:::message
**問い**: `matmul_tiled_2048x2048x2048` は 2048 × 2048 どうしの行列積、`stream_256m` は HBM から 256 MiB を読むだけのカーネルで、どちらも `program_id` で仕事を分ける。grid 1 の時間が分かっているとき、grid 2 の時間はいくらになると予想できるか。grid なしの時間は grid 1 と grid 2 のどちらに近いだろうか。
:::

:::details 答えの一例
grid 1 の時間を $T_1$、起動の固定費を $F$ とする。固定費は分けても減らず、残りがちょうど半分になるなら、grid 2 の時間は次の式になる。

$$
T_2 = F + \frac{T_1 - F}{2}
$$

測った $T_2$ がこの予想より長ければ、差は 2 つの program が重複してした仕事か、共有するメモリの混雑から来たと考えられる。grid なしは、どちらのカーネルも `program_id` で仕事を分けているので、grid 2 とほぼ同じ時間になるはずである。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。`workshop.py` には同じ計算を grid 1、grid 2、grid なしで実行するケースが、名前の末尾 `_grid1`、`_grid2`、`_griddefault` で登録してある。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_tiled_2048x2048x2048_grid1 matmul_tiled_2048x2048x2048_grid2 matmul_tiled_2048x2048x2048_griddefault stream_256m_grid1 stream_256m_grid2 stream_256m_griddefault 2>/dev/null" | tee /tmp/nkiw-ch21a.jsonl
```

```bash
python3 - <<'EOF'
import json
rows = []
for line in open("/tmp/nkiw-ch21a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    case, grid = r["case"].rsplit("_grid", 1)
    rows.append((case, "none" if grid == "default" else grid, r["correct"], r["device_us_mean"]))
base = {c: t for c, g, _, t in rows if g == "1"}
order = {"1": 0, "2": 1, "none": 2}
rows.sort(key=lambda r: (r[0], order[r[1]]))
print(f"{'case':30} {'grid':>5} {'correct':>7} {'measured[us]':>13} {'speedup_vs_grid1':>16}")
for c, g, ok, t in rows:
    print(f"{c:30} {g:>5} {str(ok):>7} {t:13.1f} {base[c] / t:16.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`speedup_vs_grid1` は、同じケースの grid 1 の時間をこの行の時間で割った速度の比で、2.00 なら時間がちょうど半分になったことを表す。

```text
case                           grid correct  measured[us] speedup_vs_grid1
matmul_tiled_2048x2048x2048       1    True         543.9             1.00
matmul_tiled_2048x2048x2048       2    True         299.4             1.82
matmul_tiled_2048x2048x2048    none    True         299.5             1.82
stream_256m                       1    True         659.0             1.00
stream_256m                       2    True         404.6             1.63
stream_256m                    none    True         404.7             1.63
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

起動の固定費を $F = 14.4$ µs として、$T_2 = F + (T_1 - F)/2$ で grid 2 の時間を予想する。行列積の予想は約［ア］µs で、実測はそれより約［イ］µs 長い。読み込みの予想は約［ウ］µs で、実測はそれより約［エ］µs 長い。grid なしの時間は grid［オ］とほぼ同じである。
:::

:::details 答えと解説
［ア］は 279、［イ］は 20、［ウ］は 337、［エ］は 68、［オ］は 2 である。固定費だけが理由なら、どちらも約 1.95 倍になるはずだった。実測の 1.82 倍と 1.63 倍との開きは、固定費では説明できない。grid 2 と grid なしの差は 1 % に満たず、測定のばらつきの範囲に入る。

![論理コア 1 個で program を 1 つにしたときと 2 つにしたときの時間。行列積は 544 µs から 299 µs、256 MiB の読み込みは 659 µs から 405 µs、grid なしは grid 2 とほぼ同じ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/grid-program-ja.png)
*図 57-1: 論理コア 1 個で program を 1 つにしたときと 2 つにしたときの時間*

grid なしの時間は grid 2 とほぼ同じで、`program_id` で仕事を分けるカーネルは grid を付けなくても 2 個の物理コアに分かれるという前の節の話と合っている。

読み込みのケースは時間のほとんどが HBM からの転送で、2 個の物理コアが同時に読むと共有するメモリの経路が混み、1 個あたりの帯域が落ちたと考えられる。行列積のケースでは演算が物理コアごとの TensorE で進むので取り合いにならず、読み込みだけのケースより 2 倍に近づいた。ただし `at` の読み込みは列のタイルのループの外にあり、どちらの program も全部を読むので、この重複は分けても減らない仕事として残る。

読み込みの 1.63 倍を帯域にすると、物理コア 1 個で $256\,\text{MiB} / 659.0\,\mu\text{s} \approx 407$ GB/s、2 個で約 664 GB/s である。起動の固定費を除いていないので下限の見積もりである。公開の [1 チップの HBM の 2.9 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) を論理コア 4 個で均等に割ると $2900 \div 4 = 725$ GB/s になる。これは 4 個が同時に読むときの取り分で、論理コア 1 個だけのこの測定の上限ではなく目安である。物理コア 1 個の 407 GB/s は約 56 %、2 個の 664 GB/s は約 92 % にあたる。
:::

# 結果の考察

この章の本質は、コアを 2 個にしたときの伸び方が、仕事のうち何を分けられて何を共有しているかで決まるということである。演算器は物理コアごとにあるので演算は分ければ同時に進むが、メモリは 2 個の物理コアが共有するので、同時に読むと 1 個あたりの帯域が落ちうる。行列積が読み込みだけのカーネルより 2 倍に近づいたことは、この違いと合っている。両方のコアが同じデータを読むような重複した仕事は、コアを増やしても減らない。コアが 2 個あるだけでは速くならず、カーネルが自分の番号を見て受け持ちを決めて初めて仕事が分かれる点も変わらない。

共有するものが伸びを抑えるなら、動くコアがもっと増えたときに何が起きるだろうか。次の章では trn2.48xlarge のすべてのコアを同時に動かして確かめる。
