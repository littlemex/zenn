---
title: "grid と program_id で論理コアの中の 2 個の物理コアに仕事を分ける"
---

# はじめに

工場の中に、2 人で 1 つの持ち場を担当する作業台があるとする。1 人だけに全部の仕事をさせることもできるし、仕事を半分ずつに分けて 2 人に渡すこともできる。渡し方を決めずに 2 人を立たせると、2 人とも同じ仕事を最初から最後までやり直してしまい、速くはならない。

trn2.48xlarge の論理コアも同じ形をしている。1 個の論理コアは 2 個の物理コアでできていて、カーネルの書き方しだいで、この 2 個に仕事を分けられる。この章では、NKI の grid と `program_id` という仕組みで仕事を分ける書き方と、分けたときに時間がどれだけ縮むかを、物理コア 1 個の上での測定と並べて確かめる。

# 物理コアと論理コア

物理コアはチップに載っている NeuronCore そのもので、論理コアは、いくつかの物理コアをまとめて 1 つのコアとして見せた単位である。[Trainium2](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) の 1 チップには NeuronCore-v3 が 8 個あり、trn2.48xlarge には 16 チップあるので、物理コアは $8 \times 16 = 128$ 個である。[Logical NeuronCore configuration](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-features/logical-neuroncore-config.html) を略した LNC は、いくつの物理コアを 1 つの論理コアとして見せるかを決めるコンパイラとランタイムの設定である。Trainium2 の既定は LNC=2 で、2 個の物理コアが 1 個の論理コアになる。trn2.48xlarge では $128 \div 2 = 64$ 個の論理コアが見え、1 チップあたりでは $8 \div 2 = 4$ 個である。設定は環境変数 `NEURON_LOGICAL_NC_CONFIG` で変えられる。この本の `workshop.py` も LNC=2 を前提に動く。

# grid と program_id で仕事を分ける

grid は、カーネルを起動するときに付ける、program の数の指定である。NKI のカーネルは、grid を付けて起動すると、同じコードが grid の数だけの program として動く。それぞれの program は `nl.program_id(0)` で自分の番号を、`nl.num_programs(0)` で program の総数を知り、それを使って自分の受け持ちを決める。引数の 0 は、program が並ぶ次元のうち最初の次元を指し、この章の grid はどれも 1 次元である。LNC=2 では、grid が 2 なら 2 つの program が論理コアの 2 個の物理コアに 1 つずつ載る。

[行列積を 128 × 512 のタイルに分けるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L8-L31)では、`G` と `p` を決める 2 行と、出力の列のタイルを回すループの 1 行が仕事の分け方を決めている。

```python
    G = nl.num_programs(0) if nl.program_ndim() else 1
    p = nl.program_id(0) if nl.program_ndim() else 0
    for ni in range(p, N // 512, G):
```

`nl.program_ndim()` は program が並ぶ次元の数である。これが 0 のときは program が 1 つだけとみなして $G = 1$、$p = 0$ にする。出力の 512 列のタイルの番号 `ni` を $p$ から始めて $G$ ずつ進めるので、program $p$ は $p$ 番目、$p + G$ 番目、$p + 2G$ 番目と、$G$ 個おきのタイルを受け持つ。2 つの program が受け持つ列のタイルは重ならず、合わせると全部の列を覆う。出力を置く `nl.shared_hbm` の配列は、2 つの program が同じ 1 つの配列として書けるので、それぞれが自分の列だけを書けば、結果は 1 つの行列にそろう。

# grid を付けないと 2 つの program になる

LNC=2 では、grid を付けないカーネルは 2 つの program として、論理コアの 2 個の物理コアに 1 つずつ載って動く。LNC=2 で、カーネルをコンパイルする途中のトレースのときに `nl.num_programs(0)` の値を書き出すと、grid を付けない起動では 2 になった。grid を 1 にすると、program は 1 つになり、物理コア 1 個だけが動く。

ここから 2 つのことが言える。1 つは、`program_id` で仕事を分けるカーネルは、grid を付けなくても自動的に 2 個の物理コアに分かれることである。もう 1 つは、`program_id` を見ないカーネルは、grid を付けないと 2 個の物理コアが同じ仕事を 1 回ずつ、合わせて 2 回することである。結果は同じ値を 2 回書くだけなので正しいが、測った時間は 2 個の物理コアが同時に動いたときの時間になる。たとえば `program_id` を見ない `matmul_rate` の BF16 のケースは、次の節と同じ条件のデバイスの時計で、grid 1 が 239.9 µs、grid なしが 241.7 µs で、grid を付けなくても時間は縮まない。

物理コア 1 個の時間を測るために、この本の `workshop.py` は既定の grid を 1 にしている。

```python
    def add(name, chapter, fn, inputs, ref, tol=1e-6, grid=1, **kw):
```

[ケースを登録する関数](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L50-L52)は `grid=1` で物理コア 1 個で測り、`grid=None` を渡したケースだけが grid を付けない既定の起動になる。前の章までの数字は、この既定のおかげで、どれも物理コア 1 個の時間になっている。

# ワークショップ: grid 1、grid 2、grid なしで同じカーネルを測る

:::message alert
**目標**: 行列積と読み込みのカーネルを 2 個の物理コアに分けると、時間が物理コア 1 個のときの何倍に縮むかを実機で確かめる。
:::

:::message
**問い**: `matmul_tiled_2048x2048x2048` と `stream_256m` を、grid 1、grid 2、grid なしで実行できる。何を比べれば、2 個の物理コアに分けた効果を読めるだろうか。
:::

:::details 答えの一例
3 通りの grid の設定で `device_us_mean` を測り、grid 1 を基準にした速度の比を出す。grid なしは、どちらのケースも `program_id` で仕事を分けているので、grid 2 とほぼ同じ時間になるはずである。行列積は TensorE と DMA の両方が、読み込みは DMA だけが 2 個の物理コアに分かれるので、測る前の予想は、どちらも 2 倍に近づくが、重複する読み込みや帯域の使い切り方の分だけ 2 倍に届かない、というものである。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドは既定の grid 1 で実行する。grid 2 と grid なしは、`workshop.py` の `_cases()` で各ケースの `grid` を 2 または `None` にしたときの値で、同じコマンドをその設定で流せば得られる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch21a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch21a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_tiled_2048x2048x2048 stream_256m 2>/dev/null" | tee /tmp/nkiw-ch21a-grid1.jsonl
```

```bash
python3 - <<'EOF'
import json
files = {"1": "/tmp/nkiw-ch21a-grid1.jsonl", "2": "/tmp/nkiw-ch21a-grid2.jsonl", "none": "/tmp/nkiw-ch21a-gridnone.jsonl"}
rows = []
for grid, path in files.items():
    for line in open(path):
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        rows.append((r["case"], grid, r["correct"], r["device_us_mean"]))
base = {c: t for c, g, _, t in rows if g == "1"}
order = {"1": 0, "2": 1, "none": 2}
rows.sort(key=lambda r: (r[0], order[r[1]]))
print(f"{'case':30} {'grid':>5} {'correct':>7} {'measured[us]':>13} {'speedup_vs_grid1':>16}")
for c, g, ok, t in rows:
    print(f"{c:30} {g:>5} {str(ok):>7} {t:13.1f} {base[c] / t:16.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`speedup_vs_grid1` が、同じケースの grid 1 の時間をこの行の時間で割った値である。

```text
case                           grid correct  measured[us] speedup_vs_grid1
matmul_tiled_2048x2048x2048       1    True         616.3             1.00
matmul_tiled_2048x2048x2048       2    True         335.8             1.84
matmul_tiled_2048x2048x2048    none    True         336.1             1.83
stream_256m                       1    True         659.7             1.00
stream_256m                       2    True         403.2             1.64
stream_256m                    none    True         403.1             1.64
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

grid なしの速度の比は、grid 1 のケースと grid［ア］のケースのどちらに近いか。行列積は grid 2 で約［イ］倍、読み込みは grid 2 で約［ウ］倍に縮んだ。縮む比率が大きいのは［エ］のケースである。
:::

:::details 答えと解説
［ア］は 2、［イ］は 1.84、［ウ］は 1.64、［エ］は行列積である。

![論理コア 1 個で program を 1 つにしたときと 2 つにしたときの時間。行列積は 616 µs から 336 µs、256 MiB の読み込みは 660 µs から 403 µs、grid なしは grid 2 とほぼ同じ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/grid-program-ja.png)
*図 51-1: 論理コア 1 個で program を 1 つにしたときと 2 つにしたときの時間*

grid なしの時間は grid 2 とほぼ同じで、`program_id` で仕事を分けるカーネルは grid を付けなくても 2 個の物理コアに分かれるという前の節の話と合っている。

行列積の 1.84 倍は、行列積と DMA の両方が 2 つの program に分かれた結果である。`b` を SBUF に 1 回だけ読む `matmul_resident` は、同じ $16 \times 4 \times 16 = 1024$ 個の行列積の命令を物理コア 1 個で 249.0 µs で終えるので、差の $616.3 - 249.0 \approx 367$ µs は HBM からの読み方の違いによる。grid を 2 にすると、列のタイルごとの行列積も、そのタイルのための `b` の読み込みも、2 つの program に半分ずつ分かれる。分かれないのは、列のタイルのループの外にある `at` の読み込みで、どちらの program も `at` の全部を読む。1.84 倍が 2 倍に届かない理由には、この重複のほかに、読み込みが 2 個の物理コアで単純に 2 倍にならないことも候補になる。

読み込みの 1.64 倍を帯域にすると、物理コア 1 個で $256\,\text{MiB} / 659.7\,\mu\text{s} \approx 407$ GB/s、2 個で $256\,\text{MiB} / 403.2\,\mu\text{s} \approx 666$ GB/s である。起動の固定の費用を除いていないので、この 2 つは帯域の下限の見積もりである。公開されている [1 チップの HBM の 2.9 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) を論理コア 4 個で均等に割ると、1 個あたり $2900 \div 4 = 725$ GB/s になる。この目安と比べると、物理コア 1 個の 407 GB/s は約 56 %、2 個の 666 GB/s は約 92 % にあたる。
:::

# 結果の考察

この章の本質は、仕事を複数のコアに分けて同時に動かすと、演算の上限は分けた数のぶんだけ単純に増えるが、実際に届くスループットはそこまできれいには増えないということである。このカーネルでは、grid という仕組みで同じ処理を複数のコアに割り当てて並行に動かした。コアを 2 個に増やすと、演算でも転送でも時間は確かに縮んだが、縮む比率はちょうど半分にはならなかった。縮み方が理想どおりにならない理由は、コアを増やしても、命令を読み込んで解釈する費用や、メモリの帯域を使い切れていない余地がそのまま残るからである。この章で見た縮み方が、trn2.48xlarge のすべてのコアを同時に動かしたときにどこまで保たれるかを、次の章で測る。
