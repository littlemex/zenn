---
title: "まな板を 2 枚にする: 読み込みと計算を重ねる"
---

# はじめに

台所にまな板が 1 枚しかないとする。料理人がまな板の上の材料を使い切るまで、次の材料を運んできた人はそれを置けない。まな板をもう 1 枚用意すれば、運んできた人は空いているまな板に次の材料を先に置いておけるので、料理人が今のまな板を使い終わった瞬間、もう 1 枚にはもう次の材料が載っている。NeuronCore でも、DMA が運ぶ先の置き場を複数用意しておくと同じことが起きる。この章では、置き場をいくつに分ければ、読み込みと計算が重なって進むかを調べる。

# なぜ計算のエンジンが待たされるのか

タイルの単位でカーネルを書くと、タイルごとの処理は、HBM から SBUF へ読む load、SBUF の上で計算する compute、結果を書く store の 3 つに分かれる。素朴に書くと、あるタイルの 3 つを全部終えてから次のタイルの load を始めるので、次の load を待つ間、計算のエンジンは手が空いていても何もできない。あるタイルを計算している裏で、次のタイルのデータを DMA が先に読んでおけばよい。これを以下では先読みと呼ぶ。先読みが足りていれば、全体の時間は load と compute の合計ではなく、長いほうに近づく。ソフトウェアパイプラインは、第 2 章 で見た不等式、全体の時間は計算の時間と転送の時間の長いほうを下回らない、の等号に近づける書き方である。

# 置き場を 2 つに分ける

先読みを実現する基本の方法が二重のバッファである。1 つの論理的なバッファ、たとえば「いま計算するタイル」に、物理的な置き場を 2 つ用意し、片方を計算のエンジンが読んでいる間に、もう片方に DMA が次のタイルを書き込む。読む側と書く側が別の場所を使うので、上書きの競合が起きない。この章の例では、計算のエンジンは ScalarE である。

二重のバッファの目的は SBUF の容量の節約ではなく、前のタイルの読み出しと次のタイルの書き込みを並行させることであり、実際には SBUF の使用量を置き場が 1 つのときの 2 倍にする。

同じ場所を使い回したときに起きる上書きの心配は、データそのものの依存ではない。タイル $i+1$ の計算はタイル $i$ の値を使わないが、同じ場所に書くなら、タイル $i$ を読み終えるまでタイル $i+1$ を書けない。場所の使い回しだけが作るこの順序の制約を、読んだあとに書くことによる偽の依存、英語で write after read を略して WAR と呼ぶ。置き場を 2 つに分けると、タイル $i$ とタイル $i+1$ の間の WAR はなくなるが、タイル $i+2$ はタイル $i$ と同じ置き場に戻るので、WAR は置き場の数だけ離れたタイルの間に移る。

# stream_exp のコード

この章のカーネル [`stream_exp`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L72-L91) は、ブロックを順に読み込み、ScalarE で指数関数を取り、行ごとの合計を積み上げる。

```python
def stream_exp(a, depth=2):
    n, _, F = a.shape
    ring = nl.ndarray((P, depth, F), dtype=nl.float32, buffer=nl.sbuf)
    e = nl.ndarray((P, F), dtype=nl.float32, buffer=nl.sbuf)
    rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for i in range(n):
        nisa.dma_copy(dst=ring[:, i % depth, :], src=a[i])
        nisa.activation_reduce(dst=e, op=nl.exp, data=ring[:, i % depth, :], reduce_op=nl.add, reduce_res=rs)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=rs, op=nl.add, engine=nisa.engine.vector)
    out = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=acc)
    return out
```

入力 `a` は $[n, 128, F]$ の fp32 で $n$ 個のブロックが並んでいる。`ring` が置き場で、形は $[128, \text{depth}, F]$ である。`depth` が置き場の数で、`depth = 2` なら二重のバッファである。ループの中では、ブロック $i$ を置き場 `i % depth` に読み込み、ScalarE の `activation_reduce` が指数関数を取りながら行ごとに `rs` へ足し合わせ、VectorE がその合計を `acc` に足していく。答えは全部のブロックの指数関数の行ごとの合計である。

`depth = 1` では置き場が 1 つしかなく、ブロック $i+1$ の読み込みはブロック $i$ を ScalarE が読み終えるまで始められない。`depth = 2` なら別の置き場に読み込めるので、ScalarE がブロック $i$ を計算している間に DMA が動けるが、ブロック $i+2$ は同じ置き場に戻るので、先に読めるのは `depth - 1` 個先までである。

![5 つのブロックの読み込みと exp を模式図にした。上の置き場 1 つでは読み込みと exp が交互にしか進まず、下の置き場 2 つでは読み込みが続けて流れ、その裏で exp が 1 つ遅れて進む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/pipeline-doublebuf-ja.png)
*図 41-1: 5 つのブロックの読み込みと exp*

図の帯の長さは説明のための仮の値で、測った値ではない。

# ワークショップ: 置き場 1 つと 2 つを測る

64 個のブロックを流す。1 つのブロックは $[128, 2048]$ の fp32 で 1 MiB、合わせて 64 MiB である。

:::message alert
**目標**: 置き場を 2 つにすると、読み込みと計算が重ならずに並ぶ場合の単純な合計より実測が短くなることを実機で確かめる。
:::

:::message
**問い**: DMA だけ、ScalarE だけにかかる 1 ブロックあたりの時間を見積もり、その単純な合計と、置き場 1 つ・2 つの実測の 1 ブロックあたりの時間をそれぞれ比べると、どちらが単純な合計に近いだろうか。
:::

:::details 答えの一例
DMA だけの 1 ブロックの時間は、1 MiB を 407 GB/s で読む時間で $2^{20} \div (407 \times 10^9) \times 10^6 \approx 2.58$ µs である。ScalarE だけの時間は、別のケースの実測から 512 列あたり約 0.33 µs と見積もり、2048 列ぶん 4 倍した約 1.3 µs とする。2 つを足すと約 3.9 µs になり、読み込みと計算がまったく重ならなければ 1 ブロックあたりの時間はここに近づき、重なりが生まれればこれより短く、足りなければこれに近いかより長くなると予想できる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-16a.jsonl` に書く。2 つ目のコマンドで、その JSON から 1 ブロックあたりの時間を単純な合計と比べる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-16a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-16a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r stream_exp_depth1 stream_exp_depth2 2>/dev/null" | tee /tmp/nkiw-16a.jsonl
```

```bash
python3 - <<'EOF'
import json
FIXED = 16.0
BW = 407e9
NBLOCKS = 64
BLOCK_BYTES = 2 ** 20
dma_per_block = BLOCK_BYTES / BW * 1e6
scalar_per_block = 1.3
naive_sum = dma_per_block + scalar_per_block
print(f"dma_per_block = {dma_per_block:.2f} us, scalar_per_block = {scalar_per_block:.2f} us, naive_sum = {naive_sum:.2f} us")
print(f"{'case':20} {'correct':>7} {'measured[us]':>13} {'per_block[us]':>14} {'per_block/naive_sum':>20}")
for line in open("/tmp/nkiw-16a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    per_block = (t - FIXED) / NBLOCKS
    print(f"{r['case']:20} {str(r['correct']):>7} {t:13.1f} {per_block:14.2f} {per_block / naive_sum:20.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`per_block` は実測から固定の 16 µs を引いて 64 で割った 1 ブロックあたりの時間、`per_block/naive_sum` はそれが DMA と ScalarE を重ならないと仮定して足した約 3.9 µs の何倍かを表す。

```text
dma_per_block = 2.58 us, scalar_per_block = 1.30 us, naive_sum = 3.88 us
case                 correct  measured[us]  per_block[us]  per_block/naive_sum
stream_exp_depth1       True         510.6           7.73                 1.99
stream_exp_depth2       True         267.2           3.92                 1.01
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

置き場 2 つの `per_block/naive_sum` は約［ア］で、DMA と ScalarE を重ならないと仮定した単純な合計にほぼ一致する。置き場 1 つの `per_block/naive_sum` は約［イ］で、単純な合計の約［ウ］倍かかっている。重ならない場合の時間が単純な合計のはずなのに、置き場 1 つの実測がそれよりさらに長いのは、exp が終わってから次の読み込みが流れ始めるまでに、単純な合計には入っていない［エ］の時間が挟まるからである。
:::

:::details 答えと解説
［ア］は 1.0 もしくは 1.01、［イ］は 2.0 もしくは 1.99、［ウ］は約 2、［エ］はアキュムレータの読み出しや DMA の命令の発行などの時間である。

![5 つのブロックの読み込みと exp を模式図にした。上の置き場 1 つでは読み込みと exp が交互にしか進まず、下の置き場 2 つでは読み込みが続けて流れ、その裏で exp が 1 つ遅れて進む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/pipeline-doublebuf-ja.png)
*図 41-1: 5 つのブロックの読み込みと exp*

図の帯の長さは説明のための仮の値で、測った値ではない。置き場が 1 つだと、exp の裏に隠れない約 2 µs の隙間と約 2.6 µs の読み込みが毎回 exp と重ならずに並ぶので、単純な合計の約 3.9 µs よりさらに長くなる。置き場が 2 つだと exp の始まりの間隔は約 2.5 µs と約 5.2 µs で交互になり、2 ブロックで約 7.7 µs、置き場 1 つの 1 ブロックと同じ周期で 2 ブロックが進むが、この約 2 µs の隙間は毎回は隠れない。
:::

# 結果の考察

置き場を 1 つから 2 つに増やすと、1 ブロックあたりの時間は、読み込みと計算をただ足した場合に比べて縮む。それでも、データを運ぶことだけにかかる時間には届かず、計算の仕事がまだ完全にはその裏に隠れていない。置き場をさらに増やせば、読み込みはより先のブロックまで進められる。どれだけ先まで読めば足りるかは、1 回の読み込みにかかる時間と、1 ブロックの計算にかかる時間の比で決まると考えられる。第 42 章 では、置き場をさらに増やした実測と、ブロックの大きさを変えた測定で、この考えを確かめる。
