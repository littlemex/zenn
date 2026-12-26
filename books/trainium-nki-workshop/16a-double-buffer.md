---
title: "まな板を 2 枚にする: 読み込みと計算を重ねる"
---

# はじめに

台所にまな板が 1 枚しかないとする。料理人がまな板の上の材料を使い切るまで、次の材料を運んできた人はそれを置けない。運ぶ人と料理人は交互にしか働けない。まな板をもう 1 枚用意すれば、料理人が 1 枚目を使っている間に、運ぶ人は 2 枚目に次の材料を置き始められる。ただし運ぶのに時間がかかれば、料理人はやはり待つ。まな板を増やしても運ぶ時間そのものは変わらないからである。

NeuronCore では、運ぶ人が DMA、料理人が計算のエンジン、まな板が SBUF 上の置き場にあたる。この章では、置き場を 1 つから 2 つに増やすと読み込みと計算がどれだけ重なり、どれだけ速くなるかを調べる。

# なぜ計算のエンジンが待たされるのか

タイルの単位でカーネルを書くと、処理は HBM から SBUF へ読む load、SBUF 上で計算する compute、結果を書く store に分かれる。素朴に書くと、あるタイルの 3 つを終えてから次の load を始めるので、待つ間は計算のエンジンの手が空いていても何もできない。あるタイルを計算している裏で次のタイルのデータを DMA が先に読んでおけば、この待ちは消える。これを先読みと呼び、別々のタイルの load、compute、store を時間の上で重ねる書き方をソフトウェアパイプラインと呼ぶ。狙いは、第 2 章 で見た下限に全体の時間を近づけることである。

ここからは 1 回に読み込むタイルをブロックと呼ぶ。このカーネルは合計だけを最後に 1 回書き出すので、重ねるのは load と compute だけである。

# 置き場を 2 つ用意する

先読みを実現する基本の方法が二重のバッファである。1 つの論理的なバッファに物理的な置き場を 2 つ用意し、片方を計算のエンジンが読んでいる間に、もう片方に DMA が次のブロックを書き込む。読む側と書く側が別の場所を使うので、上書きの競合が起きない。この章の例では、計算のエンジンは ScalarE である。目的は SBUF の節約ではなく並行なので、代わりに入力の置き場 `ring` が使う容量は 1 MiB から 2 MiB に増える。

同じ場所を使い回したときの上書きの心配は、データそのものの依存ではない。タイル $i+1$ の exp はタイル $i$ の値を使わないが、同じ場所に書くならタイル $i$ を読み終えるまで書けない。この制約を、読んだあとに書くことによる偽の依存、write after read を略して WAR と呼ぶ。置き場を 2 つにすると $i$ と $i+1$ の WAR は消えるが、$i+2$ は $i$ と同じ置き場に戻るので、WAR は置き場の数だけ離れたタイルの間に移るだけである。

# stream_exp のコード

この章のカーネル [`stream_exp`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L72-L91) は、ブロックを順に読み込んで ScalarE で指数関数を取り、合計を積み上げる。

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

Python の `for` は上から順に進むが、これは命令を並べる順序であり、実機が 1 行ずつ終わりを待つ意味ではない。DMA、ScalarE、VectorE は別々に動き、前の命令の結果を使うときや同じ場所を使うときにだけ相手を待つ。2 通りの書き方で違うのは `depth` の値だけだが、待つ必要のある相手が変わる。

`depth = 1` では置き場が 1 つしかなく、ブロック $i+1$ の読み込みはブロック $i$ を ScalarE が読み終えるまで始められない。`depth = 2` なら ScalarE がブロック $i$ を計算している間に DMA が動けるが、ブロック $i+2$ は同じ置き場に戻るので、先に読めるのは `depth - 1` 個先までである。

1 つの置き場が読み込みを始めてから次の読み込みを始められるようになるまでを 1 周と呼び、その時間を $T_{\text{loop}}$ と書く。置き場が $d$ 個なら 1 周で最大 $d$ ブロック進むので、1 ブロックあたりの時間は次を下回らない。

$$T_{\text{block}} \ge \max\left(T_{\text{DMA}},\ T_{\text{exp}},\ \frac{T_{\text{loop}}}{d}\right)$$

$T_{\text{loop}}$ には読み込みと exp のほか、命令を始める時間や待ち合わせも入り、置き場 1 つの 1 ブロックあたりの時間はほぼ $T_{\text{loop}}$ そのものである。

![5 つのブロックの読み込みと exp の模式図。上の置き場 1 つでは交互にしか進まず、下の置き場 2 つでは読み込みが続けて流れ、その裏で exp が 1 つ遅れて進む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/pipeline-doublebuf-ja.png)
*図 41-1: 5 つのブロックの読み込みと exp*

図は待ち合わせの時間を省いた理想の動きで、各処理の時間の長さは仮の値である。実機では命令を始めるまでの時間などが加わるので、置き場が 2 つでも隙間が残りうる。どれだけ残るかを、次のワークショップで測る。

# ワークショップ: 置き場 1 つと 2 つを測る

64 個のブロックを流す。1 つのブロックは $[128, 2048]$ の fp32 で 1 MiB、合わせて 64 MiB である。

:::message alert
**目標**: 置き場を 1 つから 2 つに増やすと 1 ブロックあたりの時間が何倍速くなるかを実機で測り、DMA だけの時間という下限にどこまで近づいたかを確かめる。
:::

:::message
**問い**: DMA だけ、ScalarE だけの 1 ブロックあたりの時間を見積もり、置き場が 1 つの場合と 2 つの場合の時間を、待ち合わせを無視して予想しよう。
:::

:::details 答えの一例
DMA だけの 1 ブロックの時間は、1 MiB を 第 6 章 の実測の 407 GB/s で読む時間で $2^{20} \div (407 \times 10^9) \times 10^6 \approx 2.58$ µs である。ScalarE だけの時間は別のケースの実測から 512 列あたり約 0.33 µs と見積もり、2048 列ぶん 4 倍した約 1.3 µs とするが、この値はこのカーネルの exp を直接測ったものではない。

置き場 1 つでは 2 つの仕事が交互に進むので予想は合計の約 3.9 µs、置き場 2 つでは 1 周で 2 ブロック進むので約 1.9 µs となるが、DMA だけで 2.58 µs かかるので予想は長いほうの約 2.6 µs である。この予想は待ち合わせの時間を無視している。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて貼って流す。1 つ目の枠は 2 つのケースと起動の固定費の目安 `copy_f512` を JSON に書く。2 つ目の枠は、それを読み、1 ブロックあたりの時間を単純な合計と比べる。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r stream_exp_depth1 stream_exp_depth2 2>/dev/null" | tee /tmp/nkiw-16a.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
FIXED = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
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

結果の一例を示す。`per_block` は実測から固定の時間を引いて 64 で割った値、`per_block/naive_sum` はそれが DMA と ScalarE を重ならないと仮定して足した約 3.9 µs の何倍かを表す。

```text
dma_per_block = 2.58 us, scalar_per_block = 1.30 us, naive_sum = 3.88 us
case                 correct  measured[us]  per_block[us]  per_block/naive_sum
stream_exp_depth1       True         508.7           7.72                 1.99
stream_exp_depth2       True         265.3           3.92                 1.01
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

置き場 1 つの `per_block` は、置き場 2 つの約［ア］倍である。置き場 1 つの値を置き場の数 2 で割ると約［イ］µs になり、置き場 2 つの実測に近い。置き場 2 つの実測は、`dma_per_block` よりまだ約［ウ］µs 長い。また、置き場 1 つの実測は `naive_sum` より約［エ］µs 長く、見積もりに入っていない時間があると分かる。
:::

:::details 答えと解説
［ア］$7.72 \div 3.92 \approx 2.0$、［イ］$7.72 \div 2 \approx 3.86$、［ウ］$3.92 - 2.58 \approx 1.3$、［エ］$7.72 - 3.88 \approx 3.8$ である。

置き場 2 つの実測が `naive_sum` とほぼ同じなのは偶然であり、重なっていない証拠ではない。重ねずに流した実測 7.72 µs から半分になったことこそが重なりの証拠である。この 7.72 µs は置き場が 1 周する時間 $T_{\text{loop}}$ にあたり、約 3.9 µs だけが見積もりで説明でき、残りの約 3.8 µs は命令を始める時間や待ち合わせと考えられるが、内訳はこの表だけでは決められない。置き場が 2 つなら予想は $7.72 \div 2 \approx 3.86$ µs となり実測の 3.92 µs とよく合う。1 周の時間が縮んだのではなく、2 つの周回が重なって進んだので半分になった。
:::

# 結果の考察

置き場を 1 つから 2 つに増やすと 1 ブロックあたりの時間はほぼ半分になったが、DMA も ScalarE も速くなっていない。変わったのは、片方の置き場を計算が使っている間に、もう片方へ次のブロックを読み込めるようになったことである。同じ仕事でも、待つ理由を 1 つ取り除くだけで速くなる。

それでも、DMA だけの時間という下限にはまだ届いていない。1 つの置き場が再び使えるようになるまでには読み込みと計算のほかに待ち合わせの時間もかかり、2 つの置き場ではその全部を隠しきれないからである。さらに増やせば下限に届くのか、届いたあとも増やす意味はあるのか。第 42 章 では置き場の数とブロックの大きさを変えて確かめる。
