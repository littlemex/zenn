---
title: "並べすぎた命令の落とし穴: 展開数の閾値"
---

# はじめに

第 43 章 では、場所が重ならない命令どうしをコンパイラが重ねてよいと判断することを見た。ループを展開して並べる命令には、もう 1 つ気をつけることがある。並べる命令の数がある数を超えると、同じ命令でも 1 回あたりの時間が急に伸びる。この章では、この伸び方が、閾値を超えた分の命令だけに起きるのか、それとも命令の列の全体に及ぶのかを実機で確かめる。

# 展開した命令の列が長くなるとき

次のループは、これを測ったカーネル [`matmul_rate`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L107-L108) の本体である。

```python
    for i in range(reps):
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0, perf_mode=mode)
```

このループは、SBUF に置いたままの同じ $[128, 128]$ と $[128, 512]$ のタイルの行列積を `reps` 回繰り返し、PSUM の同じ場所に積み上げる。ループは展開されるので、NEFF の中には `reps` 個の行列積の命令が並ぶ。`reps` を増やすほど、TensorE が 512 列を 2.4 GHz で流すと置いたモデルの $512 \div (2.4 \times 10^9) \approx 0.213$ µs に、1 回あたりの時間は近づいていく。ところが、ある数を境に、1 回あたりの時間が急に跳ね上がることが分かっている。閾値を超えた分の命令だけが遅くなるのなら、超えた分の割合が大きい `reps` ほど、1 回あたりの平均はより長くなるはずである。

# ワークショップ: 展開した命令の列の長さを変えて測る

:::message alert
**目標**: 展開した行列積の命令の数が増えると 1 回あたりの時間が急に跳ね上がり、しかもその跳ね上がりが超えた分の命令だけでなく命令の列の全体に及んでいることを実機で確かめる。
:::

:::message
**問い**: 「閾値を超えた分の命令だけ 1 回あたりの時間が伸びる」のか「閾値を超えると命令の列の全体で 1 回あたりの時間が切り替わる」のかを見分けるには、閾値をはさんだ複数の `reps` の 1 回あたりの時間をどう比べればよいだろうか。
:::

:::details 答えの一例
超えた分の命令だけ時間が伸びるなら、`reps` を増やすほど超えた分の割合が増えるので、12288 回と 16384 回では 1 回あたりの平均が互いに違う値になるはずである。命令の列の全体で切り替わるなら、閾値さえ超えていれば `reps` をいくつにしても 1 回あたりの時間は同じ値になる。4096 回と 8192 回で 1 回あたりの時間が短いほうの基準を測り、12288 回と 16384 回のそれぞれをその基準で割った比が互いにどれだけ近いかを見れば、どちらの仮説に合うかが分かる。合わせて、境目のすぐ内側とすぐ外側にあたる `matmul_rate_bf16_r9472` と `matmul_rate_bf16_r9536` も測れば、境目がどこにあるかも確かめられる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 6 つのケースを実行し、結果の JSON を `/tmp/nkiw-16c.jsonl` に書く。2 つ目のコマンドで、`reps` ごとの 1 回あたりの時間と、4096 回を基準にした比を計算する。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-16c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-16c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_rate_bf16_r4096 matmul_rate_bf16_r8192 matmul_rate_bf16_r9472 matmul_rate_bf16_r9536 matmul_rate_bf16_r12288 matmul_rate_bf16_r16384 2>/dev/null" | tee /tmp/nkiw-16c.jsonl
```

```bash
python3 - <<'EOF'
import json
rows = []
for line in open("/tmp/nkiw-16c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    reps = int(r["case"].rsplit("_r", 1)[1])
    per_instr = r["device_us_mean"] / reps
    rows.append((reps, r["case"], r["correct"], r["device_us_mean"], per_instr))
rows.sort()
fast = rows[0][4]
print(f"{'case':24} {'correct':>7} {'reps':>6} {'measured[us]':>13} {'per_instr[us]':>14} {'/fast':>8}")
for reps, case, correct, t, per_instr in rows:
    print(f"{case:24} {str(correct):>7} {reps:6d} {t:13.1f} {per_instr:14.3f} {per_instr / fast:8.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`per_instr` は実測を `reps` で割った 1 回あたりの時間、`/fast` はその値を最も `reps` が小さい 4096 回の `per_instr` で割った比である。

```text
case                     correct    reps  measured[us]  per_instr[us]     /fast
matmul_rate_bf16_r4096      True    4096         901.1           0.220     1.00
matmul_rate_bf16_r8192      True    8192        1785.9           0.218     0.99
matmul_rate_bf16_r9472      True    9472        2064.9           0.218     0.99
matmul_rate_bf16_r9536      True    9536        6122.1           0.642     2.92
matmul_rate_bf16_r12288     True   12288        7876.6           0.641     2.91
matmul_rate_bf16_r16384     True   16384       10502.1           0.641     2.91
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`matmul_rate_bf16_r9472` の `/fast` は約［ア］で、1 つ前の `matmul_rate_bf16_r8192` とほぼ同じである。ところが `reps` を 64 回増やしただけの `matmul_rate_bf16_r9536` では `/fast` が約［イ］に跳ね上がる。さらに `reps` を増やした `matmul_rate_bf16_r12288` と `matmul_rate_bf16_r16384` の `/fast` は、それぞれ約［ウ］と約［エ］で、2 つの差は 0.01 ほどしかない。超えた分の命令だけ時間が伸びるなら、超えた分の割合が大きい `reps` ほど `/fast` は［オ］はずだが、実際にはほぼ変わらないので、閾値を超えると命令の［カ］が切り替わると読める。
:::

:::details 答えと解説
［ア］は 0.99、［イ］は 2.92、［ウ］は 2.91、［エ］は 2.91、［オ］は増える、［カ］は列全体、である。

![matmul_rate の行列積 1 回あたりの時間を、展開した行列積の数ごとに棒で並べた。8192 回までは 2.4 GHz で 512 列を流すモデルの 0.213 µs に近づき、9536 回から約 2.9 倍に跳ね上がる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/pipeline-instruction-stream-ja.png)
*図 44-1: matmul_rate の展開数と 1 回あたりの時間*

境目は `matmul_rate_bf16_r9472` と `matmul_rate_bf16_r9536` の間にある。neuron-explorer で境目の上下の NEFF を記録すると、違いは命令そのものにあった。境目より上の NEFF では、すべての行列積の命令に、TensorE のセマフォが 1 つ前の行列積の終わりまで進むのを待つ条件と、自分が終わったらそのセマフォを 1 つ進める操作が付いていた。9216 回の NEFF では、この条件が付いた行列積は 1 つだけだった。境目より下では、行列積は前の命令の終わりを待たずに 0.216 µs の間隔で次々に始まる。1 つの命令は始まってから終わるまでに 0.379 µs かかるが、前後の命令が重なって進むので間隔は 0.216 µs で済む。境目より上では、命令は 1 つ前の終わりを待つので、0.584 µs かかる命令が 0.640 µs の間隔で 1 つずつ進む。
:::

同じ境目は ScalarE にもあった。`sweeps.py` の `act_rate` で $[128, 512]$ の relu を展開して並べて測ると、固定の約 16 µs を含む 1 回あたりの時間は、9472 回で 0.333 µs、9536 回と 12288 回で 0.664 µs で、9472 回のときの約 2 倍に伸びた。境目は行列積と同じく 9472 回と 9536 回の間である。

# 結果の考察

命令の数がある数を超えると、コンパイラが順番の守らせ方そのものを切り替える。切り替わりは TensorE でも ScalarE でも起き、命令の列の全体に及ぶので、超えた分だけを切り出して避けることはできない。なぜこの数で切り替わるのかは、公開の資料では確かめられていない。展開した回数を増やして測るときは、1 回あたりの時間が回数によらず一定かを確かめてほしい。

読み込みを計算より先に進めておくという、第 43 章 で見た考え方は、PSUM のバンクの数にも同じ理屈で当てはめられる。TensorE の結果は PSUM に出るので、次の行列積を始めるには、書き込む先のバンクが空いていなければならない。前の結果を ScalarE や VectorE が読み終えるまでバンクを空けられないなら、TensorE はそこで待つ。バンクが埋まっている割合が高いことは、スループットが高いことを意味しない。決め手は、律速するエンジンを途切れさせないことであって、バンクを埋めることそのものではない。第 45 章 のカーネルは、キーのブロック 1 つを処理する間に、スコア、transpose、出力の 3 種類の PSUM のタイルを使う。そこで、場所が重ならなければ重ねてよいという基準と、命令の列の長さという 2 つの考え方を、もう一度当てはめることになる。
