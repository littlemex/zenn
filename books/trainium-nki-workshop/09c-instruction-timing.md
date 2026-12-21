---
title: "ScalarE と VectorE の命令 1 回の時間"
---

# はじめに

前の章で測った味付け担当者の時間は、ほとんどが皿の配達を待つ時間だった。担当者の本当の手際を知りたければ、同じ野菜を配達なしで 256 回続けて刻んでもらい、かかった時間を 256 で割ればよい。最初の 1 回には台に向かう時間が乗るが、256 回で割ればその分はほとんど消える。この章では、ScalarE と VectorE の命令にこの測り方を使い、命令 1 回そのものの時間を取り出す。

# 命令を重ねて測る

ScalarE そのものの時間を測るには、データを 1 回だけ運び、同じ命令を何度も続ける必要がある。この測定は、この本のケースとは別の [nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md) で行った。$[128, 512]$ の FP32 の配列に関数を 256 回かけ、neuron-explorer でデバイスの時間を取った。neuron-explorer の時間はカーネルの起動を含まず、何もしないカーネルで 3.0 µs だった。測った単位は論理コア 1 個で、2 つの物理コアがそれぞれ同じ仕事をしている。

| 関数 | relu | silu | gelu | exp | square | copy |
|---|---|---|---|---|---|---|
| SBUF から読む | 88.4 µs | 88.6 µs | 88.4 µs | 88.4 µs | 88.4 µs | 100.2 µs |
| PSUM から読む | 84.3 µs | 84.2 µs | 84.4 µs | 84.3 µs | 84.3 µs | 95.9 µs |

relu、silu、gelu、exp、square の差は 0.2 µs 以内だった。silu や gelu は relu よりずっと込み入った式だが、この測定では ScalarE の上で同じ時間で計算された。何もしないカーネルの 3.0 µs を引いて 256 回で割ると、512 列の命令 1 回は $(88.4 - 3.0) \div 256 \approx 0.33$ µs である。copy は、関数をかける命令より約 12 µs 長く、1 命令あたり約 0.05 µs 長いことになる。PSUM から読むと、SBUF から読むより約 4 µs 短く、行列積の結果を PSUM から直接読んで関数をかけても時間は増えないと分かる。

列の数を 2 倍の 1,024 列にした測定もある。relu を SBUF から 256 回かけて 143.0 µs だった。512 列の 88.4 µs との差の 54.6 µs を 256 回で割ると、512 列を足すごとに命令 1 回が約 0.21 µs 長くなる。時間が列の数に対して直線で増えると仮定すると、列の数が $F$ の命令 1 回の時間は、µs の単位で次の式になる。

$$
T_{\text{ScalarE}} \approx 0.12 + 0.21 \times \frac{F}{512}
$$

0.12 µs は、512 列の約 0.33 µs から約 0.21 µs を引いた、列の数によらない固定の部分である。測ったのは FP32 の 512 列と 1,024 列の 2 点だけなので、この直線は外挿であることに注意する。「2 つの演算器の役割」の表の 1.2 GHz と 1 サイクル 128 要素から素朴に見積もると、512 列の命令 1 回は $512 \div 1.2\,\text{GHz} \approx 0.43$ µs になる。測った約 0.33 µs はこの見積もりより短く、1 サイクルに 1 列という読み方は、この命令の時間の下限としては使えない。

VectorE は、同じ nki-roofline で、$[128, 2048]$ の要素どうしの掛け算を 256 回して測った。

| データ型 | 時間 | 命令 1 回 | 1 サイクルあたりの要素 |
|---|---|---|---|
| FP32 | 302.5 µs | 約 1.17 µs | 約 233 |
| BF16 | 166.8 µs | 約 0.64 µs | 約 427 |

表のとおり、2,048 列では BF16 の実行時間は FP32 の約 55% だった。FP32 は 1 サイクルに約 233 要素で、「2 つの演算器の役割」の表の FP32 の 256 要素の約 91% である。BF16 は約 427 要素で、同じ表の BF16 の 512 要素の約 83% である。列を 512 にした測定では、FP32 が 96.1 µs、BF16 が 62.8 µs で、カーネルの時間の比は約 1.5 倍に縮まった。2,048 列と 512 列の差を取って固定の時間を除くと、1 サイクルあたり FP32 で約 254 要素、BF16 で約 504 要素になり、公開の値の約 99% と約 98% に届く。`tensor_tensor` の時間は、次の式で見積もれる。

$$
T_{\text{VectorE}} \approx \frac{128 \times F}{W \times 0.96\,\text{GHz}} + t_0
$$

$F$ は列の数、$W$ は 1 サイクルあたりの要素の上限で、公開の値の FP32 なら 256、BF16 なら 512 を使う。$t_0$ は命令ごとの固定の時間で、2,048 列の測定から FP32 で約 0.10 µs、BF16 で約 0.11 µs と求まり、0.96 GHz で約 100 サイクルにあたる。

# ワークショップ: 関数の種類と並びを変えて測る

:::message alert
**目標**: ScalarE の命令 1 回の時間が、関数の種類にも、silu のあとに exp をかけるような並び順にもよらないことを実機で確かめる。
:::

:::message
**問い**: ここまでの測定は同じ関数を 256 回続けたものだった。命令ごとに違う関数を使うと余分な時間がかかるかを確かめるには、どんなカーネルを用意して、何を比べればよいだろうか。
:::

:::details 答えの一例
同じ形のループの中で、関数の並べ方だけが違う 3 つのケースを用意し、どれも起動を含む全体の時間から 第 11 章 の起動の約 16 µs を引いて 256 で割り、命令 1 回の時間に直して比べる。3 つがそろえば、関数の種類も並び順も時間を決めないと言える。

`act_sequence` というカーネルで、関数ごとに違う命令を 256 回出せる。

```python
def act_sequence(a, ops=("relu",), reps=256):
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=a)
    y = nl.ndarray((P, 2, a.shape[1]), dtype=a.dtype, buffer=nl.sbuf)
    for i in range(reps):
        nisa.activation(dst=y[:, i % 2, :], op=ACTS[ops[i % len(ops)]], data=x)
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=y[:, (reps - 1) % 2, :])
    return out
```

[kernels/extras.py の act_sequence](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L13-L26)

`P` は 128、`ACTS` は関数の名前から NKI の関数を引く辞書である。`ops` は関数の名前の組で、`i` 番目の命令は `ops[i % len(ops)]` の関数を使う。`ops=("relu", "exp")` なら relu と exp を命令ごとに交互にかける。書き込み先の `y` は 2 つの区画を持ち、命令ごとに交互に書く。出力には、最後の命令が書いた区画を写す。`act_seq_relu` は relu を 256 回、`act_seq_exp` は exp を 256 回、`act_seq_relu_exp` は relu と exp を交互に 256 回出すケースである。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 3 つのケースを実行し、結果の JSON を `/tmp/nkiw-09c.jsonl` に書く。2 つ目のコマンドで、起動を引いて 256 で割った命令 1 回の時間を計算する。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-09c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-09c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r act_seq_relu act_seq_exp act_seq_relu_exp 2>/dev/null" | tee /tmp/nkiw-09c.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH = 16.0
REPS = 256
naive = 512 / 1.2e9 * 1e6
print(f"launch ~= {LAUNCH:.1f} us, reps = {REPS}, 1 cycle/col naive estimate for 512 cols = {naive:.3f} us")
print(f"{'case':20} {'correct':>7} {'measured[us]':>13} {'per instr[us]':>14}")
rows = []
for line in open("/tmp/nkiw-09c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    per = (t - LAUNCH) / REPS
    rows.append(per)
    print(f"{r['case']:20} {str(r['correct']):>7} {t:13.1f} {per:14.3f}")
print(f"spread across cases = {max(rows) - min(rows):.3f} us")
EOF
```
:::

コマンドの結果の一例を示す。`measured` が起動を含む 20 回の平均で、`per instr` がそこから起動の約 16 µs を引いて 256 で割った、命令 1 回の時間である。最後の行が 3 ケースの `per instr` の最大と最小の差である。

```text
launch ~= 16.0 us, reps = 256, 1 cycle/col naive estimate for 512 cols = 0.427 us
case                 correct  measured[us]  per instr[us]
act_seq_relu            True         100.5          0.330
act_seq_exp             True         100.7          0.331
act_seq_relu_exp        True         100.4          0.330
spread across cases = 0.002 us
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

3 ケースの `per instr` はどれも約［ア］µs で、最大と最小の差は約［イ］µs しかない。これは、公開の値を 1 サイクルに 1 列と読んだ素朴な見積もりの約［ウ］µs より［エ］。したがって、この範囲では、ScalarE で使う関数の種類も、関数の並べ方も、命令 1 回の時間を［オ］。
:::

:::details 答えと解説
［ア］は 0.33、［イ］は 0.002、［ウ］は 0.43、［エ］は短い、［オ］は決めない、である。

0.002 µs は 256 回ぶんの差を 256 で割った値よりもさらに小さく、関数を切り替える 1 回の時間は、あってもこの大きさより小さい。0.33 µs は nki-roofline の測定と同じ値で、1 サイクルに 1 列という読み方から出る 0.43 µs の下限としては使えないことを、別の測り方でも裏づけている。

同じ形の測定は、第 27 章 の `two_engines` というカーネルの ScalarE だけを動かすケースでもできる。$[128, 512]$ の FP32 に relu を 256 回かけ、1 つの物理コアで 102.0 µs になる。起動の 16 µs を引いて 256 回で割ると、命令 1 回は $(102.0 - 16) \div 256 \approx 0.34$ µs である。このカーネルは入力 3 つの DMA と出力 2 つの DMA を含み、コピーのカーネルより前後の仕事が多いので、0.34 µs は多めに出た値である。2 つの測定はどちらも、512 列の命令 1 回が約 0.33 µs から約 0.34 µs であることを示していて、1 サイクルに 1 列という素朴な見積もりの約 0.43 µs より短い。読み方のどこが実際と違うのかは、公開の文書からは確かめられなかった。この本では、ScalarE の命令 1 回の時間として、測定の値である約 0.33 µs を使う。
:::

# 結果の考察

4 つの関数を 256 回ずつ続けて測ると、関数の種類による差はほとんど見えず、関数を途中で切り替えても時間は変わらなかった。これは、第 21 章 で 1 回だけ呼び出して測ったときには起動とデータ転送に隠れて見えなかった、ScalarE の命令そのものの時間を、繰り返して測る方法では取り出せることを示している。前後の仕事が違う別のカーネルで同じ測り方を試しても近い値が得られ、この値をこの本では ScalarE の命令 1 回の時間として使う。

VectorE についても同じ測り方を試すと、要素どうしの演算 1 回の時間はデータ型で変わり、BF16 は FP32 よりずっと短い時間で終わった。1 サイクルで処理できる要素の数が、BF16 では FP32 の 2 倍あることに対応する。

まとめると、行列積のあとに続く計算のうち、出力の 1 要素が入力の 1 要素だけで決まる計算は ScalarE に、複数の要素を一緒に見る計算は VectorE に任せる。どちらの演算器も、128 個のパーティションを使い切ったときに最もよく働き、使うパーティションが少ないカーネルは、同じ命令でも実際より多くの時間がかかる。この差は 第 35 章 で測る。ScalarE は DMA の起動のキューも兼ねているので、計算の命令を続けて積むと、そのうしろに並ぶ DMA の起動が待たされると考えられるが、この本ではこの待ちを測っていない。

命令 1 回の時間が分かったので、次に聞くべきことは、複数の命令をどうつなぐかである。第 23 章 では、行列積の結果に ScalarE の関数をかける 2 つの演算を 1 つのカーネルにまとめ、間の結果を HBM に出さない書き方を測る。
