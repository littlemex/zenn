---
title: "ScalarE と VectorE の命令 1 回の時間"
---

# はじめに

前の章で測った味付け担当者の時間は、ほとんどが皿の配達を待つ時間だった。担当者の本当の手際を知りたければ、皿を 1 回だけ届け、同じ味付けを 256 回続けてもらえばよい。全体の時間から準備と配達の時間を引き、残りを 256 で割ると、味付け 1 回の時間になる。準備の時間は 256 回で割るだけでは消えきらないので、先に引いておくことが大切である。この章では、この測り方で ScalarE と VectorE の命令 1 回の時間を取り出し、味付けの種類や並び順を変えても時間が延びないかを確かめる。

# 命令を重ねて測る

ScalarE そのものの時間を測るには、データを 1 回だけ運び、同じ命令を何度も続ける必要がある。この測定は、この本のケースとは別の [nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md) で行った。$[128, 512]$ の FP32 の配列に関数を 256 回かけ、neuron-explorer でデバイスの時間を取った。neuron-explorer の時間はカーネルの起動を含まず、何もしないカーネルで 3.0 µs だった。測った単位は論理コア 1 個で、2 つの物理コアが同じ仕事をする。

| 関数 | relu | silu | gelu | exp | square | copy |
|---|---|---|---|---|---|---|
| SBUF から読む | 88.4 µs | 88.6 µs | 88.4 µs | 88.4 µs | 88.4 µs | 100.2 µs |
| PSUM から読む | 84.3 µs | 84.2 µs | 84.4 µs | 84.3 µs | 84.3 µs | 95.9 µs |

relu、silu、gelu、exp、square の差は 0.2 µs 以内だった。silu や gelu は relu より複雑な式だが、ScalarE の上では同じ時間で計算された。時間がそろうと言えるのは、ここで測った 5 つの関数についてである。copy は約 12 µs、約 13% 長く、理由はこの測定からは分からない。何もしないカーネルの 3.0 µs を引いて 256 回で割ると、FP32 の $[128, 512]$ に関数をかける ScalarE の命令 1 回は $(88.4 - 3.0) \div 256 \approx 0.33$ µs である。この値は、命令を続けて出したときの 1 回あたりの平均である。PSUM から読むと SBUF から読むより約 4 µs 短く、PSUM から直接読んで関数をかけても時間は増えないと分かる。

列の数を 2 倍の 1,024 列にした測定もある。relu を SBUF から 256 回かけて 143.0 µs だった。512 列の 88.4 µs との差の 54.6 µs を 256 回で割ると、512 列を足すごとに命令 1 回が約 0.21 µs 長くなる。時間が列の数に対して直線で増えると仮定すると、列の数が $F$ の命令 1 回の時間は、µs の単位で次の式になる。

$$
T_{\text{ScalarE}} \approx 0.12 + 0.21 \times \frac{F}{512}
$$

0.12 µs は、512 列の約 0.33 µs から約 0.21 µs を引いた、列の数によらない固定の部分である。測ったのは FP32 の 512 列と 1,024 列の 2 点だけで、2 点を通る直線は必ず引けるため、直線で増えるかはこの測定だけでは分からない。512 列より少ない場合や 1,024 列より多い場合は特に注意する。

第 21 章 の表の 1.2 GHz・1 サイクル 128 要素は、配列の 1 列が 128 パーティションに並ぶことから 1 サイクルに 1 列と読め、512 列には $512 \div 1.2\,\text{GHz} \approx 0.43$ µs かかる計算になる。これは列に比例する時間の見積もりなので、比べる相手は約 0.33 µs ではなく式の傾きの約 0.21 µs である。測った傾きは見積もりの半分で、1 サイクルに約 2 列を処理した計算になる。理由は公開の文書からは確かめられず、この本では測った式を使う。

VectorE は、同じ nki-roofline で、$[128, 2048]$ の要素どうしの掛け算を 256 回して測った。

| データ型 | 2,048 列 | 512 列 |
|---|---|---|
| FP32 | 302.5 µs | 96.1 µs |
| BF16 | 166.8 µs | 62.8 µs |

表のとおり、2,048 列では BF16 の実行時間は FP32 の約 55% だった。固定の時間は列の数によらず同じだと考えると、2 つの列数の時間を引き算すれば消える。FP32 では、増えた 1,536 列に $(302.5 - 96.1) \div 256 \approx 0.81$ µs かかった。VectorE のクロックの 0.96 GHz で数えると約 774 サイクルなので、$128 \times 1536 \div 774 \approx 254$ 要素になる。BF16 も同じ計算で約 504 要素になり、第 21 章 の表の公開の値の約 99% と約 98% に届く。`tensor_tensor` の時間は、次の式で見積もれる。

$$
T_{\text{VectorE}} \approx \frac{128 \times F}{W \times 0.96\,\text{GHz}} + t_0
$$

$F$ は列の数、$W$ は 1 サイクルあたりの要素の上限で、公開の値の FP32 なら 256、BF16 なら 512 を使う。$t_0$ は命令ごとの固定の時間で、2,048 列の測定から FP32 で約 0.10 µs、BF16 で約 0.11 µs と求まり、0.96 GHz で約 100 サイクルにあたる。

# ワークショップ: 関数の種類と並びを変えて測る

:::message alert
**目標**: ScalarE の命令 1 回の時間が、relu と exp で変わらず、2 つの関数を命令ごとに切り替えても延びないことを実機で確かめる。
:::

:::message
**問い**: ここまでの測定は同じ関数を 256 回続けたものだった。命令ごとに違う関数を使うと余分な時間がかかるかを確かめるには、どんなカーネルを用意して、何を比べればよいだろうか。
:::

:::details 答えの一例
同じ形のループで関数の並べ方だけが違う 3 つのケースを用意し、起動を引いて 256 で割った命令 1 回の時間を比べる。式から全体の時間は $14.4 + 256 \times 0.33 \approx 99$ µs になると予想できる。切り替えに時間がかからなければ、交互のケースは relu だけと exp だけの結果に一致するはずである。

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

`P` は 128、`ACTS` は関数の名前から NKI の関数を引く辞書である。`i` 番目の命令は `ops[i % len(ops)]` の関数を使い、`ops=("relu", "exp")` なら relu と exp を交互にかける。どの命令も同じ入力 `x` を読むので、relu の結果に exp をかけているのではなく、前の命令の結果を待たずに関数の切り替えだけを調べている。書き込み先の `y` は 2 つの区画を持ち、命令ごとに交互に書く。`act_seq_relu` は relu を 256 回、`act_seq_exp` は exp を 256 回、`act_seq_relu_exp` は relu と exp を交互に 256 回出すケースである。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目で 3 つのケースを実行し、結果の JSON を `/tmp/nkiw-09c.jsonl` に書く。2 つ目は `copy_f512` を測り、`/tmp/nkiw-launch.jsonl` に書く。3 つ目のスクリプトが、そこから起動を引いて 256 で割った命令 1 回の時間を計算する。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r act_seq_relu act_seq_exp act_seq_relu_exp 2>/dev/null" | tee /tmp/nkiw-09c.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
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

コマンドの結果の一例を示す。`measured` が起動を含む 20 回の平均で、`per instr` がそこから起動の約 14.4 µs を引いて 256 で割った、命令 1 回の時間である。最後の行が 3 ケースの `per instr` の最大と最小の差である。

```text
launch ~= 14.4 us, reps = 256, 1 cycle/col naive estimate for 512 cols = 0.427 us
case                 correct  measured[us]  per instr[us]
act_seq_relu            True          98.9          0.330
act_seq_exp             True          98.8          0.330
act_seq_relu_exp        True          99.0          0.330
spread across cases = 0.001 us
```

:::message
**穴埋め問題**: 結果の表を読み、必要なら計算して、空欄を埋めよう。

`act_seq_relu` の `measured` を、起動を引かずに 256 で割ると約［ア］µs、起動を引いてから割ると約［イ］µs になる。3 ケースの `per instr` の差は約［ウ］µs である。1.2 GHz の 1 サイクルの時間は約 0.0008 µs なので、この差はサイクル数にして約［エ］回ぶんにすぎない。したがって、関数の種類や切り替えによる差があるとは［オ］。
:::

:::details 答えと解説
［ア］は 0.39、［イ］は 0.33、［ウ］は 0.001、［エ］は 1、［オ］は言えない、である。

起動を引かずに割ると約 2 割長く見えるのは、256 回の繰り返しだけでは起動の影響が消えきらないからで、先に引いてから割る理由がここにある。3 ケースの差 0.001 µs は 1.2 GHz の 1 クロックにも満たず、関数を切り替える特別な時間があっても、この測定では見分けられない。

同じ形の測定は 第 29 章 の `two_engines` でも確かめられ、relu を 256 回かけると約 0.34 µs になる。前後の DMA が多いぶん約 0.33 µs より多めだが、どちらも約 0.43 µs より短い。列に比例する時間が 1 サイクルに約 2 列のペースで進むからで、この本では FP32 の $[128, 512]$ に関数をかける ScalarE の命令 1 回の時間として約 0.33 µs を使う。
:::

# 結果の考察

1 回だけ呼び出すカーネルでは、命令の時間は起動とデータ転送に隠れて見えない。同じ命令を何度も続け、1 回だけかかる時間を引いてから回数で割ると、命令そのものの時間が取り出せる。

この方法で測ると、ScalarE では relu と exp の時間に見分けられる差はなく、2 つを命令ごとに切り替えても時間は延びなかった。式が複雑な関数ほど遅いという感覚はここでは当てはまらない。時間を左右したのは関数の種類ではなく、命令 1 回で処理する列の数だった。VectorE ではデータ型も効き、1 サイクルに多くの要素を処理できる BF16 のほうが短い時間で終わった。

どちらの演算器でも、命令 1 回ごとに列の数によらない固定の時間がかかる。使うパーティションが少ないと命令 1 回で処理できる要素が減り、同じ量のデータに多くの命令が必要になって全体の時間が延びる。この差は 第 37 章 で測る。

命令 1 回の時間が分かったので、次の問いは、複数の命令をどうつなぐかである。第 24 章 では、行列積の結果に ScalarE の関数をかける 2 つの演算を 1 つのカーネルにまとめ、間の結果を HBM に出さない書き方を測る。
