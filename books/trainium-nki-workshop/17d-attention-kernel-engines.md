---
title: "attention の 1 ステップをエンジンごとに見積もる"
---

# はじめに

第 47 章 で、クエリのブロックとキーのブロックの組 1 つにかかる時間が、系列の長さによらずほぼ一定であることを見た。この章では、1 ステップの残りの命令を読み、TensorE、ScalarE、DMA のそれぞれにかかる時間を見積もって、この一定の時間がどこから来ているのかを確かめる。

# models.attention の後半を読む

```python
            al = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=al, op=nl.exp, data=m, bias=neg)
            nisa.scalar_tensor_tensor(dst=l, data=l, op0=nl.multiply, operand0=al, op1=nl.add, operand1=rs)
            pT = nl.ndarray((P, CW // P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            for t in range(CW // P):
                pt = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=pt, data=p[:, t * P:(t + 1) * P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=pT[:, t, :], src=pt, engine=nisa.engine.vector)
            po = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.psum)
            for t in range(CW // P):
                vt = nl.ndarray((P, d), dtype=v.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=vt, src=v[kj * CW + t * P:kj * CW + (t + 1) * P, :])
                nisa.nc_matmul(dst=po, stationary=pT[:, t, :], moving=vt, accumulate=t > 0)
            nisa.scalar_tensor_tensor(dst=o, data=o, op0=nl.multiply, operand0=al, op1=nl.add, operand1=po)
            nisa.tensor_copy(dst=m, src=mn, engine=nisa.engine.vector)
        rl = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rl, data=l)
        nisa.tensor_scalar(dst=o, data=o, op0=nl.multiply, operand0=rl, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out[qi * P:(qi + 1) * P, :], src=o)
    return out
```

[kernels/models.py の attention の後半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L136-L155) から引用した。割り引きの倍率 $\alpha$ を ScalarE で計算する。`data=m` に `bias=neg` を足して指数を取れば $e^{m - m'}$ になる。続けて指数の和を更新する。次に計算する $p V$ はキーの方向に縮約するので、partition がキーになるように `p` を 128 列ずつ 4 回 TensorE で転置して `pT` を作り、結果は PSUM に出るので VectorE で SBUF に写す。そのあと、4 つの 128 キーの小片について `pT` を stationary、バリューの小片を moving にした行列積を PSUM の `po` に積み上げる。`accumulate=t > 0` は、第 34 章 で見た、最初だけ上書きして残りを足す指定である。出力を更新し、最大値を置き換えて次のブロックへ進む。すべてのキーのブロックが終わったら `l` の逆数を取って `o` に掛け、$o / \ell$ を作る。割り算はクエリのブロックごとに 1 回だけで、ブロックごとには行わない。

すでに埋め込まれている工夫が 3 つ見える。割り算を最後まで遅らせ、正規化前の出力を積み上げてから 1 回だけ逆数を掛けること。$1/\sqrt{d}$ を掛ける、最大値を引く、指数を取る、行の和を取るという 4 つを ScalarE の 1 命令にまとめ、VectorE の負担を増やさないこと。転置する `p` を bf16 にして、PSUM に出る結果も SBUF に写す量も半分にすることである。

![models.attention の 1 ステップの命令を、依存の順に縦に並べた図。TensorE の QK から始まり、VectorE の最大値、ScalarE の exp と行の和、TensorE の 4 回の transpose、VectorE のコピー、TensorE の 4 回の pv、VectorE の出力の更新までが 1 本につながる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/flash-chain-ja.png)
*図 48-1: models.attention の 1 ステップ、命令を依存の順に並べる*

図のとおり、1 ステップの命令はほとんどが前の命令の結果を使う。最大値を取るにはスコアが要り、指数を取るには新しい最大値が要り、transpose には `p` が要り、$p V$ には `pT` が要り、出力の更新には `po` と $\alpha$ が要る。依存のない仕事ならエンジンどうしで重なるが、ここでは計算の命令が前の命令の結果を待つので重ならず、時間が足し合わさる。さらに、次のステップの `mn` から後ろは前のステップが書いた `m` を使うので、同じクエリのブロックの中では最大値の更新から後ろはステップどうしも順番にしか進めない。

# ワークショップ: エンジンごとの見積もりと実測を比べる

:::message alert
**目標**: TensorE・ScalarE・DMA の命令ごとの時間を実機の別のケースから見積もり、それを単純に足した値が 1 ステップの実測に近いことを確かめる。
:::

:::message
**問い**: 1 ステップの TensorE は 512 列の行列積 1 回と 128 列の transpose 4 回、128 列の行列積 4 回を合わせて 1536 列、ScalarE は 512 列の指数関数 1 回、DMA はキーの 128 KiB が 1 命令、バリューの 32 KiB が 4 命令である。これらを実機の別のケースの時間から見積もり、第 47 章 で取り出した 1 ステップの実測と比べるには、どのケースの、どの値を使えばよいだろうか。
:::

:::details 答えの一例
TensorE は 512 列の行列積 1 回の時間を測った `matmul_rate_bf16` を使い、時間が列の数に比例すると仮定して 1536 列に引き伸ばす。ScalarE は 512 列の指数関数を測った `act_seq_exp` をそのまま使う。DMA はキーと同じ 128 KiB の命令を測った `stream_p128_c256_contiguous` を 1 回分、バリューと同じ 32 KiB の命令を測った `stream_p128_c64_contiguous` を 4 回分として足す。3 つを合わせた見積もりと、`attention_s512`、`attention_s2048` の 1 ステップあたりの実測を比べれば、比が 1 に近いかどうかが分かる。
:::

:::details テストコマンド
付録の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドで 6 つのケースを実行し、結果の JSON を `/tmp/nkiw-17d.jsonl` に書く。2 つ目のコマンドで、エンジンごとの見積もりと 1 ステップの実測を比べる。1 つ目のコマンドの次の行は、起動の固定費として `copy_f512` を同じクラスタで測り、`/tmp/nkiw-launch.jsonl` に書く。表のスクリプトは、引く固定費をこのファイルから読む。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_rate_bf16 act_seq_exp stream_p128_c256_contiguous stream_p128_c64_contiguous attention_s512 attention_s2048 2>/dev/null" | tee /tmp/nkiw-17d.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
startup = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
REPS = {"matmul_rate_bf16": 1024, "act_seq_exp": 256, "stream_p128_c256_contiguous": 128, "stream_p128_c64_contiguous": 512}
rows = {}
for line in open("/tmp/nkiw-17d.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r

per_matmul512 = (rows["matmul_rate_bf16"]["device_us_mean"] - startup) / REPS["matmul_rate_bf16"]
per_exp = (rows["act_seq_exp"]["device_us_mean"] - startup) / REPS["act_seq_exp"]
per_dma_key = (rows["stream_p128_c256_contiguous"]["device_us_mean"] - startup) / REPS["stream_p128_c256_contiguous"]
per_dma_value = (rows["stream_p128_c64_contiguous"]["device_us_mean"] - startup) / REPS["stream_p128_c64_contiguous"]

tensore = per_matmul512 * (1536 / 512)
scalare = per_exp
dma = 1 * per_dma_key + 4 * per_dma_value
estimate = tensore + scalare + dma
print(f"per 512-col matmul = {per_matmul512:.3f} us, per exp = {scalare:.3f} us, per 128KiB DMA = {per_dma_key:.3f} us, per 32KiB DMA = {per_dma_value:.3f} us")
print(f"TensorE(1536 cols) = {tensore:.2f} us, ScalarE(1 exp) = {scalare:.2f} us, DMA(1 key + 4 value) = {dma:.2f} us, estimate total = {estimate:.2f} us")

steps = {"attention_s512": 4, "attention_s2048": 64}
print(f"{'case':18} {'correct':>7} {'steps':>6} {'measured[us]':>13} {'per_step[us]':>13} {'per_step/estimate':>18}")
for case, n in steps.items():
    r = rows[case]
    t = r["device_us_mean"]
    per = (t - startup) / n
    print(f"{case:18} {str(r['correct']):>7} {n:6d} {t:13.1f} {per:13.2f} {per / estimate:18.2f}")
EOF
```
:::

コマンドの結果の一例を示す。1 行目と 2 行目がエンジンごとの見積もりの内訳、その下が 1 ケース 1 行の表である。`per_step` が 1 ステップあたりの実測、最後の列がエンジンごとの見積もりの合計に対する比である。

```text
per 512-col matmul = 0.219 us, per exp = 0.331 us, per 128KiB DMA = 0.556 us, per 32KiB DMA = 0.480 us
TensorE(1536 cols) = 0.66 us, ScalarE(1 exp) = 0.33 us, DMA(1 key + 4 value) = 2.48 us, estimate total = 3.46 us
case               correct  steps  measured[us]  per_step[us]  per_step/estimate
attention_s512        True      4          31.4          3.85               1.11
attention_s2048       True     64         235.2          3.42               0.99
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

エンジンごとの見積もりの合計のうち、最も大きいのは［ア］で、1 ステップの見積もりの約［イ］割を占める。$S = 2048$ の 1 ステップあたりの実測は、この見積もりの合計の約［ウ］倍で、ほぼ一致する。
:::

:::details 答えと解説
［ア］は DMA、［イ］は 7、［ウ］は 0.99 である。

DMA の見積もり 2.48 µs は、TensorE の 0.66 µs と ScalarE の 0.33 µs を合わせた 0.99 µs よりずっと長く、見積もりの合計 3.46 µs の約 7 割を占める。$S = 2048$ の比が 0.99 とほぼ 1 に一致することは、TensorE・ScalarE・DMA を単純に足すモデルが測った時間の大きさを説明できることを示す。ただし、これは小さな DMA 命令の固定費が時間の大半を占める証拠にはならない。キーとバリューの読み込みは計算の結果に依存しないので計算と重なる余地があり、見積もりに入れていない 10 個ほどの小さな命令もあるからである。
:::

# 結果の考察

この章の本質は、1 ステップでかかる時間が、演算やメモリの帯域の上限から出した下限ではなく、小さな DMA 命令 1 つずつにかかる固定の費用と、命令どうしが前の結果を待つ依存の連なりで決まっているという仮説である。ワークショップでは、TensorE・ScalarE・DMA のそれぞれにかかる時間を別のケースから見積もり、単純に足した値が実測に近いことを確かめた。ただしこの一致は、小さな DMA 命令の固定費が時間の大半を占める証拠にはならない。見積もりに入っていない小さな命令が複数あり、キーとバリューの読み込みは計算の結果に依存しないので、計算と重なる余地も残っているからである。

縮める余地は 2 つ考えられる。1 つは、キーとバリューをコアの中のメモリに置いたままにして、ステップごとの DMA 命令をなくすことである。もう 1 つは、互いに独立な別のクエリのブロックの計算を交互に進めて、一方が演算器を使っている間にもう一方がメモリの転送をする余地を作ることである。どちらもこの本では測っていない。

次の章では、同じ DMA、TensorE、ScalarE、VectorE、transpose、PSUM の使い方を、MoE の expert という別のカーネルでもう一度たどる。
