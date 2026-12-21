---
title: "1 回の呼び出しでは命令の時間が分からない"
---

# はじめに

配達の係に、材料を受け取ってから 1 皿を仕上げて渡すまでの時間を計ったとする。その時間には、材料が届くまでの待ち時間と、仕上げにかかる時間の両方が混ざっていて、1 皿だけを計ってもこの 2 つを分けることはできない。同じ係に同じ皿を 256 回続けて作らせ、最初の 1 回だけ材料を受け取らせれば、256 回ぶんの合計のうち待ち時間が占める割合はずっと小さくなり、仕上げそのものにかかる時間に近づく。

第 20 章 で見た ScalarE の活性化関数は、関数の種類によらず速いのか、それとも測り方のせいで差が見えていないだけなのか。この章では、カーネルを 1 回だけ呼び出す測り方をまず試し、その中に何が混ざっているかを見積もりと比べて確かめる。

# 1 回の呼び出しに混ざるもの

カーネルを 1 回だけ呼び出して測った時間には、カーネルの起動にかかる固定の時間、入力を読む DMA、命令そのものの時間、出力を書く DMA がすべてまとまって入っている。第 11 章 で測った、何もしないで写すだけのカーネルの起動はおよそ 16 µs だった。この固定の時間を引いて初めて、残りが入力と出力の DMA、そして命令そのものの時間に分かれる。関数をかける命令そのものがどれだけ速くても、起動と DMA がそれよりずっと大きければ、関数ごとの違いは測った時間にほとんど現れない。

# ワークショップ: 1 回だけ呼び出した時間を測る

:::message alert
**目標**: ScalarE の活性化関数は、種類によらずほぼ同じ時間で終わることを実機で確かめる。そのうえで、カーネルを 1 回だけ呼び出す測り方では、ScalarE の命令そのものの時間を取り出せないことを数で示す。
:::

:::message
**問い**: 5 つの活性化関数のうち 4 つを使った同じ形のカーネルを用意し、デバイスの時間を比べる。4 つの時間がそろっていたとして、それだけで「ScalarE は関数の種類によらず速い」と言い切ってよいだろうか。言い切る前に、ほかに何を計算して確かめればよいだろうか。
:::

:::details 答えの一例
`activation` のカーネルを $[128, 2048]$ の FP32 で、relu、silu、exp、square の 4 つの関数について測る。測った時間から 第 11 章 の起動の約 16 µs を引いた残りが、1 MiB の入力の DMA、ScalarE の命令 1 回、1 MiB の出力の DMA の 3 つにどれだけ配分できるかを見積もり、残りの時間とつじつまが合うかを確かめる。つじつまが合わなければ、この測り方では ScalarE の命令そのものの時間を取り出せていないことになる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 4 つのケースをコンテナの中で実行し、結果の JSON を `/tmp/nkiw-09b.jsonl` に書く。2 つ目のコマンドで、その JSON から DMA と ScalarE の見積もりを計算し、実測の残りと並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-09b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-09b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r act_relu act_silu act_exp act_square 2>/dev/null" | tee /tmp/nkiw-09b.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH = 16.0
BW = 407e9
BYTES = 128 * 2048 * 4
dma_2x = 2 * BYTES / BW * 1e6
scalar_1cycle = 2048 / 1.2e9 * 1e6
est_sum = dma_2x + scalar_1cycle
print(f"launch ~= {LAUNCH:.1f} us, DMA x2 >= {dma_2x:.2f} us, ScalarE 1 cycle/col estimate = {scalar_1cycle:.2f} us, estimate sum = {est_sum:.2f} us")
print(f"{'case':12} {'correct':>7} {'measured[us]':>13} {'minus launch[us]':>17} {'estimate sum[us]':>17} {'excess[us]':>11}")
for line in open("/tmp/nkiw-09b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    rem = t - LAUNCH
    excess = est_sum - rem
    print(f"{r['case']:12} {str(r['correct']):>7} {t:13.1f} {rem:17.1f} {est_sum:17.2f} {excess:11.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`correct` が `true` なら、デバイスの結果が NumPy の答えと決めた誤差の範囲で一致している。`measured` がデバイスの時計で 20 回測った平均の時間で、`minus launch` がそこから起動の約 16 µs を引いた残りである。`estimate sum` が、1 MiB の DMA 2 回と ScalarE の 1 サイクル 1 列の見積もりを足した値で、`excess` がその見積もりの合計が `minus launch` をどれだけ超えるかである。

```text
launch ~= 16.0 us, DMA x2 >= 5.15 us, ScalarE 1 cycle/col estimate = 1.71 us, estimate sum = 6.86 us
case         correct  measured[us]  minus launch[us]  estimate sum[us]  excess[us]
act_relu        True          21.6               5.6              6.86        1.26
act_silu        True          21.6               5.6              6.86        1.26
act_exp         True          21.7               5.7              6.86        1.16
act_square      True          21.6               5.6              6.86        1.26
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

4 つの関数の `measured` の差は［ア］µs 以内である。`minus launch` の残り約 5.6 µs に対して、DMA 2 回と ScalarE の素朴な見積もりを足した `estimate sum` は約［イ］µs で、残りより［ウ］。したがって、この測り方では ScalarE の命令そのものの時間を［エ］。
:::

:::details 答えと解説
［ア］は 0.1、［イ］は 6.9、［ウ］は大きい、［エ］は取り出せない、である。

4 つの関数はどれも `minus launch` が 5.6 µs から 5.7 µs の範囲に収まり、関数の種類による差はほとんど見えない。しかし `estimate sum` の約 6.9 µs は、この残りをすでに超えている。見積もりの内訳である DMA 2 回と ScalarE 1 回を、実測の残りの中に過不足なく収めることができないということである。超える理由の 1 つは、引いた約 16 µs そのものが 第 11 章 の $[128, 512]$ のコピーのカーネルの時間で、その中に 256 KiB の DMA が 2 回含まれ、起動だけの時間より大きいことである。つまり約 5.6 µs は、コピーのカーネルと比べて増えた時間であり、DMA と ScalarE の時間をそのまま足したものではない。このカーネルの時間の大半は起動と DMA が占めていて、ScalarE の命令 1 回そのものの時間をこの測り方から取り出すことはできない。
:::

# 結果の考察

この章の本質は、カーネルを 1 回だけ呼び出して測った時間には、起動の固定の時間、入力と出力を運ぶ DMA、命令そのものの時間がすべて混ざっていて、測った値だけからは命令そのものの時間を取り出せないことである。4 つの活性化関数を測ると時間はほとんどそろっていたが、起動と DMA を差し引いた残りに対して DMA と命令の素朴な見積もりを足すと、その合計がすでに残りを超えてしまい、内訳を割り切れなかった。

関数の種類による差が見えなかったのは、ScalarE が実際に関数によらず速いからなのか、それとも起動と DMA に隠れて見えていないだけなのかは、この測り方では区別できない。命令そのものの時間を見るには、データを運ぶのを 1 回で済ませ、同じ命令を何度も続けて、その合計を繰り返しの回数で割る必要がある。第 22 章 では、この測り方で ScalarE と VectorE の命令 1 回の時間を求める。
