---
title: "使う行を数えるカーネル"
---

# はじめに

第 49 章 で見た読み方は、どれも使う行の番号があらかじめ分かっている前提だった。使う行が実行時にしか分からないときは、まずどの行を使うかを調べて、行の番号の一覧を作る必要がある。この章では、0 でない要素を数える NKI の命令を見て、数える時間がどれだけかかり、それが読む時間を減らす効果とつり合うかどうかを実機で確かめる。

# 使う行を数える

ReLU² の expert なら、$h$ の列のうち 0 でない列の番号の一覧を作ればよい。NKI には、0 でない要素の位置と個数を書き出す `nonzero_with_count` がある。

```python
    for i in range(reps):
        nisa.nonzero_with_count(dst=d[:, i % 2, :], src=s, index_offset=0, padding_val=-1)
    c = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c, src=d[:, (reps - 1) % 2, F:F + 1], engine=nisa.engine.vector)
```

[数えるカーネル](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L208-L211) は、SBUF に置いた $[128, F]$ の FP32 に `nonzero_with_count` を 16 回当てる。入力は、要素の約 75% を 0 にした乱数である。命令は 0 でない要素の番号を並べ、その後ろの位置 $F$ に個数を書く。この命令は GpSimd という汎用のエンジンで動き、NeuronCore-v3 では partition 0、16、32、…、112 の 8 個だけを処理する。

# ワークショップ: 数える時間と読む時間を比べる

:::message alert
**目標**: `nonzero_with_count` 1 回あたりの時間を測り、それが 第 49 章 で確かめた塊 1 個を読む時間の何個分にあたるかを実機で確かめる。
:::

:::message
**問い**: `count_nonzero_f512`、`count_nonzero_f2048`、`count_nonzero_f8192` の `device_us_mean` から 1 回あたりの時間を取り出し、塊 1 個を読む時間と比べるには、何を計算すればよいだろうか。
:::

:::details 答えの一例
16 回の合計から起動の固定の費用約 16 µs を引いて 16 で割れば、`nonzero_with_count` 1 回あたりの時間になる。塊 1 個を読む時間は、第 49 章 で使った `live_blocks_2_contiguous` と `live_blocks_8_contiguous` の時間の差を塊の数の差で割れば、このワークショップの中だけで計算できる。1 回あたりの数える時間をこの塊 1 個の時間で割れば、数える時間が塊何個分に相当するかが出る。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-19c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-19c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r count_nonzero_f512 count_nonzero_f2048 count_nonzero_f8192 live_blocks_2_contiguous live_blocks_8_contiguous 2>/dev/null" | tee /tmp/nkiw-19c.jsonl
```

```bash
python3 - <<'EOF'
import json
rows = {}
for line in open("/tmp/nkiw-19c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r

per_block_us = (rows["live_blocks_8_contiguous"]["device_us_mean"] - rows["live_blocks_2_contiguous"]["device_us_mean"]) / (8 - 2)
print(f"per_block[us] = {per_block_us:.2f}")
print()
print("count_nonzero: F と 16 回の合計、1 回あたりの時間")
print(f"{'F':>5} {'correct':>7} {'total16[us]':>11} {'per_call[us]':>12} {'blocks_equiv':>12}")
for f in [512, 2048, 8192]:
    r = rows[f"count_nonzero_f{f}"]
    t = r["device_us_mean"]
    per_call = (t - 16) / 16
    print(f"{f:5} {str(r['correct']):>7} {t:11.1f} {per_call:12.2f} {per_call / per_block_us:12.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`per_block[us]` が塊 1 個を読む時間、`per_call[us]` が `nonzero_with_count` 1 回あたりの時間、`blocks_equiv` がその時間を塊 1 個あたりの時間で割った値である。

```text
per_block[us] = 2.48

count_nonzero: F と 16 回の合計、1 回あたりの時間
    F correct total16[us] per_call[us] blocks_equiv
  512    True        45.4         1.84         0.74
 2048    True       116.0         6.25         2.52
 8192    True       399.6        23.98         9.65
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$F = 512$ の数える時間は塊 1 個の時間より［ア］。$F = 2048$ では塊［イ］個分、$F = 8192$ では塊［ウ］個分の時間がかかる。$F$ を 4 倍にするたびに `blocks_equiv` はおよそ［エ］倍に増える。
:::

:::details 答えと解説
［ア］は短い、［イ］は約 2.5、［ウ］は約 9.7、［エ］は 4 である。

$F = 512$ の `blocks_equiv` が 1 を下回るのは、数える時間が塊 1 個を読む時間より短いからである。$F$ を 4 倍にするたびに `blocks_equiv` もおよそ 4 倍になるのは、`nonzero_with_count` 1 回の時間が $F$ にほぼ比例するからである。数える時間が塊 1 個の時間の何個分かが分かれば、数えてから読む構成が、数えずに全部読む構成よりも読む塊の数を何個分減らせれば元が取れるかが分かる。使う行がコンパイルのときに決まっているなら、この数える時間そのものが要らない。
:::

# 結果の考察

どの行を使うかが実行時にしか分からないときは、まず `nonzero_with_count` で使う行の番号を数える必要があり、この数える時間にも費用がかかる。数える時間より、読まずに済む分の時間のほうが大きいときにだけ、数えてから読む意味がある。使う行がコンパイルのときに決まっているなら、数える命令も indirect DMA の上乗せも要らない。

第 51 章 では、この本がここまで扱ってきた型より精度を落とした型で、演算器と HBM の使い方がどう変わるかを見る。
