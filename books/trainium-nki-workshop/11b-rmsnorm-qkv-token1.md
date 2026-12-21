---
title: "RMSNorm と QKV 射影の融合をトークン 1 個で測る"
---

# はじめに

第 26 章 で読んだ `rmsnorm_qkv` は、正規化した値を HBM に出さずに転置と行列積へ渡す。この転置そのものは新しく足した命令であり、HBM への往復を消した分だけ得をしても、転置の分だけ損をするかもしれない。この章では、トークン数がいちばん小さい場合でこのカーネルを実際に動かし、融合と往復のどちらが速いか、そしてその差を運ぶバイト数だけで説明できるかを確かめる。

# ワークショップ: トークン 1 個で測る

:::message alert
**目標**: トークン 1 個という、いちばん小さい場合でも融合が効くこと、そしてその効き目が往復のバイト数ではまったく説明できないことを実機で確かめる。
:::

:::message
**問い**: トークン 1 個のとき、往復させる正規化後の `y` は $[1, 4096]$ の BF16 で、書いて読む 2 回ぶんのバイト数は何バイトだろうか。第 3 章 の約 407 GB/s で割った下限と、`rmsnorm_qkv_fused_t1`、`rmsnorm_qkv_hbm_t1` の実測の差を比べると、どちらが大きいだろうか。
:::

:::details 答えの一例
$y$ は $4{,}096 \times 2\ \text{B} = 8$ KiB で、書いて読むので 16 KiB を運ぶ。約 407 GB/s で割ると、下限は 1 µs よりずっと小さくなるはずである。$H = 4{,}096$、$N = 384$、入力は FP32、重みは BF16 のまま、この下限を実測の差と比べる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドでトークン 1 個の 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-11a.jsonl` に書く。2 つ目のコマンドで、16 KiB の往復から決まる下限と実測の差を比べる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-11a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-11a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r rmsnorm_qkv_fused_t1 rmsnorm_qkv_hbm_t1 2>/dev/null" | tee /tmp/nkiw-11a.jsonl
```

```bash
python3 - <<'EOF'
import json
BW = 407e9
ROUND_TRIP_BYTES = 16 * 1024
bound = ROUND_TRIP_BYTES / BW * 1e6
rows = {}
for line in open("/tmp/nkiw-11a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r
    print(f"{r['case']:24} correct={r['correct']} measured[us]={r['device_us_mean']:.1f}")
diff = rows["rmsnorm_qkv_hbm_t1"]["device_us_mean"] - rows["rmsnorm_qkv_fused_t1"]["device_us_mean"]
print(f"round trip bound[us] = {bound:.4f}, measured diff[us] = {diff:.2f}, explained by bytes = {bound / diff:.4f}")
EOF
```
:::

コマンドの結果の一例を示す。`measured` が起動を含む 20 回の平均、比べる値は NumPy で RMSNorm を計算し BF16 に丸めてから重みを掛けたものである。`round trip bound` が 16 KiB の往復から計算した下限、`measured diff` が往復させた場合と融合した場合の実測の差、`explained by bytes` が下限を差で割った割合である。

```text
rmsnorm_qkv_fused_t1    correct=True measured[us]=41.3
rmsnorm_qkv_hbm_t1      correct=True measured[us]=44.5
round trip bound[us] = 0.0403, measured diff[us] = 3.20, explained by bytes = 0.0126
```

:::message
**穴埋め問題**: 結果を読んで、空欄を埋めよう。

16 KiB の往復から計算した下限は約［ア］µs で、実測の差 3.2 µs の約［イ］% にしかならない。残りの［ウ］%近くは、バイト数では説明できない。
:::

:::details 答えと解説
［ア］は 0.04、［イ］は 1、［ウ］は 99、である。

トークン 1 個では運ぶバイト数そのものが小さすぎて、帯域で割った下限はほぼ 0 に等しい。それでも実測の差は 3.2 µs ある。往復の 2 回の DMA が終わるまで転置と行列積を始められないことによる待ち時間と考えられるが、内訳はこの測り方では分けていない。
:::

# 結果の考察

この章の本質は、積み方が食い違う 2 つの処理を 1 つのカーネルにまとめるとき、チップの上で積み直す命令そのものが新しく必要になり、その命令の分だけ融合の効き目がバイト数の勘定から外れることである。トークン数がいちばん小さい場合で試すと、往復させるデータの量は極めて小さく、帯域から決まる時間の下限はほぼ 0 に等しかった。それでも融合と往復では測った時間に差があり、その差は運ぶ量ではなく、HBM への書き込みと読み戻しが終わるまで後ろの転置と行列積を始められないという、依存の鎖の待ち時間で説明できる。

トークン数がいちばん小さい場合は、128 個あるパーティションのうち 1 個しかデータを持たない、極端なケースでもある。トークンの数を増やすと、運ぶデータの量は増えるが、ScalarE や VectorE の 1 回の命令が同時に使うパーティションの数も増える。第 28 章 では、トークン数を増やして測り、時間がどれだけ増えるか、そして往復させた場合との差がどう変わるかを見る。
