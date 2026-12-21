---
title: "attention カーネルの前半を命令ごとに読む"
---

# はじめに

第 42 章 で、online softmax のカーネルの実測が、演算とメモリの転送から出した下限から遠く離れていることを見た。演算と転送の量だけでは説明がつかないので、この章では、クエリのブロックとキーのブロックの組ごとに出る命令のうち前半を 1 つずつ読み、どの命令がどのエンジンで動くかを確かめる。後半は次の章で読む。

# models.attention の前半を読む

入力は、クエリとキーを転置した $[d, S]$ の `qt` と `kt`、バリューの $[S, d]$ の `v` で、どれも bf16 である。$d = 128$ で、$S$ は 512 の倍数とする。前の行で `scale` に $1/\sqrt{d}$ を入れ、HBM に $[S, d]$ の出力 `out` を確保している。`P` は 128 で SBUF と PSUM の partition の数、`CW` は 512 で fp32 が PSUM の 1 バンクに収まる列数である。

```python
    for qi in range(S // P):
        q = nl.ndarray((d, P), dtype=qt.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=q, src=qt[:, qi * P:(qi + 1) * P])
        m = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf); nisa.memset(dst=m, value=-3.0e38)
        l = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf); nisa.memset(dst=l, value=0.0)
        o = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.sbuf); nisa.memset(dst=o, value=0.0)
        for kj in range(S // CW):
            k = nl.ndarray((d, CW), dtype=kt.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=k, src=kt[:, kj * CW:(kj + 1) * CW])
            ps = nl.ndarray((P, CW), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=q, moving=k)
            mx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ps, axis=1)
            mn = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=mn, data=mx, op0=nl.multiply, operand0=scale, op1=nl.maximum, operand1=m)
            neg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=neg, data=mn, op0=nl.multiply, operand0=-1.0, engine=nisa.engine.vector)
            p = nl.ndarray((P, CW), dtype=nl.bfloat16, buffer=nl.sbuf)
            rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=p, op=nl.exp, data=ps, bias=neg, scale=scale, reduce_op=nl.add, reduce_res=rs)
```

[kernels/models.py の attention の前半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L116-L135) から、行末のコメントを除いて引用した。外側のループはクエリを 128 個ずつ進め、$[d, 128]$ として SBUF に読み込む。第 35 章 で見たとおり、ヘッドの次元 $d$ が partition に来る。続けて、クエリのブロックが持ち歩く `m`、`l`、`o` を用意する。`m` は最大値で最初は $-3 \times 10^{38}$ という小さな値、`l` は指数の和、`o` は正規化前の出力で、どちらも 0 にしておく。

内側のループはキーを 512 個ずつ進める。TensorE がクエリを stationary、キーを moving にした行列積を行い、PSUM に $[128, 512]$ のスコアを書く。まだ $1/\sqrt{d}$ は掛けていない。VectorE がキーの方向に最大値を取り、`scalar_tensor_tensor` が 1 命令で、ブロックの最大値に $1/\sqrt{d}$ を掛けてこれまでの最大値 `m` の大きいほうを取り、新しい最大値 `mn` にする。最後の `activation` は、PSUM のスコア `ps` に `scale` を掛けて `bias` の `neg` を足し、指数関数を取り、同じ命令の中でキーの方向の和を `rs` に書く。4 つの演算を 1 命令にまとめているので、ScalarE は PSUM を 1 回読むだけで済む。

# ワークショップ: 1 ステップあたりの時間を取り出す

:::message alert
**目標**: クエリブロックとキーブロックの組 1 つ分、つまり 1 ステップあたりの時間が、系列の長さ $S$ によらずほぼ一定であることを実機で確かめる。
:::

:::message
**問い**: `device_us_mean` から 第 11 章 の起動の固定費約 16 µs を引き、クエリブロックとキーブロックの組の数で割ると 1 ステップあたりの時間になる。$S = 512$ と $S = 2048$ でこれを計算し、比べるには、組の数をそれぞれいくつと置けばよいだろうか。
:::

:::details 答えの一例
$S = 512$ はクエリブロック 4 個とキーブロック 1 個で 4 ステップ、$S = 2048$ はクエリブロック 16 個とキーブロック 4 個で 64 ステップである。第 42 章 と同じ 2 つのケースの `device_us_mean` をこのステップ数で割れば、$S$ によらず 1 ステップあたりの時間が近いかどうかが分かる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドは 第 42 章 と同じ 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-17c.jsonl` に書く。2 つ目のコマンドで、1 ステップあたりの時間を取り出す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-17c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-17c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r attention_s512 attention_s2048 2>/dev/null" | tee /tmp/nkiw-17c.jsonl
```

```bash
python3 - <<'EOF'
import json
steps = {"attention_s512": 4, "attention_s2048": 64}
startup = 16.0
rows = {}
for line in open("/tmp/nkiw-17c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r
print(f"{'case':18} {'correct':>7} {'steps':>6} {'measured[us]':>13} {'per_step[us]':>13}")
pers = {}
for case, n in steps.items():
    r = rows[case]
    t = r["device_us_mean"]
    per = (t - startup) / n
    pers[case] = per
    print(f"{case:18} {str(r['correct']):>7} {n:6d} {t:13.1f} {per:13.2f}")
diff = pers["attention_s512"] - pers["attention_s2048"]
print(f"per_step diff (s512 - s2048) = {diff:.2f} us")
EOF
```
:::

コマンドの結果の一例を示す。`steps` がクエリブロックとキーブロックの組の数、`measured` が `device_us_mean`、`per_step` が起動の固定費を引いて `steps` で割った 1 ステップあたりの時間である。最後の行は $S = 512$ と $S = 2048$ の 1 ステップあたりの時間の差を示す。

```text
case               correct  steps  measured[us]  per_step[us]
attention_s512        True      4          31.4          3.85
attention_s2048       True     64         235.2          3.42
per_step diff (s512 - s2048) = 0.42 us
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

1 ステップあたりの時間は $S = 512$ で約［ア］µs、$S = 2048$ で約［イ］µs で、どちらも近い値である。2 つの差は約［ウ］µs しかない。
:::

:::details 答えと解説
［ア］は 3.85、［イ］は 3.42、［ウ］は 0.42 である。

1 ステップあたりの時間がほぼ一定であることは、1 ステップの中身が $S$ によらず同じ命令の並びでできていることと向きが合う。約 0.42 µs の差は、クエリの読み込み、3 回の `memset`、逆数、出力の書き出しという、クエリのブロックごとに 1 回だけ行う仕事が、$S = 512$ では 1 ステップに 1 回入るのに対して、$S = 2048$ では 4 ステップに 1 回しか入らないことと向きが合う。ステップの数で均すと、この仕事の分だけ $S = 512$ のほうが 1 ステップあたりの時間が長くなる。
:::

# 結果の考察

この章の本質は、クエリのブロックとキーのブロックの組 1 つにかかる時間が、系列の長さによらずほぼ一定であることである。これは、1 ステップの中身が同じ命令の並びでできていて、系列が長くなっても新しい種類の仕事が増えるわけではないことを示す。わずかな差は、クエリのブロックごとに 1 回だけ行う仕事が、ステップの数で均したときにどれだけ薄まるかで説明がつく。

次の章では、1 ステップの残りの命令を読み、TensorE、ScalarE、DMA のそれぞれにかかる時間を見積もって、この一定の時間がどこから来ているのかを確かめる。
