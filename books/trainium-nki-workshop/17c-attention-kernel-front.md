---
title: "attention カーネルの前半を命令ごとに読む"
---

# はじめに

128 人の採点者が、512 枚ずつ束で届く答案を採点する場面を考えよう。どの採点者も同じ束を見るが、採点の基準は 1 人ずつ違う。各自の手元のメモには、これまでの最高点と、重みの合計が書いてある。束が届くたびに、全員が点を付け、束の中の最高点を探し、メモの最高点と比べ、新しい最高点を基準にして点を重みに直す。

採点者がクエリ、答案がキー、1 つの束の処理が 1 ステップに当たる。束の大きさが同じなら手順も同じで、束が増えても 1 束あたりの時間はあまり変わらないはずである。

第 46 章 では、このカーネルの実測が、演算と転送の量から出した下限から遠く離れていた。その理由を探すため、この章では 1 ステップの命令の前半を読み、どの命令がどのエンジンで動き、どの結果を待つのかを確かめる。後半は次の章で読む。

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

[kernels/models.py の attention の前半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L116-L135) から、行末のコメントを除いて引用した。外側のループはクエリを 128 個ずつ進め、$[d, 128]$ として SBUF に読み込む。第 37 章 で見たとおり、ヘッドの次元 $d$ が partition に来る。続けて、クエリのブロックが持ち歩く `m`、`l`、`o` を用意する。`m` はこれまでの最大値で、fp32 で表せる下限に近い $-3 \times 10^{38}$ から始め、最初のブロックの最大値が必ず選ばれるようにする。`l` は指数の和、`o` は正規化前の出力で、どちらも足し込むので 0 から始める。

内側のループはキーを 512 個ずつ進める。TensorE は、クエリの $[d, 128]$ を stationary、キーの $[d, 512]$ を moving として受け取り、$d$ の方向に積を足し合わせて PSUM に $[128, 512]$ のスコアを書く。行がクエリ、列がキーである。この章では $d$ も 128 だが、行の 128 はクエリの個数であり $d$ ではない。まだ $1/\sqrt{d}$ は掛けていない。VectorE がキーの方向に最大値を取り、`scalar_tensor_tensor` が 1 命令で、ブロックの最大値に $1/\sqrt{d}$ を掛けてこれまでの最大値 `m` の大きいほうを取り、新しい最大値 `mn` にする。

指数関数は入力が大きいとすぐに桁あふれするので、softmax では先に最大値を引いて、指数の中身を 0 以下にそろえる。前半の命令が作るのは次の 2 つである。

$$p_{ij} = \exp\left(\frac{s_{ij}}{\sqrt{d}} - m'_i\right), \qquad r_i = \sum_j p_{ij}$$

$s_{ij}$ は `ps`、$m'_i$ は `mn`、$r_i$ は `rs` に当たる。`activation` には引き算の入力がなく足し算の `bias` があるので、VectorE の `tensor_scalar` で `mn` に $-1$ を掛けた `neg` を先に作る。最後の `activation` は `ps` に `scale` を掛けて `neg` を足し、指数を取って `rs` に和を書く。4 つの演算を 1 命令にまとめているので ScalarE が `ps` を読むのは 1 回で済むが、VectorE が最大値を取る 1 回と合わせて `ps` は 2 回読まれる。

| 順 | 命令 | エンジン | 仕事 |
|---|---|---|---|
| 1 | `dma_copy` | DMA | キーを 512 個読み込む |
| 2 | `nc_matmul` | TensorE | スコア `ps` を作る |
| 3 | `tensor_reduce` | VectorE | ブロック内の最大値 `mx` を取る |
| 4 | `scalar_tensor_tensor` | VectorE | これまでの最大値と比べて `mn` を作る |
| 5 | `tensor_scalar` | VectorE | 符号を反転して `neg` を作る |
| 6 | `activation` | ScalarE | 指数 `p` と、その和 `rs` を作る |

`scalar_tensor_tensor` の scalar は、入力の 1 つがスカラーであることを表す。動くのは ScalarE ではなく VectorE である。

# ワークショップ: 1 ステップあたりの時間を取り出す

:::message alert
**目標**: クエリブロックとキーブロックの組 1 つ分、つまり 1 ステップあたりの時間が、系列の長さ $S$ によらずほぼ一定であることを実機で確かめる。
:::

ここで測る 1 ステップには、この章で読んだ前半の命令と次の章で読む後半の命令の両方が入る。エンジンどうしは並行して動けるので、この時間は各命令の時間の合計ではなく、ステップが平均して何 µs ごとに 1 つ進むかを表す。

:::message
**問い**: `device_us_mean` から、起動の固定費を引いて組の数で割ると 1 ステップあたりの時間になる。起動の固定費は `copy_f512` という最小のカーネルを同じクラスタで測って求める。$S = 512$ と $S = 2048$ でこれを計算し、比べるには、組の数をそれぞれいくつと置けばよいだろうか。
:::

:::details 答えの一例
$S = 512$ はクエリブロック 4 個とキーブロック 1 個で 4 ステップ、$S = 2048$ はクエリブロック 16 個とキーブロック 4 個で 64 ステップである。`device_us_mean` をこのステップ数で割れば、$S$ によらず 1 ステップあたりの時間が近いかどうかが分かる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドは 第 46 章 と同じ 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-17c.jsonl` に書く。2 つ目のコマンドで、1 ステップあたりの時間を取り出す。1 つ目のコマンドの次の行は、起動の固定費として `copy_f512` を同じクラスタで測り、`/tmp/nkiw-launch.jsonl` に書く。表のスクリプトは、引く固定費をこのファイルから読む。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r attention_s512 attention_s2048 2>/dev/null" | tee /tmp/nkiw-17c.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
steps = {"attention_s512": 4, "attention_s2048": 64}
startup = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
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

結果の一例を示す。`steps` がクエリブロックとキーブロックの組の数、`measured` が `device_us_mean`、`per_step` は固定費を引いて `steps` で割った 1 ステップあたりの時間である。最後の行は $S = 512$ と $S = 2048$ の 1 ステップあたりの時間の差を示す。

```text
case               correct  steps  measured[us]  per_step[us]
attention_s512        True      4          29.5          3.78
attention_s2048       True     64         233.3          3.42
per_step diff (s512 - s2048) = 0.36 us
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$S$ を 512 から 2048 にすると、`steps` は［ア］倍になるのに、`measured` は約［イ］倍にしかならない。`measured` には、ステップの数によらない［ウ］が含まれるからである。これを引いてステップの数で割った `per_step` は、約［エ］倍で、1 に近い。
:::

:::details 答えと解説
［ア］は 16、［イ］は 233.3 ÷ 29.5 で 7.9、［ウ］は起動の固定費、［エ］は 3.42 ÷ 3.78 で 0.90 である。

`measured` の倍率だけを見ると、系列が長いほど 1 ステップが大幅に速くなったように見える。固定費を引くと、その見かけの差の大部分が消える。残った約 1 割の差は、測定のばらつきより大きいので、理由を考える価値がある。

差の候補は 2 つある。1 つは、クエリの読み込みや 3 回の `memset`、次の章で読む出力の仕上げなど、クエリのブロックごとに 1 回だけ行う仕事で、$S = 512$ では毎ステップ入るが $S = 2048$ では 4 ステップに 1 回しか入らない。もう 1 つは、カーネル全体で 1 回だけかかる時間のうち、`copy_f512` で測った固定費では引ききれない分である。どちらも差の向きと合うので、この 2 点の測定だけでは、どちらがどれだけ効いているかは決められない。
:::

# 結果の考察

attention カーネルは、同じ形の小さな仕事の繰り返しでできている。クエリのブロックとキーのブロックの組ごとに、DMA がキーを運び、TensorE がスコアを作り、VectorE が最大値を求め、ScalarE が指数に直す。それぞれが前の結果を使うので、1 つのステップの中では、エンジンは順番を待ちながら動く。

系列を長くすると、増えるのは主にこの繰り返しの回数であり、1 回の中身は変わらない。実機でも、起動の固定費を除いた時間はステップの数にほぼ比例して増えた。カーネル全体の時間を知るには、まず 1 ステップの時間を説明できればよい。少し残った差は、繰り返しの外側にも仕事があることをうかがわせるが、内訳はこの測定だけでは決められない。

では、1 ステップの時間は何で決まっているのだろうか。次の章では残りの命令を読み、TensorE、VectorE、ScalarE、DMA の仕事を見積もって、この時間がどこから来るのかを確かめる。
