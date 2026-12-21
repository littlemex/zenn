---
title: "測る前に確かめる 3 つのこと"
---

# はじめに

台所で料理の出来上がりを計るとき、壁の時計を見ずに自分の体感で測ると、鍋を探していた時間まで調理時間に入ってしまう。火を止めた直後に皿へ盛った料理が本当に中まで火が通っているかも、見た目だけでは分からない。カーネルの時間を測るときも同じで、何を測っているつもりかと、実際に測れているものの間にずれが起きやすい。

この章の目的は、その数字が本当に信じてよいものかを、プロファイラを開く前に確かめる 3 つの手順を身につけることである。ここを飛ばすと、もっともらしい間違った数字を元に最適化を始めてしまう。

# 測る前に確かめる 3 つのこと

## ホストの時計ではなく装置の時計で測る

Python の `time.perf_counter()` で実行の呼び出しを挟むと、測った時間には、NeuronCore が計算していた時間のほかに、ホストが実行を起動する手続きの時間が入る。この本の測定は、Neuron runtime の Python バインディングである nrtpy の `benchmark` を、装置の時計を使う `mode="device"` で呼んでいる。

```python
            m(ins, outs)
            got = next(iter(outs.values())).numpy()
            ok, err = close(got, case["ref"](**inputs), case["tol"])
            b = m.benchmark(ins, outs, warmup_iter=5, benchmark_iter=20, mode="device")
            rec.update(correct=ok, max_rel_err=err, device_us_mean=b.mean_ms * 1e3, device_us_min=b.min_ms * 1e3, iterations=b.iterations)
```

[workshop.py の run](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L250-L254)

1 行目は NEFF を 1 回実行する。NEFF は、コンパイラが書き出す実行形式のファイルである。2 行目と 3 行目は、出力を NumPy の配列に戻し、NumPy で計算した参照の答えと比べる。4 行目は、最初の 5 回を慣らしとして捨て、続く 20 回を装置の時計で測る。5 行目は、20 回の平均と最小をマイクロ秒に直して記録する。この本の表に載せる時間は、この平均である。

## 1 回の実行に必ず乗る固定の時間を知る

装置の時計で測っても、1 回の実行には、カーネルの中身と関係なく決まった時間が乗る。この本の環境で、128 × 512 の fp32 のタイルを 1 枚コピーするだけのカーネル `copy_f512` は 15.9 µs かかった。コピーする量は $128 \times 512 \times 4$ B $= 256$ KiB で、HBM の帯域からすれば 1 µs もかからない量である。したがって、15.9 µs のほとんどは起動などの固定の時間であり、以下ではこれを約 16 µs と置く。

固定の時間を除く方法は 2 つある。1 つは、仕事の量を変えて何回か測り、量を増やした分に対して時間がどれだけ増えたかという傾きを取る方法である。もう 1 つは、1 回の測定から固定の約 16 µs を引く方法で、ここではこちらを使う。stationary 側が 128 × 128、moving 側が 128 × 512 の行列積を 1024 回繰り返すカーネル `matmul_rate_bf16` は、1 つの物理コアで 240.1 µs だった。固定の約 16 µs を引いて 1024 で割ると、行列積 1 回は $(240.1 - 16) / 1024 \approx 0.219$ µs になる。TensorE は 2.4 GHz で動き、moving 側の列を 1 サイクルに 1 列ずつ流すので、512 列なら $512 / (2.4 \times 10^9) \approx 0.213$ µs である。固定の時間を引いて出した 0.219 µs は、この見積もりと 3% の範囲で合う。

![copy_f512 の実測 15.9 µs を固定費の基準に取り、matmul_rate_bf16 の実測 240.1 µs から固定費を引いて 1024 で割ると、1 回の行列積はモデルの 0.213 µs と 3% の範囲で合う 0.219 µs になる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/fixed-overhead-ja.png)
*図 28-1: 固定の時間を引いて 1 回あたりの時間を出す*

固定の時間があると、1 回の測定の量を時間で割って出したスループットは、実際より小さく出る。仕事の量が小さいほど、時間に占める固定の時間の割合が大きいからである。

## 仕事が消えていないかを確かめる

3 つ目は、仕事が本当に行われたかの確認である。コンパイラは、結果に影響しない命令を省くことがある。同じ値を何度も足すだけのような測定用のカーネルを書くと、繰り返しが畳まれて、時間が仕事の量に比例しなくなることがある。そこから出した FLOPS が仕様の何倍にもなれば気づけるが、もっともらしい範囲に収まると気づけない。

この本の [workshop.py](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py) は、すべてのケースで出力を NumPy の答えと比べてから時間を測る。答えが合わないケースは `correct=False` と記録され、summarize.py がその名前を出して終了コード 1 で終わる。繰り返しの回数が答えに掛かる `matmul_rate` のようなケースは、繰り返しが省かれれば答えが合わなくなる。同じ結果を書き直すだけの繰り返しは、省かれても答えが変わらないので、答えの比較だけでは確かめられない。そうした測定用のカーネルでは別の確かめ方がいる。同じリポジトリの [nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md) は、プロファイラの記録から行列積の命令の数と HBM から読んだバイト数を数え、期待した値と一致することを確かめてから時間を使う。もう 1 つの確かめ方は、仕事を 2 倍、4 倍にしたときに、固定の約 16 µs を除いた時間も同じ比で伸びるかを見ることである。

# ワークショップ: 固定の時間を引いて 1 回あたりの時間を確かめる

:::message alert
**目標**: `copy_f512` の実測から取った固定の時間を `matmul_rate_bf16` の実測から引くと、1 回の行列積の時間がクロックから計算したモデルの値と近い値になることを実機で確かめる。
:::

:::message
**問い**: 固定の時間を引いた「1 回あたりの時間」が、クロックから計算した値と合うことを確かめるには、何を測って何を比べればよいだろうか。
:::

:::details 答えの一例
タイル 1 枚をコピーするだけの `copy_f512` を測り、その実測を固定の時間の基準にする。moving 512 列の行列積を 1024 回繰り返す `matmul_rate_bf16` を測り、実測から固定の時間を引いて 1024 で割ったものを 1 回あたりの時間とする。これを、TensorE が 2.4 GHz で 1 サイクルに 1 列流すと置いたモデルの値 $512 / 2.4\,\text{GHz} \approx 0.213$ µs と比べる。別の確かめ方として、繰り返しの回数を 2 倍にしたケースを測り、固定の時間を引いた時間も 2 倍になるかを見る方法もある。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-fixed.jsonl` に書く。2 つ目のコマンドで、その JSON から 1 回あたりの時間とモデルの値を計算し、並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-fixed && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-fixed:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r copy_f512 matmul_rate_bf16 2>/dev/null" | tee /tmp/nkiw-fixed.jsonl
```

```bash
python3 - <<'EOF'
import json
REPS = 1024
MODEL = 512 / 2.4e9 * 1e6
rows = {}
for line in open("/tmp/nkiw-fixed.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r
fixed = rows["copy_f512"]["device_us_mean"]
print(f"fixed[us] = {fixed:.1f} (from copy_f512)")
print(f"{'case':18} {'correct':>7} {'measured[us]':>12} {'per_op[us]':>10} {'model[us]':>9} {'diff[%]':>7}")
for case, r in rows.items():
    t = r["device_us_mean"]
    if case == "matmul_rate_bf16":
        per_op = (t - fixed) / REPS
        diff = (per_op - MODEL) / MODEL * 100
        print(f"{case:18} {str(r['correct']):>7} {t:12.1f} {per_op:10.4f} {MODEL:9.4f} {diff:7.1f}")
    else:
        print(f"{case:18} {str(r['correct']):>7} {t:12.1f} {'-':>10} {'-':>9} {'-':>7}")
EOF
```
:::

コマンドの結果の一例を示す。`fixed` は `copy_f512` の実測で、固定の時間の基準である。`per_op` は `matmul_rate_bf16` の実測から `fixed` を引いて 1024 で割った値、`model` はクロックから計算した値、`diff` はその差を百分率で表したものである。

```text
fixed[us] = 15.9 (from copy_f512)
case               correct measured[us] per_op[us] model[us] diff[%]
copy_f512             True         15.9          -         -       -
matmul_rate_bf16      True        240.1     0.2188    0.2133     2.6
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`matmul_rate_bf16` の実測 240.1 µs から `copy_f512` の実測［ア］µs を引いて 1024 で割ると、1 回の行列積は約［イ］µs になる。これは、クロックから計算したモデルの値約［ウ］µs より約［エ］% 長い。この差が小さいことは、［オ］で測った時間が、カーネルの中身と関係のない固定の部分と、仕事の量に比例する部分の和でほぼ説明できることを示している。
:::

:::details 答えと解説
［ア］は 15.9、［イ］は約 0.219、［ウ］は約 0.213、［エ］は約 3、［オ］は装置の時計である。

$(240.1 - 15.9) / 1024 \approx 0.219$ µs で、モデルの $512 / 2.4\,\text{GHz} \approx 0.213$ µs との差は $(0.219 - 0.213) / 0.213 \approx 2.8\%$ である。この差は、固定の時間の見積もり方や、クロックのモデルが命令の前後にかかる細かな時間を数えていないことから来ると考えられる。差がわずか 3% 程度に収まっていること自体が、装置の時計で測り、固定の時間を引くという手順が、仕事の量に比例する部分を正しく取り出せていることの確認になる。
:::

# 結果の考察

この章の本質は、プロファイラの記録を読む前に、記録そのものの性質を確かめておく必要があることである。ホストの時計は装置の時計より粗く、カーネルの実行時間を見誤らせる。1 回の実行には、カーネルの中身によらない固定の時間が必ず乗り、これを引かずに回数で割ると、1 回あたりの時間を取り違える。そして、記録された仕事が実際にカーネルの計算と結びついているかどうかも、別に確かめる必要がある。ワークショップでは、装置の時計で測り、固定の時間を引くという手順が、仕事の量に比例する部分を正しく取り出せていることを、クロックから出した見積もりと突き合わせて確かめた。

この 3 つの確認が済んで初めて、数字を信じて先に進める。次の章では、信じてよい数字を記録する仕組みそのもの、つまりプロファイラがエンジンごとに何を残すかを見る。第 29 章
