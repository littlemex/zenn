---
title: "TensorE だけのスループットを測る"
---

# はじめに

短距離走の選手の最高速度を測りたいとき、スタートの号砲から測った平均の秒速では、靴ひもを結び直す時間やスタートの立ち上がりが混ざってしまう。選手が十分に加速してからの区間だけを測れば、脚そのものの最高速度に近づく。第 17 章 と 第 18 章 で測った小さな行列積は、起動の時間と DMA の時間が TensorE の時間よりずっと長く、TensorE 自身のスループットを覆い隠していた。この章では、入力を SBUF に置いたまま行列積だけを何度も続けるカーネルで、起動と DMA の割合を小さくし、TensorE そのもののスループットを測る。

# matmul_rate: 行列積だけを繰り返す

TensorE そのもののスループットを測るには、DMA と起動の時間が全体に占める割合を小さくする必要がある。そこで、入力を 1 回だけ SBUF に運び、同じ行列積を 1,024 回続けるカーネルを書く。docstring は省いて示す。

```python
def matmul_rate(st, mv, reps=1024, double_fp8=False):
    s = nl.ndarray(st.shape, dtype=st.dtype, buffer=nl.sbuf)
    m = nl.ndarray(mv.shape, dtype=mv.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=st)
    nisa.dma_copy(dst=m, src=mv)
    ps = nl.ndarray((st.shape[-1], mv.shape[-1]), dtype=nl.float32, buffer=nl.psum)
    mode = nisa.matmul_perf_mode.double_row if double_fp8 else nisa.matmul_perf_mode.none
    for i in range(reps):
        nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0, perf_mode=mode)
    c = nl.ndarray(ps.shape, dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=c, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray(ps.shape, dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=c)
    return out
```

[kernels/shapes.py の matmul_rate](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/shapes.py#L94-L113)

`st` は $[128, 128]$、`mv` は $[128, 512]$ で、どちらも最大の大きさである。ループの中では DMA を出さず、SBUF に置いたままの `s` と `m` で `nc_matmul` を 1,024 回出す。結果は同じ PSUM の `ps` に足し込み続けるので、最後の `ps` は $1{,}024 \times s^{\top} m$ になる。この足し込みには意味がある。毎回 `accumulate=False` で上書きすると、最後の 1 回以外の命令は結果に効かない。足し込みにすると、1,024 回すべてが結果に効く。そのため、結果を NumPy で計算した $1{,}024 \times s^{\top} m$ と比べることで、1,024 回実行されたことを確かめられる。入力には $-2$ から $2$ の整数を使う。この範囲の整数は BF16 でも FP8 でも誤差なく表せるので、相対誤差 $10^{-6}$ という厳しい許容誤差で比べられる。`perf_mode` の引数は、FP8 の `double_row` モードを使うためのもので、第 55 章 で扱う。この章では `none` である。

# ワークショップ: BF16 と FP8 で 1,024 回測る

:::message alert
**目標**: SBUF に置いたままの BF16 の行列積を詰め込めば、公開値の 79 TFLOPS に近づくこと、そして `perf_mode=none` では FP8 が BF16 と同じ時間になることを確かめる。
:::

:::message
**問い**: 測った時間には、どのカーネルにも乗る起動の時間が混ざっている。公開値と公平に比べるには、起動込みと起動抜きのどちらを、何と比べればよいだろうか。また、BF16 と FP8 で命令の時間が同じかどうかは、何を比べれば分かるだろうか。
:::

:::details 答えの一例
起動込みの時間で出した TFLOPS と、第 11 章 で測った起動の目安約 16 µs を引いた時間で出した TFLOPS の両方を、公開値の 79 TFLOPS と比べる。BF16 と FP8 は、`perf_mode=none` なら同じ命令数で同じサイクル数のはずなので、デバイスの時計で測った時間そのものを並べて比べればよい。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで BF16 と FP8 の 2 つのケースをコンテナの中で実行し、結果の JSON を `/tmp/nkiw-08b.jsonl` に書く。2 つ目のコマンドで、その JSON から起動込みと起動抜きの TFLOPS を計算し、公開値に対する割合を表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-08b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-08b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_rate_bf16 matmul_rate_fp8 2>/dev/null" | tee /tmp/nkiw-08b.jsonl
```

```bash
python3 - <<'EOF'
import json
PEAK = 79.0
LAUNCH = 16.0
REPS = 1024
FLOP = REPS * 2 * 128 * 128 * 512
print(f"{'case':20} {'correct':>7} {'measured[us]':>13} {'incl[TFLOPS]':>13} {'excl[TFLOPS]':>13} {'incl[% of P]':>13} {'excl[% of P]':>13}")
for line in open("/tmp/nkiw-08b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    incl = FLOP / (t * 1e-6) / 1e12
    excl = FLOP / ((t - LAUNCH) * 1e-6) / 1e12
    print(f"{r['case']:20} {str(r['correct']):>7} {t:13.1f} {incl:13.1f} {excl:13.1f} {incl / PEAK * 100:13.1f} {excl / PEAK * 100:13.1f}")
EOF
```
:::

コマンドの結果の一例を示す。`correct` が `true` なら、デバイスの結果が NumPy の答えと決めた誤差の範囲で一致している。`measured` がデバイスの時計で 20 回測った平均。`incl` が起動込みの時間で出した TFLOPS、`excl` が起動の約 16 µs を引いた時間で出した TFLOPS、`incl[% of P]` と `excl[% of P]` はそれぞれ公開値 79 TFLOPS に対する割合である。

```text
case                 correct  measured[us]  incl[TFLOPS]  excl[TFLOPS]  incl[% of P]  excl[% of P]
matmul_rate_bf16         true         240.1          71.5          76.7          90.6          97.0
matmul_rate_fp8          true         239.9          71.6          76.7          90.6          97.1
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

起動を引いた TFLOPS は、起動込みの TFLOPS より公開値に［ア］。BF16 と FP8 の `measured` の差は約［イ］µs しかなく、`incl`、`excl` とも小数第 1 位まで［ウ］。これは、`perf_mode=none` では FP8 の 1 命令のサイクル数が BF16 と［エ］ことを示している。
:::

:::details 答えと解説
［ア］は近い、［イ］は 0.2、［ウ］はほぼ同じ、［エ］は変わらない、である。

![TensorE だけを測った BF16 と FP8 のスループット。起動込みで約 72 TFLOPS、起動を引いて約 77 TFLOPS、公開値の 79 TFLOPS に対してそれぞれ約 91%、約 97%。perf_mode=none の FP8 は BF16 とほぼ同じ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/matmul-rate-ja.png)
*図 19-1: TensorE だけを測ったスループット*

命令 1 回あたりで見ると、起動を引いた 224 µs を 1,024 で割って約 219 ns で、512 サイクルの 213 ns より長い。丸める前の値では $218.8 - 213.3 \approx 5.5$ ns の差で、2.4 GHz のサイクルにして約 13 サイクルである。この差には、起動を 16 µs とした見積もりの誤差、行列積のほかに出している DMA 3 回と eviction 1 回の時間、命令の間隔が $\max(N, 64)$ ちょうどではなくおおよその値であることが混ざっており、この測定では分けていない。

同じカーネルの回数を 8,192 回に増やすと、起動を含めても 1 命令あたり 218 ns だった。9,472 回でも 218 ns だったが、9,536 回以上では 1 命令あたり 641〜642 ns に延びた。neuron-explorer で命令の列を見ると、この境界より短い命令の列では、行列積 1 命令は 379 ns かかりながら 216 ns おきに重なって始まっていた。境界を超えた命令の列では、すべての行列積に 1 つ前の行列積の完了を待つ条件が付き、間隔が 640 ns になっていた。詳しくは 第 41 章 で扱う。そのため、この章の約 77 TFLOPS は 9,472 回までの命令の列についての値である。

公開値では cFP8 が BF16 の 2 倍の 158 TFLOPS だが、`perf_mode` が `none` の FP8 では TensorE の時間は BF16 と同じである。第 55 章 の測定では、`double_row` モードを指定すると、`none` の場合と比べて、同じ時間で 1 命令の FLOP が 2 倍になる。
:::

# 結果の考察

この章の本質は、起動とデータの転送の影響を取り除けば、TensorE は公開されている演算性能にかなり近いところまで出せることである。入力を一度だけ運び、同じ行列積をひたすら繰り返すカーネルで測ると、BF16 でも、同じ命令を使う FP8 でも、ほぼ同じ演算性能になった。型を小さくしただけでは演算性能そのものは上がらず、運ぶバイト数が減るだけだということである。

もう 1 つ分かったのは、同じ命令を詰め込みすぎると、ある回数を境に 1 命令あたりの時間が急に伸びることである。これは命令どうしが互いの終わりを待ち合うようになるためで、詳しくは 第 41 章 で扱う。

残る問いは、流し込む側の列の本数をそろえたまま、置きっぱなしにする側の行列を小さくしていっても、同じだけの演算性能が出るかどうかである。トークンを 1 個ずつ作る decode の段階では、どちらの行列を置きっぱなしにするかを選ぶ余地があり、この選び方が性能を左右する。次の章でこの選び方を実機で測る。
