---
title: "小さな中間の結果でも融合が効く理由"
---

# はじめに

できかけの皿が片手に収まるほど小さくても、倉庫への扉を開けて閉める時間は、皿の大きさでは縮まらない。第 22 章 で見た 32 MiB の中間の結果は、融合の効き目がほぼバイト数の比どおりだった。この章では、行列積のあとに relu をかける、中間の結果がわずか 256 KiB しかないカーネルで同じ比較をする。バイト数で説明できる分がどれだけ小さくなり、残りが何で埋まるかを見る。

# mm_relu の 2 つのデータの通り道

`mm_relu` は $h = \mathrm{relu}(x^{\top} w)$ を計算するカーネルで、2 通りに書かれている。2 通りとも 1 つのカーネルの中に入っているので、起動の時間は同じである。違いは、行列積の結果を HBM に往復させるかどうかと、往復の前に PSUM から SBUF へ写す命令が要るかどうかである。

![mm_relu の 2 つのデータの通り道。HBM を往復させる場合は TensorE、PSUM、VectorE の写し、SBUF、DMA の書き込み、HBM、DMA の読み込み、SBUF、ScalarE の relu の順に進み、融合した場合は TensorE、PSUM、PSUM を読む ScalarE の relu の 3 つで済む様子を示す図](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/fusion-paths-ja.png)
*図 23-1: mm_relu の 2 つのデータの通り道*

```python
def mm_relu(xt, w, scratch, mode="fused"):
    K, T = xt.shape
    N = w.shape[1]
    s = _load_stationary(xt)
    ps = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(K // P):
        m = nl.ndarray((P, N), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=m, accumulate=k > 0)
    h = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
    if mode == "fused":
        nisa.activation(dst=h, op=nl.relu, data=ps)
    else:
        z = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=z, src=ps, engine=nisa.engine.vector)
        nisa.dma_copy(dst=scratch, src=z)
        z2 = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=z2, src=scratch)
        nisa.activation(dst=h, op=nl.relu, data=z2)
    out = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=h)
    return out
```

[kernels/combine.py の mm_relu](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L17-L44)

`xt` は $[K, T]$ でトークンの入力を転置した形、`w` は $[K, N]$ の重みである。[`_load_stationary`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L8-L14) は `xt` を 128 行ずつ SBUF に読み込む関数で、トークンの入力は小さいので最初に全部を SBUF に置いておける。ループは 第 15 章 の行列積と同じ形で、重みを 128 行ずつ運び、PSUM の `ps` に足し込む。`mode="fused"` では `nisa.activation` の `data` に PSUM の `ps` を直接渡し、PSUM の結果を SBUF に移す仕事と relu をかける仕事を 1 つの命令で済ませる。`mode="hbm"` では、VectorE の `tensor_copy` で PSUM の結果を SBUF の `z` に写し、DMA で HBM の `scratch` に書き、読み戻してから relu をかける。

# ワークショップ: 融合と往復を測る

:::message alert
**目標**: 中間の結果がわずか 256 KiB しかなくても融合が効くこと、そしてその効き目の大部分がバイト数では説明できないことを実機で確かめる。
:::

:::message
**問い**: 第 22 章 の `two_step` は中間の結果が 32 MiB あり、バイト数の比で効き目がほぼ説明できた。`mm_relu` の中間の結果はその 128 分の 1 以下の 256 KiB しかない。往復させるバイト数から決まる時間の下限を計算し、`mm_relu_fused` と `mm_relu_hbm` の実測の差と比べると、どれくらいの割合が説明できるだろうか。
:::

:::details 答えの一例
$K = 8{,}192$、$T = 128$、$N = 512$ で、入力は BF16 である。往復させる中間の結果は $[128, 512]$ の FP32 で 256 KiB あり、書いて読むので 512 KiB、約 0.52 MB を運ぶ。第 3 章 の約 407 GB/s で割ると、バイト数から決まる下限は 1 µs あまりにしかならない。これを実測の差と比べれば、バイト数で説明できる割合が分かる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-10b.jsonl` に書く。2 つ目のコマンドで、バイト数から決まる下限が実測の差のうちどれだけを説明するかを計算する。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-10b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-10b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r mm_relu_fused mm_relu_hbm 2>/dev/null" | tee /tmp/nkiw-10b.jsonl
```

```bash
python3 - <<'EOF'
import json
BW = 407e9
ROUND_TRIP_BYTES = 512 * 1024
bound = ROUND_TRIP_BYTES / BW * 1e6
rows = {}
for line in open("/tmp/nkiw-10b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r
    print(f"{r['case']:16} correct={r['correct']} measured[us]={r['device_us_mean']:.1f}")
diff = rows["mm_relu_hbm"]["device_us_mean"] - rows["mm_relu_fused"]["device_us_mean"]
print(f"round trip bound[us] = {bound:.2f}, measured diff[us] = {diff:.2f}, explained by bytes = {bound / diff:.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`measured` が起動を含む 20 回の平均、`round trip bound` が 512 KiB をバイト数と帯域から計算した下限、`measured diff` が往復させた場合と融合した場合の実測の差、`explained by bytes` が下限を差で割った割合である。

```text
mm_relu_fused    correct=True measured[us]=114.8
mm_relu_hbm      correct=True measured[us]=121.7
round trip bound[us] = 1.29, measured diff[us] = 6.90, explained by bytes = 0.19
```

:::message
**穴埋め問題**: 結果を読んで、空欄を埋めよう。

融合した場合と往復させた場合の実測の差は約［ア］µs である。512 KiB の往復をバイト数と帯域から計算した下限は約［イ］µs で、差のうち約［ウ］割しか説明できない。残りの約［エ］割は、バイト数に比例しない時間である。
:::

:::details 答えと解説
［ア］は 6.9、［イ］は 1.3、［ウ］は 2、［エ］は 8、である。

往復の場合、PSUM からの写し、HBM への書き込み、HBM からの読み込み、relu の 4 つが依存の鎖でつながり、前の命令の結果が出るまで次の命令を始められない。第 12 章 で測った DMA の命令 1 回の固定の時間は、hwdge で約 0.9 µs、swdge で約 0.8 µs である。`mm_relu` の `dma_copy` は `dge_mode` を指定していないので、大きい方の 0.9 µs で数えると、2 回分にバイト数の下限 1.3 µs を足しても約 3.1 µs にしかならない。残りの約 4 µs は、VectorE の写しと、鎖の上で前の命令を待つ時間と考えられるが、この測定では分けていない。VectorE の写しは、往復のバイト数とも DMA とも別に、ScalarE が PSUM を直接読むことで要らなくなる命令である。同じ比較を [nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md) でも測ると、融合した場合が 24.7 µs、往復させた場合が 30.6 µs で、差は 5.9 µs、往復させた場合の約 19% にあたり、この章の約 2 割と近い。

![融合と HBM 往復の時間の実測の棒グラフ。mm_relu は融合が 114.8 µs、往復が 121.7 µs。rmsnorm_qkv はトークン 1 個で 41.3 µs と 44.5 µs、トークン 128 個で 42.0 µs と 57.1 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/fusion-measured-ja.png)
*図 23-2: 融合と HBM 往復の時間の実測*

図 23-2 には、第 24 章 と 第 25 章 で測る RMSNorm と QKV 射影の融合の結果も並べた。中間の結果が大きいほど融合の効き目も大きく、`rmsnorm_qkv` の 1 往復の差は、トークン 1 個の場合に 3.2 µs、128 個の場合に 15.1 µs である。この値はどの往復にも使える定数ではなく、往復の回数と、往復が依存の鎖のどこに挟まるかで変わる。

融合した場合の 114.8 µs を、部品ごとの時間の下限とも比べておく。TensorE は、moving の 512 列の行列積を 64 回する。第 15 章 で測る `matmul_rate` の起動を引いた 1 回あたりの時間、約 0.22 µs を当てはめると、64 回で約 14 µs になる。DMA が運ぶバイト数は、BF16 で入力が 2 MiB、重みが 8 MiB、出力の 256 KiB を合わせて約 10.7 MB である。約 407 GB/s なら約 26 µs かかる。DMA と TensorE が完全に重なって動くとすると、長い方の約 26 µs に起動の 16 µs を足した約 42 µs が、このカーネルの時間の下限の見積もりになる。実測の 114.8 µs は、この下限の約 2.7 倍にあたる。実測が長いのは DMA の回数が多いからと考えられる。融合した場合、このカーネルは stationary のタイルを 64 回、重みを 64 回、出力を 1 回、合わせて 129 回の DMA を出す。重みの DMA は 1 回 128 KiB で、第 12 章 で帯域が頭打ちになった 1 命令あたり 512 KiB より小さく、1 回あたりの固定の時間が効く大きさである。起動の 16 µs を引いた約 99 µs を 129 回で割ると 1 回あたり約 0.77 µs で、DMA 1 回の固定の時間の 0.8 から 0.9 µs に近い。この一致は見立てと矛盾しないというだけで、内訳を測った結果ではない。例えば重みを 1 回 1 MiB の DMA で運べば、重みの DMA の回数は 64 回から 8 回になるはずだが、この書き方の `mm_relu` はこの章では測っていない。DMA をまとめる書き方と、DMA と行列積を重ねる書き方は 第 31 章 と 第 36 章 で扱う。
:::

# 結果の考察

この章の本質は、運ぶデータの量がもともと小さいカーネルでは、融合で縮む時間の大部分がバイト数では説明できないことである。中間の結果を小さくしても、往復には依存の鎖が残る。前の命令が HBM に書き終えるまで、次の命令は読み出しを始められず、読み出しが終わるまで、その先の計算も始められない。この待ちの時間は運ぶバイト数にほとんど比例しない。ScalarE が PSUM の結果を直接読んで関数をかけられるために、往復させる書き方で必要だった写しの命令そのものが、融合すると丸ごと要らなくなる。これも、バイト数の勘定には現れない効き目である。

運ぶ量がもともと大きい 第 22 章 の場合と比べると、融合の効き目の中身は違っていても、どちらも実測の時間をバイト数の比だけでは言い当てられなかった。部品ごとの時間の下限と比べても、このカーネルの実測はまだその下限から離れていて、縮める余地は融合以外にも残っている。

融合は 2 つの演算だけでなく、もっと多くの演算に広げられる。範囲を広げるほど消える往復は増えるが、書くのは難しくなる。集計を含む計算では、どの演算器でどの順に計算し、どこで次の演算を始めるかを決める必要がある。計算によって望ましいデータの並べ方が違えば、チップの上で並べ替える命令が要る。中間の結果をチップの上に置いておく置き場にも限りがある。第 24 章 では、この並べ方の食い違いを実際に抱えるカーネル、RMSNorm と QKV 射影の融合を読む。
