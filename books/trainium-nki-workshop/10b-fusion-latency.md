---
title: "小さな中間の結果でも融合が効く理由"
---

# はじめに

料理の途中の皿を、いったん奥の倉庫にしまい、すぐ取り出して仕上げるとしよう。皿がどんなに小さくても、倉庫の扉を開け閉めする時間は縮まらない。しまう前には、皿を運搬用の盆に移す手間もかかる。調理した場所でそのまま仕上げれば、扉の開け閉めも盆への移し替えも要らない。

倉庫は HBM、盆は SBUF、調理した場所は PSUM、扉の開け閉めは DMA 1 回ごとの固定の時間に当たる。第 24 章 では中間の結果が 32 MiB と大きく、融合の効き目は運ぶバイト数でほぼ説明できた。この章では、中間の結果が 256 KiB しかない、行列積のあとに relu をかけるカーネルで同じ比較をする。縮む時間のうちバイト数で説明できるのはどれだけか、残りは何かを調べる。

# mm_relu の 2 つのデータの通り道

`mm_relu` は $h = \mathrm{relu}(xw)$ を計算するカーネルで、$x$ は $[T, K]$、$w$ は $[K, N]$、$h$ は $[T, N]$ であり、2 通りに書かれている。どちらの書き方でも、1 回の実行で起動するカーネルは 1 つである。そのため起動の時間はほぼ同じとみなせ、2 つの差には往復の有無が表れる。違いは、行列積の結果を HBM に往復させるかどうかと、往復の前に PSUM から SBUF へ写す命令が要るかどうかである。

![mm_relu の 2 つのデータの通り道。HBM を往復させる場合は TensorE、PSUM、VectorE の写し、SBUF、DMA の書き込み、HBM、DMA の読み込み、SBUF、ScalarE の relu の順に進み、融合した場合は TensorE、PSUM、PSUM を読む ScalarE の relu の 3 つで済む様子を示す図](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/fusion-paths-ja.png)
*図 25-1: mm_relu の 2 つのデータの通り道*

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

`xt` は $x$ を転置した $[K, T]$ の配列である。`nc_matmul` は stationary を転置して moving に掛けるので、転置した `xt` を渡すと $xw$ が求まる。`w` は $[K, N]$ の重みである。ループは 第 17 章 の行列積と同じ形で、重みを 128 行ずつ運び、PSUM の `ps` に足し込む。`mode="fused"` では `nisa.activation` の `data` に PSUM の `ps` を直接渡し、SBUF へ移す仕事と relu をかける仕事を 1 命令で済ませる。`mode="hbm"` では、VectorE の `tensor_copy` で PSUM の結果を SBUF の `z` に写し、DMA で HBM の `scratch` に書き、読み戻してから relu をかける。

# ワークショップ: 融合と往復を測る

:::message alert
**目標**: 中間の結果が 256 KiB しかないカーネルで、融合によって何 µs 縮むかを測る。その時間を、往復のバイト数、DMA の固定の時間、それ以外の 3 つに分けて説明できるようになる。
:::

:::message
**問い**: 第 24 章 の `two_step` の中間の結果は 32 MiB だった。`mm_relu` の中間の結果は、その 128 分の 1 の 256 KiB である。往復をなくすと何 µs 縮むかを、測る前に予想しよう。まず往復のバイト数を帯域で割り、次に 第 13 章 で測った DMA 1 回の固定の時間を足す。この予想に入っていない仕事は何だろうか。
:::

:::details 答えの一例
$K = 8{,}192$、$T = 128$、$N = 512$ で、入力は BF16 である。往復させる中間の結果は $[128, 512]$ の FP32 で 256 KiB あり、書いて読むので 512 KiB を運ぶ。第 6 章 の約 407 GB/s で割ると、約 1.3 µs になる。DMA は書き込みと読み込みの 2 回で、1 回の固定の時間を約 0.9 µs とすると約 1.8 µs である。合わせて約 3.1 µs 縮むと予想できる。この予想には、PSUM の結果を SBUF へ写す VectorE の時間が入っていない。実測の差が 3.1 µs より大きければ、その分は写しや命令どうしの待ちを疑う。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドで 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-10b.jsonl` に書く。2 つ目のコマンドで、バイト数から決まる下限が実測の差のうちどれだけを説明するかを計算する。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r mm_relu_fused mm_relu_hbm 2>/dev/null" | tee /tmp/nkiw-10b.jsonl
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
mm_relu_fused    correct=True measured[us]=101.5
mm_relu_hbm      correct=True measured[us]=108.2
round trip bound[us] = 1.29, measured diff[us] = 6.73, explained by bytes = 0.19
```

縮んだのは全体の約 6% である。測り直すと差は 6.73〜6.87 µs で、大きな 2 つの数の引き算のため約 2% ばらつくが、`explained by bytes` はどの回でも約 0.19 で動かない。割合は 2 割前後と読み、細かい桁には意味を持たせない。

:::message
**穴埋め問題**: 結果を読んで、空欄を埋めよう。

融合すると、往復させる場合に比べて全体の時間が約［ア］% 短くなる。縮んだ 6.7 µs のうち、往復のバイト数と帯域から計算した下限で説明できるのは約［イ］割である。第 13 章 で測った DMA 1 回の固定の時間を 0.9 µs とすると、往復の DMA は［ウ］回なので、固定の時間は合わせて約［エ］µs になる。下限と固定の時間を引いても、約［オ］µs が残る。融合した場合に無くなる命令のうち、DMA でないものは［カ］である。
:::

:::details 答えと解説
［ア］は 6、［イ］は 2、［ウ］は 2、［エ］は 1.8、［オ］は 3.6、［カ］は VectorE の `tensor_copy` である。［ア］は 6.7 を 108.2 で割って求める。

往復させる場合に増える命令は、PSUM からの写し、HBM への書き込み、HBM からの読み込みの 3 つで、この 3 つと最後の relu は依存の鎖でつながる。第 13 章 で測った DMA 1 回の固定の時間は、hwdge で約 0.9 µs、swdge で約 0.8 µs である。`dma_copy` は `dge_mode` を指定しておらず、どちらの方式かはここでは確かめていないので、大きい方の 0.9 µs で見積もる。2 回分の固定の時間 1.8 µs にバイト数の下限 1.3 µs を足しても約 3.1 µs にしかならない。残りの約 3.6 µs には、VectorE の写し、命令どうしの待ち、256 KiB では帯域が 407 GB/s に届かない分が含まれ、この測定では分けられない。

![融合と HBM 往復の時間の実測の棒グラフ。mm_relu は融合が 101.5 µs、往復が 108.2 µs。rmsnorm_qkv はトークン 1 個で 37.0 µs と 41.6 µs、トークン 128 個で 39.2 µs と 54.1 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/fusion-measured-ja.png)
*図 25-2: 融合と HBM 往復の時間の実測*

図 25-2 には、第 27 章 と 第 28 章 で測るカーネルの結果も並べた。同じ `rmsnorm_qkv` でも、トークンを 1 個から 128 個に増やすと、融合で縮む時間は 3.2 µs から 15.1 µs に広がる。`mm_relu` とは計算の中身も往復の仕方も違うので、カーネルどうしの差をそのまま比べることはできない。ここでは、融合で縮む時間が、どのカーネルにも使える定数ではないことだけを読み取ればよい。

融合しても 101.5 µs かかる理由は、往復とは別のところにある。入力と重みと出力は合わせて約 10.7 MB で、約 407 GB/s なら約 26 µs で運べる。第 17 章 で測った 1 回あたりの時間なら、行列積は約 14 µs で終わる。どちらに起動の時間を足しても、実測には遠く届かない。重みを 128 KiB ずつ 64 回に分けて運んでいるので、DMA 1 回ごとの固定の時間が積み重なっている可能性がある。DMA をまとめる書き方は 第 34 章、DMA と行列積を重ねる書き方は 第 41 章 で確かめる。
:::

# 結果の考察

この章の本質は、融合が省くのはデータを運ぶ時間だけではない、ということである。中間の結果を HBM に往復させると、運ぶ時間のほかに、DMA を 1 回始めるごとの固定の時間と、PSUM から SBUF へ写す命令の時間がかかる。これらの命令は前の命令が終わらないと次を始められない順番で並ぶので、かかった時間がそのまま積み上がる。融合すると、ScalarE が PSUM の結果を直接読んで関数をかけるので、この並びがまとめて消える。残りの約 3.6 µs はバイト数を帯域で割るだけでは出てこない時間であり、バイト数と無関係という意味ではない。中間の結果の大きさを変えて測らない限り、比例するかどうかは分からない。

運ぶ量が大きい 第 24 章 では、運ぶ時間がほかの時間を覆い隠すほど長く、バイト数を数えれば効き目をほぼ予想できた。運ぶ量が小さくなると、隠れていた固定の時間や写しの時間が前に出てくる。融合の効き目を予想するときは、減るバイト数だけでなく、減る命令も数える必要がある。このカーネルでは往復をなくして縮む時間は全体のごく一部で、融合は時間を縮める手段の 1 つにすぎない。部品ごとの時間の下限と比べても実測はまだ遠く、縮める余地は融合以外にも残っている。

融合は 2 つの演算だけでなく、もっと多くの演算に広げられる。範囲を広げるほど消える往復は増えるが、書くのは難しくなる。集計を含む計算では、どの演算器でどの順に計算するかを決める必要があり、演算ごとに望ましいデータの並べ方が違えば、チップの上で並べ替える命令が要る。第 26 章 では、この食い違いを実際に抱えるカーネル、RMSNorm と QKV 射影の融合を読む。
