---
title: "RMSNorm と QKV 射影を 1 つのカーネルにする"
---

# はじめに

伝票の束を、日付ごとに集計したいときと、商品ごとに単価をかけたいときでは、積み方を変える必要がある。積み方を変えるには、束をいったんばらして積み直すしかない。ラベルを書き換えるだけでは済まない。第 24 章 で融合した行列積と relu は、どちらも同じ積み方で良かった。この章で融合する RMSNorm と QKV 射影は、望ましい積み方が逆で、チップの上で実際に積み直す命令が要る。

RMSNorm は、トークンのベクトルを、その要素の 2 乗の平均の平方根で割って大きさをそろえる正規化である。RMS は root mean square を略した名前で、2 乗の平均の平方根を指す。QKV 射影は、正規化したベクトルに重みの行列を掛けて、attention で使う query、key、value の 3 つのベクトルを作る行列積である。この章の目的は、積み方の食い違いを NKI の命令でどう埋めるかを、コードを読みながら理解することである。

# 計算の中身と積み方の食い違い

トークン 1 個の入力を $H$ 次元のベクトル $x$ とする。RMSNorm は、まず全要素の 2 乗の平均を取る。

$$
\mathit{ms} = \frac{1}{H} \sum_{i=1}^{H} x_i^2
$$

次に、各要素をその平方根で割り、学習した倍率 $g_i$ を掛ける。$\varepsilon$ は 0 で割らないための小さな値で、この本では $10^{-6}$ にした。

$$
\hat{x}_i = \frac{x_i}{\sqrt{\mathit{ms} + \varepsilon}}\, g_i
$$

最初の式は全要素を 1 つの値に畳む集計で、2 つ目の式は要素ごとの演算である。QKV 射影は、正規化した $\hat{x}$ に重み $W$ を掛ける行列積である。

$$
\text{out} = \hat{x}\, W
$$

$W$ は $[H, N]$ の行列で、$N$ は query、key、value の次元を合わせた幅である。この本のカーネルでは $H = 4{,}096$、$N = 384$ とした。実際のモデルの $N$ はもっと大きいが、384 なら結果が PSUM の bank 1 個に収まる。FP32 では 1 つの bank に 512 列まで入るので、出力を分割するループが要らず、カーネルが短くなる。$N$ を大きくする書き方は 第 32 章 で扱う。RMSNorm は要素を 1 から 2 回触るだけの計算で、演算強度が低い。正規化した $\hat{x}$ を HBM に書いて射影のカーネルが読み直すと、その往復が丸ごと足される。そこで $\hat{x}$ を HBM に出さず、そのまま行列積の入力にする。これがこの章の融合である。

RMSNorm は $[T, H]$、行列積は $[H, T]$ と、2 つの処理は行と列が逆の積み方を必要とする。$T$ はトークン数である。RMSNorm の集計は、トークンごとに $H$ 個の要素を足し合わせる。このカーネルが使う ScalarE の集計の命令は、自由な次元に沿って足し合わせる。第 20 章 で見たとおり、自由な次元はパーティションの中で要素が並ぶ次元である。トークンをパーティションの次元に、$H$ を自由な次元に置くと、1 つのパーティションの中でそのトークンの $H$ 個の要素を足し合わせられる。$x$ を $[T, H]$ の形で SBUF に置くのが、RMSNorm には都合がよい。

一方、行列積は TensorE がパーティションの次元で縮約する。縮約は、2 つの入力の同じ位置の要素を掛けて足し合わせ、その次元を消す計算である。$\hat{x} W$ では、$\hat{x}$ の $H$ 個の要素と $W$ の $H$ 行を掛けて足すので、縮約の次元は $H$ である。そのため、TensorE の 2 つの入力のうち stationary に渡す $\hat{x}$ は、$H$ をパーティションの次元に置いた $[H, T]$ の形でなければならない。もう一方の moving には重み $W$ を渡す。TensorE の 1 命令はパーティション 128 個分までしか縮約しないので、$[128, T]$ のタイルを $H/128 = 32$ 枚に分けて渡す。

この食い違いを埋めるのが、転置の命令 `nisa.nc_transpose` である。この命令は[パーティションの次元と自由な次元を入れ替える](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_transpose.html)。TensorE で実行すると結果は PSUM に書かれ、TensorE で扱えるのは $[128, 128]$ までのタイルである。VectorE でも実行できるが、扱えるのは $[32, 32]$ までになる。

ほかの解き方もある。第 24 章 の `mm_relu` のように、呼び出す側が $x$ を転置した $[H, T]$ の形で HBM に置いて渡せば、カーネルは最初から $[H, T]$ の形で読める。ただしその場合、RMSNorm の集計がパーティションをまたぐ足し算になり、自由な次元に沿った集計の命令が使えなくなる。この本のカーネルは、$[T, H]$ で読んで RMSNorm を済ませ、TensorE で転置する方を選んだ。

# コードを読む

カーネルは [kernels/combine.py の rmsnorm_qkv](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L78-L115) である。前半の RMSNorm と、後半の転置と行列積に分けて読む。

![rmsnorm_qkv の命令の流れを 8 ステップで示す図。1 の DMA から 2 と 3 の ScalarE、4 の VectorE で正規化を終え、5 と 6 の TensorE で転置と行列積を行い、7 の VectorE で写して 8 の DMA で HBM へ書く](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/rmsnorm-qkv-flow-ja.png)
*図 25-1: rmsnorm_qkv の命令の流れ*

```python
    T, H = x.shape
    N = w.shape[1]
    xs = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    gs = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=xs, src=x)
    nisa.dma_copy(dst=gs, src=g)
    sq = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    ss = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=xs, reduce_op=nl.add, reduce_res=ss)
    rr = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rr, op=nl.rsqrt, data=ss, scale=1.0 / H, bias=1e-6)
    y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.scalar_tensor_tensor(dst=y, data=xs, op0=nl.multiply, operand0=rr, op1=nl.multiply, operand1=gs)
```

[kernels/combine.py の rmsnorm_qkv の前半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L84-L96)

入力の `x` は $[T, H]$ の FP32 で、トークンが行に並んでいる。`g` は倍率で、この本のカーネルでは簡単のため `x` と同じ $[T, H]$ の形で渡している。実際のモデルの倍率は $H$ 個の値をすべてのトークンで共有する。最初の 2 つの `dma_copy` で `x` と `g` を SBUF の `xs` と `gs` に運ぶ。`nisa.activation_reduce` が集計の命令で、ScalarE が `xs` の各要素を 2 乗し、自由な次元に沿って足し合わせて `ss` に書く。2 乗した値そのものは `sq` に書かれるが使わない。次の `nisa.activation` は、$f(\text{data} \cdot \text{scale} + \text{bias})$ の式で $r = 1/\sqrt{\mathit{ss}/H + \varepsilon}$ を 1 命令で計算する。$H$ で割って平均にすること、$\varepsilon$ を足すこと、平方根を取ること、逆数にすることの 4 つが 1 つの命令に入っている。

`nisa.scalar_tensor_tensor` は $(x \times r) \times g$ を計算する。`rr` は $[T, 1]$ なので、各トークンの $r$ がそのパーティションの全要素に配られる。配るための別の命令は要らず、1 つの命令の中で行われる。書き込み先の `y` は BF16 で、入力の `xs`、`rr`、`gs` は FP32 なので、次の行列積の入力を BF16 にするための型の変換が、この命令の中で済んでいる。

```python
    yT = nl.ndarray((P, H // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(H // P):
        pt = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=y[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=yT[:, j, :], src=pt, engine=nisa.engine.vector)
    ps = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.psum)
    for k in range(H // P):
        m = nl.ndarray((P, N), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, :])
        nisa.nc_matmul(dst=ps, stationary=yT[:, k, :], moving=m, accumulate=k > 0)
    o = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=o, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray((T, N), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=o)
    return out
```

[kernels/combine.py の rmsnorm_qkv の後半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L101-L115)

`yT` は転置した結果を置く SBUF の $[128, H/128, T]$ の配列である。最初のループは 32 回まわり、`y` の $[T, 128]$ の部分を `nc_transpose` で TensorE により $[128, T]$ に入れ替え、PSUM の `pt` に書く。TensorE の結果は PSUM にしか書けないので、VectorE の `tensor_copy` で SBUF の `yT[:, j, :]` に写す。2 つ目のループは 第 24 章 の `mm_relu` と同じ行列積で、重み `w` を 128 行ずつ運び、`yT` の $k$ 枚目のタイルを stationary に、重みを moving にして PSUM の `ps` に 32 回足し込む。最後に VectorE で PSUM から SBUF に写し、DMA で HBM に書く。正規化した値は、`y` から `pt` を経て `yT` に移り、そのまま行列積に入る。融合した場合、この値は一度も HBM に出ない。[`mode="hbm"` のときだけ](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L97-L100)、正規化した `y` を HBM の `scratch` に書き、読み戻す。往復させるのは BF16 に丸めた後の正規化の結果である。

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

トークン数がいちばん小さい場合は、128 個あるパーティションのうち 1 個しかデータを持たない、極端なケースでもある。トークンの数を増やすと、運ぶデータの量は増えるが、ScalarE や VectorE の 1 回の命令が同時に使うパーティションの数も増える。第 26 章 では、トークン数を増やして測り、時間がどれだけ増えるか、そして往復させた場合との差がどう変わるかを見る。
