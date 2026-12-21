---
title: "2 つの演算と上限のモデルの層"
---

# はじめに

第 9 章 までは、カーネルの中の演算を 1 つだけ考えてきた。実際のカーネルには、行列積のあとに活性化関数をかけるなど、複数の演算が並ぶ。この章では、演算が 2 つあるときに下限の考え方がどう変わるかを、2 つの場合に分けて見る。最後に、第 2 章 から 第 9 章 までの考え方を、下限と実測の差を読むための層としてまとめる。

# 演算が 2 つになったとき

1 つ目は、2 つの演算が順番に並ぶ場合である。行列積の結果に活性化関数をかけるのがその例である。2 つを別々のカーネルにすると、間の結果を HBM に書いて読み戻す転送が増え、DMA の仕事 $W_{\text{DMA}}$ が増える。2 つを 1 つのカーネルにまとめると、間の結果は PSUM や SBUF に残り、転送が消える。まとめたカーネルを fused kernel と呼ぶ。trn2.48xlarge で測ると、行列積のあと ReLU をかけるカーネルは、まとめた `mm_relu_fused` が 114.8 µs、間に HBM の往復を入れた `mm_relu_hbm` が 121.7 µs だった。この差の詳細は 第 23 章 で読む。

2 つ目は、2 つの演算が互いの結果を使わない場合である。部品ごとの下限の式は、順番に走らせても同時に走らせても、長い方の時間を返す。違うのは実測が下限に届くかどうかで、別々の部品で同時に走らせれば、実測は 2 つの和ではなく長い方に近づく。これを NKI のカーネル [`two_engines`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L47-L75) で確かめた。

```python
def two_engines(st, mv, a, reps=256, mode="both"):
    s = nl.ndarray(st.shape, dtype=st.dtype, buffer=nl.sbuf)
    m = nl.ndarray(mv.shape, dtype=mv.dtype, buffer=nl.sbuf)
    x = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=s, src=st)
    nisa.dma_copy(dst=m, src=mv)
    nisa.dma_copy(dst=x, src=a)
    ps = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.psum)
    y = nl.ndarray((P, 2, 512), dtype=nl.float32, buffer=nl.sbuf)
    r = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=r, value=0.0)
    nisa.memset(dst=y, value=0.0)
    for i in range(reps):
        if mode in ("mm", "both"):
            nisa.nc_matmul(dst=ps, stationary=s, moving=m, accumulate=i > 0)
        if mode in ("act", "both"):
            nisa.activation(dst=y[:, i % 2, :], op=nl.relu, data=x)
```

ループは `reps` の既定の 256 回まわる。ループの中に、TensorE の `nc_matmul` と ScalarE の `activation` が交互に書いてある。2 つの命令の間にはデータの受け渡しがない。行列積は `s` と `m` から `ps` へ、ReLU は `x` から `y` へ書くだけである。`y[:, i % 2, :]` は、ReLU の書き先を 2 つの場所で交互に使う指定で、同じ場所への書き込みが続かないようにしている。`mode` で、行列積だけ、ReLU だけ、両方を選ぶ。

部品ごとの時間を出す。TensorE の下限は、256 命令で 1 命令 512 列なので、$256 \times 512 \div (2.4 \times 10^{9}) \approx 55$ µs である。ScalarE の時間には、ReLU だけを走らせた `two_engines_act` の実測 102.0 µs から起動の費用の約 16 µs を引いた約 86 µs を使う。この値はループの外の転送の時間も含み、256 命令で割ると 1 命令あたり $86 \div 256 \approx 0.34$ µs である。この約 86 µs は、ScalarE の最大のスループットから出した下限ではなく、同じカーネルの実測である。2 つを同時に走らせたときに届きうる時間は長い方の約 86 µs で、起動の費用を足すと約 102 µs になる。だから、ここで確かめるのは下限との一致ではなく、行列積を足しても時間が延びないことである。

![互いの結果を使わない 2 つの演算を 2 つの部品で動かした実測。TensorE だけは 74.3 µs、ScalarE だけは 102.0 µs、1 つのカーネルで両方を動かしても 102.1 µs で、長い方とほぼ同じになる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/two-ops-ja.png)
*図 10-1: 2 つの演算を 2 つの部品で動かした実測*

実測では、行列積だけの `two_engines_mm` が 74.3 µs、ReLU だけの `two_engines_act` が 102.0 µs、両方の `two_engines_both` が 102.1 µs だった。行列積だけの 74.3 µs は、TensorE の下限の約 55 µs に起動の費用を足した約 71 µs に近い。両方を入れても、2 つの和から起動の費用の 1 回分を引いた $74.3 + 102.0 - 16 \approx 160$ µs ではなく、長い方の 102.0 µs とほぼ同じ時間で終わった。TensorE と ScalarE が別々の部品として同時に動き、短い方の仕事が長い方の時間の中に収まったからである。2 つの演算が互いの結果を使わない場合は、第 27 章 でさらに詳しく扱う。

# 上限のモデルの層

ここまでの考え方を、以降の章で使う上限のモデルとして層に分けてまとめる。表の下の行ほど、コアの中身を細かく分け、部品の間の制約を足したものになる。

| 層 | 足すこと | 下限、または下限と実測の差への効き方 |
|---|---|---|
| L0 roofline | チップの演算性能 $P$ と HBM の帯域 $BW$ の 2 つだけ | 演算の回数 $F$ と運ぶバイト数 $B$ から $\max(F/P,\ B/BW)$ |
| L1 部品ごとの roofline | TensorE、ScalarE、VectorE、DMA のそれぞれの仕事 $W_c$ と最大のスループット $R_c$ | $\max_c W_c / R_c$。TensorE は列の数、DMA はバイト数で数える |
| L2 依存 | ある部品の出力を別の部品が待つ順序 | 待つ部品が働けない時間が加わり、実測が下限より延びる |
| L3 容量 | PSUM の 8 個の bank と、SBUF の上で使い回す場所の数 | 場所が足りないと、同時に進むはずの仕事が順番になる |
| L4 固定の費用 | 命令ごと、カーネルごとにかかる時間 | 小さな仕事を多く出すほど効く |

L4 の固定の費用は、trn2.48xlarge で測ると次の大きさだった。カーネルの起動は約 16 µs で、これは 第 11 章 の `copy_f512` から出す。`dge_mode` が hwdge の DMA の命令は 1 回あたり約 0.9 µs で、これは 第 13 章 で測る。ScalarE については固定の分だけを分けて測っておらず、この章で出した約 0.34 µs は `[128, 512]` の ReLU 1 命令の全体の時間である。

L0 と L1 は不等式で、$P$、$BW$、$R_c$ に本当の最大の値を入れる限り、どんなカーネルでも成り立つ下限である。407 GB/s や ReLU の約 0.34 µs のような実測の値を入れたときは、下限の見積もりになる。L2 から L4 は、カーネルの書き方によって下限と実測の差を作る原因の分類である。以降の章では、まず L1 で下限を出し、実測との差を L2 から L4 のどれで説明できるかを考える。

たとえば 第 23 章 の `mm_relu_fused` で L1 の下限を出す。TensorE の仕事は 64 命令で 1 命令 512 列なので、$64 \times 512 \div (2.4 \times 10^{9}) \approx 14$ µs である。DMA が運ぶのは、BF16 の入力 `[8192, 128]` と重み `[8192, 512]`、FP32 の出力 `[128, 512]` を合わせて約 $1.07 \times 10^{7}$ バイトで、407 GB/s で割ると約 26 µs である。L1 の下限は長い方の約 26 µs で、起動の費用を足しても約 42 µs だが、実測は 114.8 µs である。実測との差は $114.8 - 42 \approx 73$ µs である。このカーネルは、stationary に 64 回、重みに 64 回、出力に 1 回の、合わせて 129 回の小さな DMA の命令を出す。第 13 章 で測る hwdge の DMA の 1 命令あたり約 0.9 µs を仮に当てはめると $129 \times 0.9 \approx 116$ µs で、差の約 73 µs と同じ桁になる。ただし 116 µs は差の約 73 µs を超えるので、129 回の固定の費用が順番にすべて足されるという説明は成り立たない。固定の費用の一部が重なっているか、`dge_mode` を指定していないこのカーネルの DMA では 1 命令あたりの費用が約 0.9 µs と違うかである。

# ワークショップ: 2 つの演算を同時に動かす

:::message alert
**目標**: 互いの結果を使わない 2 つの演算を 1 つのカーネルで動かすと、実測が 2 つの和ではなく長い方に近づくことを確かめる。
:::

:::message
**問い**: 2 つの演算が同時に働けることを確かめるには、単独の時間と、1 つにまとめたときの時間を、それぞれ何と比べればよいだろうか。
:::

:::details 答えの一例
TensorE だけを使う時間、ScalarE だけを使う時間、両方を 1 つのカーネルで動かした時間の 3 つを測る。2 つが別々の部品で同時に働けるなら、3 つ目は 1 つ目と 2 つ目の和から起動の費用の重複分を引いた値ではなく、長い方に近いはずである。別のやり方として、順番に並ぶ演算どうしの融合でも同じ発想を使える。間に HBM の往復を挟んだカーネルと、PSUM や SBUF の上で完結させた融合カーネルを比べれば、往復をなくした分だけ時間が縮むかを確かめられる。

この章では `two_engines_mm`、`two_engines_act`、`two_engines_both` の 3 つと、`mm_relu_hbm`、`mm_relu_fused` の 2 つを使う。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-05c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-05c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r two_engines_mm two_engines_act two_engines_both mm_relu_fused mm_relu_hbm 2>/dev/null" | tee /tmp/nkiw-05c.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH_US = 16
rows = {}
for line in open("/tmp/nkiw-05c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r["device_us_mean"]
mm, act, both = rows["two_engines_mm"], rows["two_engines_act"], rows["two_engines_both"]
hbm, fused = rows["mm_relu_hbm"], rows["mm_relu_fused"]
print("independent engines (TensorE + ScalarE, no data dependency)")
print(f"  mm={mm:.1f}us  act={act:.1f}us  both={both:.1f}us  sum-1launch={mm + act - LAUNCH_US:.1f}us  max={max(mm, act):.1f}us")
print("sequential (matmul then ReLU, data dependency)")
print(f"  hbm-roundtrip={hbm:.1f}us  fused={fused:.1f}us  diff={hbm - fused:.1f}us")
EOF
```
:::

コマンドの結果の一例を示す。`sum-1launch` は `mm` と `act` の和から起動の費用 1 回分を引いた値、`max` はそのうち長い方である。`both` がどちらに近いかを見る。下の行の `diff` は、HBM の往復を挟んだ場合と融合した場合の時間の差である。

```text
independent engines (TensorE + ScalarE, no data dependency)
  mm=74.3us  act=102.0us  both=102.1us  sum-1launch=160.3us  max=102.0us
sequential (matmul then ReLU, data dependency)
  hbm-roundtrip=121.7us  fused=114.8us  diff=6.9us
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`both` の実測の 102.1 µs は、`sum-1launch` の［ア］µs よりも、`max` の［イ］µs に近い。これは、TensorE と ScalarE が［ウ］働き、短い方の仕事が長い方の時間に隠れたからである。一方、順番に並ぶ `mm_relu` では、融合によって時間が往復ありの 121.7 µs から［エ］µs へ縮んだ。
:::

:::details 答えと解説
［ア］は 160.3、［イ］は 102.0、［ウ］は同時に、［エ］は 114.8、である。

`two_engines_both` は、`mm` と `act` を別々に走らせた時間の和から起動の費用の重複分を引いた 160.3 µs ではなく、長い方の `act` の 102.0 µs とほぼ同じ 102.1 µs だった。図 10-1 の 3 本の帯のうち、両方を動かした帯の長さが、単独の帯のうち長い方とほぼ重なっているのがこの結果である。これは、TensorE と ScalarE が別々の部品として同時に動き、短い方の TensorE の仕事が、長い方の ScalarE の時間の中に収まったからである。一方、`mm_relu` は行列積の結果に ReLU をかける、データの依存がある組み合わせである。間に HBM の往復を挟むと 121.7 µs かかるが、PSUM や SBUF の上で完結させる融合にすると 114.8 µs に縮む。縮んだのは 6.9 µs で、`two_engines_both` のような同時実行の効果ではなく、往復の転送そのものが減った分である。
:::

# 結果の考察

この章の本質は、2 つの演算の関係によって、性能の上限への近づき方が変わることである。互いの結果を使わない演算どうしは、別々の部品で同時に動けるので、実測は 2 つを足した時間ではなく、長い方の時間に近づく。一方、片方の結果をもう片方が使う演算どうしは、同時には動けないので、間の結果をメモリに書いて読み直す往復をなくし、仕事そのものを減らすしか時間を縮める手がない。どちらの場合も、実測は部品ごとの性能の上限からまだ離れている。部品どうしが互いを待つ順序、メモリの容量、命令ごとに積み重なる決まった費用という、ここまで積み上げてきた見方が、その差を読むための共通の道具になる。次の章では、実際にカーネルを 1 つ書いて、ここまでの値がコードのどの行から出てくるかを、はじめから最後まで追う。
