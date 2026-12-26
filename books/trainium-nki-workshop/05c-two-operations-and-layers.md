---
title: "2 つの演算と上限のモデルの層"
---

# はじめに

洗濯に 30 分、炊飯に 50 分かかるとする。別の機械なので、同時に動かせば 80 分ではなく 50 分で両方終わる。では洗濯と乾燥ならどうか。同じ服は洗い終わるまで乾かせないが、洗った服をいったん押し入れにしまい、取り出してから乾燥機に入れるような手間は省ける。

カーネルの中の 2 つの演算にも、別々の部品で同時に動かせる場合と、片方の結果をもう片方が待つ場合がある。押し入れへの往復にあたるのが、間の結果を HBM に書いて読み戻す転送である。この章では、それぞれの時間を実機で確かめ、最後に下限と実測の差を読む見方を 5 つの層にまとめる。

# 演算が 2 つになったとき

1 つ目は、2 つの演算が順番に並ぶ場合である。行列積の結果に活性化関数をかけるのがその例である。別々のカーネルにすると HBM に書いて読み戻す転送と起動 1 回分が余計にかかるが、1 つのカーネルにまとめて PSUM や SBUF に残せば、どちらも消える。まとめたカーネルを fused kernel と呼び、詳細は 第 24 章 で読む。ワークショップでは転送の効果だけを見るため起動 1 回で往復だけを挟んだカーネルと比べる。

2 つ目は、2 つの演算が互いの結果を使わない場合である。部品ごとの下限の式は各部品の仕事の量だけを見ていちばん長くかかる部品の時間を返し、命令を出す順番は入らない。違うのは実測が下限に届くかどうかで、同時に走らせれば実測は和ではなく長い方に近づく。これを NKI のカーネル [`two_engines`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/combine.py#L47-L75) で実機で確かめる。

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

載せたのは関数の前半で、結果を HBM に書き出す後半は省いた。`r` はこの範囲では使わず、測りたいのは最後のループである。

ループは `reps` の既定の 256 回まわる。`nc_matmul` と `activation` が交互に書いてあるが、Python の行が上から順に読まれることと計算の実行順序は別で、できた命令は TensorE 用、ScalarE 用と部品ごとの流れに分かれ、ほかの部品の結果が必要なときだけ待つ。2 つの命令にデータの受け渡しはなく待つ理由がないので並んで進む。行列積は `s` と `m` から `ps` へ、ReLU は `x` から `y` へ書くだけで、`mode` で行列積だけ、ReLU だけ、両方を選ぶ。

TensorE の下限は 256 命令で 1 命令 512 列なので $256 \times 512 \div (2.4 \times 10^{9}) \approx 55$ µs、起動の約 16 µs を足すと `mm` の予想は約 71 µs になる。ScalarE は最大スループットが分からないので、ReLU だけの実測から起動の費用を引いて 256 で割った約 0.34 µs を代わりに使うが、実測からの逆算なので `act` と合うのは当然で、確かめたいのは `both` である。同時なら `act` とほぼ同じ約 100 µs、順番なら約 159 µs になるはずである。第 29 章 でさらに扱う。

# 上限のモデルの層

性能の上限とは、これより速くはならないという限界であり、時間で言えばこれより短くはならない下限になる。この本では同じ限界を時間の下限として計算し、以降の章で使う上限のモデルを層に分けてまとめる。下の行ほど、コアの中身を細かく分け制約を足す。

| 層 | 足すこと | 下限、または下限と実測の差への効き方 |
|---|---|---|
| L0 roofline | チップの演算性能 $P$ と HBM の帯域 $BW$ の 2 つだけ | 演算の回数 $F$ と運ぶバイト数 $B$ から $\max(F/P,\ B/BW)$ |
| L1 部品ごとの roofline | TensorE、ScalarE、VectorE、DMA それぞれの仕事 $W_c$ と最大スループット $R_c$ | $\max_c W_c / R_c$。TensorE は列数、DMA はバイト数で数える |
| L2 依存 | ある部品の出力を別の部品が待つ順序 | 隠れきらない待ち時間の分、実測が下限より延びる |
| L3 容量 | PSUM の 8 個の bank と SBUF の使い回す場所の数 | 場所が足りないと、同時に進むはずの仕事が順番になることがある |
| L4 固定の費用 | 命令ごと、カーネルごとにかかる時間 | 小さな仕事を多く出すほど効く |

L4 の固定の費用は、trn2.48xlarge では次の大きさだった。起動は約 16 µs で 第 11 章 の `copy_f512` から出す。DMA の命令は、指示書を誰が作るかを選ぶ `dge_mode` が hwdge のとき約 0.9 µs で、意味は 第 13 章 で扱う。ScalarE は分けておらず、約 0.34 µs は ReLU 1 命令の全体の時間である。

以降の章ではまず L1 で下限を出し、差を L2 から L4 で考える。たとえば 第 24 章 の `mm_relu_fused` では、L1 の下限は TensorE 約 14 µs、DMA 約 26 µs で長い方の 26 µs、起動を足しても約 42 µs にしかならず、実測の 101.3 µs との差は約 59 µs ある。次に L4 を疑うと、行列積の 2 つの入力を 64 回ずつ読み出力を 1 回書くので DMA の命令は 129 回あり、1 回 0.9 µs が順番にかかるなら $129 \times 0.9 \approx 116$ µs で、今度は差の 59 µs を超える。小さな DMA の多さは有力な原因だが、費用は単純な足し算にはならず、DMA どうしが一部重なっているか、1 回あたりの費用がもっと小さいと考えられる。

# ワークショップ: 2 つの演算を同時に動かす

:::message alert
**目標**: 互いの結果を使わない 2 つの演算を 1 つのカーネルで動かすと、実測が 2 つの和ではなく長い方に近づくことを確かめる。
:::

:::message
**問い**: 2 つの演算が同時に働けることを確かめるには、単独の時間とまとめた時間を、それぞれ何と比べればよいだろうか。
:::

:::details 答えの一例
TensorE だけ、ScalarE だけ、両方を動かした時間の 3 つを測る。2 つが同時に働けるなら、3 つ目は和ではなく長い方に近いはずである。融合でも同じ発想を使え、HBM の往復を挟んだカーネルと融合カーネルの時間差を見れば、往復をなくした効果を確かめられる。この章では `two_engines_mm`、`two_engines_act`、`two_engines_both`、`mm_relu_hbm`、`mm_relu_fused` の 5 ケースを使う。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタへ、端末からそのまま貼って流す。次の行は起動の固定費として `copy_f512` を測り `/tmp/nkiw-launch.jsonl` に書き、表のスクリプトはそこから読む。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r two_engines_mm two_engines_act two_engines_both mm_relu_fused mm_relu_hbm 2>/dev/null" | tee /tmp/nkiw-05c.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH_US = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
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

コマンドの結果の一例を示す。`sum-1launch` は `mm` と `act` の和から起動の費用を引いた値、`max` はそのうち長い方で `both` がどちらに近いかを見る。`diff` は往復ありと融合の時間差である。

```text
independent engines (TensorE + ScalarE, no data dependency)
  mm=72.8us  act=100.4us  both=100.3us  sum-1launch=158.6us  max=100.4us
sequential (matmul then ReLU, data dependency)
  hbm-roundtrip=108.1us  fused=101.3us  diff=6.8us
```

:::message
**穴埋め問題**: 結果の表から計算して、空欄を埋めよう。

`mm` と `act` の和から `sum-1launch` を引くと、起動の費用は［ア］µs と分かる。これを `mm` から引くと TensorE の仕事の時間は［イ］µs である。一方、`sum-1launch` から `both` を引くと、同時に動かして縮んだ時間は［ウ］µs になる。［イ］と［ウ］がほぼ等しいので、TensorE の仕事は［エ］の仕事の時間にほぼ隠れたと言える。
:::

:::details 答えと解説
［ア］は $72.8 + 100.4 - 158.6 = 14.6$、［イ］は $72.8 - 14.6 = 58.2$、［ウ］は $158.6 - 100.3 = 58.3$、［エ］は ScalarE、である。

![互いの結果を使わない 2 つの演算を 2 つの部品で動かした実測。TensorE だけは 72.8 µs、ScalarE だけは 100.4 µs、1 つのカーネルで両方を動かしても 100.3 µs で、長い方とほぼ同じになる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/two-ops-ja.png)
*図 10-1: 2 つの演算を 2 つの部品で動かした実測*

`two_engines_both` は長い方の `act` の 100.4 µs とほぼ同じ 100.3 µs だった。図 10-1 で両方を動かした時間が、単独で動かした時間のうち長い方とほぼ重なるのがこの結果で、TensorE と ScalarE が同時に動き、短い方の仕事が長い方の時間に収まったからである。一方 `mm_relu` は依存のある組み合わせで、HBM の往復を挟むと 108.1 µs、融合にすると 101.3 µs に縮む。縮んだ 6.8 µs は往復をなくした効果だが、DMA の命令を出す費用や待ち時間も含まれ、内訳は分けられない。
:::

# 結果の考察

2 つの演算にかかる時間は、仕事の量だけでなく 2 つの関係で決まる。互いの結果を使わず別々の部品で動く演算は重ねられ、全体の時間を決めるのは長い方で短い方はその陰に隠れる。短い方をいくら速くしても全体は速くならない。

片方の結果をもう片方が使う場合は、同じデータは待つしかない。それでも、間の結果をコアの中に残せば HBM への往復をなくせる。データを分け別の部分どうしを重ねる方法もあり、後の章で扱う。

部品ごとの下限は、すべてが重なったときの目標である。実測がそこに届かなければ、部品が互いを待っていないか、置き場所が足りているか、小さな命令を出しすぎていないかを順に疑う。層はその探し方の道具であり、次の章ではカーネルを 1 つ書き、値がコードのどの行から生まれるのかを追う。
