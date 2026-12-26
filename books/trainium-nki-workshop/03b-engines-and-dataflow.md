---
title: "コアの中の部品とデータが通る道"
---

# はじめに

工場のたとえを続けると、物理コアは生産ラインの中の作業場である。作業場には、得意な仕事の違う機械が並ぶ。行列の掛け算だけをする機械、材料の 1 つずつに同じ加工をする機械、複数の材料を 1 つにまとめる機械、手順を自由に組める機械である。材料は搬送機が倉庫から手元の置き場へ運び、機械は置き場にある材料だけを加工する。機械と搬送機は、それぞれ別の材料を相手に同時に動ける。

第 2 章 の下限の式では、1 秒あたりに計算できる回数を $P$ と書いた。機械ごとにスループットが違うので、$P$ は、どの機械で計算するかを決めて初めて数字になる。

この章では、物理コアの中の機械にあたる演算器と、搬送機にあたる DMA を説明し、行列積 1 回分のデータが通る道をたどる。最後に、行列の演算器のスループットを式で予想し、実測で確かめる。

# コアの中の部品

物理コアは、何でもこなす 1 つのプロセッサではない。役割の違う専用の演算器の集まりである。NKI では、演算器のことを engine と呼び、TensorE のように E を付けて書く。

| 部品 | 役割 | 公開文書の数字 |
|---|---|---|
| TensorE | 行列積と転置を受け持つ行列の演算器 | $128 \times 128$ の systolic array、2.4 GHz、FP8 で 158 TFLOPS、BF16 で 79 TFLOPS |
| VectorE | 出力の 1 要素が入力の複数の要素で決まる演算。合計、最大、正規化、要素どうしの演算 | 0.96 GHz、FP32 で 1.0 TFLOPS |
| ScalarE | 出力の 1 要素が入力の 1 要素で決まる演算。活性化関数など | 1.2 GHz、FP32 で 1.2 TFLOPS |
| GpSimd | C のコードを実行できる 8 個の汎用のプロセッサ | 1.2 GHz |
| DMA | メモリの間でデータを運ぶ | 物理コア 1 個あたり 16 個、チップあたり $16 \times 8 = 128$ 個 |

表の数字は [アーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)と [NeuronCore-v3 の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)のものである。

TensorE の systolic array は、掛け算と足し算をする小さなセルを $128 \times 128$ の格子に並べた回路である。片方の行列を格子に置いたまま、もう片方の行列を流し込んで行列積を計算する。格子に置く側を stationary、流す側を moving と呼ぶ。NKI からは、この行列積を `nisa.nc_matmul` という 1 つの命令で使える。行列積の時間が何で決まるかは 第 17 章 で詳しく測る。

表の 79 TFLOPS は、格子の大きさとクロックから計算できる。BF16 では、1 つのセルが 1 サイクルに掛け算と足し算を 1 回ずつ、合わせて 2 FLOP 行う。セルは $128 \times 128$ 個あるので、

$$
P = 128 \times 128 \times 2 \times 2.4 \times 10^{9} \approx 78.6 \times 10^{12}\ \text{FLOP/s}
$$

となり、四捨五入すると公開文書の 79 TFLOPS になる。

これらの部品は、それぞれ別々に命令を受け取り、同時に動ける。仕事を完全に重ねられれば、全体の時間はいちばん時間のかかる部品で決まる。たとえば TensorE が 10 µs、DMA が 6 µs なら全体は 10 µs で、DMA を 3 µs に縮めても 10 µs のままだが、TensorE を 4 µs に縮めると今度は DMA の 6 µs で決まる。第 29 章 では、実際に 2 つの演算器を同時に動かして時間を測る。

# データが通る道

行列積 1 回分のデータが、どの部品を通るかを図にする。図には、チップの HBM のほかに、コアの中の 2 つのメモリが出てくる。State Buffer を略した SBUF は演算器の作業用のメモリで、Partial Sum Buffer を略した PSUM は TensorE の結果を受けるメモリである。

![行列積 1 タイル分のデータが通る道。DMA が重みと活性値を HBM から SBUF へ運び、TensorE が SBUF の入力を読んで PSUM に足し込み、ScalarE か VectorE が PSUM の結果を SBUF へ退避させ、DMA が結果を HBM へ書き戻す](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-dataflow-ja.png)
*図 4-1: データが通る道*

1. **運び込む**: DMA が、重みのタイルと活性値のタイルを HBM から SBUF へ運ぶ。タイルは、計算のために小さく切ったデータの 1 枚である。活性値は、モデルの層に入る入力や、層が出した途中の計算結果である。
2. **掛ける**: TensorE が、SBUF にある 2 つの入力を読んで行列積を計算し、結果を PSUM に足し込む。
3. **退避する**: ScalarE か VectorE が、PSUM の結果を読んで SBUF へ書く。ScalarE なら、このとき活性化関数も一緒にかけられる。
4. **書き戻す**: DMA が、結果を SBUF から HBM へ運ぶ。

この 4 つの順番は、1 枚のタイルについては必ず守らなければならない。前の仕事の結果を次の仕事が使うからである。同時に動かせるのは、別々のタイルの仕事である。1 枚目を TensorE が計算している間に、DMA は 2 枚目を運べる。

この道で大事なのは、演算器が HBM を直接読めないことである。[HBM と SBUF の間の転送は DMA だけが行う](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)。HBM にあるデータを使う計算は、必ず DMA で SBUF へ運ぶところから始まる。

# 測り方

ここで、以降の章で使う実測の値の測り方をまとめておく。この本では、リポジトリの `workshop.py` に登録した測定の 1 つずつをケースと呼ぶ。ケースの時間は、trn2.48xlarge のデバイスの側の時計で 20 回実行した平均である。以下ではこの時計をデバイスの時計と書く。時間は、名前に `grid2` が付くケースを除いて物理コア 1 個で測った。`grid2` が付くケースは、論理コアの 2 個の物理コアに仕事を分けて実行する。

どの時間も、カーネルを 1 回実行するたびにかかる一定の時間を含む。この本ではこれを起動の費用と呼ぶ。起動の費用だけを直接測ることは難しいので、512 個の要素をコピーするだけの小さなケース `copy_f512` の時間で代用する。コピーの時間もわずかに含むので、起動の費用の近似値である。

# ワークショップ: 行列積の演算器の実測

:::message alert
**目標**: 行列積の時間を格子の大きさとクロックから予想し、実機の TensorE が 79 TFLOPS にどこまで近づくかを確かめる。
:::

:::message
**問い**: TensorE が 79 TFLOPS にどこまで近づけるかを調べるには、どんなカーネルを流し、測った時間から何を取り除いて比べればよいだろうか。
:::

:::details 答えの一例
入力を SBUF に置いたまま行列積だけを繰り返すケースを流し、演算の回数を時間で割った値を 2 通り、測った時間のままの値と起動の費用を引いた値で求めて公開値と比べる。

この章では `matmul_rate_bf16` を使う。$128 \times 128$ の行列と $128 \times 512$ の行列の積を 1,024 回繰り返す。結果の 1 要素につき掛け算と足し算を 128 回ずつ行うので、演算の回数は $F = 1024 \times 2 \times 128 \times 128 \times 512 \approx 1.72 \times 10^{10}$ FLOP である。すべてのセルが休まず働けば、時間は $F / P \approx 218.5$ µs になる。これが測る前の予想である。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。2 つ目のコマンドは `copy_f512` で起動の費用を測って `/tmp/nkiw-launch.jsonl` に書き、表のスクリプトはそこから引く起動の費用を読む。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_rate_bf16 2>/dev/null" | tee /tmp/nkiw-03a.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
P_PUBLIC = 79e12
LAUNCH_US = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
F = 1024 * 2 * 128 * 128 * 512
print(f"P_public = {P_PUBLIC / 1e12:.0f} TFLOPS, F = {F / 1e9:.2f} GFLOP, launch cost = {LAUNCH_US:.1f} us")
print(f"{'case':18} {'correct':>7} {'measured[us]':>13} {'TFLOPS raw':>10} {'TFLOPS -launch':>14} {'raw/public':>10}")
for line in open("/tmp/nkiw-03a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    raw = F / (t * 1e-6) / 1e12
    no_launch = F / ((t - LAUNCH_US) * 1e-6) / 1e12
    print(f"{r['case']:18} {str(r['correct']):>7} {t:13.1f} {raw:10.1f} {no_launch:14.1f} {raw / (P_PUBLIC / 1e12):10.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`correct` はデバイスの結果と NumPy の答えが一致したことを示す。`TFLOPS raw` は演算回数を `measured[us]` で割った値、`TFLOPS -launch` は起動の費用を引いてから割った値、`raw/public` は `TFLOPS raw` を 79 TFLOPS で割った比である。

```text
P_public = 79 TFLOPS, F = 17.18 GFLOP, launch cost = 14.4 us
case               correct  measured[us] TFLOPS raw TFLOPS -launch raw/public
matmul_rate_bf16      True         238.3       72.1           76.7       0.91
```

:::message
**穴埋め問題**: 結果の表と、測る前の予想の 218.5 µs を使って、空欄を埋めよう。

実測の時間から起動の費用を引くと約［ア］µs になり、予想より約［イ］µs 長い。起動の費用は約 14 µs なので、実測と予想の差のうち約［ウ］割はこれで説明できる。繰り返しの回数を 10 倍にすると起動の費用の割合は小さくなるので、`raw/public` は 0.91 から［エ］へ近づくと予想できる。
:::

:::details 答えと解説
［ア］は 223.9、［イ］は 5.4、［ウ］は 7、［エ］は 1、である。

実測 238.3 µs から起動の費用 14.4 µs を引くと 223.9 µs、予想 218.5 µs との差は 5.4 µs である。実測と予想の差 19.8 µs のうち 14.4 µs が起動の費用で、約 7 割を占める。残る約 5.4 µs は、ループ前後の DMA と PSUM への退避、または 1,024 回の命令間の隙間のどちらかで、この測定だけでは切り分けられない。起動の費用は実行のたびに一定なので、回数を増やすほど割合は縮み、`raw/public` は 0.91 より 1 に近づく。
:::

# 結果の考察

物理コアは、役割の違う専用の部品の集まりである。行列の演算器のスループットは、格子の大きさとクロックの掛け算で予想でき、実機でも、行列積だけを続ければその値の近くまで出た。公開文書の性能は、すべてのセルが休まず働いたときの上限であり、手の届かない数字ではない。

ただし、カーネルの時間には、起動の費用や、データを運んで退避させる時間も入る。行列積が短いカーネルほど、これらの割合が大きくなり、公開値から遠ざかる。上限に近づけるには、行列の演算器に仕事を切らさず渡し、運搬や退避をその裏で進める必要がある。

演算器に仕事を渡し続けられるかは、材料の置き場の広さと、運ぶ帯域で決まる。次の章では、HBM、SBUF、PSUM という 3 つの置き場を比べ、DMA がどんな条件で多くのデータを運べるかを見る。
