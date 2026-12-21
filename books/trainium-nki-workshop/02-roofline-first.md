---
title: "1 コア 1 演算の roofline"
---

# はじめに

カーネルの時間は、厨房の料理人と運び手の関係にたとえられる。料理人は届いた材料を調理し、運び手は倉庫から材料を運ぶ。料理人がどれだけ手早くても、材料が届かなければ調理できない。運び手がどれだけ急いでも、料理人の手が空かなければ料理は進まない。2 人が同時に働いても、料理が出そろう時刻は、仕事の量が多い方の人が自分の分を終える時刻より早くならない。

カーネルでは、料理人が演算器、運び手がメモリとの間の転送、材料がデータにあたる。この章では、演算器が 1 つ、メモリが 1 つのコアで演算を 1 つだけする、いちばん単純な場合を roofline モデルで扱う。roofline モデルは、演算器の性能とメモリの帯域から、カーネルが出せる性能の上限を見積もるモデルである。性能の上限は、時間で言えばこれより短くは終わらないという下限で、この本ではおもにこの時間の下限の形で使う。

![1 コア 1 演算の 3 つの場合。演算で決まる場合、メモリで決まる場合、釣り合う場合のそれぞれで、コアの帯とメモリの帯にタイル 1 から 6 を時間の順に並べ、長い方の帯の終わりが時間 T になる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roof-three-ja.png)
*図 2-1: 1 コア 1 演算の 3 つの場合*

図 2-1 は、仕事を 6 つのタイルに分け、メモリがタイル $i+1$ を運ぶ間にコアがタイル $i$ を計算する様子を、3 つの場合で並べたものである。タイルは、仕事を小さく分けた 1 個分を指す。演算で決まる場合は計算の帯が長く、転送は計算の裏に隠れる。英語では compute-bound と呼ぶ。メモリで決まる場合は転送の帯が長く、コアは毎回データを待つ。英語では memory-bound と呼ぶ。釣り合う場合は、2 つの帯の長さが等しい。どの場合でも、時間 $T$ は長い方の帯の終わりで決まる。

# 下限の式

roofline モデルは、Williams、Waterman、Patterson が 2009 年に示した[性能の上限の見積もり方](https://doi.org/10.1145/1498765.1498785)である。カーネルが浮動小数点の演算を $F$ 回し、メモリとの間で $B$ バイトを運ぶとする。演算器は 1 秒に $P$ 回まで演算でき、メモリは 1 秒に $BW$ バイトまで運べるとする。$P$ を演算性能、$BW$ を帯域と呼ぶ。

$F$ 回の演算には少なくとも $F/P$ 秒、$B$ バイトの転送には少なくとも $B/BW$ 秒かかる。カーネルは両方を終えなければならないので、実行時間 $T$ は次の値より短くならない。

$$
T \ge \max\left(\frac{F}{P},\ \frac{B}{BW}\right)
$$

$\max$ は、2 つのうち大きい方を表す。この式は、演算と転送が同時に進むかどうかによらず成り立つ。$T$ が下限に一致するのは、長い方の仕事が最初から最後まで最大のスループットで動き、短い方の仕事がその間にすべて収まるときだけである。図 2-1 で時間が下限より少し長いのは、最初のタイルを運ぶ間はコアが待ち、最後のタイルを計算する間はメモリが休むからである。逆に、演算と転送がまったく重ならずに順に進むと、時間は $F/P + B/BW$ に近づく。これは下限の 2 倍を超えない。

2 つの項のどちらが大きいかは、1 バイトあたりの演算の回数 $F/B$ で決まる。この値を演算強度と呼び、英語の operational intensity を略して $\mathit{OI}$ と書く。$F/P \ge B/BW$ は $\mathit{OI} \ge P/BW$ と同じなので、$P/BW$ が 2 つの場合の分かれ目になる。性能を $F/T$ とすると、下限の式は性能の上限 $\min(P,\ \mathit{OI} \times BW)$ と同じことを言っている。横軸に演算強度、縦軸に性能をとって両方を対数の目盛りで描くと、上限は右上がりの線と水平な線をつないだ屋根の形になる。名前の roofline は、この形から来ている。

![物理コア 1 個の roofline。両対数の軸で、性能の上限は OI × BW の右上がりの線に沿って分かれ目の約 194 FLOP/バイトまで上がり、その先は P = 79 TFLOPS で水平になる。ベクトルの足し算、行列とベクトルの積、2048 の 3 乗の行列積の 3 点を線の上に置いている](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roofline-ja.png)
*図 2-2: 物理コア 1 個の roofline*

図 2-2 の $P$ と $BW$ は、このあとのワークショップで使う物理コア 1 個の値である。$P$ は BF16 の演算性能の公開値の 79 TFLOPS、$BW$ は HBM というメモリから読む帯域の実測の 407 GB/s で、分かれ目は約 194 FLOP/バイトになる。どちらの値の出どころも次の章で説明する。

演算強度は、計算の形だけで決まる。FP32 のベクトルの足し算は、1 要素あたり 1 FLOP の演算に対して読み 8 バイトと書き 4 バイトを運ぶので、演算強度は $1/12 \approx 0.08$ である。BF16 の行列とベクトルの積は、2 バイトの重み 1 個につき掛け算と足し算を 1 回ずつするので、約 1 である。BF16 の $N \times N$ の行列積は、$2N^3$ FLOP に対して入力 2 枚と出力 1 枚の $6N^2$ バイトを運ぶので $N/3$ になり、$N = 2048$ なら約 683 である。前の 2 つは分かれ目よりずっと左にあり、行列積は右にある。

# ワークショップ: 同じ行列積で B を変える

:::message alert
**目標**: 演算の回数 $F$ が同じでも、運ぶバイト数 $B$ を変えると、下限を決める側が転送から演算へ入れ替わることを実機で確かめる。
:::

:::message
**問い**: 下限の式 $T \ge \max(F/P,\ B/BW)$ のうち、$B$ だけが下限を動かすことを確かめるには、どんなカーネルを用意して、何を比べればよいだろうか。
:::

:::details 答えの一例
$F$ が同じで $B$ だけが違う 2 つのカーネルを用意し、それぞれの演算強度を roofline の上に置いて、測る前に下限を予想する。そのうえで実測の時間を下限と比べる。

この章では、同じ $2048 \times 2048 \times 2048$ の BF16 の行列積を 2 通りに書いたカーネルを使う。出力はどちらも FP32 で、$F = 2 \times 2048^3 \approx 1.72 \times 10^{10}$ FLOP である。どちらのカーネルも、2 つの入力の行列 `at` と `b` から、出力の行列 $c = \mathrm{at}^{\top} \times b$ を計算する。`at` と `b` はどちらも $2048 \times 2048$ の BF16 の行列である。`matmul_tiled` は出力を 128 行ずつ計算し、そのたびに `b` の全体を読み直すので、`b` を $2048 \div 128 = 16$ 回読む。`matmul_resident` は `b` の全体をコアの中のメモリに 1 回だけ読み込み、出力のすべての行でそれを使い回す。

| ケース | 書き方 | $B$ | 演算強度 |
|---|---|---|---|
| `matmul_tiled_2048x2048x2048_grid1` | 入力の行列 `b` の全体を 16 回読み直す | 約 $1.59 \times 10^{8}$ バイト | 約 108 |
| `matmul_resident_2048x2048x2048` | `b` をコアの中のメモリに 1 回だけ読み込む | 約 $3.36 \times 10^{7}$ バイト | 512 |

![測る前の予想。物理コア 1 個の roofline の上で、B が大きい書き方は分かれ目の左の転送で決まる側に、B が小さい書き方は分かれ目の右の演算で決まる側に置かれる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roof-predict-ja.png)
*図 2-3: 測る前の予想*

図 2-3 のとおり、`b` を読み直す書き方は分かれ目の約 194 より左に、1 回だけ読む書き方は右に来る。$B$ の数え方は第 6 章でコードを読みながら説明する。確かめ方はほかにもある。たとえば、読み直しの回数を 16 回から 1 回まで段階的に変えるケースを並べれば、分かれ目を越える点を直接探せる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つのケースをコンテナの中で実行し、結果の JSON を `/tmp/nkiw-ch02.jsonl` に書く。2 つ目のコマンドで、その JSON から下限を計算し、実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch02 && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch02:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_tiled_2048x2048x2048_grid1 matmul_resident_2048x2048x2048 2>/dev/null" | tee /tmp/nkiw-ch02.jsonl
```

```bash
python3 - <<'EOF'
import json
P, BW = 79e12, 407e9
N = 2048
F = 2 * N ** 3
B = {
    "matmul_tiled_2048x2048x2048_grid1": N * N * 2 + 16 * N * N * 2 + N * N * 4,
    "matmul_resident_2048x2048x2048": N * N * (2 + 2 + 4),
}
print(f"P = {P / 1e12:.0f} TFLOPS, BW = {BW / 1e9:.0f} GB/s, ridge P/BW = {P / BW:.0f} FLOP/byte, F = {F / 1e9:.2f} GFLOP")
print(f"{'case':36} {'correct':>7} {'B[MB]':>7} {'OI':>5} {'F/P[us]':>8} {'B/BW[us]':>9} {'bound[us]':>10} {'bound by':>9} {'measured[us]':>13} {'measured/bound':>15}")
for line in open("/tmp/nkiw-ch02.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    b = B[r["case"]]
    tf, tb = F / P * 1e6, b / BW * 1e6
    bound = max(tf, tb)
    t = r["device_us_mean"]
    side = "compute" if tf >= tb else "memory"
    print(f"{r['case']:36} {str(r['correct']):>7} {b / 1e6:7.1f} {F / b:5.0f} {tf:8.1f} {tb:9.1f} {bound:10.1f} {side:>9} {t:13.1f} {t / bound:15.2f}")
EOF
```
:::

コマンドの結果の一例を示す。1 行目は計算に使った値で、その下が 1 ケース 1 行の表である。`correct` が `True` なのは、デバイスの結果が NumPy の答えと決めた誤差の範囲で一致したことを表す。`F/P` と `B/BW` が下限の 2 つの項で、大きい方が `bound`、どちらの項で決まったかが `bound by` である。`measured` はデバイスの時計で 20 回測った平均で、最後の列は実測が下限の何倍かを表す。

```text
P = 79 TFLOPS, BW = 407 GB/s, ridge P/BW = 194 FLOP/byte, F = 17.18 GFLOP
case                                 correct   B[MB]    OI  F/P[us]  B/BW[us]  bound[us]  bound by  measured[us]  measured/bound
matmul_tiled_2048x2048x2048_grid1       True   159.4   108    217.5     391.6      391.6    memory         616.3            1.57
matmul_resident_2048x2048x2048          True    33.6   512    217.5      82.4      217.5   compute         249.0            1.14
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`matmul_resident` は `matmul_tiled` に比べて $B$ が約［ア］分の 1 で、下限を決める項が［イ］から［ウ］に入れ替わった。実測の時間は約［エ］分の 1 になったが、下限の比の約 1.8 分の 1 より大きく縮んでいる。これは、`matmul_tiled` の実測が下限の［オ］倍で、`matmul_resident` の［カ］倍より下限から遠いからである。
:::

:::details 答えと解説
［ア］は約 4.8、［イ］は転送の項 $B/BW$、［ウ］は演算の項 $F/P$、［エ］は約 2.5、［オ］は 1.57、［カ］は 1.14 である。

![同じ行列積で B を変えたときの実測。matmul_tiled は演算強度 108 で上限 44 TFLOPS に対して実測 28 TFLOPS、matmul_resident は演算強度 512 で上限 79 TFLOPS に対して実測 69 TFLOPS。白抜きの印が上限、塗りの印が実測](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/roof-workshop-ja.png)
*図 2-4: 同じ行列積で B を変えたときの実測*

$B$ は 159.4 MB から 33.6 MB になり、$159.4 \div 33.6 \approx 4.8$ である。`matmul_tiled` では $B/BW$ の 391.6 µs が $F/P$ の 217.5 µs より大きいので、下限は転送で決まる。`matmul_resident` では $B/BW$ が 82.4 µs まで下がり、$F/P$ の 217.5 µs の方が大きくなる。図 2-4 で、白抜きの印が分かれ目の左の斜めの線から、右の水平な線へ移ったのがこの入れ替わりである。

下限は 391.6 µs から 217.5 µs へ約 1.8 分の 1 になった。一方、実測は 616.3 µs から 249.0 µs へ、$616.3 \div 249.0 \approx 2.5$ 分の 1 になった。実測の方が大きく縮んだのは、2 つのカーネルで下限からの離れ方が違うからである。図 2-4 の白抜きと塗りの印の縦の間隔がその離れ方で、`matmul_tiled` は下限の 1.57 倍、`matmul_resident` は 1.14 倍だった。`b` を読み直す書き方は、$B$ を増やすだけでなく、下限から遠い時間の使い方もしている。
:::

# 結果の考察

この章の本質は、カーネルの時間の下限がハードウェアの性能だけでは決まらず、カーネルの書き方で変わることである。下限は、演算にかかる時間と、メモリとの間でデータを運ぶ時間の長い方だった。ワークショップでは、同じ行列積を、片方の入力の行列をメモリから何度も読み直す書き方と、1 回だけ読んで使い回す書き方で比べた。演算の回数は同じなのに、読み直しをやめて運ぶバイト数を減らすと、下限を決める側が転送から演算へ入れ替わり、実測の時間もそれに合わせて縮んだ。どちらの側が下限を決めるかが分かれば、時間を縮めるには演算を減らすべきか、運ぶ量を減らすべきかが決まる。

もう 1 つの本質は、実測と下限の差が次に調べる所を教えることである。読み直す書き方は、運ぶ量が多いだけでなく、実測が下限からも遠かった。差の候補は、転送と演算がどれだけ同時に進んでいるか、1 回の転送の大きさで帯域が出ているか、などである。

この差を切り分けるには、この章の式だけでは足りない。この章のコアは、演算器が 1 つ、メモリが 1 つという単純なものだった。実際のコアには、行列積をする演算器、要素ごとの演算をする演算器、データを運ぶ仕組みが別々にあり、メモリも容量と帯域の違う複数のメモリに分かれている。カーネルの演算も、行列積のあとに正規化をするように、複数が並ぶ。どの部品の仕事が下限を決め、部品どうしが互いを待つと時間がどれだけ延びるかを考えるには、先にコアの作りを知る必要がある。次の章でハードウェアの作りを見ていく。
