---
title: "TensorE の systolic array"
---

# はじめに

作業者が縦横の格子に並んだ工場を思い浮かべる。どの作業者も、自分の持ち場に固有の数字を 1 つ覚えており、持ち場を動かない。左からは、数字の書かれた部品が流れてくる。作業者は部品の数字と自分の数字を掛け、上の人から受け取った合計に足して、下の人へ渡す。部品はそのまま右の人へ渡す。いちばん下の人から出てくる合計が、完成した製品である。TensorE はこれと同じ動きで行列積を計算する。動かずに持ち場へ置いたままの数字が stationary、流れてくる部品が moving で、完成した合計は PSUM という結果用のメモリに入る。

この工場では、数字を持つ人が 1 列しかいなくても、128 列いても、部品を流し込む時間は変わらない。時間を決めるのは、流す部品の列の数である。

第 7 章 の下限の式 $T \ge \max(F/P,\ B/BW)$ は、演算の回数 $F$ を演算性能 $P$ で割った時間を使っていた。attention の射影と FFN の中心である行列積は、NeuronCore の中では TensorE が受け持つ。この章で使う TFLOPS の公開値も、TensorE の値である。ところが、TensorE に続けて出す命令の間隔は、公開文書の目安では FLOP の数ではなく、流し込む側の行列の列の数で決まる。置く側の行列が 1 列の命令は、128 列の命令と同じサイクル数を使って、128 分の 1 の FLOP しか計算しない。この章の目的は、TensorE の命令を何サイクルおきに出せるかを、行列の形から数えられるようになることである。

# TensorE の作り: stationary と moving

NeuronCore-v3 の TensorE は、[積和のセルを $128 \times 128$ 個、格子に並べた回路](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)で、2.4 GHz で動く。積和のセルは英語で processing element と呼ばれ、以下では PE と書く。PE を格子に並べ、データを次の PE へ 1 サイクルごとに手渡しながら計算する回路を systolic array と呼ぶ。公開されている演算性能は、dense な行列積で BF16 が 79 TFLOPS、cFP8 が 158 TFLOPS である。この章では BF16 を中心に測る。

![TensorE の PE 格子。stationary が格子に 1 回読み込まれて置かれたまま、moving が列ごとに流れ込み、下から出た和が PSUM に入る](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/tensore-pe-grid-ja.png)
*図 17-1: TensorE の PE 格子*

TensorE は、2 つの行列を役割の違う 2 つの入力として受け取る。置く側の `stationary` は、PE の格子に 1 回読み込まれ、命令の間ずっと置かれたままになる。この読み込みの時間は、目安の式には現れない。流す側の `moving` は、列が順に格子に流し込まれる。どちらも最初の次元はパーティションの次元である。TensorE は、stationary と moving の同じパーティションにある値どうしを掛け、その積をパーティションの次元に沿って足し合わせる。以下ではこの次元を縮約の次元と呼ぶ。stationary を $[K, M]$、moving を $[K, N]$ とすると、命令 1 回で $M \times N$ の結果を計算する。

$$
C_{mn} = \sum_{k=0}^{K-1} S_{km}\, V_{kn}
$$

ここで $S$ が stationary、$V$ が moving、$C$ が結果である。行列の記号で書くと $C = S^{\mathsf T} V$ である。普通の行列積 $AB$ を計算したいときは、$A$ を転置したものを stationary に置く。格子の $k$ 行 $m$ 列の PE は $S_{km}$ を持ち、格子の列 1 本が結果の行 1 本を受け持つ。たとえば $S_{00}=1$、$S_{10}=3$、$V_{00}=5$、$V_{10}=7$ なら、$C_{00} = 1 \times 5 + 3 \times 7 = 26$ である。$K$ と $M$ は 128 まで、$N$ は 512 までという[大きさの上限](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)がある。図 17-1 のとおり、moving の列は 1 サイクルに 1 本ずつ、行ごとに 1 サイクルずつずれて格子に入る。各 PE は 1 サイクルごとに 2 つのことをする。受け取った moving の値をそのまま同じ行の次の PE へ渡し、同時にその値と自分の stationary の値を掛けて上の PE から来た途中の和に足し、下の PE へ渡す。moving の値は横に、途中の和は縦に流れるので、moving の値 1 個は同じ行の最大 128 個の PE で使い回される。縮約の次元が格子の行の数より長い行列は、行の数ごとのタイルに分け、2 枚目以降のタイルの命令では、和が 1 枚目と同じ PSUM のマスに足し込まれる。この足し込みの仕組みは 第 18 章 で詳しく扱う。

続けて出す行列積の命令の間隔は、[おおよそ $\max(N, 64)$ サイクル](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)である。$N$ は moving の列の数である。この式では、moving の列が 64 本より少なくても、命令 1 回は 64 サイクルかかる。この式は Trainium と Inferentia2 向けの目安で、この章では NeuronCore-v3 でも成り立つと仮定して使う。次の節の実測は命令 1 回だけなので、この式が正しいかどうかまでは確かめられない。確かめるには命令を多く並べる必要があり、それは 第 19 章 で行う。この値は次の命令を出せるまでの間隔で、命令 1 回が終わるまでの時間ではない。格子を抜けるのに時間がかかるため、1 回だけの命令はこれより長くかかるが、続けて出せば前の和が抜けきる前に次が入り、全体の時間はほぼ間隔の合計になる。以下ではこの間隔を 1 命令の時間の下限として使う。

ここから、命令 1 回の性能が計算できる。$K = M = 128$、$N = 512$ のとき、命令 1 回の FLOP の数は掛け算と足し算を 1 回ずつと数えて $2 \times 128 \times 128 \times 512 \approx 1.68 \times 10^{7}$ である。かかる時間は 512 サイクルで、2.4 GHz なら $512 \div (2.4 \times 10^{9}) \approx 213$ ns になる。割り算すると約 78.6 TFLOPS で、公開値の BF16 の 79 TFLOPS と丸めて一致する。1 サイクルあたりの FLOP は、$N$ が 64 以上なら $2KM$ になり、$N$ によらない。つまり公開値は、stationary が $128 \times 128$ で格子を埋め、moving の列が 64 本以上あり、命令を隙間なく続けた場合の値と読める。この計算は BF16 の場合であり、cFP8 の公開値はその 2 倍なので、同じ計算は当てはめられない。

# ワークショップ: 命令 1 回の時間を測る

:::message alert
**目標**: $\max(N, 64)$ サイクルという TensorE 自身の時間の下限が、カーネルを起動する固定の時間と比べてどれだけ小さいかを実機で確かめる。
:::

:::message
**問い**: 次の 3 つの命令について、間隔の目安のサイクル数と、FLOP の数を計算しよう。A は $K = M = 128$、$N = 512$、B は A の $M$ だけを 1 に変えたもの、C は A の $N$ だけを 32 に変えたものである。1 サイクルあたりの FLOP がいちばん多いのはどれか。また、A を 1 回だけ出すカーネルを測ると、実測は A の目安に近い値になるだろうか。
:::

:::details 答えの一例
| 命令 | サイクル数 | FLOP の数 | 1 サイクルあたりの FLOP |
|---|---|---|---|
| A | 512 | 16,777,216 | 32,768 |
| B | 512 | 131,072 | 256 |
| C | 64 | 1,048,576 | 16,384 |

いちばん多いのは A である。B は PE の列を 1 本しか使わず、C は 32 列しか流さないのに 64 サイクルかかる。A の 512 サイクルは約 0.213 µs にあたる。一方、第 11 章 で測ったとおり、タイル 1 枚を写すだけのカーネルでも 14.4 µs かかる。A を 1 回だけ出すカーネルにも同じ起動の時間がかかるので、実測は 0.213 µs ではなく、14.4 µs を少し超える値になると予想できる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドで `matmul_k128_m128_n512` をコンテナの中で実行し、結果の JSON を `/tmp/nkiw-08a.jsonl` に書く。2 つ目のコマンドで、その JSON から下限を計算し、起動の目安および実測と並べて表にする。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_k128_m128_n512 2>/dev/null" | tee /tmp/nkiw-08a.jsonl
```

```bash
python3 - <<'EOF'
import json
CLOCK = 2.4e9
N = 512
LAUNCH = 14.4
n_instr = 1
bound = n_instr * max(N, 64) / CLOCK * 1e6
for line in open("/tmp/nkiw-08a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    t = r["device_us_mean"]
    print(f"{'case':24} {'correct':>7} {'bound[us]':>9} {'launch[us]':>10} {'measured[us]':>13} {'measured/bound':>15}")
    print(f"{r['case']:24} {str(r['correct']):>7} {bound:9.3f} {LAUNCH:10.1f} {t:13.1f} {t / bound:15.1f}")
EOF
```
:::

コマンドの結果の一例を示す。`correct` が `true` なら、デバイスの結果が NumPy の答えと決めた誤差の範囲で一致している。`bound` が $\max(N, 64)$ サイクルから出した TensorE の時間の下限、`launch` が 第 11 章 で測った起動の目安、`measured` がデバイスの時計で 20 回測った平均、最後の列が実測が下限の何倍かを表す。

```text
case                     correct bound[us] launch[us]  measured[us]  measured/bound
matmul_k128_m128_n512       True     0.213       14.4          15.7            73.4
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

実測は、TensorE の時間の下限の約［ア］倍である。実測から起動の目安を引くと約［イ］µs が残り、起動の目安は実測の約［ウ］% にあたる。残った時間を全部 TensorE の計算時間と見なすことは［エ：できる・できない］。このカーネルは、行列積の前後に［オ］も出しているからである。
:::

:::details 答えと解説
［ア］は 73、［イ］は 1.3、［ウ］は 92、［エ］はできない、［オ］は DMA である。

![命令1回の行列積の時間。起動の目安14.4µsと実測15.7µsはほぼ同じ高さで、TensorEの下限0.213µsだけが桁違いに低い](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/matmul-launch-ja.png)
*図 17-2: 命令 1 回の行列積の下限・起動・実測*

実測のほとんどは起動の時間で説明でき、下限の 0.213 µs は実測の約 1 % にすぎない。残りの 1.3 µs には、入力と結果を運ぶ DMA の時間も混ざっており、この実測から TensorE の計算時間を取り出すことはできない。命令 1 回のカーネルをいくら測っても TensorE のスループットは見えないということであり、命令を増やして測る方法は 第 19 章 で扱う。
:::

# 結果の考察

TensorE の命令の間隔を決めるのは、流し込む側の列の数である。置く側を小さくしても間隔は縮まず、使われない PE が増えるだけである。だから速く使うには、置く側で格子を埋め、流す側の列を十分に長くする。これは公開文書の目安からの予想で、この章の実測ではまだ確かめていない。

実測から分かったのは、命令を 1 回だけ出すカーネルの時間はほとんどが起動の時間だということで、遅く見えても TensorE が遅いとは言えない。スループットを知るには、起動が目立たなくなるまで命令を増やし、複数の命令の結果を 1 つにまとめる必要がある。次の章では、命令を続けて出し、その結果を PSUM の上で足し込んでいくカーネルを見ていく。
