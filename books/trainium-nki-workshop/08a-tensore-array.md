---
title: "TensorE の systolic array"
---

# はじめに

工場の組み立てラインを思い浮かべる。作業者はそれぞれ自分の持ち場に固定され、流れてくる部品を受け取って次の持ち場へ渡す。ある作業者だけが特別な道具を手元にずっと持ったまま、流れてくる部品にその道具を当て続ける。部品が流れ切ったとき、ラインの終わりには完成した製品が積み上がっている。TensorE はこれと同じ形の回路で、行列積を計算する。手元にずっと置く道具が stationary、流れてくる部品が moving、積み上がる製品が PSUM の中の和にあたる。

第 7 章 の下限の式 $T \ge \max(F/P,\ B/BW)$ は、演算の回数 $F$ を演算性能 $P$ で割った時間を使っていた。attention の射影と FFN の中心である行列積を NeuronCore で受け持ち、公開されている TFLOPS の値もその値であるのが TensorE である。ところが、TensorE に続けて出す命令の間隔は、公開文書の目安では FLOP の数ではなく、流し込む側の行列の列の数で決まる。置く側の行列が 1 列の命令は、128 列の命令と同じサイクル数を使って、128 分の 1 の FLOP しか計算しない。この章の目的は、TensorE の 1 命令が何サイクルかかるかを、行列の形から数えられるようになることである。

# TensorE の作り: stationary と moving

NeuronCore-v3 の TensorE は、[積和のセルを $128 \times 128$ 個、格子に並べた回路](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)で、2.4 GHz で動く。積和のセルは英語で processing element と呼ばれ、以下では PE と書く。PE を格子に並べ、データを次の PE へ 1 サイクルごとに手渡しながら計算する回路を systolic array と呼ぶ。systolic は心臓の拍動を指す言葉で、データが脈打つように進むことから来ている。公開されている演算性能は、dense な行列積で BF16 が 79 TFLOPS、cFP8 が 158 TFLOPS である。この章では BF16 を中心に測る。

![TensorE の PE 格子。stationary が格子に 1 回読み込まれて置かれたまま、moving が列ごとに流れ込み、下から出た和が PSUM に入る](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/tensore-pe-grid-ja.png)
*図 17-1: TensorE の PE 格子*

TensorE は、2 つの行列を役割の違う 2 つの入力として受け取る。置く側の `stationary` は、PE の格子に 1 回読み込まれ、命令の間ずっと置かれたままになる。流す側の `moving` は、列が順に格子に流し込まれる。どちらも最初の次元はパーティションの次元である。TensorE は、stationary と moving の同じパーティションにある値どうしを掛け、その積をパーティションの次元に沿って足し合わせる。以下ではこの次元を縮約の次元と呼ぶ。stationary を $[K, M]$、moving を $[K, N]$ とすると、命令 1 回で $M \times N$ の結果を計算する。

$$
C_{mn} = \sum_{k=0}^{K-1} S_{km}\, V_{kn}
$$

ここで $S$ が stationary、$V$ が moving、$C$ が結果である。$K$ と $M$ は 128 まで、$N$ は 512 までという[大きさの上限](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)がある。図 17-1 のとおり、moving の列は 1 サイクルに 1 本ずつ、行ごとに 1 サイクルずつずれて格子に入る。各 PE は、流れてきた moving の値と自分に置かれた stationary の値を掛け、上の PE から来た途中の和に足して下へ渡す。いちばん下から出た和が PSUM に入る。縮約の次元が格子の行の数より長い行列は、行の数ごとのタイルに分け、2 枚目以降のタイルの命令では、和が 1 枚目と同じ PSUM のマスに足し込まれる。この足し込みの仕組みは 第 18 章 で詳しく扱う。

続けて出す行列積の命令の間隔は、[おおよそ $\max(N, 64)$ サイクル](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)である。$N$ は moving の列の数である。この式では、moving の列が 64 本より少なくても、命令 1 回は 64 サイクルかかる。この式は Trainium と Inferentia2 向けの目安で、この章では NeuronCore-v3 でも同じ式が成り立つと仮定し、次の節の実測で確かめる。

ここから、命令 1 回の性能が計算できる。$K = M = 128$、$N = 512$ のとき、命令 1 回の FLOP の数は掛け算と足し算を 1 回ずつと数えて $2 \times 128 \times 128 \times 512 \approx 1.68 \times 10^{7}$ である。かかる時間は 512 サイクルで、2.4 GHz なら $512 \div (2.4 \times 10^{9}) \approx 213$ ns になる。割り算すると約 78.6 TFLOPS で、公開値の BF16 の 79 TFLOPS と丸めて一致する。この一致から、公開値は、stationary も moving も最大の大きさで、命令を隙間なく続けた場合の値と読める。

# ワークショップ: 命令 1 回の時間を測る

:::message alert
**目標**: $\max(N, 64)$ サイクルという TensorE 自身の時間の下限が、カーネルを起動する固定の時間と比べてどれだけ小さいかを実機で確かめる。
:::

:::message
**問い**: 下限がどれだけ小さいかを実感するには、何と比べればよいだろうか。
:::

:::details 答えの一例
$K = M = 128$、$N = 512$ の行列積を 1 回だけ出すカーネル `matmul_k128_m128_n512` を実行し、実測を 2 つの値と比べる。1 つは $\max(N, 64)$ サイクルの式から出す TensorE の時間の下限、約 0.2 µs である。もう 1 つは 第 11 章 で測った、タイル 1 枚を写すだけのカーネルの起動の目安、15.9 µs である。下限がこれほど小さいので、実測は起動の目安に近い値になり、TensorE 自身の計算時間ではなく起動の時間がほとんどを占めると予想できる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで `matmul_k128_m128_n512` をコンテナの中で実行し、結果の JSON を `/tmp/nkiw-08a.jsonl` に書く。2 つ目のコマンドで、その JSON から下限を計算し、起動の目安および実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-08a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-08a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_k128_m128_n512 2>/dev/null" | tee /tmp/nkiw-08a.jsonl
```

```bash
python3 - <<'EOF'
import json
CLOCK = 2.4e9
N = 512
LAUNCH = 15.9
for line in open("/tmp/nkiw-08a.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    bound = 1 * max(N, 64) / CLOCK * 1e6
    t = r["device_us_mean"]
    print(f"{'case':24} {'correct':>7} {'bound[us]':>9} {'launch[us]':>10} {'measured[us]':>13} {'measured/bound':>15}")
    print(f"{r['case']:24} {str(r['correct']):>7} {bound:9.1f} {LAUNCH:10.1f} {t:13.1f} {t / bound:15.1f}")
EOF
```
:::

コマンドの結果の一例を示す。`correct` が `true` なら、デバイスの結果が NumPy の答えと決めた誤差の範囲で一致している。`bound` が $\max(N, 64)$ サイクルから出した TensorE の時間の下限、`launch` が 第 11 章 で測った起動の目安、`measured` がデバイスの時計で 20 回測った平均、最後の列が実測が下限の何倍かを表す。

```text
case                     correct bound[us] launch[us]  measured[us]  measured/bound
matmul_k128_m128_n512       true       0.2       15.9          17.1            80.2
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

実測の 17.1 µs は、TensorE の時間の下限の約［ア］倍である。一方で、実測から起動の目安 15.9 µs を引くと約［イ］µs しか残らない。この差は下限の 0.2 µs より［ウ］。これは、命令 1 回だけのこのカーネルでは、TensorE 自身の計算時間ではなく［エ］の時間がほとんどを占めていることを示している。
:::

:::details 答えと解説
［ア］は 80.2、［イ］は 1.2、［ウ］は大きい、［エ］は起動である。

![命令1回の行列積の時間。TensorEの下限0.2µs、起動の目安15.9µs、実測17.1µsがほぼ重なる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/matmul-launch-ja.png)
*図 17-2: 命令 1 回の行列積の下限・起動・実測*

実測の 17.1 µs は、起動の目安 15.9 µs とほぼ同じ高さで、TensorE の時間の下限 0.2 µs とは 2 桁違う。このカーネルは、行列積の前後に、入力を SBUF へ運ぶ DMA と結果を HBM へ書く DMA も出しており、実測にはその時間も混ざっている。それでも、TensorE 自身の計算時間がどれだけ小さいかは、この 1 桁 2 桁の差からはっきり分かる。命令の数を増やして TensorE の計算そのものを測る方法は 第 19 章 で扱う。
:::

# 結果の考察

この章の本質は、TensorE の 1 命令にかかる時間が、流し込む側の行列の列の本数だけで決まり、置きっぱなしにする側の行列の大きさにはほとんど左右されないことである。 $\max(N, 64)$ サイクルという目安は、公開されている演算性能とも計算のうえで一致した。

もう 1 つ分かったのは、命令 1 回だけを出すような小さなカーネルでは、TensorE 自身の計算時間がカーネルを起動する固定の時間よりはるかに小さく、TensorE の実力がまったく見えていないことである。この事実は、行列積を複数回積み重ねたカーネルを測るときにも効いてくる。次の章では、TensorE に続けて命令を出し、その結果を PSUM の上で足し込んでいく実際のカーネルを見ていく。
