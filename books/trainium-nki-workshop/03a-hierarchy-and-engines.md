---
title: "コアの階層と中の部品"
---

# はじめに

工場にたとえると、インスタンスは工場の建物、チップは建物の中の生産ラインである。ラインの中には、材料を運ぶ搬送機と、材料を加工する機械が並ぶ。機械には、行列の掛け算だけをする機械、要素を 1 個ずつ処理する機械、自由な手順を実行できる機械という、役割の違う何台かが並ぶ。第 2 章 の下限の式に出てくる演算性能 $P$ と帯域 $BW$ は、このうちどの機械とどの搬送機の値かを決めないと、式に数字を入れられない。

この章では、外側から内側へ順にたどる。インスタンス、チップ、コアの数え方から始め、コアの中の演算器と、データを運ぶ DMA という仕組みを説明する。最後に、公開文書の性能の値を、物理コア 1 個の実測で確かめる。

# インスタンス、チップ、コアの数え方

Trainium2 は、外側から順に 4 つの単位で数える。

いちばん外側はインスタンスである。この本で使う trn2.48xlarge は、Trainium2 のチップを 16 個持つ。

その内側がチップである。1 個のチップは、8 個の NeuronCore-v3 と、High Bandwidth Memory を略した HBM を持つ。HBM はチップごとに付く大容量のメモリで、[容量は 96 GiB、帯域はチップ全体で 2.9 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。チップの演算性能は、[FP8 で 1,299 TFLOPS、BF16 で 667 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。TFLOPS は 1 秒あたり $10^{12}$ 回の浮動小数点の演算を表す単位で、FP8 と BF16 はそれぞれ 8 ビットと 16 ビットの数値の型である。

さらに内側が NeuronCore-v3 で、これが演算をする物理的なコアである。以下では物理コアとも書く。NeuronCore-v3 1 個の行列の演算器の性能は、[FP8 で 158 TFLOPS、BF16 で 79 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html) である。8 個分にすると FP8 で $158 \times 8 = 1{,}264$ TFLOPS、BF16 で $79 \times 8 = 632$ TFLOPS で、チップの公称値より FP8 で約 3%、BF16 で約 5% 小さい。公開文書の FP8 の値は、cFP8 と表記された型の値である。

最後が論理コアである。Trainium2 には、複数の物理コアを 1 つのコアとして扱う設定があり、Logical NeuronCore Configuration を略して LNC と呼ぶ。この本の測定は、物理コア 2 個を 1 つにまとめる LNC=2 で行う。このとき、1 チップには $8 \div 2 = 4$ 個の論理コアがある。インスタンス全体では $16 \times 4 = 64$ 個の論理コアになる。

![Trainium2 の階層。trn2.48xlarge は 16 個のチップを持ち、1 個のチップは 8 個の NeuronCore-v3 と 96 GiB の HBM を持つ。NeuronCore-v3 は TensorE、VectorE、ScalarE、GpSimd という演算器と、28 MiB の SBUF、2 MiB の PSUM を持ち、DMA が HBM との間でデータを運ぶ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-hierarchy-ja.png)
*図 3-1: コアの階層*

この本で「1 コア」と書くとき、どちらのコアを指すかは文ごとに明示する。コアの中のメモリも演算器も物理コアに属し、HBM だけはチップの単位で付く。論理コアの中の 2 個の物理コアにどう仕事を分けるかは、第 51 章 で扱う。

ここで、以降の章で使う実測の値の測り方をまとめておく。この本では、リポジトリの `workshop.py` に登録した測定の 1 つずつをケースと呼ぶ。ケースの時間は、trn2.48xlarge の LNC=2 で nrtpy 2.36.47 を使い、デバイスの側の時計で 20 回実行した平均である。以下ではこの時計をデバイスの時計と書く。時間は、名前に `grid2` が付くケースを除いて物理コア 1 個で測った。`grid2` が付くケースは、論理コアの 2 個の物理コアに仕事を分けて実行する。どの時間も、カーネルを 1 回実行するたびにかかる約 16 µs の固定の時間を含む。この本ではこれを起動の費用と呼ぶ。64 個の論理コアが同時に読む測定だけは、ホストの時計でコアごとに 100 回実行して測り、いちばん遅いコアの値を使った。

この測り方で、物理コア 1 個の行列積の性能を公開文書の値と比べた。ケース `matmul_rate_bf16` は、$128 \times 128$ の行列と $128 \times 512$ の行列の積を 1,024 回繰り返す。演算の量は合わせて 17.2 GFLOP、つまり $17.2 \times 10^{9}$ 回の浮動小数点の演算である。BF16 では 240.1 µs かかった。$17.2 \times 10^{9} \div (240.1 \times 10^{-6}) \approx 72 \times 10^{12}$ なので、約 72 TFLOPS である。FP8 には、1 つの命令で通常の 2 倍の 256 個の要素を掛けて足し合わせる double_row というモードがある。このモードを使うと、同じ 240.1 µs で 2 倍の演算ができ、約 143 TFLOPS だった。どちらの時間も起動の費用を含むので、この 2 つの値は行列の演算器だけの性能を低めに見積もった値である。公開文書の 79 TFLOPS と 158 TFLOPS は、上限の側の値として読む。double_row を指定しない FP8 の時間は 239.9 µs で、BF16 とほぼ同じである。公開文書の FP8 の値に近づくのは double_row を指定した場合で、この測定は 第 49 章 で扱う。

# コアの中の部品

物理コアは、何でもこなす 1 つのプロセッサではない。役割の違う専用の演算器の集まりである。行列積、要素ごとの関数、要素どうしの演算、自由なプログラムを、それぞれ別の演算器が受け持つ。NKI では、演算器のことを engine と呼び、TensorE のように E を付けて書く。

| 部品 | 役割 | 公開文書の数字 |
|---|---|---|
| TensorE | 行列積と転置を受け持つ行列の演算器 | $128 \times 128$ の systolic array、2.4 GHz、FP8 で 158 TFLOPS、BF16 で 79 TFLOPS |
| VectorE | 出力の 1 要素が入力の複数の要素で決まる演算。合計、最大、正規化、要素どうしの演算 | 0.96 GHz、FP32 で 1.0 TFLOPS |
| ScalarE | 出力の 1 要素が入力の 1 要素で決まる演算。活性化関数など | 1.2 GHz、FP32 で 1.2 TFLOPS |
| GpSimd | C のコードを実行できる 8 個の汎用のプロセッサ | 1.2 GHz |
| DMA | メモリの間でデータを運ぶ | 物理コア 1 個あたり 16 個、チップあたり $16 \times 8 = 128$ 個 |

表の数字は [アーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)と [NeuronCore-v3 の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)のものである。GHz は 1 秒あたりのサイクルの数で、2.4 GHz なら 1 秒に $2.4 \times 10^{9}$ サイクルである。

TensorE の systolic array は、掛け算と足し算をする小さなセルを $128 \times 128$ の格子に並べた回路である。片方の行列を格子に置いたまま、もう片方の行列を流し込んで行列積を計算する。格子に置く側を stationary、流す側を moving と呼ぶ。NKI からは、この行列積を `nisa.nc_matmul` という 1 つの命令で使える。行列積の時間が何で決まるかは 第 15 章 で詳しく測る。

これらの部品は、それぞれ別々に命令を受け取り、同時に動ける。TensorE が行列積をしている間に VectorE が合計を計算し、同じ間に DMA が次のデータを運ぶ、という動かし方ができる。カーネルの時間を下限に近づけるには、いちばん時間のかかる部品を止めずに動かし、ほかの部品の仕事をその間に重ねる。1 つの部品の仕事だけを縮めても、ほかの部品の仕事が残れば時間は縮まない。第 26 章 では、実際に 2 つの演算器を同時に動かして時間を測る。

# データが通る道

行列積 1 回分のデータが、どの部品を通るかを図にする。図には、チップの HBM のほかに、コアの中の 2 つのメモリが出てくる。State Buffer を略した SBUF は演算器の作業用のメモリで、Partial Sum Buffer を略した PSUM は TensorE の結果を受けるメモリである。

![行列積 1 タイル分のデータが通る道。DMA が重みと活性値を HBM から SBUF へ運び、TensorE が SBUF の入力を読んで PSUM に足し込み、ScalarE か VectorE が PSUM の結果を SBUF へ退避させ、DMA が結果を HBM へ書き戻す](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-dataflow-ja.png)
*図 3-2: データが通る道*

図の番号の順に進む。最初に、DMA が重みのタイルと活性値のタイルを HBM から SBUF へ運ぶ。タイルは、計算のために小さく切ったデータの 1 枚である。活性値は、モデルの層に入る入力や、層が出した途中の計算結果である。次に、TensorE が SBUF にある 2 つの入力を読んで行列積を計算し、結果を PSUM に書いて足し込む。続いて、ScalarE か VectorE が PSUM の結果を読み、必要なら活性化関数をかけながら SBUF へ書く。最後に、DMA が結果を SBUF から HBM へ書き戻す。

この道で大事なのは、演算器が HBM を直接読めないことである。[HBM と SBUF の間の転送は DMA だけが行う](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium_inferentia2_arch.html)。そのため、どんな計算も、先に DMA で SBUF にデータを運ぶところから始まる。

# ワークショップ: 行列積の演算器の実測

:::message alert
**目標**: 公開文書の 79 TFLOPS が、この物理コアの行列の演算器のスループットの上限として実際に現れることを確かめる。
:::

:::message
**問い**: 公開文書の 79 TFLOPS が本当に物理コア 1 個の上限かを確かめるには、何を測って何と比べればよいだろうか。
:::

:::details 答えの一例
入力をコアの中のメモリに置いたまま行列積だけを繰り返すケースを流し、演算の回数を時間で割った値を公開値の 79 TFLOPS と比べる。別のやり方として、どのケースにも乗る約 16 µs の起動の費用を時間から引いてから割れば、TensorE だけの性能に近い値になる。

この章では `matmul_rate_bf16` を使う。$128 \times 128$ の行列と $128 \times 512$ の行列の積を 1,024 回繰り返し、演算の回数は $F = 1024 \times 2 \times 128 \times 128 \times 512 \approx 1.72 \times 10^{10}$ FLOP である。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-03a && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-03a:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matmul_rate_bf16 2>/dev/null" | tee /tmp/nkiw-03a.jsonl
```

```bash
python3 - <<'EOF'
import json
P_PUBLIC = 79e12
LAUNCH_US = 16
F = 1024 * 2 * 128 * 128 * 512
print(f"P_public = {P_PUBLIC / 1e12:.0f} TFLOPS, F = {F / 1e9:.2f} GFLOP, launch cost = {LAUNCH_US} us")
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

コマンドの結果の一例を示す。`correct` はデバイスの結果と NumPy の答えが一致したことを示す。`TFLOPS raw` は演算の回数を `measured[us]` でそのまま割った値、`TFLOPS -launch` は約 16 µs の起動の費用を引いてから割った値である。`raw/public` は `TFLOPS raw` を公開値の 79 TFLOPS で割った比である。

```text
P_public = 79 TFLOPS, F = 17.18 GFLOP, launch cost = 16 us
case               correct  measured[us]  TFLOPS raw  TFLOPS -launch  raw/public
matmul_rate_bf16      True         240.1        71.6            76.7        0.91
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

起動の費用を含めたまま FLOP を時間で割ると、公開値の 79 TFLOPS の約［ア］倍にしかならない。約 16 µs の起動の費用を引いてから割ると、約［イ］TFLOPS になり、公開値に［ウ］。
:::

:::details 答えと解説
［ア］は 0.91、［イ］は 76.7、［ウ］は近づく、である。

起動の費用を含む 240.1 µs でそのまま割ると 71.6 TFLOPS で、公開値の 79 TFLOPS の 91% にしかならない。しかし、このケースはループの前後に DMA と PSUM からの退避も含んでおり、それらの時間を個別に引いていない。約 16 µs の起動の費用だけを引いた約 224 µs で割ると 76.7 TFLOPS になり、公開値との差は 1 割から 3% まで縮む。残った差は、ループの外で 1 回だけ行う DMA と退避の時間がまだ混じっているからである。
:::

# 結果の考察

この章の本質は、公開文書に書かれた演算器の性能が、カーネルの起動にかかる時間や前後の転送を含まない、理想の条件での上限だということである。実際に動くカーネルの時間には、これらの余計な時間が必ず混じる。だから測った性能は公開値にそのままは届かず、起動の時間を取り除いて初めて公開値に近づく。コアがどんな部品でできているかは分かったが、実際にデータを置く場所は、まだ容量と帯域を見ていない。次の章では、HBM、SBUF、PSUM という容量の違う 3 つの置き場を比べ、DMA がどんな条件で多くのデータを運べるかを見る。
