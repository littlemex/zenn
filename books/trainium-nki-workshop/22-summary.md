---
title: "まとめ 上限から組み立てたカーネルを振り返る"
---

# はじめに

この章では、本全体を 1 本の軸で振り返る。軸は、1 つのコアの上の 1 つの演算の上限から始めて、演算を増やし、コアを増やしたときに、上限と測った時間がどう変わったかである。各章の数字を 1 つの表にまとめ、どの章のどの手が、roofline の式のどの項に効いたかを並べる。最後に、この本のコードと数字を手元で再現する手順と、次に読むものを示す。

# 1 本の式で全体を見る

本の最初に置いた roofline の式は、実行時間の下限を、演算の時間と転送の時間の長い方で表した。

$$
T \ge \max\left(\frac{F}{P},\ \frac{B}{BW}\right)
$$

$F$ は演算の回数、$P$ は演算器の最大の性能、$B$ は運ぶバイト数、$BW$ はメモリの最大の帯域である。この本の手は、どれもこの式のどれかの項を動かしている。

| 手 | 動かした項 | 章の例 |
|---|---|---|
| DMA を大きくまとめ、起動の列を分ける | 実際に出る $BW$ を上限に近づける | 1 命令 512 KiB 以上で 585〜633 GB/s |
| カーネル融合で HBM との往復を消す | $B$ を減らす | RMSNorm と QKV の射影を融合すると $T=128$ で 57.1 µs から 42.0 µs |
| 2 つのエンジンを同時に動かす | 和の時間を $\max$ に近づける | TensorE だけ 74.3 µs、ScalarE だけ 102.0 µs、両方で 102.1 µs |
| 二重バッファで読み込みを先に始める | 和の時間を $\max$ に近づける | 読み込みの置き場を 1、2、4 個にすると 510.6、267.2、182.1 µs |
| タイルの形を partition 128 と PSUM の 512 列に合わせる | TensorE の $P$ を引き出す | BF16 の行列積で物理コア 1 個 約 72 TFLOPS |
| 使う行だけを読む | $B$ を減らす | down の重みを連続した塊で読むと 1 塊 約 5.0 µs |
| 低精度にする | $B$ を減らし、対応する型では $P$ を上げる | FP8 の double_row で約 143 TFLOPS、通常の FP8 は BF16 と同じ |
| 2 個の物理コアに分ける | $P$ を 2 倍にし、$BW$ は論理コアの取り分まで | 行列積で約 1.84 倍、読み込みで約 1.64 倍 |
| 64 個の論理コアで動かす | 全体の $P$ と $BW$ を増やす | 1 回あたりの時間の延びは 1.03 倍以内 |
| 集団通信を選び、計算と重ねる | 通信の時間を減らし、$\max$ に隠す | 64 rank で all_gather 362 GB/s、all_to_all 21 GB/s |

時間の値は、表の行ごとに章で示した条件で trn2.48xlarge の上で測ったもので、物理コア 1 個、論理コア 1 個、64 rank のどれで測ったかは各章に書いた。

表の上の半分は、1 つのコアの中で式の下限に近づく手である。下の半分は、コアを増やして $P$ と $BW$ そのものを大きくし、そのかわりに増える通信の時間を扱う手である。

# 上限との差はいつも部品の言葉で説明できた

この本で測った時間は、どれも上限に一致したわけではない。それでも差は、毎回どの部品の何の待ち時間かを名指しできた。

1 個の起動にかかる約 16 µs は、小さなカーネルの時間の大部分を占めた。128 × 512 の 1 タイルのコピーが 15.9 µs だったことが、その目安である。memory-bound のカーネルでは、HBM の帯域そのものより、1 回の DMA の命令が運ぶバイト数と、同時に流れている DMA の数が時間を決めた。expert の FFN は、重みのバイト数から出した下限の約 3 倍かかり、その差は 128 KiB の DMA を 1 回ずつ読む書き方で説明できた。疎な行の読み出しでは、命令をまとめすぎると読み込みと行列積の重なりを失って遅くなった。低精度では、FP8 にしても TensorE の時間は変わらず、double_row の形に並べたときだけ速くなった。

これらは、チップの仕様書の 2 つの数字で引いた roofline では見えない差である。roofline は NeuronCore の部品ごとにも引けて、部品ごとに引くと、差がどこから来たかを説明する言葉が手に入る。

# 手元で再現する

この本のカーネルと測定は、すべて [awsome-aws-neuron の nki-workshop](https://github.com/littlemex/awsome-aws-neuron/tree/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop) にある。trn2.48xlarge の上で、ほかのジョブが NeuronCore を使っていないときに、次のコマンドで全部のケースの組み立て、NumPy との答え合わせ、時間の測定、64 個の論理コアの同時実行、集団通信の測定を流せる。

```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git
cd awsome-aws-neuron/micro-benchmarks/nki-workshop
./run.sh
```

[run.sh](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/run.sh) は、固定したコンテナのイメージの中で各カーネルを NEFF に組み立て、Neuron のランタイムの Python の結びつけである nrtpy で論理コアに載せて実行する。結果は `~/awsome-aws-neuron-results/nki-workshop/` の `nki-workshop-result.json` にまとまり、最後に何件のケースが NumPy と一致したかと、ケースごとの時間が表として出る。1 つのケースだけを試すときは、ケースの名前を `workshop.py run` に渡せばよい。ケースの一覧は `workshop.py cases` で出る。

自分のカーネルを足すときは、`kernels/` に NKI の関数を書き、`workshop.py` の `_cases()` に入力の作り方と NumPy の答えを 1 行で登録する。登録したケースは、ほかのケースと同じ答え合わせと時間の測定を通る。

# 次に読むもの

NKI の命令と言語の正確な定義は、[NKI の文書](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/index.html)にある。この本で使った命令は、`nki.isa` の `dma_copy`、`nc_matmul`、`nc_transpose`、`activation`、`tensor_tensor`、`tensor_copy` などで、引数の意味と対応するコアの世代はそこで確かめられる。NeuronCore-v3 と Trainium2 の部品と数字は [NeuronCore-v3 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/neuron-core-v3.html)と [Trainium2 の解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)に、MX の行列積を持つ次の世代は [Trainium3 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html)にある。

# まとめ

この本は、1 つのコアの 1 つの演算の roofline から始め、DMA、エンジン、融合、パイプライン、タイル、疎な行、低精度、コアの数、集団通信の順に部品と制約を足して、上限と測った時間を並べてきた。どの手も roofline の式のどれかの項を動かすもので、上限との差は毎回、部品の待ち時間として名指しできた。
