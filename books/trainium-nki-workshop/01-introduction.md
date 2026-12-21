---
title: "この本の読み方"
---

# はじめに

この本は、AWS のアクセラレータのチップである Trainium2 の上で動くカーネルを NKI で書き、測り、上限と比べるための入門書である。NKI は Neuron Kernel Interface を略した名前で、Trainium の演算器とメモリを直接指示するための言語である。演算器は、計算を実行する回路を指す。カーネルは Python だけで書き、書き方は NumPy や Triton に近い。カーネルは、アクセラレータの上で動く計算のひとまとまりのコードを指す。上限は、1 秒あたりにこなせる仕事の量の限界を指す。この量をスループットと呼ぶ。上限は次の「この本の軸」で詳しく述べる。

対象の読者は、PyTorch で LLM を動かしたことがあり、行列積がどんな計算かを知っている人である。GPU のカーネルを書いた経験は前提にしない。Trainium の仕組みは第 3 章で一から説明する。

# この本の軸

カーネルの時間を縮めるとき、この本は先に上限を出し、そのあとで実測を上限にどう近づけるかを考える。この本で上限と言うときは、1 秒あたりの演算の数や転送のバイト数、つまりスループットの上限を指す。同じことを時間で言えば、あるカーネルがそれより短くは終わらないという時間の下限である。カーネルの仕事の量をスループットの上限で割ると、この時間の下限が出る。時間の下限が分かれば、今の実装の時間に縮む余地がどれだけ残っているかを見積もれる。

この本は、この考え方を 1 本の軸に沿って 3 つのステップで積み上げる。軸に出てくるコアは、Trainium2 のチップの中で計算を受け持つ単位で、NeuronCore と呼ばれる。チップの中に実際にあるコア 1 個を物理コアと呼び、複数の物理コアをまとめて 1 つとして扱う単位を論理コアと呼ぶ。

一つ目のステップは第 2 章から第 23 章で、物理コア 1 個の上に 1 つの演算しかない、いちばん単純な場合を扱う。このステップでは roofline という上限の出し方を厳密に定義し、Trainium2 のコアの中の部品ごとに上限を出す。

二つ目のステップは第 24 章から第 56 章で、同じコアの上に演算を増やす。まず、演算の組み合わせ方を順に足す。足すのは、演算を 1 つのカーネルにまとめる**融合**、別々の演算器を同時に動かす**重ね合わせ**、大きな行列を小さく切る**タイリング**、転送と計算を重ねて進める**パイプライン**である。次に、LLM の層の部品をまるごと 1 つのカーネルにする。扱う部品は、Attention の 1 ヘッドと、Mixture of Experts を略した MoE の Expert である。このステップの終わりでは、必要な行だけを読む場合と、FP8 のような低精度のデータ型を使う場合まで進む。

三つ目のステップは第 57 章から第 61 章で、コアを増やす。この本の測定では、物理コア 2 個を 1 つの論理コアにまとめる設定を使う。この設定のもとで、1 つの論理コアの中の 2 個の物理コア、1 台のインスタンスの 64 個の論理コア、コアの間でデータを交換する集団通信の順に扱う。

![The axis of this book. Three stages from left to right: one core with one operation, chapters 2 to 9; one core with more operations, chapters 10 to 20; more cores, chapters 21 and 22. Each step goes from the bound to the NKI code, the measurement on trn2.48xlarge, and the reason for the gap](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/book-axis.png)

どのステップでも、章の進め方は同じである。まず、その場面での上限を式で出す。次に、その場面を表す小さな NKI のカーネルのコードを 1 行ずつ読む。続いて、そのカーネルを trn2.48xlarge で実行し、NumPy で計算した答えとあらかじめ決めた誤差の範囲で一致することを確かめたうえで時間を測る。最後に、上限から出した時間の下限と実測の時間の差が、実装から来るのか、上限の前提から来るのかを、測定と見比べて切り分ける。

この本のカーネルのコードは、すべて [awsome-aws-neuron の micro-benchmarks/nki-workshop](https://github.com/littlemex/awsome-aws-neuron/tree/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop) にある。
