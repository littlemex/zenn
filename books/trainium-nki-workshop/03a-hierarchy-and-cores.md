---
title: "インスタンス、チップ、コアの数え方"
---

# はじめに

工場にたとえると、インスタンスは工場の建物、チップは建物の中の生産ラインである。ラインの中には、材料を加工する機械が何台か並ぶ。この機械にあたるのがコアである。第 2 章 の下限の式に出てくる演算性能 $P$ と帯域 $BW$ は、建物全体の値なのか、ライン 1 本の値なのか、機械 1 台の値なのかを決めないと、式に数字を入れられない。

この章では、外側から内側へ順に、インスタンス、チップ、物理コア、論理コアの 4 つの単位を数える。最後に、`neuron-ls` というコマンドで、手元のインスタンスが本当にその数のチップとコアを持つかを確かめる。

# 4 つの単位

Trainium2 は、外側から順に 4 つの単位で数える。

いちばん外側はインスタンスである。この本で使う trn2.48xlarge は、Trainium2 のチップを 16 個持つ。

その内側がチップである。1 個のチップは、8 個の NeuronCore-v3 と、High Bandwidth Memory を略した HBM を持つ。HBM はチップごとに付く大容量のメモリで、[容量は 96 GiB、帯域はチップ全体で 2.9 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。チップの演算性能は、[FP8 で 1,299 TFLOPS、BF16 で 667 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。TFLOPS は 1 秒あたり $10^{12}$ 回の浮動小数点の演算を表す単位で、FP8 と BF16 はそれぞれ 8 ビットと 16 ビットの数値の型である。

さらに内側が NeuronCore-v3 で、これが演算をする物理的なコアである。以下では物理コアとも書く。NeuronCore-v3 1 個の行列の演算器の性能は、[FP8 で 158 TFLOPS、BF16 で 79 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html) である。

最後が論理コアである。Trainium2 には、複数の物理コアを 1 つのコアとして扱う設定があり、Logical NeuronCore Configuration を略して LNC と呼ぶ。この本の測定は、物理コア 2 個を 1 つにまとめる LNC=2 で行う。このとき、1 チップには $8 \div 2 = 4$ 個の論理コアがある。インスタンス全体では $16 \times 4 = 64$ 個の論理コアになる。

![Trainium2 の階層。trn2.48xlarge は 16 個のチップを持ち、1 個のチップは 8 個の NeuronCore-v3 と 96 GiB の HBM を持つ。NeuronCore-v3 は TensorE、VectorE、ScalarE、GpSimd という演算器と、28 MiB の SBUF、2 MiB の PSUM を持ち、DMA が HBM との間でデータを運ぶ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-hierarchy-ja.png)
*図 3-1: コアの階層*

4 つの単位の数は、次の掛け算でつながる。

$$
\text{論理コアの数} = \text{チップの数} \times \frac{\text{チップあたりの物理コアの数}}{\text{LNC}}
$$

この本で「1 コア」と書くとき、どちらのコアを指すかは文ごとに明示する。コアの中のメモリも演算器も物理コアに属し、HBM だけはチップの単位で付く。そのため、下限の式に入れる $P$ は物理コア 1 個の値、$BW$ はチップの HBM の帯域を物理コアで分けた値になる。帯域をどう分けるかは 第 6 章 で、論理コアの中の 2 個の物理コアにどう仕事を分けるかは 第 57 章 で扱う。

チップどうしも線でつながっている。1 個のチップは、ほかの 4 個のチップと直接つながる。この線は、コアの間でデータを交換する集団通信が使う道で、第 59 章 で扱う。

# ワークショップ: neuron-ls で階層を数える

:::message alert
**目標**: インスタンス、チップ、物理コア、論理コアの 4 つの単位の数が、公開文書のとおりに手元のインスタンスに現れることを確かめる。LNC の設定を変えると、論理コアの数だけが変わり、物理コアの数は変わらないことも確かめる。
:::

:::message
**問い**: 手元のインスタンスが何個のチップと何個のコアを持つかを、カーネルを 1 本も動かさずに確かめるには、何を見ればよいだろうか。
:::

:::details 答えの一例
Neuron のツールに入っている `neuron-ls` を使う。`neuron-ls` は、インスタンスにつながったチップを 1 行ずつ並べ、チップごとのコアの数、コアの番号、HBM の容量、つながっている相手のチップを表示する。`-j` を付けると同じ内容を JSON で出すので、Python で合計を数えられる。

LNC の設定は、環境変数 `NEURON_LOGICAL_NC_CONFIG` で変えられる。値を 2 と 1 にして 2 回流し、チップあたりのコアの数がどう変わるかを比べる。ほかにも、`neuron-top` で動いているコアを眺める確かめ方もある。
:::

:::details テストコマンド
付録の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。カーネルは動かさないので、ほかの人がコアを使っていても流せる。

```bash
kubectl exec nkiw-bench -- bash -c "NEURON_LOGICAL_NC_CONFIG=2 neuron-ls -j 2>/dev/null" > /tmp/nkiw-03a-lnc2.json
kubectl exec nkiw-bench -- bash -c "NEURON_LOGICAL_NC_CONFIG=1 neuron-ls -j 2>/dev/null" > /tmp/nkiw-03a-lnc1.json
```

```bash
python3 - <<'EOF'
import json
for path in ["/tmp/nkiw-03a-lnc2.json", "/tmp/nkiw-03a-lnc1.json"]:
    d = json.load(open(path))
    lnc = d[0]["logical_neuroncore_config"]
    cores = sum(x["nc_count"] for x in d)
    mem = sum(x["memory_size"] for x in d)
    print(f"instance = {d[0]['instance_type']}, LNC = {lnc}")
    print(f"chips = {len(d)}, logical cores = {cores}, physical cores = {cores * lnc}, HBM total = {mem / 2**30:.0f} GiB")
    print(f"{'chip':>4} {'cores':>5} {'core ids':>9} {'HBM[GiB]':>8} {'connected to':>14}")
    for x in d[:3]:
        ids = x["neuroncore_ids"]
        print(f"{x['neuron_device']:>4} {x['nc_count']:>5} {f'{ids[0]}-{ids[-1]}':>9} {x['memory_size'] / 2**30:8.0f} {','.join(map(str, x['connected_to'])):>14}")
    print()
EOF
```
:::

コマンドの結果の一例を示す。1 行目と 2 行目はインスタンス全体の合計で、`logical cores` は論理コアの数、`physical cores` は論理コアの数に LNC を掛けた物理コアの数である。表はチップごとの行で、紙面の都合で最初の 3 個だけを表示する。`core ids` はそのチップに属するコアの番号の範囲、`connected to` は直接つながっている相手のチップの番号である。

結果の一例は trn2.48xlarge で取った。trn2.3xlarge では `chips` が 1、`logical cores` が LNC=2 で 4、LNC=1 で 8 になり、表は 1 行だけになる。どちらの型でも、LNC を変えると論理コアの数だけが変わり物理コアの数は変わらない、という読み方は同じである。

```text
instance = trn2.48xlarge, LNC = 2
chips = 16, logical cores = 64, physical cores = 128, HBM total = 1536 GiB
chip cores  core ids HBM[GiB]   connected to
   0     4       0-3       96       12,3,4,1
   1     4       4-7       96       13,0,5,2
   2     4      8-11       96       14,1,6,3

instance = trn2.48xlarge, LNC = 1
chips = 16, logical cores = 128, physical cores = 128, HBM total = 1536 GiB
chip cores  core ids HBM[GiB]   connected to
   0     8       0-7       96       12,3,4,1
   1     8      8-15       96       13,0,5,2
   2     8     16-23       96       14,1,6,3
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

LNC=2 のとき、1 個のチップは［ア］個の論理コアを持ち、インスタンス全体では［イ］個になる。LNC=1 にすると、チップあたりの論理コアは［ウ］個に増えるが、物理コアの合計は［エ］個のまま変わらない。HBM はチップあたり［オ］GiB で、LNC を変えても変わらない。1 個のチップが直接つながる相手は［カ］個である。
:::

:::details 答えと解説
［ア］は 4、［イ］は 64、［ウ］は 8、［エ］は 128、［オ］は 96、［カ］は 4、である。

LNC=2 の表では、チップ 0 の `core ids` が 0 から 3 で、4 個の論理コアを持つ。16 個のチップで $16 \times 4 = 64$ 個になり、上の掛け算の式と一致する。LNC=1 にすると、チップ 0 の `core ids` は 0 から 7 に広がり、論理コアは 8 個になる。どちらの設定でも `physical cores` は 128 で、LNC はコアの数え方を変えるだけで、回路の数は変えないことが分かる。

HBM の容量は、どちらの設定でもチップあたり 96 GiB である。HBM はチップの単位で付くので、コアの数え方には左右されない。`connected to` はどのチップでも 4 個の番号が並び、1 個のチップがほかの 4 個と直接つながることを示す。
:::

# 結果の考察

この章の本質は、Trainium2 の性能の数字を読むときには、その数字がどの単位に属するかを先に決める必要がある、ということである。演算器とコアの中のメモリは物理コアに属し、大容量のメモリはチップに属する。論理コアは、物理コアをいくつまとめて 1 つと数えるかという設定で、回路の数は変わらない。下限の式に数字を入れるときは、演算性能は物理コア 1 個の値を使い、帯域はチップの値を物理コアで分けて使う。次の章では、物理コアの中に入り、どんな演算器が並び、データがどの道を通るかを見る。
