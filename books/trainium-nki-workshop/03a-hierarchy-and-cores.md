---
title: "インスタンス、チップ、コアの数え方"
---

# はじめに

工場にたとえると、インスタンスは工場の敷地、チップは敷地に並ぶ作業棟である。1 つの作業棟には、同じ種類の機械が 8 台と、全部の機械が共用する倉庫が 1 つある。機械が物理コア、倉庫が HBM というメモリにあたる。機械は 2 台を 1 組にして仕事を割り当てることもでき、この組が論理コアにあたる。組にしても、機械の台数は増えも減りもしない。

第 2 章 の下限の式には、演算性能 $P$ と帯域 $BW$ が出てきた。機械 1 台の仕事の時間を見積もるのに、作業棟全体の加工能力を入れると、答えは大きく外れる。式に数字を入れる前に、それがどの単位の値かを決める必要がある。

この章では、インスタンス、チップ、物理コアを外側から順に数え、次に物理コアを束ねた論理コアを数える。最後に、`neuron-ls` というコマンドで、手元のインスタンスの数と比べる。

# 4 つの単位

Trainium2 のハードウェアは、外側から順に、インスタンス、チップ、物理コアの 3 つの単位でできている。これに、物理コアを何個かまとめて 1 つと数える論理コアという単位が加わる。論理コアは部品の名前ではなく、数え方の名前である。

いちばん外側はインスタンスである。この本で使う trn2.48xlarge は、Trainium2 のチップを 16 個持つ。

その内側がチップである。1 個のチップは、8 個の NeuronCore-v3 と、High Bandwidth Memory を略した HBM を持つ。HBM はチップごとに付く大容量のメモリで、[容量は 96 GiB、帯域はチップ全体で 2.9 TB/s](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。チップの演算性能は、[FP8 で 1,299 TFLOPS、BF16 で 667 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html) である。TFLOPS は 1 秒あたり $10^{12}$ 回の浮動小数点の演算を表す単位で、FP8 と BF16 はそれぞれ 8 ビットと 16 ビットの数値の型である。

さらに内側が NeuronCore-v3 で、これが演算をする物理的なコアである。以下では物理コアとも書く。NeuronCore-v3 1 個の行列の演算器の性能は、[FP8 で 158 TFLOPS、BF16 で 79 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html) である。8 個分を足すと BF16 で $79 \times 8 = 632$ TFLOPS、FP8 で $158 \times 8 = 1264$ TFLOPS になり、どちらもチップの値より 35 TFLOPS 小さい。数える範囲の違いと考えられるが内訳は未確認で、この本は物理コアの行列の演算器の値を使う。

残る 1 つが論理コアである。論理コアは物理コアの中にあるのではなく、物理コアを束ねたものである。何個を束ねるかを決める設定を、Logical NeuronCore Configuration を略して LNC と呼ぶ。この本の測定は、物理コア 2 個を束ねる LNC=2 で行う。CPU には 1 個の物理コアを 2 個の論理コアに見せる仕組みがあるが、Trainium2 の論理コアは向きが逆である。LNC=2 のとき、1 チップには $8 \div 2 = 4$ 個の論理コアがあり、インスタンス全体では $16 \times 4 = 64$ 個になる。

次の図で、TensorE や SBUF などの演算器とメモリの名前は次の章で 1 つずつ説明する。2 個 1 組の NeuronCore-v3 を囲む破線が、LNC=2 のときの論理コアである。

![Trainium2 の階層。trn2.48xlarge は 16 個のチップを持ち、1 個のチップは 8 個の NeuronCore-v3 と 96 GiB の HBM を持つ。2 個 1 組の NeuronCore-v3 を囲む破線が LNC=2 のときの論理コアを示し、NeuronCore-v3 は TensorE、VectorE、ScalarE、GpSimd という演算器と、28 MiB の SBUF、2 MiB の PSUM を持ち、DMA が HBM との間でデータを運ぶ](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/hw-hierarchy-ja.png)
*図 3-1: コアの階層*

4 つの単位の数は、次の掛け算でつながる。

$$
\text{論理コアの数} = \text{チップの数} \times \frac{\text{チップあたりの物理コアの数}}{\text{LNC}}
$$

この本で「1 コア」と書くとき、どちらのコアを指すかは文ごとに明示する。コアの中のメモリも演算器も物理コアに属し、HBM は物理コアではなくチップに付き、8 個の物理コアが共用する。論理コアの中の 2 個の物理コアにどう仕事を分けるかは 第 57 章 で扱う。

下限の式を物理コア 1 個について書くなら、$P$ も $BW$ も物理コア 1 個の値にそろえる。BF16 の行列積では $P = 79$ TFLOPS である。全部の物理コアが同時に同じだけ読み書きするなら、1 個の取り分は $BW = 2.9 \div 8 \approx 0.36$ TB/s になる。1 個だけが動くときの帯域はこの等分とは限らず、第 6 章 で確かめる。

trn2.48xlarge では、チップどうしも線でつながっている。16 個のチップを [4 × 4 の 2 次元のトーラス](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trn2-arch.html)に並べ、上下左右の 4 個とつなぐが、端は反対側の端とつながる。この線は、コアの間でデータを交換する集団通信が使う道で、第 59 章 で扱う。

# ワークショップ: neuron-ls で階層を数える

:::message alert
**目標**: チップの数、論理コアの数、HBM の容量が、公開文書から計算した値と一致することを確かめる。LNC を変えると論理コアの数が変わり、それに LNC を掛けた値は、どちらの設定でも公開文書の物理コアの数 $16 \times 8 = 128$ に一致することも確かめる。
:::

:::message
**問い**: LNC を 2 から 1 に変えると、チップの数、論理コアの数、チップあたりの HBM の容量のうち、どれが何倍になるだろうか。上の掛け算の式で予想してから、`neuron-ls` で確かめよう。
:::

:::details 答えの一例
変わるのは論理コアの数だけで、2 倍になると予想できる。式の分母の LNC が半分になるからである。チップと HBM は部品そのものなので、数え方を変えても変わらない。

確かめるには Neuron のツールの `neuron-ls` を使う。チップごとのコアの数、コアの番号、HBM の容量、つながっている相手を表示し、`-j` を付けると JSON で出す。環境変数 `NEURON_LOGICAL_NC_CONFIG` を 2 と 1 にして 2 回流し、結果を比べる。ほかに `neuron-top` を使う方法もある。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。カーネルは動かさないので、ほかの人がコアを使っていても流せる。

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

結果の一例は trn2.48xlarge で取った。trn2.3xlarge では `chips` が 1 になり表は 1 行だけになるが、LNC を変えると論理コアの数だけが変わるという読み方は同じである。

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

LNC=2 の表で、番号 10 の論理コアはチップ［ア］に属する。LNC=1 の表では、同じ番号 10 の論理コアはチップ［イ］に属する。番号が指すコアが変わるのは、チップあたりの論理コアが［ウ］個から［エ］個に増えるからである。一方、チップあたりの HBM は［オ］GiB のまま変わらない。HBM を論理コアの数で等分すると、1 個あたりは LNC=2 で［カ］GiB、LNC=1 で［キ］GiB になる。
:::

:::details 答えと解説
［ア］は 2、［イ］は 1、［ウ］は 4、［エ］は 8、［オ］は 96、［カ］は 24、［キ］は 12、である。

番号 10 は、LNC=2 では `core ids` が 8-11 の行に、LNC=1 では 8-15 の行に入る。コアの番号は論理コアに付くので、番号だけでは場所が決まらず、LNC と組にして初めて決まる。

`physical cores` は `neuron-ls` が直接数えた値ではなく、論理コアの数に LNC を掛けた計算値である。$64 \times 2$ と $128 \times 1$ がどちらも 128 になり、公開文書の $16 \times 8$ とも一致する。これは、LNC が同じ 128 個の物理コアの束ね方だけを変える、という説明と合っている。

表示した 3 個のチップでは `connected to` に 4 個の番号が並ぶ。チップ 0 の相手は同じ行の 1 と 3、同じ列の 4 と 12 で、3 と 12 は端から反対側へ回り込む相手である。残りは `d[:3]` を `d` に変えると確かめられる。
:::

# 結果の考察

この章の本質は、性能の数字はどの単位の値かとセットで初めて意味を持つ、ということである。物理コア 1 個の時間を見積もる式にチップ全体の演算性能を入れると、実際にはあり得ない短い時間が出てしまう。

単位は、その部品がどこに付いているかで決まる。演算器は物理コアごとにあるので、物理コア 1 個の値をそのまま使える。HBM はチップに付き、物理コアが共用するので、同時に使うコアの間で帯域を分け合う。

論理コアは部品ではなく、物理コアの束ね方である。実験で LNC を変えると、論理コアの数と番号は変わったが、チップと HBM は変わらなかった。測定の結果にコアの数や番号が出てきたら、まず LNC を確かめるとよい。

これで、どの単位の値を式に入れるかを選べるようになった。次の章では物理コアの中を開け、どんな演算器が並び、データがどの道を通るかを見る。
