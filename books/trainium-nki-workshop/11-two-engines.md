---
title: "2 つの演算器を同時に動かす"
---

# はじめに

前の 2 つの章では、順番につながった演算をまとめた。順番につながった演算では、前の演算が終わらないと次の演算を始められない。この章では、もう 1 つの組み合わせ方、互いに関係のない 2 つの演算を扱う。

NeuronCore の TensorE、ScalarE、VectorE、GpSimd は、それぞれ自分の命令の列を持ち、独立に動く。関係のない 2 つの演算を別々の演算器に任せれば、2 つは同時に進み、時間は合計ではなく長い方で決まるはずである。この章の目的は、このことを実際に測って確かめ、第 3 章の roofline の式 $T \ge \max(F/P, B/BW)$ を、演算器が複数ある場合に広げることである。

結論を先に書く。TensorE だけの仕事が 74.3 µs、ScalarE だけの仕事が 102.0 µs のとき、2 つを 1 つのカーネルに並べると 102.1 µs で終わった。合計の約 160 µs ではなく、長い方とほぼ同じである。

# 演算器が並んで動く仕組み

[Trainium と Inferentia2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)は、4 つの演算器が 4 本の独立した命令の列を非同期に並んで実行すると説明している。演算器の間でデータの依存があるときは、ハードウェアのセマフォで順番をそろえる。セマフォは、ある命令が終わったことを別の命令に知らせるための数を数える仕組みである。

NKI でカーネルを書くとき、命令はプログラムの順に 1 列に並んで見える。コンパイラはそれを演算器ごとの命令の列に振り分け、データの依存がある命令の間にだけ、セマフォの待ちを入れる。依存のない命令どうしは、プログラムの上で前後していても、別の演算器で同時に進む。

演算器が同時に動くとき、取り合うものが 2 つある。1 つは SBUF と PSUM の読み書きの口である。[Trainium2 のアーキテクチャの解説](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)によると、NeuronCore-v3 では VectorE と ScalarE が PSUM を同時に読み書きできるのは、同じ bank に重ならないときである。もう 1 つは命令の列そのものである。DMA の章で見たとおり、ScalarE の命令の列は DMA の起動のキューも兼ねる。ScalarE が計算で忙しいと、そこに積んだ DMA の起動は待たされる。

この章のカーネルは、この 2 つを避けるように書いてある。TensorE は PSUM に書き、ScalarE は SBUF を読んで SBUF に書くので、置き場が重ならない。DMA は最初と最後にしか出さない。

# 測るカーネル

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
    if mode in ("mm", "both"):
        nisa.tensor_copy(dst=r, src=ps, engine=nisa.engine.vector)
    out = nl.ndarray((P + 1, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out[0:1, :], src=r)
    nisa.dma_copy(dst=out[1:P + 1, :], src=y[:, (reps - 1) % 2, :])
    return out
```

[kernels/combine.py の two_engines](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-workshop/kernels/combine.py#L47-L75)

1 行ずつ読む。入力は 3 つある。`st` は $[128, 1]$、`mv` は $[128, 512]$ で、どちらも BF16 の行列積の入力である。`a` は $[128, 512]$ の FP32 で、relu をかける入力である。最初に 3 つとも SBUF に運び、そのあとは DMA を出さない。

`ps` は行列積の結果を受ける PSUM の $[1, 512]$ で、bank 1 個に収まる。`y` は relu の結果を受ける SBUF の $[128, 2, 512]$ で、2 つの区画を持つ。`r` は、行列積の結果を PSUM から写す先である。

ループは 256 回まわり、`mode` によって中身が変わる。`mode="mm"` では TensorE の行列積だけ、`mode="act"` では ScalarE の relu だけ、`mode="both"` では両方を出す。

行列積は、`accumulate=i > 0` で、256 回の結果を同じ PSUM に足し込む。TensorE の章の `matmul_rate` と同じく、足し込みにしておくと、どの命令も結果に効くので消されない。stationary は $[128, 1]$ でトークン 1 個にあたり、moving は 512 列なので、命令 1 回は 512 サイクルである。

relu は、毎回同じ `x` を読み、`y` の 2 つの区画に交互に書く。毎回同じ区画に書くと、ある命令の書き込みが前の命令の書き込みを待つ依存がコンパイラに入りうる。区画を 2 つにして交互に書くと、隣り合う 2 命令は別の区画に書くので、その依存がなくなる。最後の命令の結果は区画 `(reps - 1) % 2` にあり、それを出力に書く。

2 つの演算の間には、データの依存が 1 つもない。行列積は `s` と `m` を読んで `ps` に書き、relu は `x` を読んで `y` に書く。プログラムの上ではループの中で交互に並んでいるが、コンパイラは行列積を TensorE の命令の列に、relu を ScalarE の命令の列に振り分ける。2 つの列の間にセマフォの待ちを入れる理由はない。

ループのあと、行列積の結果を VectorE で `r` に写し、`r` と `y` の 1 区画を出力の $[129, 512]$ に書く。出力の 1 行目が行列積の結果 $256 \times s^{\top} m$、残りの 128 行が relu の結果で、どちらも NumPy と比べて確かめる。

# 測った値

1 つの物理コアで、起動の約 16 µs を含むデバイスの時計の値を取った。3 つとも結果は NumPy と一致した。

| `mode` | 出す命令 | 時間 |
|---|---|---|
| `mm` | 行列積 256 回 | 74.3 µs |
| `act` | relu 256 回 | 102.0 µs |
| `both` | 両方 | 102.1 µs |

2 つを同時に出した `both` の 102.1 µs は、relu だけの `act` の 102.0 µs と 0.1 µs しか違わなかった。

![2 つの演算器が重なる様子のモデル図。mm は TensorE が 256 回の行列積で忙しく、act は ScalarE が 256 回の relu で忙しい。both では 2 つの帯が同じ時刻に重なり、時間は長い方の act とほぼ同じ 102.1 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/two-engines-timeline.png)

図の帯は、測った全体の時間から起動の時間を引いて並べたモデルで、命令ごとの時間を記録したものではない。

もし 2 つが重ならずに順番に進んだら、時間は起動の 16 µs に 2 つの仕事の時間を足した値になる。

$$
T_{\text{重ならない}} \approx 16 + (74.3 - 16) + (102.0 - 16) \approx 160.3\,\mu\text{s}
$$

実測の 102.1 µs はこれより 58 µs 短く、行列積の仕事は relu の陰にほぼ丸ごと隠れた。

同じ比較を、[nki-roofline](https://github.com/littlemex/awsome-aws-neuron/blob/b643b1794ed2d4a01b0990a0bd26861c4490deae/micro-benchmarks/nki-roofline/README.md) では行列積 512 回で測っている。neuron-explorer のデバイスの時間は、行列積だけが 61.2 µs、relu だけが 88.3 µs、両方が 90.0 µs だった。こちらも合計の約 150 µs ではなく、長い方の 88.3 µs に近い。両方のときに 1.7 µs 長くなったのは、2 つの命令の列が最後にそろうまでの時間や、演算器の間の小さな取り合いの分と考えられるが、この測定では内訳を分けていない。

## 片方ずつの時間を見積もる

それぞれの時間が、前の章までの見積もりと合うかを確かめる。

TensorE は、512 サイクルの命令を 256 回出すので、$256 \times 512 \div 2.4\,\text{GHz} \approx 54.6$ µs である。`mm` の 74.3 µs から起動の 16 µs を引くと 58.3 µs で、見積もりの約 94% の速さで動いている。差の約 3.7 µs には、最初の DMA と最後の写しと書き込みが含まれる。

ScalarE は、ScalarE と VectorE の章で、512 列の relu 1 回を約 0.33 µs と測った。256 回なら約 85 µs である。`act` の 102.0 µs から起動の 16 µs を引くと 86.0 µs で、見積もりとほぼ合う。

2 つの演算器で長いのは ScalarE で、`both` の時間は ScalarE の時間で決まった。

# roofline を演算器が複数ある場合に広げる

第 3 章の roofline の式は、演算器 1 つとメモリ 1 つの場合のものだった。

$$
T \ge \max\left(\frac{F}{P},\ \frac{B}{BW}\right)
$$

この式の考え方は、2 つの部品が同時に動けるなら、時間は遅い方で決まる、ということである。NeuronCore には、TensorE、ScalarE、VectorE、GpSimd、DMA の部品がある。それぞれの部品について、その部品がこのカーネルで忙しい時間 $T_e$ を数えると、同じ考え方で次の下限が出る。

$$
T \ge \max_{e \in \{\text{TensorE},\, \text{ScalarE},\, \text{VectorE},\, \text{GpSimd},\, \text{DMA}\}} T_e
$$

$T_e$ は、その部品の命令の時間の合計である。TensorE なら $\max(N, 64)$ サイクルの和、ScalarE なら 512 列あたり約 0.33 µs の和、DMA なら DMA の章のモデルの値を使う。

この下限は、部品どうしが完全に重なったときの時間である。この章のカーネルは、2 つの部品の間に依存がなく、置き場も重ならないので、下限にほぼ一致した。

実際のカーネルでは、下限に届かない理由が 3 つある。1 つ目は、データの依存である。前の 2 つの章のように、ScalarE が TensorE の結果を使うなら、ScalarE は TensorE が終わるのを待つ。2 つ目は、置き場の数である。TensorE が次のタイルの結果を書く PSUM の bank が空いていなければ、ScalarE が前のタイルを追い出すまで TensorE は待つ。3 つ目は、命令ごとの固定の時間と、命令の列の取り合いである。ScalarE の列に DMA の起動を積めば、計算と起動が同じ列で順番に並ぶ。

依存のある演算でも、仕事を小さなタイルに分ければ、部品を重ねて動かせる。TensorE がタイル $i+1$ を計算している間に、ScalarE がタイル $i$ に関数をかけ、DMA がタイル $i+2$ を運ぶ。こうすると、タイルの間には依存があっても、違うタイルを受け持つ部品どうしは同時に進む。この書き方はソフトウェアパイプラインと呼ばれ、パイプラインの章で扱う。この章の測定は、その前提にあたる「依存がなければ部品は本当に重なる」ことを確かめたものである。

# 重ねて速くするときの考え方

この章の結果から、カーネルを速くするときの考え方を 2 つ挙げる。

1 つ目は、いちばん長い部品を探すことである。部品が重なって動くなら、時間はいちばん長い部品で決まる。この章の `both` では、TensorE の仕事をいくら速くしても、時間は ScalarE の約 86 µs より縮まない。速くするなら、ScalarE の仕事を減らすか、ScalarE の仕事の一部を VectorE などの別の部品に移すかである。

2 つ目は、短い部品に仕事を足しても時間が増えないことである。この章の `both` では、ScalarE の陰で TensorE に 256 回の行列積を足しても、時間はほとんど増えなかった。ある部品が律速しているとき、ほかの部品はまだ余っている。Expert の章では、活性化関数の種類を変えたときに ScalarE や VectorE の仕事が増えても、それが TensorE と DMA の陰に隠れるかどうかを見る。

# まとめ

関係のない行列積と relu を 1 つのカーネルに並べると、時間は合計の約 160 µs ではなく、長い方の relu とほぼ同じ 102.1 µs だった。部品が重なって動くとき、カーネルの時間の下限は、部品ごとの忙しい時間のうちいちばん長いものになる。次の章からは、この下限との差を、プロファイラの記録で部品ごとに読む。
