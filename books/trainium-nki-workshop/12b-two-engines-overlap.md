---
title: "2 つの演算器を重ねて動かす"
---

# はじめに

第 29 章 で、揚げ物の係と和え物の係が、互いの手元を待たずにそれぞれの持ち場を進めることを確かめた。では、2 人が同時に働き始めたら、2 品がそろうのはいつだろうか。揚げ物に 5 分、和え物に 8 分かかるなら、13 分後ではなく 8 分後である。揚げ物の係は先に終わり、残りの 3 分は手が空く。ただし、和え物に揚げ物を混ぜる献立なら、和え物の係は揚がるのを待つので、こうはいかない。

カーネルのコードでは、行列積の行の次に relu の行が並ぶ。しかし、並べて書いた順に 1 つずつ終わるとは限らない。TensorE と ScalarE はそれぞれ自分の命令の列を持ち、相手の結果を待つ必要がなければ、自分の列を先へ進める。

全体の時間の見積もりは、次の 2 つが考えられる。

$$
T_{\text{重ならない}} = T_{\text{起動}} + T_{\text{TensorE}} + T_{\text{ScalarE}}
$$

$$
T_{\text{重なる}} = T_{\text{起動}} + \max(T_{\text{TensorE}},\ T_{\text{ScalarE}})
$$

この章の目的は、2 つの仕事を同じループに並べて測り、実測がどちらの式に近いかを確かめることである。測る前に、どちらになるかを予想しておこう。

# ワークショップ: 行列積と relu を同時に流す

:::message alert
**目標**: 依存のない 2 つの演算を別々の演算器に割り当てると、実行時間は 2 つの合計ではなく長い方に近づくことを実機で確かめる。
:::

:::message
**問い**: 「長い方に近づく」ことを確かめるには、`two_engines` のどのモードを測り、何と比べればよいだろうか。
:::

:::details 答えの一例
第 29 章 の `two_engines` カーネルを `mode="both"` で測り、測る前に 2 つの見積もりを作る。1 つは 2 つの演算器が重ならずに順番に進むと置いた見積もりで、起動の時間に TensorE と ScalarE それぞれの仕事の時間を足したものである。もう 1 つは 2 つが重なって進むと置いた見積もりで、起動の時間に長い方の仕事の時間だけを足したものである。`both` の実測がどちらに近いかを見る。別の確かめ方として、ループ 1 回あたりの行列積だけを 2 つに増やす方法もある。TensorE の仕事は約 109.2 µs になって ScalarE の 84.5 µs を超えるので、`both` の時間は今度は TensorE の側で決まるはずである。`reps` を増やす方法では、2 つの仕事が同じ割合で長くなるので、長い方は入れ替わらない。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目の枠には 2 行のコマンドがある。1 行目は `both` を測り、2 行目は起動の固定費として `copy_f512` を測る。2 つ目の枠のスクリプトは、この 2 つの結果を読み、第 29 章 で確かめた TensorE と ScalarE それぞれの仕事の予想を使って 2 つの見積もりを計算し、実測と並べて表にする。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r two_engines_both 2>/dev/null" | tee /tmp/nkiw-two-engines-overlap.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
STARTUP = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
REPS = 256
CLOCK = 2.4e9
COLS = 512
SCALAR_RATE = 0.33
tensor_time = REPS * COLS / CLOCK * 1e6
scalar_time = REPS * SCALAR_RATE
print(f"{'case':20} {'correct':>7} {'tensorE[us]':>11} {'scalarE[us]':>11} {'bound[us]':>9} {'nonoverlap[us]':>14} {'measured[us]':>12} {'measured/bound':>14}")
for line in open("/tmp/nkiw-two-engines-overlap.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    bound = STARTUP + max(tensor_time, scalar_time)
    nonoverlap = STARTUP + tensor_time + scalar_time
    t = r["device_us_mean"]
    print(f"{r['case']:20} {str(r['correct']):>7} {tensor_time:11.1f} {scalar_time:11.1f} {bound:9.1f} {nonoverlap:14.1f} {t:12.1f} {t / bound:14.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`tensorE` と `scalarE` は 第 29 章 で確かめたそれぞれの仕事の予想の時間、`bound` は起動の時間に長い方を足した重なる場合の見積もり、`nonoverlap` は起動の時間に両方を足した重ならない場合の見積もりである。`measured` はデバイスの時計で 20 回測った平均で、最後の列は実測が `bound` の何倍かを表す。

```text
case                 correct tensorE[us] scalarE[us] bound[us] nonoverlap[us] measured[us] measured/bound
two_engines_both        True        54.6        84.5      98.9          153.5        100.4           1.02
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`both` の実測は、重ならない場合の見積もりの約［ア］倍、重なる場合の見積もりの約［イ］倍である。したがって、2 つの仕事は［ウ］と判断できる。重なる場合の見積もりを決めているのは［エ］で、もう片方の演算器には約［オ］µs の空きがある。ループ 1 回あたりの行列積を 2 つに増やすと、重なる場合の見積もりは約［カ］µs になり、それを決めるのは［キ］に変わる。
:::

:::details 答えと解説
［ア］は 0.65、［イ］は 1.02、［ウ］は「重なって進んだ」、［エ］は ScalarE、［オ］は 29.9、［カ］は 123.6、［キ］は TensorE である。

［ア］は $100.4 \div 153.5 \approx 0.65$、［イ］は $100.4 \div 98.9 \approx 1.02$ で求める。重なった時間は、単独の実測から計算できる。起動を除いた時間を $T$ と書くと、

$$
T_{\text{重なり}} = T_{\text{mm}} + T_{\text{act}} - T_{\text{both}} = 58.2 + 85.9 - 86.0 = 58.1\ \mu\text{s}
$$

である。並べて流しても各演算器の仕事の時間が単独のときと変わらないとすれば、TensorE の仕事 58.2 µs のほぼすべてが、ScalarE の仕事と同じ時間帯に進んだことになる。［オ］は $84.5 - 54.6 = 29.9$ で求まる。［カ］では、起動の時間を表の $98.9 - 84.5 = 14.4$ から読み取り、2 倍になった TensorE の時間 109.2 を足す。

![2 つの演算器が重なる様子のモデル図。mm は TensorE が 256 回の行列積で忙しく、act は ScalarE が 256 回の relu で忙しい。both では 2 つの演算器の働く時間が同じ時刻に重なり、時間は長い方の act とほぼ同じ 100.4 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/two-engines-timeline-ja.png)
*図 30-1: 2 つの演算器が重なる様子*

図の横棒の長さは、起動の約 14.4 µs を除いた時間である。`both` の横棒は約 86.0 µs で、これに起動を足すと実測の 100.4 µs になる。測ったのは全体の時間だけであり、横棒の位置は、2 つの仕事が同時に始まると仮定して描いた。`both` の 100.4 µs と `act` の 100.3 µs の差は、測定のばらつきより小さく、この測定では区別できない。

2 つの予想は、作り方が違う。TensorE の 54.6 µs は、512 列を 1 クロックに 1 列ずつ処理すると置いて、クロックから計算した値である。ScalarE の 84.5 µs は、第 21 章 で測った relu 1 回あたり約 0.33 µs を 256 倍した値である。つまり、この章で新しく確かめたのは relu 1 回あたりの時間ではなく、2 つの仕事の時間を足すのか、長い方を取るのかという組み合わせ方である。
:::

# 結果の考察

この章の本質は、互いの結果を待たない 2 つの仕事を別々の演算器に割り当てると、全体の時間は足し算ではなく、長い方の仕事で決まることである。行列積と relu を同じループに並べて測ると、全体の時間は relu だけのときとほぼ同じだった。行列積は、relu が進んでいる間に終わっていたことになる。

ここから、速くするための考え方が 1 つ得られる。縮めるべきなのは、いちばん長く働いている演算器の仕事である。短い方をいくら速くしても、その演算器の空き時間が増えるだけで、全体は縮まない。長い方を縮めていくと、やがてもう片方の方が長くなり、次はそちらが全体の時間を決める。

この考え方がそのまま成り立つのは、片方の結果をもう片方が使わず、SBUF や PSUM のような同じメモリも取り合わない場合である。実際のカーネルでは、行列積の結果に relu をかけるように、依存があるのが普通である。その場合でも、仕事を小さなタイルに分ければ、あるタイルの relu を計算している間に、次のタイルの行列積を進められる。この書き方をソフトウェアパイプラインと呼び、後の章で扱う。

依存や取り合いがあると、実測は長い方の仕事の時間より延びる。では、延びた分は、どの演算器が何を待った時間なのだろうか。全体の時間を測るだけでは、これに答えられない。次の 第 31 章 では、プロファイラの記録から演算器ごとの動きを読む方法を学ぶ。
