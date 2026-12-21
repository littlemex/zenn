---
title: "2 つの演算器を重ねて動かす"
---

# はじめに

第 26 章 で、揚げ物の係と和え物の係が、互いの手元を待たずにそれぞれの持ち場を進めることを確かめた。では、2 人が同じ厨房で同時に働き始めたら、2 品がそろう時刻はいつになるだろうか。2 人の持ち時間をただ足した時刻だろうか、それとも、長くかかる方の係が終える時刻に近いのだろうか。

この章の目的は、第 26 章 で測った TensorE だけの仕事と ScalarE だけの仕事を同じループに並べて測り、全体の時間が 2 つの仕事の合計ではなく、長い方の仕事の時間に近づくことを実機で確かめることである。

結論を先に書く。TensorE だけの仕事は起動を含めて 74.3 µs、ScalarE だけの仕事は 102.0 µs だった。2 つを 1 つのカーネルに並べると 102.1 µs で終わった。2 つが重ならない場合の見積もりは、起動の時間に 2 つの仕事の時間を足した約 155 µs である。測った時間はこの見積もりではなく、長い方の ScalarE の時間とほぼ同じだった。

# ワークショップ: 行列積と relu を同時に流す

:::message alert
**目標**: 依存のない 2 つの演算を別々の演算器に割り当てると、実行時間は 2 つの合計ではなく長い方に近づくことを実機で確かめる。
:::

:::message
**問い**: 「長い方に近づく」ことを確かめるには、`two_engines` のどのモードを測り、何と比べればよいだろうか。
:::

:::details 答えの一例
第 26 章 の `two_engines` カーネルを `mode="both"` で測り、測る前に 2 つの見積もりを作る。1 つは 2 つの演算器が重ならずに順番に進むと置いた見積もりで、起動の時間に TensorE と ScalarE それぞれの仕事の時間を足したものである。もう 1 つは 2 つが重なって進むと置いた見積もりで、起動の時間に長い方の仕事の時間だけを足したものである。`both` の実測がどちらに近いかを見る。別の確かめ方として、`reps` を増やして TensorE の仕事を ScalarE より長くし、`both` の時間が TensorE の側に合わせて動くかを見る方法もある。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで `both` のケースを実行し、結果の JSON を `/tmp/nkiw-two-engines-overlap.jsonl` に書く。2 つ目のコマンドで、第 26 章 で確かめた TensorE と ScalarE それぞれの仕事の予想を使って 2 つの見積もりを計算し、実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-two-engines-overlap && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-two-engines-overlap:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r two_engines_both 2>/dev/null" | tee /tmp/nkiw-two-engines-overlap.jsonl
```

```bash
python3 - <<'EOF'
import json
STARTUP = 16.0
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

コマンドの結果の一例を示す。`tensorE` と `scalarE` は 第 26 章 で確かめたそれぞれの仕事の予想の時間、`bound` は起動の時間に長い方を足した重なる場合の見積もり、`nonoverlap` は起動の時間に両方を足した重ならない場合の見積もりである。`measured` はデバイスの時計で 20 回測った平均で、最後の列は実測が `bound` の何倍かを表す。

```text
case                 correct tensorE[us] scalarE[us] bound[us] nonoverlap[us] measured[us] measured/bound
two_engines_both        True        54.6        84.5     100.5          155.1        102.1           1.02
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`both` の実測 102.1 µs は、2 つが重ならない場合の見積もり約［ア］µs の約［イ］倍である。重なる場合の見積もりは約［ウ］µs で、それを決めているのは［エ］である。実測はこの見積もりの約［オ］倍で、重ならない場合の見積もりよりずっと近い。これは、［カ］の仕事がもう片方とほぼ同じ時間帯に収まったからである。
:::

:::details 答えと解説
［ア］は約 155、［イ］は約 0.66、［ウ］は約 100、［エ］は ScalarE、［オ］は約 1.02、［カ］は TensorE である。

ScalarE の仕事の予想 84.5 µs は TensorE の仕事の予想 54.6 µs より長いので、重なる場合の見積もりは ScalarE の仕事に起動を足した約 100.5 µs になる。重ならない場合の見積もり約 155.1 µs との比は $102.1 \div 155.1 \approx 0.66$ で、実測はその見積もりの 3 分の 2 ほどに収まっている。一方、実測と重なる場合の見積もりの比は $102.1 \div 100.5 \approx 1.02$ で、ほぼ一致している。これは、54.6 µs の TensorE の仕事が、84.5 µs の ScalarE の仕事と同じ時間帯にほぼ丸ごと重なって進んだことを示している。

![2 つの演算器が重なる様子のモデル図。mm は TensorE が 256 回の行列積で忙しく、act は ScalarE が 256 回の relu で忙しい。both では 2 つの帯が同じ時刻に重なり、時間は長い方の act とほぼ同じ 102.1 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/two-engines-timeline-ja.png)
*図 27-1: 2 つの演算器が重なる様子*

図の帯は、測った全体の時間から起動の時間を引いて並べたモデルであり、命令ごとの時間を記録したものではない。`both` の 102.1 µs は、relu だけの `act` の 102.0 µs より 0.1 µs 長いだけで、重ならない場合の見積もりにはまったく届いていない。

この章で使った予想は、クロックから出した行列積の時間と、別の章で測った relu の時間を当てはめただけのものだが、実測とよく合った。第 15 章 で `matmul_rate_bf16` から出した 1 回あたり約 0.219 µs を使うと、256 回の行列積は約 56.0 µs で、測った `mm` の起動抜き 58.3 µs との差は約 2.3 µs に縮む。ScalarE の側も、第 19 章 の `act_seq_relu` が同じ relu 256 回で 100.5 µs だった値と、`act` の 102.0 µs は 1.5 µs の差で合う。`both` から起動を引いた 86.1 µs は、ScalarE の仕事の予想 84.5 µs より約 1.6 µs 長いだけで、ここでも予想は実測の近くまで届いた。
:::

# 結果の考察

この章の本質は、互いの結果を使わない 2 つの演算を別々の演算器に割り当てると、実行時間は 2 つの仕事を足し合わせた時間ではなく、長い方の仕事の時間に近づくことである。ワークショップでは、行列積だけを流す場合、relu だけを流す場合、両方を同じループに並べた場合を比べ、両方を流しても実行時間は短い方の仕事を足した分だけ延びるのではなく、長い方の仕事の時間とほぼ同じになることを確かめた。

この結果が成り立つ前提は、2 つの演算器の間にデータの依存がなく、書き込み先の置き場も取り合わないことである。実際のカーネルでは、ある演算の結果を別の演算が使う依存があったり、複数の演算器が同じ置き場を取り合ったりして、この前提が崩れることがある。それでも、仕事を小さな単位に分ければ、ある単位をある演算器が処理している間に、別の単位を別の演算器が処理するという形で、部品を重ねて動かし続けられる。この書き方はソフトウェアパイプラインと呼ばれ、後の章で扱う。

部品が重なって動くときに実行時間を縮めるには、いちばん時間のかかっている部品を見つけてその仕事を減らすことが筋である。それより短い部品に仕事を足しても、長い方の部品に追いつくまでは全体の時間は増えない。

次の章では、データの依存や置き場の取り合いが残るカーネルを対象に、プロファイラの記録から、実測と見積もりの差をどの部品のどの待ち時間に割り当てられるかを読む方法を見る。第 28 章
