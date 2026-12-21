---
title: "expert の時間が重みのバイト数の下限から離れる理由"
---

# はじめに

第 46 章 で、ReLU² と SwiGLU の expert を物理コア 1 個で測ると、どちらも重みのバイト数で決まる下限の約 3 倍かかることを見た。この章では、その差の中身をトークンの数による違いと DMA の出し方の 2 つに分けて確かめ、ReLU² と SwiGLU をどう選ぶかを整理する。

# 達成した帯域とトークンの数の効き方

![expert の時間と重みのバイト数による下限の比較。ReLU² は下限 82 µs に対して T = 1 で 240 µs、T = 128 で 244 µs。SwiGLU は下限 124 µs に対して 339 µs と 344 µs。達成した帯域は ReLU² が約 150 GB/s、SwiGLU が約 156 GB/s](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/expert-bounds-ja.png)
*図 47-1: expert の時間と重みのバイト数による下限の比較*

達成した帯域は、$T = 1$ の時間から起動の固定の費用の約 16 µs を除き、その時間で重みのバイト数を割った値である。行列積、活性化、transpose の時間も分母に入るカーネル全体の実効の値で、DMA だけの帯域ではない。ReLU² は約 150 GB/s、SwiGLU は約 156 GB/s になる。図から 3 つのことが読み取れる。

1 つ目に、トークンの数 $T$ が 1 のときと 128 のときの差は約 5 µs しかない。$T$ を変えても DMA と行列積の命令の数は同じで、行列積 1 回の時間は stationary の列数が 1 でも 128 でも変わらないことが 第 16 章 の `matmul_k1024_m128_n512` と `matmul_k1024_m1_n512` が同じ 28.0 µs だったことから分かる。同じ重みを読むあいだに処理するトークンを 128 個に増やすと、1 トークンあたりの時間は ReLU² で 239.6 µs から $244.4 / 128 \approx 1.9$ µs に下がる。

2 つ目に、$T = 1$ で SwiGLU は ReLU² より $339.2 - 239.6 = 99.6$ µs 長い。増えた仕事は、gate の 16 MiB を読む 128 回の DMA とそれを掛ける 128 回の行列積で、16 MiB を 99.6 µs で割ると約 168 GB/s になる。この値はカーネル全体の約 150〜156 GB/s より 1 割ほど高く、gate の追加分には transpose や入出力の DMA が含まれないことと合う。重みのバイト数で決まる下限は SwiGLU が ReLU² の 1.5 倍だが、測った時間の比は $339.2 / 239.6 \approx 1.42$ 倍である。

3 つ目に、起動の固定の費用を含む測った時間は、下限の 2.7〜3.0 倍ある。達成した約 150〜156 GB/s は、物理コア 1 個が 1 MiB の DMA を 2 本のキューに交互に出して読んだ約 407 GB/s と比べると、4 割弱にあたる。

# DMA を 128 KiB ずつ発行する費用

このカーネルは読みやすさを優先し、128 KiB の DMA をキューも DGE のモードも指定せずに 1 回ずつ発行して、`_project` のループの中で読み込みの直後にその重みを使う。起動の固定の費用を除いた時間を重みの DMA の回数で割ると、ReLU² で $223.6 / 256 \approx 0.87$ µs、SwiGLU で $323.2 / 384 \approx 0.84$ µs とほぼそろう。DMA はどれも 128 KiB なので、この 2 つの値がそろうことは達成した帯域がそろうことの言い換えである。第 13 章 で hwdge について測った命令ごとの固定の費用は約 0.9 µs で、128 KiB を約 407 GB/s で運ぶ約 0.32 µs を足した大きさと近いが、行列積、活性化、transpose の時間も含むので、この一致だけで説明できたとは言えない。

DMA を 128 KiB に刻む影響は、読むだけのケースでも見える。同じ 32 MiB を 2 本のキューに交互に出して読むだけの時間は、第 13 章 の `stream_b8192_q2` が 99.3 µs、`stream_b1024_q2` が 155.3 µs だった。ReLU² の 239.6 µs は、この 155.3 µs よりさらに約 84 µs 長く、ここには行列積、活性化、transpose、PSUM から SBUF への写し、入出力の DMA がまとめて入っている。行列積だけなら最初の見積もりで約 60 µs なので、読み込みと行列積が重ならずに順に進めば差の大半を説明できるが、この章の測定は内訳を分けていない。

下限との差を縮めるために試せるのは、第 38 章 と 第 13 章 で見た、重みの DMA を 1 回ずつではなくまとめて発行し、次の行列積が終わる前に次の重みを読み始めるやり方である。同じリポジトリの nki-roofline のベンチマークに、隠れ層の幅 8192、中間の幅 4096、FP8 の重みを 2 個の物理コアをまとめた論理コア 1 個で動かす別の expert があり、DMA を 1 本のキューにまとめる、2 乗を 512 列ごとに計算する、up の重みを 1 回の DMA で読む、down の重みを 1 回の DMA で 4 ブロック読むという 4 点を組み直した結果がある。組み直した後のケースの名前は `expert_relu2_i4096_tb1_tuned` と `expert_relu2_i4096_tb128_tuned` で、1 トークンでは 148.5 µs が 138.6 µs に、128 トークンでは 175.2 µs が 158.2 µs に[縮んだ](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md#L76-L88)。この expert は幅もデータ型もコアの数もこの章のカーネルと違うので時間そのものは比べられないが、同じ重みを読む expert でも DMA の出し方と 2 乗を計算する場所を組み直すと、1 トークンで約 7%、128 トークンで約 10% 縮むことが分かる。4 つの変更のどれが効いたかは、この結果からは言えない。

# ワークショップ: 達成帯域をもう一度確かめる

:::message alert
**目標**: カーネル全体の実効の帯域が、$T$ を 1 から 128 に増やしても HBM の帯域の実測の 4 割弱にとどまることを実機で確かめる。
:::

:::message
**問い**: `device_us_mean` から起動の固定の費用約 16 µs を引いて重みのバイト数を割れば達成帯域になる。$T = 1$ と $T = 128$ の差、そして ReLU² と SwiGLU の比を数字で出すには、4 つのケースから何を計算すればよいだろうか。
:::

:::details 答えの一例
$T = 1$ のケースから達成帯域を出し、$T = 128$ との時間の差をそのまま引き算で求める。ReLU² と SwiGLU を比べるには、$T = 1$ どうしの時間の比を取ればよい。どちらも 第 46 章 で使った 4 つのケースの `device_us_mean` だけで計算でき、新しいケースを測る必要はない。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドは 第 46 章 と同じ 4 つのケースを実行し、結果の JSON を `/tmp/nkiw-18c.jsonl` に書く。2 つ目のコマンドで、達成帯域と $T$ による差、活性化どうしの比を計算する。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-18c && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-18c:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r expert_relu2_t1 expert_relu2_t128 expert_swiglu_t1 expert_swiglu_t128 2>/dev/null" | tee /tmp/nkiw-18c.jsonl
```

```bash
python3 - <<'EOF'
import json
H, I, BW_PEAK = 4096, 2048, 407e9
mats = {"expert_relu2": 2, "expert_swiglu": 3}
rows = {}
for line in open("/tmp/nkiw-18c.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r
pairs = [("expert_relu2_t1", "expert_relu2_t128"), ("expert_swiglu_t1", "expert_swiglu_t128")]
print(f"{'case':20} {'correct':>7} {'bytes[MiB]':>11} {'achieved[GB/s]':>15} {'t128-t1[us]':>12}")
for c1, c128 in pairs:
    r1, r128 = rows[c1], rows[c128]
    act = c1.rsplit("_", 1)[0]
    m = mats[act]
    b = m * H * I * 2
    t1 = r1["device_us_mean"]
    achieved = (b / ((t1 - 16) * 1e-6)) / 1e9
    diff = r128["device_us_mean"] - t1
    print(f"{c1:20} {str(r1['correct']):>7} {b / 2 ** 20:11.1f} {achieved:15.1f} {diff:12.1f}")
t1_relu2 = rows["expert_relu2_t1"]["device_us_mean"]
t1_swiglu = rows["expert_swiglu_t1"]["device_us_mean"]
print(f"swiglu_t1 / relu2_t1 = {t1_swiglu / t1_relu2:.2f}, peak bandwidth fraction relu2 = {(mats['expert_relu2'] * H * I * 2 / ((t1_relu2 - 16) * 1e-6)) / BW_PEAK:.2f}")
EOF
```
:::

コマンドの結果の一例を示す。1 行目から 2 行目が 1 ケース 1 行の表で、`bytes[MiB]` が読む重みのバイト数、`achieved[GB/s]` が $T = 1$ から出した達成帯域、`t128-t1[us]` が $T = 128$ との時間差である。最後の行は SwiGLU と ReLU² の $T = 1$ どうしの時間の比と、達成帯域が HBM の帯域の実測に対してどれだけの割合かを示す。

```text
case                 correct  bytes[MiB]  achieved[GB/s]  t128-t1[us]
expert_relu2_t1         True        32.0           150.1          4.8
expert_swiglu_t1        True        48.0           155.7          5.2
swiglu_t1 / relu2_t1 = 1.42, peak bandwidth fraction relu2 = 0.37
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$T$ を 1 から 128 に増やしたときの時間の増分は、ReLU² が約［ア］µs、SwiGLU が約［イ］µs で、どちらも小さい。達成帯域は ReLU² が約［ウ］GB/s で、HBM の帯域の実測の約［エ］割にとどまる。SwiGLU は ReLU² より重みを 1.5 倍読むが、$T = 1$ の時間の比は［オ］倍で 1.5 より小さい。
:::

:::details 答えと解説
［ア］は 4.8、［イ］は 5.2、［ウ］は 150、［エ］は 4、［オ］は 1.42 である。

時間の増分が小さいのは、$T$ を変えても DMA と行列積の命令の数が変わらず、増える仕事がトークンの次元を広げるだけの小さな計算だからである。達成帯域が HBM の帯域の実測の 4 割にとどまるのは、分母の時間に行列積・活性化・transpose の時間も入っていて、DMA だけの帯域ではないからである。$T = 1$ の時間の比が重みのバイト数の比の 1.5 より小さいのは、SwiGLU で増える gate の DMA と行列積が、ReLU² の全体に含まれる transpose や入出力の DMA を含まない分だけ軽いからで、この中身は次の段落で数字を分けて確かめる。
:::

# 結果の考察

NKI のコードで見ると、ReLU² と SwiGLU の違いはモデルの精度の良し悪しではなく、読む重みの枚数と、up 側の行列積に使う PSUM のバンクの数に現れる。SwiGLU は gate の重みが増える分だけ多くの重みを読み、その分だけ時間の下限も上がる。どちらを選ぶかはモデルの精度で決めることであり、カーネルの側から言えるのは、重みのバイト数が増えればそれだけ下限も上がるということである。

DMA の出し方を直す手は、実測の時間を下限に近づけはするが、下限そのものを動かしはしない。下限を下げられるのは、読む重みの量を減らす手だけである。次の章では、使われない行を読まずに飛ばす方法を、indirect DMA のコードで見る。
