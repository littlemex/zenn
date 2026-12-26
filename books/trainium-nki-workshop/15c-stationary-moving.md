---
title: "stationary と moving: どちらを先に TensorE へ載せるか"
---

# はじめに

ゴム印で紙に押していく仕事を思い浮かべてほしい。まず印を台に取り付け、そこへ紙を 1 枚ずつ送り込む。1 つの印で 512 枚押すなら、仕事の時間は紙を送る時間でほぼ決まる。ところが、1 枚押すたびに印を取り替えるなら、取り替えの手間のほうが目立ってくる。

TensorE の行列積にも同じ形の選択がある。先に TensorE へ載せておく入力を stationary、そこへ流し込む入力を moving と呼ぶ。印が stationary、紙が moving である。どちらの入力を印にするかで、送る紙の枚数と印を取り替える回数が変わる。この章では、その違いが時間にどう現れるかを予想し、実機で確かめる。

# stationary と moving の割り当て

プロファイラの上では、1 回の `nc_matmul` は stationary を読み込む命令と moving を流す命令の [2 つに分かれる](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。

以下の実測は、特に断らない限り trn2.48xlarge の 1 つの物理コアで 20 回実行したデバイスの時計の平均である。stationary を $[1024, 128]$ と $[1024, 1]$ の 2 通りにし、moving を $[1024, 512]$ にそろえると、どちらも 28.0 µs だった。行列積は 8 回だけで moving を流す時間は約 1.7 µs しかなく、測定のばらつきも 0.4 µs ほどあるので、この測定だけでは強いことは言えない。同じリポジトリの nki-roofline のカーネルでも、[moving の列を 128 から 512 に増やすと 1 列あたり TensorE の 1 サイクルずつ時間が伸び、stationary の列を 1 から 128 に変えても時間は同じだった](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md)。moving の列が多い行列積では、時間は moving の列の数でほぼ決まる。ゴム印の例えで言えば、印の大きさではなく、紙を何枚送るかで時間が決まることにあたる。

LLM の decode のように、トークンが 1 つで重みの列が多い形では、どちらを stationary にするかで時間が変わる。1 つのトークン $x$ と重み $W$ の積 $y = xW$ を、[`matvec`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L122-L139) の 2 つの分岐で 2 通りに書いて測る。$W$ は $[1024, 4096]$ の bf16 で、最初に 1 回だけ SBUF に読み込み、重みの読み込みでなく行列積の時間で差が決まるよう同じ積を 16 回繰り返す。以下では、$y = xW$ 全体を 1 回と数えるときは「積」、`nc_matmul` の命令 1 つを数えるときは「行列積」と書き分ける。

`nc_matmul` は、stationary を $S$、moving を $M$ とすると $S^\top M$ を計算し、$S$ が $[128, a]$、$M$ が $[128, b]$ なら出力は $[a, b]$ である。$a$ は最大 128、$b$ は最大 512 である。コードの `KT` は 1024 を 128 ずつに分けた 8、`xs` は $[128, 8, 1]$ のトークン、`ws` は $[128, 8, 4096]$ の重みで、`accumulate=k > 0` は 2 回目以降を PSUM に足し込む指定である。

```python
    if stationary == "token":
        y = nl.ndarray((1, N), dtype=nl.float32, buffer=nl.sbuf)
        for r in range(reps):
            for ni in range(N // 512):
                ps = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.psum)
                for k in range(KT):
                    nisa.nc_matmul(dst=ps, stationary=xs[:, k, :], moving=ws[:, k, ni * 512:(ni + 1) * 512], accumulate=k > 0)
                nisa.tensor_copy(dst=y[:, ni * 512:(ni + 1) * 512], src=ps, engine=nisa.engine.vector)
```

```python
    y = nl.ndarray((P, N // P), dtype=nl.float32, buffer=nl.sbuf)
    for r in range(reps):
        for ni in range(N // P):
            ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
            for k in range(KT):
                nisa.nc_matmul(dst=ps, stationary=ws[:, k, ni * P:(ni + 1) * P], moving=xs[:, k, :], accumulate=k > 0)
            nisa.tensor_copy(dst=y[:, ni:ni + 1], src=ps, engine=nisa.engine.vector)
```

1 つ目はトークンを stationary にする書き方で、moving は重みの $[128, 512]$ の小片であり、1 回の積で 64 回の行列積をする。2 つ目は重みを stationary にする書き方で、moving はトークンの 1 列だけであり、1 回の積で 256 回の行列積をする。

| 書き方 | 積 1 回あたりの行列積の回数 | 行列積 1 回に流す moving の列 |
|---|---:|---:|
| トークンを stationary | 64 | 512 |
| 重みを stationary | 256 | 1 |

# ワークショップ: 16 回の積をどちらの書き方で測るか

:::message alert
**目標**: 同じ $y = xW$ を 2 通りに書き、どちらを stationary にすると速いかを実機で確かめる。あわせて、「moving の 1 列を 1 サイクルで流す」という単純なモデルがどちらの書き方で外れるかを見つけ、その理由を説明できるようになる。
:::

:::message
**問い**: moving の 1 列を 1 サイクルで流し、ほかの時間はかからないとする。積 16 回の時間は、2 つの書き方でそれぞれ何 µs と予測できるだろうか。また、この予測が外れるとしたらどちらの書き方で、それはなぜだろうか。
:::

:::details 答えの一例
トークンを stationary にした書き方は、積 16 回で行列積が $16 \times 64 = 1024$ 回、1 回の moving が 512 列である。TensorE は [2.4 GHz で動く](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)ので、起動の固定費の約 14.4 µs を足すと、モデルの予測は $14.4 + 1024 \times 512 \div (2.4 \times 10^9) \times 10^6 \approx 233$ µs になる。重みを stationary にした書き方は行列積が $16 \times 256 = 4096$ 回、1 回の moving が 1 列で、同じモデルで予測すると約 16.1 µs になる。

外れやすいのは、重みを stationary にした書き方である。このモデルは stationary の載せ替え時間を 0 と見なしており、1 列しか流さないのに 4096 回も載せ替えるなら、無視できない可能性が高い。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目の枠は 2 行で、2 つのケースと起動の固定費の目安 `copy_f512` をそれぞれ JSON に書く。2 つ目の枠は、その 2 つを読み、モデルの予測と実測を並べる。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matvec_token_stationary matvec_weight_stationary 2>/dev/null" | tee /tmp/nkiw-15b.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
FIXED = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
FREQ = 2.4e9
SHAPE = {
    "matvec_token_stationary": {"instr": 64 * 16, "moving_cols": 512},
    "matvec_weight_stationary": {"instr": 256 * 16, "moving_cols": 1},
}
print(f"{'case':26} {'correct':>7} {'instr':>6} {'model[us]':>9} {'measured[us]':>13} {'measured/model':>14} {'per_instr[us]':>14}")
for line in open("/tmp/nkiw-15b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    s = SHAPE[r["case"]]
    model = FIXED + s["instr"] * s["moving_cols"] / FREQ * 1e6
    t = r["device_us_mean"]
    per_instr = (t - FIXED) / s["instr"]
    print(f"{r['case']:26} {str(r['correct']):>7} {s['instr']:6} {model:9.2f} {t:13.1f} {t / model:14.2f} {per_instr:14.4f}")
EOF
```
:::

コマンドの結果の一例を示す。`instr` は行列積の回数、`model` は moving の列数だけで時間が決まるとした予測、`measured/model` は実測がモデルの何倍か、`per_instr` は固定時間を引いて `instr` で割った 1 回あたりの時間である。

```text
case                       correct  instr  model[us]  measured[us]  measured/model  per_instr[us]
matvec_token_stationary        True   1024     232.86         246.5           1.06         0.2267
matvec_weight_stationary        True   4096      16.11         148.0           9.19         0.0326
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`per_instr` に 2400 を掛けると行列積 1 回あたりのサイクル数になる。トークン側は約［ア］サイクルで moving の 512 列より約［イ］サイクル長い。重み側は約［ウ］サイクルで、moving は 1 列しかない。［ウ］とほぼ同じ時間が毎回足されるなら、トークン側は約［エ］サイクルになるはずだが、実測はそれより短い。この時間は毎回足されるのではなく、moving が［オ］ときには流す時間の陰に隠れると考えられる。
:::

:::details 答えと解説
［ア］は $0.2267 \times 2400 \approx 544$、［イ］は 32、［ウ］は $0.0326 \times 2400 \approx 78$、［エ］は $512 + 78 = 590$、［オ］は「長い」である。`per_instr` には $W$ の読み込みと PSUM からのコピーの時間も混ざるので、78 サイクルは行列積だけの時間ではなく、その上限の目安である。

![x W を 16 回繰り返した実測を 2 本の棒で比べる。トークンを stationary にすると 246.5 µs、重みを stationary にすると 148.0 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/layout-matvec-ja.png)
*図 39-1: x W を 16 回: stationary の選び方で時間が変わる*

トークンを stationary にした書き方では、実測とモデルの差は約 14 µs で、$W$ の読み込みとコピーの時間が入る。重みを stationary にした書き方では差が約 132 µs あり、回数が 4 倍でも同じ固定費なら $14 \times 4 \approx 56$ µs で済むはずが、実測はそれを大きく超える。行列積 1 回には moving が短くても縮まない下限があり、moving が長いときはその下限が隠れる、と考えるとどちらも説明できる。

$$\text{行列積 1 回のサイクル数} \approx \max(\text{moving の列数},\ \text{下限})$$

下限の候補は、次の stationary を TensorE に載せる時間である。それでも実測は重みを stationary にした書き方の 148.0 µs がトークン側の 246.5 µs より短い。トークン側は TensorE の 1 列しか使わず重みを 524,288 列流すのに対し、重み側は 128 列をすべて使い、流す列は 4,096 列で済むからである。
:::

# 結果の考察

行列積の時間は、まず moving を何列流すかで決まる。だから、列の多い入力を stationary に載せ、列の少ない入力を moving として流すと、流す列の合計が減って速くなる。トークンが 1 つで重みの列が多い decode の形では、重みを stationary にするのがこれにあたる。トークンを stationary にすると、TensorE の列のほとんどが遊んだまま、重みを延々と流すことになる。

ただし、流す列を減らした分だけ速くなるわけではない。moving が極端に短いと、列数だけのモデルでは見えなかった下限が現れる。ゴム印で言えば、紙を 1 枚押すたびに印を取り替えている状態である。moving が長ければ、この手間は紙を送る時間の陰に隠れる。この差がはっきり見えたのは重みを SBUF に置いたまま繰り返し使ったからで、積のたびに重みを読み直すなら差は目立たなくなる。

ここまでは、行列積の入力をどう置くかを見てきた。要素ごとの演算では、また別の形でレイアウトが効く。第 40 章 では、同じ要素数を partition にどう割り振るかで時間がどれだけ変わるかを測る。
