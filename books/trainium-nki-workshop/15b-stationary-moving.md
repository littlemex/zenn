---
title: "stationary と moving: どちらを先に TensorE へ載せるか"
---

# はじめに

ゴム印を思い浮かべてほしい。印を手に持って机に固定し、紙を 1 枚ずつ送り込んで押していく。印を持ち替える手間は最初の 1 回だけで、あとは紙を送るペースで仕事の時間が決まる。TensorE の行列積にも、同じ形の選択がある。2 つの入力のうち、先に TensorE へ載せておく側を stationary、そこへ流し込む側を moving と呼ぶ。ゴム印にあたるのが stationary、送り込む紙にあたるのが moving である。どちらの入力を印にして、どちらを紙にするかで、仕事の時間が変わる。

# stationary と moving の割り当て

stationary は TensorE に先に読み込んでおく入力で、moving はそこへ流して掛ける入力である。プロファイラの上では、1 回の `nc_matmul` は stationary を読み込む命令と、moving を流して掛ける命令の [2 つに分かれる](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。

以下の実測は、特に断らない限り trn2.48xlarge の 1 つの物理コアで 20 回実行したデバイスの時計の平均で、実行 1 回の起動にかかる固定の約 16 µs を含む。stationary を $[1024, 128]$ と $[1024, 1]$ の 2 通りにし、moving を $[1024, 512]$ にした行列積は、どちらも 28.0 µs だった。この 28.0 µs は固定の約 16 µs と入力の読み込みを含み、行列積は $1024 / 128 = 8$ 回だけなので、stationary の列の数による差は 0.1 µs の桁より小さいという範囲までしか言えない。同じリポジトリの nki-roofline のカーネルでも、[moving の列を 128 から 512 に増やすと 1 列あたり TensorE の 1 サイクルずつ時間が伸び、stationary の列を 1 から 128 に変えても時間は同じだった](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/README.md)。moving の列が多い行列積では、時間は moving の列の数でほぼ決まる。ゴム印の例えで言えば、印の大きさではなく、紙を何枚送るかで時間が決まることにあたる。

LLM の decode のように、トークンが 1 つで重みの列が多い形では、どちらを stationary にするかで時間が変わる。1 つのトークン $x$ と重み $W$ の積 $y = xW$ を、[`matvec`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L122-L139) の 2 つの分岐で 2 通りに書いて測る。$W$ は $[1024, 4096]$ の bf16 で、最初に 1 回だけ SBUF に読み込み、同じ積を 16 回繰り返す。重みの読み込みではなく行列積の時間で差が決まるようにするためである。以下では、$y = xW$ の全体を 1 回と数えるときは「積」、`nc_matmul` の命令 1 つを数えるときは「行列積」と書き分ける。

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

1 つ目はトークンを stationary にする書き方で、moving は重みの $[128, 512]$ の小片である。1 回の積で $4096 / 512 = 8$ 個の列のタイルについて、$1024 / 128 = 8$ 回ずつ、合わせて 64 回の行列積をする。2 つ目は重みを stationary にする書き方で、moving はトークンの $[128, 1]$、つまり 1 列だけである。1 回の積で $4096 / 128 = 32$ 個のブロックについて 8 回ずつ、合わせて 256 回の行列積をする。

| 書き方 | 積 1 回あたりの行列積の回数 | 行列積 1 回に流す moving の列 |
|---|---:|---:|
| トークンを stationary | 64 | 512 |
| 重みを stationary | 256 | 1 |

# ワークショップ: 16 回の積をどちらの書き方で測るか

:::message alert
**目標**: 「moving の 1 列を TensorE の 1 サイクルで流す」という単純なモデルが、トークンを stationary にした書き方では実測に近いのに、重みを stationary にした書き方では成り立たないことを実機で確かめる。
:::

:::message
**問い**: 重みを stationary にした書き方は、moving がトークンの 1 列だけである。moving の列数だけで時間が決まるという同じモデルをこの書き方に当てはめて積 16 回の時間を予測すると何 µs になり、それは実測の 145.9 µs とどれだけずれるだろうか。
:::

:::details 答えの一例
トークンを stationary にした書き方は、積 16 回で行列積が $16 \times 64 = 1024$ 回、1 回の moving が 512 列である。TensorE は [2.4 GHz で動く](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html)ので、モデルの予測は $16 + 1024 \times 512 \div (2.4 \times 10^9) \times 10^6 \approx 234$ µs になる。

重みを stationary にした書き方は、行列積が $16 \times 256 = 4096$ 回、1 回の moving が 1 列である。同じモデルで予測すると $16 + 4096 \times 1 \div (2.4 \times 10^9) \times 10^6 \approx 17.7$ µs になる。行列積の回数はトークンを stationary にした書き方の 4 倍なのに、モデルの予測はずっと小さい。この予測が実測の 145.9 µs にどれだけ近いかで、モデルの当てはまりを確かめる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 2 つのケースを実行し、結果の JSON を `/tmp/nkiw-15b.jsonl` に書く。2 つ目のコマンドで、その JSON からモデルの予測と実測を並べる。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-15b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-15b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r matvec_token_stationary matvec_weight_stationary 2>/dev/null" | tee /tmp/nkiw-15b.jsonl
```

```bash
python3 - <<'EOF'
import json
FIXED = 16.0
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

コマンドの結果の一例を示す。`instr` は積 16 回ぶんの行列積の回数、`model` は moving の列数だけで時間が決まるとしたモデルの予測、`measured/model` は実測がモデルの何倍かを、`per_instr` は固定時間を引いて `instr` で割った行列積 1 回あたりの時間を表す。

```text
case                       correct  instr  model[us]  measured[us]  measured/model  per_instr[us]
matvec_token_stationary        True   1024     234.45         247.8           1.06         0.2264
matvec_weight_stationary        True   4096      17.71         145.9           8.24         0.0317
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

トークンを stationary にした書き方では、実測はモデルの予測の約［ア］倍で、モデルによく合っている。重みを stationary にした書き方では、実測はモデルの予測の約［イ］倍で、モデルとは合っていない。重みを stationary にした書き方の `per_instr` は約［ウ］µs で、これは 2.4 GHz の TensorE の約［エ］サイクルにあたる。moving が 1 列なら 1 サイクルで終わるはずなので、この差は moving の列数に比例しない［オ］の時間があることを示している。
:::

:::details 答えと解説
［ア］は 1.06、［イ］は 8.24、［ウ］は 0.032、［エ］は約 76、［オ］は固定の時間である。

![x W を 16 回繰り返した実測を 2 本の棒で比べる。トークンを stationary にすると 247.8 µs、重みを stationary にすると 145.9 µs](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/layout-matvec-ja.png)
*図 34-1: x W を 16 回: stationary の選び方で時間が変わる*

トークンを stationary にした書き方は、moving の列数だけで時間が決まるモデルによく合い、実測との差の約 14 µs には $W$ を SBUF に読み込む時間と PSUM からのコピーの時間が入る。重みを stationary にした書き方は、行列積の回数がその 4 倍なのにモデルの予測よりずっと長く、行列積 1 回には moving の列数に比例しない固定の時間があることが分かる。それでも実測どうしを比べると、重みを stationary にした書き方の 145.9 µs は、トークンを stationary にした書き方の 247.8 µs より短い。固定の約 16 µs を引いた時間で比べると、積 16 回はそれぞれ約 232 µs と約 130 µs で、トークンを stationary にした書き方はその約 1.8 倍の時間がかかる。
:::

# 結果の考察

moving 側の列の数だけで行列積 1 回の時間が決まるという単純な考え方は、トークンを stationary に据えた書き方ではおおむね当てはまるが、重みを stationary に据えた書き方では成り立たない。行列積には、moving の列数に関わらずかかる、起動ごとの決まった時間があるからである。それでも、重みを stationary にした書き方のほうが実測は短い。どちらの書き方が有利かは、同じ重みを何度も使い回せるかどうかで変わる。積のたびに重みをメモリから読み直す場面では、読み込みにかかる時間のほうが、行列積そのものの時間より長くなることがあり、その場合は行列積の書き方を変えても全体の時間はあまり縮まない。また、重みを stationary にした書き方は、moving の列数がトークンの数になるので、トークンの数が増えるほど行列積 1 回の時間も伸びる。どちらの書き方が有利かは、重みを使い回せるかとトークンの数の両方で入れ替わるので、実際の使い方に合わせて測って選んでほしい。

縮約・集計・stationary の 3 つの選択がそろっても、要素ごとの演算にはまた別のレイアウトの効き方がある。第 35 章 では、同じ要素数を partition にどう割り振るかで時間がどれだけ変わるかを測る。
