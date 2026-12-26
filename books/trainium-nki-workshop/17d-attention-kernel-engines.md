---
title: "attention の 1 ステップをエンジンごとに見積もる"
---

# はじめに

台所で料理を作る場面を考えよう。切る人、焼く人、盛り付ける人がいても、1 皿の料理では切り終わるまで焼けず焼き終わるまで盛り付けられない。人が 3 人いても、かかる時間は作業の足し算に近い。材料を取りに行く係は進み具合を待たずに動けるが、1 往復の時間は荷物が少なくてもあまり縮まず、同じ量でも 4 回に分ければ往復は 4 回になる。

attention の 1 ステップも同じで、切る・焼く・盛り付けるが TensorE、ScalarE、VectorE、材料を運ぶのが DMA に当たる。第 47 章 では時間が系列の長さによらずほぼ一定になることを見た。この章では、その内訳を命令ごとに見積もり、実測と比べる。

# models.attention の後半を読む

1 ステップでは、キーのブロックを 1 つ読むたびに、次の 3 つを更新する。

$$\alpha = e^{m - m'}, \qquad \ell \leftarrow \alpha\,\ell + r, \qquad o \leftarrow \alpha\,o + pV$$

$m$ は前のステップまでの最大値、$m'$ は新しい最大値、$p$ はそれを引いた指数、$r$ は行ごとの和、$\ell$ は和の累計、$o$ は正規化前の出力で、過去の基準がずれる分は $\alpha$ を掛けてそろえる。コードでは `mn` が $m'$、`neg` が $-m'$、`rs` が $r$、`al` が $\alpha$ に当たる。

```python
            al = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=al, op=nl.exp, data=m, bias=neg)
            nisa.scalar_tensor_tensor(dst=l, data=l, op0=nl.multiply, operand0=al, op1=nl.add, operand1=rs)
            pT = nl.ndarray((P, CW // P, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            for t in range(CW // P):
                pt = nl.ndarray((P, P), dtype=nl.bfloat16, buffer=nl.psum)
                nisa.nc_transpose(dst=pt, data=p[:, t * P:(t + 1) * P], engine=nisa.engine.tensor)
                nisa.tensor_copy(dst=pT[:, t, :], src=pt, engine=nisa.engine.vector)
            po = nl.ndarray((P, d), dtype=nl.float32, buffer=nl.psum)
            for t in range(CW // P):
                vt = nl.ndarray((P, d), dtype=v.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=vt, src=v[kj * CW + t * P:kj * CW + (t + 1) * P, :])
                nisa.nc_matmul(dst=po, stationary=pT[:, t, :], moving=vt, accumulate=t > 0)
            nisa.scalar_tensor_tensor(dst=o, data=o, op0=nl.multiply, operand0=al, op1=nl.add, operand1=po)
            nisa.tensor_copy(dst=m, src=mn, engine=nisa.engine.vector)
        rl = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rl, data=l)
        nisa.tensor_scalar(dst=o, data=o, op0=nl.multiply, operand0=rl, engine=nisa.engine.vector)
        nisa.dma_copy(dst=out[qi * P:(qi + 1) * P, :], src=o)
    return out
```

[kernels/models.py の attention の後半](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L136-L155) から引用した。$\alpha$ を ScalarE で計算し指数の和を更新する。次の $pV$ はキーの方向に縮約するので、partition がキーになるよう `p` を 128 列ずつ 4 回 TensorE で転置して `pT` を作り、PSUM の結果を VectorE で SBUF に写す。4 つの小片について `pT` を stationary、バリューの小片を moving にした行列積を `po` に積み上げる。最初だけ上書きし残りを足す `accumulate=t > 0` は、第 34 章 で見た指定である。終わったら `l` の逆数を `o` に掛け $o / \ell$ を作る。この割り算はクエリのブロックごとに最後の 1 回だけで、キーのブロックごとには行わない。

工夫が 3 つ見える。割り算を最後まで遅らせ 1 回だけ逆数を掛けること、4 つの演算を ScalarE の 1 命令にまとめ VectorE の負担を増やさないこと、転置する `p` を bf16 にして SBUF に写す量を半分にすることである。

![models.attention の 1 ステップの命令を依存の順に縦に並べた図。TensorE の QK から VectorE の最大値、ScalarE の exp、TensorE の transpose と pv、VectorE の出力の更新までが 1 本につながり、キーとバリューを読む DMA は鎖の外から矢印で合流する](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/flash-chain-ja.png)
*図 48-1: models.attention の 1 ステップ、命令を依存の順に並べる*

図のとおり、1 ステップの主な計算は前の命令を使う長い鎖で、鎖の上は重ねられず時間はほぼ足し算になる。2 回目の transpose は 1 回目のコピーを使わないので TensorE と VectorE は同時に動けるし、キーとバリューを読む DMA も計算を待たないので鎖の外で重なる余地がある。`m` の更新は出力の更新の後に置かれ、次のステップの最大値の計算はその後になる。

# ワークショップ: エンジンごとの見積もりと実測を比べる

:::message alert
**目標**: TensorE・ScalarE・DMA の時間を別のケースから見積もり、足した値を 1 ステップの実測と比べ、一致から言えることと言えないことを区別する。
:::

:::message
**問い**: 命令 1 つの時間を知るには、どんなカーネルを測ればよいだろうか。起動の固定費の扱いも考えよう。1 ステップの TensorE は 512 列の行列積 1 回と 128 列の transpose・行列積を 4 回ずつで 1536 列、ScalarE は 512 列の指数関数 1 回、DMA はキーの 128 KiB が 1 命令、バリューの 32 KiB が 4 命令として見積もり、実測と比べよう。
:::

:::details 答えの一例
同じ大きさの命令を繰り返すカーネルを測り、固定費を引いて繰り返し数で割れば命令 1 つの時間になる。TensorE は列数に比例すると仮定して 1536 列に引き伸ばし、ScalarE と DMA はそのまま足す。見積もりと実測を比べれば、比が 1 に近いかどうかが分かる。VectorE の命令と小さな指数関数は数えない粗いモデルで、命令は重ならず進むと仮定する。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドは 6 つのケースを実行し JSON を `/tmp/nkiw-17d.jsonl` に書き、次の行で固定費として `copy_f512` を測り `/tmp/nkiw-launch.jsonl` に書く。2 つ目のコマンドで見積もりと実測を比べる。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_rate_bf16 act_seq_exp stream_p128_c256_contiguous stream_p128_c64_contiguous attention_s512 attention_s2048 2>/dev/null" | tee /tmp/nkiw-17d.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
startup = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
REPS = {"matmul_rate_bf16": 1024, "act_seq_exp": 256, "stream_p128_c256_contiguous": 128, "stream_p128_c64_contiguous": 512}
rows = {}
for line in open("/tmp/nkiw-17d.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r

per_matmul512 = (rows["matmul_rate_bf16"]["device_us_mean"] - startup) / REPS["matmul_rate_bf16"]
per_exp = (rows["act_seq_exp"]["device_us_mean"] - startup) / REPS["act_seq_exp"]
per_dma_key = (rows["stream_p128_c256_contiguous"]["device_us_mean"] - startup) / REPS["stream_p128_c256_contiguous"]
per_dma_value = (rows["stream_p128_c64_contiguous"]["device_us_mean"] - startup) / REPS["stream_p128_c64_contiguous"]

tensore = per_matmul512 * (1536 / 512)
scalare = per_exp
dma = 1 * per_dma_key + 4 * per_dma_value
estimate = tensore + scalare + dma
print(f"per 512-col matmul = {per_matmul512:.3f} us, per exp = {scalare:.3f} us, per 128KiB DMA = {per_dma_key:.3f} us, per 32KiB DMA = {per_dma_value:.3f} us")
print(f"TensorE(1536 cols) = {tensore:.2f} us, ScalarE(1 exp) = {scalare:.2f} us, DMA(1 key + 4 value) = {dma:.2f} us, estimate total = {estimate:.2f} us")

steps = {"attention_s512": 4, "attention_s2048": 64}
print(f"{'case':18} {'correct':>7} {'steps':>6} {'measured[us]':>13} {'per_step[us]':>13} {'per_step/estimate':>18}")
for case, n in steps.items():
    r = rows[case]
    t = r["device_us_mean"]
    per = (t - startup) / n
    print(f"{case:18} {str(r['correct']):>7} {n:6d} {t:13.1f} {per:13.2f} {per / estimate:18.2f}")
EOF
```
:::

結果の一例を示す。`correct` は結果が正解と一致したか、`steps` は組の数、`measured` は固定費を含む全体の時間である。1、2 行目が見積もりの内訳、その下の表で `per_step` は固定費を引いて `steps` で割った実測、最後の列が見積もりの合計との比である。

```text
per 512-col matmul = 0.219 us, per exp = 0.330 us, per 128KiB DMA = 0.567 us, per 32KiB DMA = 0.487 us
TensorE(1536 cols) = 0.66 us, ScalarE(1 exp) = 0.33 us, DMA(1 key + 4 value) = 2.52 us, estimate total = 3.50 us
case               correct  steps  measured[us]  per_step[us]  per_step/estimate
attention_s512        True      4          29.6          3.81               1.09
attention_s2048       True     64         233.2          3.42               0.98
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

見積もりの合計で最も大きいのは［ア］で、約［イ］割を占める。128 KiB の DMA は 32 KiB の DMA の 4 倍の量を運ぶが時間は約［ウ］倍にしかならない。時間が量に比例するなら、32 KiB の命令は約［エ］µs で終わるはずである。実測と見積もりの比が 1 に近いのは、$S = 512$ と $S = 2048$ のうち［オ］である。
:::

:::details 答えと解説
［ア］は DMA、［イ］は 7、［ウ］は 1.16、［エ］は 0.14、［オ］は $S = 2048$ である。

DMA の見積もりは 2.52 µs で合計 3.50 µs の約 7 割である。128 KiB の命令は 32 KiB の命令の 4 倍の量を運ぶが時間は 0.567 µs と 0.487 µs で約 1.16 倍しか違わず、DMA の時間は量よりも命令の数でほぼ決まる。バリューを 4 命令に分けたために約 1.95 µs かかる見積もりになるのはこのためで、これは単独で並べた時間であり、計算が DMA を実際に何 µs 待ったかはこの表では分からない。

$S = 2048$ の比 0.98 は 1 に近く、足すモデルで大きさが合うことを示す。$S = 512$ の比 1.09 が大きいのは、最後の逆数や出力の書き戻しなどクエリのブロックごとの仕事が、$S = 512$ では毎ステップ乗るが $S = 2048$ では 4 ステップに分け合うからだと考えられる。言えるのは大きさが合うところまでで、数えていない命令の分と DMA の重なりが打ち消し合っている可能性は残る。
:::

# 結果の考察

この章の本質は、カーネルの時間が計算量や転送量だけで決まらないことである。命令の分け方や依存関係も時間を左右する。小さな DMA は運ぶ量を減らしても時間があまり減らず、細かく分けて運ぶほど不利になる。主な命令を足すだけの粗いモデルでも大きさは言い当てられるが、内訳まで正しいとは限らず、数えていない命令の分と DMA が重なって隠れた分が打ち消し合っている可能性がある。内訳はプロファイラで確かめる。

縮める案は、バリューの読み込みを少ない命令にまとめること、キーとバリューをコアの中のメモリに残して使い回すこと、独立な別のクエリのブロックを交互に進めることの 3 つが考えられるが、どれも測っておらず予想にとどまる。

次の章では MoE の expert という別のカーネルを読み、同じ見方が使えることを確かめる。
