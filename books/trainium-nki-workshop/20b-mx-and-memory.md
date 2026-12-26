---
title: "転送の側で低精度が効く量と、trn2 に無い MX 形式"
---

# はじめに

倉庫から荷物を 64 便のトラックで運ぶとする。荷物を小さく作り直して全体の量を 4 分の 1 にしても、便の数が 64 のままなら、1 便ごとの受付と積み下ろしの準備は 64 回必要である。では、運び終わるまでの時間も 4 分の 1 になるだろうか。

この章では、同じことを HBM からの読み込みで測る。荷物の量がバイト数、1 便が 1 回の DMA にあたる。前の章では FP8 で演算の側が速くなる条件を調べた。今度は運ぶ側で、同じ要素数を FP32、BF16、FP8 で読み、時間がバイト数のとおりに縮むかを予想してから確かめる。後半では、trn2 が行列積を持たない MX 形式と FP4 を取り上げ、trn2 でできることの範囲をはっきりさせる。

# ワークショップ: 同じ要素数を型だけ変えて読む

:::message alert
**目標**: 同じ要素数の配列を FP32、BF16、FP8 で読む時間を、バイト数の比から予想する。実機で測り、予想がどの型でどれだけ外れるかを確かめる。
:::

:::message
**問い**: 同じ要素数を 3 つの型で読むカーネル [`stream_dtype`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L62-L74) がある。何を実行して何を比べれば、目標を確かめられるだろうか。
:::

:::details 答えの一例
`stream_dtype_fp32`、`stream_dtype_bf16`、`stream_dtype_fp8` を実行し、`device_us_mean` から起動の固定費を引いた時間を、FP32 を基準にした比で比べる。入力は $[64, 128, 1024]$ で、1 回の DMA が $128 \times 1024$ 要素のタイルを 1 枚運ぶ。バイト数は型の比のとおりに小さくなり、命令の数は 3 つの型で同じ DMA 64 回、VectorE 128 回である。VectorE の仕事もほぼ同じだが、BF16 と FP8 は結果を FP32 に型変換してから足し込む。まず時間がバイト数だけで決まると仮定すると、時間の比は BF16 で 0.5、FP8 で 0.25 になる。実測がこれより大きければ、バイト数に比例しない時間が隠れていることになる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドの次の行は、起動の固定費として `copy_f512` を同じクラスタで測り、`/tmp/nkiw-launch.jsonl` に書く。表のスクリプトは、引く固定費をこのファイルから読む。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r stream_dtype_fp32 stream_dtype_bf16 stream_dtype_fp8 2>/dev/null" | tee /tmp/nkiw-ch20b.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
BYTES = {"stream_dtype_fp32": 32 * 2 ** 20, "stream_dtype_bf16": 16 * 2 ** 20, "stream_dtype_fp8": 8 * 2 ** 20}
DMA = {"stream_dtype_fp32": 512 * 2 ** 10, "stream_dtype_bf16": 256 * 2 ** 10, "stream_dtype_fp8": 128 * 2 ** 10}
base_bytes = BYTES["stream_dtype_fp32"]
rows = {}
for line in open("/tmp/nkiw-ch20b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    rows[r["case"]] = r
base_t_ex = rows["stream_dtype_fp32"]["device_us_mean"] - LAUNCH
print(f"{'case':22} {'correct':>7} {'bytes[MiB]':>10} {'dma[KiB]':>8} {'measured[us]':>13} {'t-launch[us]':>13} {'GB/s':>6} {'byte_ratio':>10} {'time_ratio':>10}")
for name, r in rows.items():
    b, dma, t = BYTES[name], DMA[name], r["device_us_mean"]
    t_ex = t - LAUNCH
    bw = b / (t_ex * 1e-6) / 1e9
    print(f"{name:22} {str(r['correct']):>7} {b / 2**20:10.0f} {dma / 2**10:8.0f} {t:13.1f} {t_ex:13.1f} {bw:6.0f} {b / base_bytes:10.2f} {t_ex / base_t_ex:10.2f}")
EOF
```
:::

コマンドの結果の一例を示す。`dma` が 1 回の DMA のバイト数、`t-launch` が測定値から測った起動の固定費を引いた時間、`GB/s` がその時間から出した帯域、`byte_ratio` が FP32 を基準にしたバイト数の比、`time_ratio` が同じく時間の比である。

```text
case                   correct bytes[MiB] dma[KiB]  measured[us]  t-launch[us]   GB/s byte_ratio time_ratio
stream_dtype_fp32         True         32      512         101.7          87.3    384       1.00       1.00
stream_dtype_bf16         True         16      256          63.6          49.2    341       0.50       0.56
stream_dtype_fp8          True          8      128          52.5          38.1    220       0.25       0.44
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

BF16 から FP8 に変えると、バイト数は 0.5 倍になるが、時間は約［ア］倍にしかならない。帯域は FP32 の 384 GB/s から FP8 の［イ］GB/s へ、約［ウ］倍に落ちた。3 つの型で変わらないのは DMA の［エ］で、変わるのは 1 回の DMA が運ぶ［オ］である。
:::

:::details 答えと解説
［ア］は $38.1 \div 49.2 \approx 0.77$、［イ］は 220、［ウ］は $220 \div 384 \approx 0.57$、［エ］は回数、［オ］はバイト数である。

BF16 の時間の比 0.56 はバイト数の比の 0.5 に近いが、FP8 の時間の比 0.44 はバイト数の比の 0.25 から離れている。FP32 と BF16 の 2 点から「固定費とバイト数に比例する項の和」の直線を引いて FP8 を予想すると約 30 µs だが、実測は 38.1 µs で約 8 µs 長く、測定のばらつきでは説明できない。DMA の回数はどの型でも 64 回で、1 回が運ぶ量は 512 KiB から 128 KiB に減る。1 回が小さくなるほど DMA を始めて終えるまでの待ちが目立つ、というのが有力な説明だが、型と DMA の大きさが同時に変わるこの実験だけでは断定できない。
:::

ワークショップでは、trn2 で行列積に使える最も小さい型である FP8 まで試した。では、4 ビットまで小さくするとどうなるだろうか。trn2 はその行列積を持たないので、ここからは公開の仕様を読んで考える。

# MX 形式の行列積を持つコアと持たないコア

trn2 の NeuronCore-v3 は MX 形式の行列積を持たない。`nc_matmul_mx` と `quantize_mx` は、公開文書で NeuronCore-v4 以降の命令とされており、NeuronCore-v4 は Trainium3 のコアである。

4 ビットの浮動小数点数は表せる値の種類が少なく、1 要素では大きい値も小さい値も表せない。そこで MX 形式は 32 要素ごとに共通の倍率であるスケールを 2 のべき乗で持つ。スケールが 8 なら要素の値 6 は $6 \times 8 = 48$ を表す。1 要素あたりの追加は $8 \div 32 = 0.25$ ビットで、合計は MXFP8 が 8.25 ビット、MXFP4 が 4.25 ビットになる。

NeuronCore-v4 の TensorE の演算性能の上限は、[MXFP8 と MXFP4 のどちらでも 1 コアあたり 315 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html) で、BF16 の 4 倍である。NeuronCore-v4 では TensorE の配列の 1 つのマスが 4 組の MX の積を処理し、$128 \times 128$ の配列がプログラムからは $512 \times 128$ の配列に見える。この仕組みは前の章で見た double_row のモードに近いが、データの並べ方の要件は別で、[MXFP の行列積の並べ方](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/mxfp-matmul.html)に従う。公開の値では MXFP4 と MXFP8 の演算性能の上限は同じで、MXFP4 にすると重みのバイト数は MXFP8 の約半分になるが、TensorE の演算性能の上限は変わらない。MXFP4 が効くのは、重みの読み込みで時間が決まる memory-bound のカーネルと、重みを HBM に載せる容量の側である。

# MX 形式を持たないコアに MXFP4 のモデルを載せると何が起きるか

gpt-oss で MXFP4 になっているのは MoE の expert の重みである。vLLM Neuron では、[MXFP4 は Trainium3 の gpt-oss だけに対応する](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/guides/features-guide.html)。Trainium2 では worker が `mxfp4` の指定を拒み、expert の重みは BF16 に戻して動く。1 要素 4.25 ビットが 16 ビットになるので、$16 \div 4.25 \approx 3.8$ より、expert の重みのバイト数は MXFP4 のままの場合の約 3.8 倍になる。元から MXFP4 でない重みは変わらないので、モデル全体の倍率は 3.8 より小さい。第 49 章 と第 52 章で見たとおり decode の FFN は重みの読み込みで時間が決まるので増加は時間にも響くが、同じ 3.8 倍になるとは限らない。理由はこの章のワークショップで見たとおりである。

# GPU と比べるときの公平な見方

チップの大きさが違うので、絶対値ではなく、同じチップの BF16 を 1 としたときの倍率で比べる。dense は、行列の 0 を飛ばさずにすべて計算するときの値である。

| 型 | Trainium2 1 チップ | BF16 比 | B200 1 個 | BF16 比 |
|---|---|---|---|---|
| BF16 | 667 TFLOPS | 1 | 2,250 TFLOPS | 1 |
| FP8 | 1,299 TFLOPS、double_row が要る | 約 1.9 | 4,500 TFLOPS | 2 |
| FP4 | 行列積を持たない | なし | 9,000 TFLOPS | 4 |

Trainium2 の値は [Trainium2 の仕様](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)、B200 の値は [HGX の仕様](https://www.nvidia.com/en-us/data-center/hgx/)の 8 個分を 8 で割った値である。NVIDIA の公開の仕様は FP8 と BF16 で sparse の値を示し dense はその半分と注記するので、ここでは半分にした。表の値はどれも仕様の上限で、カーネルが届いた値ではない。FP8 までの倍率はほぼ同じで、差が出るのは FP4 である。

trn2 で型を小さくして得られるのは FP8 までで、演算の側は double_row のカーネルで上限が BF16 の約 2 倍、メモリの側は FP8 の checkpoint で重みのバイト数が BF16 の半分になる。読む時間まで半分になるのは、1 回の DMA を十分に大きく保てたときである。FP4 で配られたモデルを FP4 のまま動かすなら、MX 形式を持つ Trainium3 か、FP4 の行列積を持つ GPU を選ぶことになる。

# 結果の考察

型を小さくすると、運ぶバイト数は必ず減る。しかし、時間が同じ割合で減るとは限らない。この章のカーネルでは、DMA の回数を変えずに 1 回の量だけを小さくしたので、型を小さくするほどメモリの帯域を使い切れなくなった。教訓は、型を変えたらタイルの大きさも見直す、ということである。要素が小さくなった分だけ 1 回の DMA に多くの要素を載せれば、バイト数の減りを時間の減りに近づけられると期待できる。低精度の効果は、型だけでなく運び方と組になって決まる。

低精度にはハードウェアが決める限界もある。trn2 が行列積に使える型は 8 ビットまでで、4 ビットの重みは大きな型に戻してから計算する。スケールを共有する MX 形式の行列積は、次の世代の Trainium3 から使える。これは細かさの問題ではなく、倍率をまとめて持つ仕組みを TensorE が受け止めるかどうかの問題で、第 55 章 で見た double_row と同じ形をしている。

ここまでは 1 個のコアの中で、演算と転送を速くしてきた。次の章では、仕事を複数のコアに分けたとき、時間がどれだけ縮むかを測る。
