---
title: "転送の側で低精度が効く量と、trn2 に無い MX 形式"
---

# はじめに

前の章では、TensorE の演算性能の側を測った。入力を FP8 にしただけでは速くならず、double_row という専用の仕組みを使ったときだけ 2 倍になった。この章では、もう 1 つの側、HBM から運ぶバイト数の側を測る。型を小さくすればバイト数は確実に減るが、1 回の DMA が小さくなると、時間はバイト数の比ほどには縮まない。これを、FP32、BF16、FP8 で同じ要素数を読むだけのカーネルで確かめる。

あわせて、trn2 には無い仕組みも 2 つ位置づける。1 つは、32 要素のまとまりでスケールを共有する MX 形式で、次の世代の Trainium3 から入る。もう 1 つは FP4 の行列積で、trn2 は持たない。測った数字と公開文書の両方で、trn2 でできることとできないことの境を引く。

# MX 形式の行列積を持つコアと持たないコア

trn2 の NeuronCore-v3 は、MX 形式の行列積を持たない。MX 形式の行列積の `nc_matmul_mx` と、MX 形式への量子化の `quantize_mx` は、公開文書で NeuronCore-v4 以降の命令とされており、NeuronCore-v4 は Trainium3 のコアである。

NeuronCore-v4 の TensorE は、[MXFP8 と MXFP4 のどちらでも 315 TFLOPS](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium3_arch.html) で、BF16 の 4 倍の演算性能で動く。MX 形式では、32 要素のまとまりが 8 ビットのスケールを共有する。スケールのぶんの追加は 32 要素に 8 ビットで、1 要素あたり $8 \div 32 = 0.25$ ビットにとどまる。1 要素あたりの合計は、MXFP8 が $8 + 0.25 = 8.25$ ビット、MXFP4 が $4 + 0.25 = 4.25$ ビットになる。NeuronCore-v4 では、TensorE の配列の 1 つのマスが 4 組の MX の積を処理するので、$128 \times 128$ の配列が、プログラムからは $512 \times 128$ の配列に見える。この仕組みは、前の章で見た double_row のモードに近い。ただしデータの並べ方の要件は別で、[MXFP の行列積の並べ方](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/mxfp-matmul.html)に従う。

ここで大事なのは、公開の値では Trainium3 でも MXFP4 と MXFP8 の演算性能の上限が同じという点である。MXFP4 にすると重みのバイト数は MXFP8 の約半分になるが、TensorE の演算性能の上限は MXFP8 と変わらない。MXFP4 が効くのは、重みの読み込みで時間が決まる memory-bound のカーネルと、重みを HBM に載せる容量の側である。

# MX 形式を持たないコアに MXFP4 のモデルを載せると何が起きるか

MXFP4 で配られた gpt-oss を trn2 の vLLM Neuron で動かすと、MXFP4 だった重みは BF16 になり、その重みを読むバイト数は MXFP4 のままの場合の約 3.8 倍になる。

vLLM Neuron では、[MXFP4 は Trainium3 の gpt-oss だけに対応する](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/docs/guides/features-guide.html)。Trainium2 では worker が `mxfp4` の指定を拒み、gpt-oss は BF16 に戻して動く。1 要素 4.25 ビットの重みが 16 ビットになるので、$16 \div 4.25 \approx 3.8$ より、HBM に載せる重みも、decode で 1 トークンごとに読む重みも、MXFP4 のままの場合の約 3.8 倍のバイト数になる。第 43 章 と第 46 章で見たとおり、decode の FFN は重みの読み込みで時間が決まる。重みの読み込みだけで時間が決まると仮定すると、1 トークンの時間の比は約 3.8 倍が上限になる。この章の後半の測定のとおり、1 回の DMA が小さいときは、時間の比はバイト数の比より小さくなる。

# GPU と比べるときの公平な見方

FP4 の行列積を持つ GPU と trn2 は、それぞれのチップの中で型を小さくしたときに演算性能が何倍になるかで比べる。比べるのは公開の仕様の値、つまり roofline の演算の上限である。

| 項目 | Trainium2 1 チップ | Blackwell B200 1 個 |
|---|---|---|
| BF16 の dense の演算性能 | 667 TFLOPS | 2,250 TFLOPS |
| FP8 の dense の演算性能 | 1,299 TFLOPS、double_row のカーネルが要る | 4,500 TFLOPS |
| FP4 の dense の演算性能 | FP4 の行列積を持たず、FP8 の double_row の値までを使う | 9,000 TFLOPS |
| FP4 の行列積 | 持たない。vLLM Neuron の gpt-oss は BF16 に戻る | 持つ |

Trainium2 の値は [Trainium2 の仕様](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/platforms/arch/neuron-hardware/trainium2.html)、B200 の値は [HGX の仕様](https://www.nvidia.com/en-us/data-center/hgx/)の 8 個分を 8 で割った値である。NVIDIA の公開の仕様では FP8 と BF16 は sparse の値が示され、dense はその半分と注記されているので、ここでは半分にした値を書いた。1 PFLOPS は 1,000 TFLOPS なので、8 個分の FP4 72 PFLOPS、FP8 36 PFLOPS、BF16 18 PFLOPS を 8 で割ると、表の値になる。表の値はどれも仕様の上限で、カーネルが届いた値ではない。チップ 1 個の絶対値はチップの大きさと値段が違うので、そのまま比べる意味は薄い。

FP4 の行列積を持つ GPU は、compute-bound の prefill や大きなバッチの演算では FP4 にすると演算性能の上限が FP8 の 2 倍になり、memory-bound の decode では重みのバイト数が FP8 の半分になる。trn2 で型を小さくして得られるのは FP8 までで、演算の側は double_row のカーネルで上限が BF16 の約 2 倍、メモリの側は FP8 の checkpoint で BF16 の半分のバイト数になる。FP4 で配られたモデルを FP4 のまま動かすことが目的なら、MX 形式の行列積を持つ Trainium3 か、FP4 の行列積を持つ GPU を選ぶことになる。

# ワークショップ: 同じ要素数を型だけ変えて読む

:::message alert
**目標**: 同じ要素数の配列を FP32、BF16、FP8 で読むとき、起動の時間を除いた時間の比が、バイト数の比までは縮まないことを実機で確かめる。
:::

:::message
**問い**: 同じ要素数を 3 つの型で読むカーネル [`stream_dtype`](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L62-L74) がある。何を実行して何を比べれば、目標を確かめられるだろうか。
:::

:::details 答えの一例
`stream_dtype_fp32`、`stream_dtype_bf16`、`stream_dtype_fp8` を実行し、`device_us_mean` から 1 回の起動の約 16 µs を引いた時間を、FP32 を基準にした比で比べる。バイト数の比は FP32 を 1 とすると BF16 が 0.5、FP8 が 0.25 である。

```python
    n, _, F = a.shape
    ring = nl.ndarray((P, 8, F), dtype=a.dtype, buffer=nl.sbuf)
    c = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    acc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    for i in range(n):
        nisa.dma_copy(dst=ring[:, i % 8, :], src=a[i], dge_mode=nisa.dge_mode.hwdge,
                      engine=nisa.engine.sync if i % 2 == 0 else nisa.engine.scalar)
        nisa.tensor_copy(dst=c, src=ring[:, i % 8, 0:1], engine=nisa.engine.vector)
        nisa.tensor_tensor(dst=acc, data1=acc, data2=c, op=nl.add, engine=nisa.engine.vector)
```

入力は $[64, 128, 1024]$ で、1 回の DMA が $128 \times 1024$ 要素のタイルを 1 枚運ぶ。要素数を揃えたまま型だけ変えるので、全体のバイト数と 1 回の DMA のバイト数は型の比のとおりに小さくなる。各タイルの先頭の列だけを足し合わせるので、VectorE の仕事は 3 つの型で同じである。型による時間の差は読み込みの側だけから出る。測る前の予想は、時間の比もバイト数の比どおりに 0.5 と 0.25 になる、というものである。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch20b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch20b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r stream_dtype_fp32 stream_dtype_bf16 stream_dtype_fp8 2>/dev/null" | tee /tmp/nkiw-ch20b.jsonl
```

```bash
python3 - <<'EOF'
import json
LAUNCH = 16.0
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

コマンドの結果の一例を示す。`dma` が 1 回の DMA のバイト数、`t-launch` が測定値から起動の約 16 µs を引いた時間、`GB/s` がその時間から出した帯域、`byte_ratio` が FP32 を基準にしたバイト数の比、`time_ratio` が同じく時間の比である。

```text
case                   correct bytes[MiB] dma[KiB]  measured[us]  t-launch[us]   GB/s byte_ratio time_ratio
stream_dtype_fp32         True         32      512         103.1          87.1    385       1.00       1.00
stream_dtype_bf16         True         16      256          64.5          48.5    346       0.50       0.56
stream_dtype_fp8          True          8      128          53.4          37.4    224       0.25       0.43
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

BF16 のバイト数の比は 0.5 で、時間の比は約［ア］だった。FP8 のバイト数の比は 0.25 で、時間の比は約［イ］だった。バイト数の比から時間の比が離れているのは［ウ］のケースで、その理由は 1 回の DMA のバイト数が［エ］KiB まで小さくなったことである。
:::

:::details 答えと解説
［ア］は 0.56、［イ］は 0.43、［ウ］は FP8、［エ］は 128 である。

BF16 の時間の比 0.56 はバイト数の比の 0.5 に近いが、FP8 の時間の比 0.43 はバイト数の比の 0.25 から大きく離れている。trn2 の実際の選択肢である BF16 から FP8 への切り替えで見ると、BF16 に対する FP8 の時間の比は $37.4 \div 48.5 \approx 0.77$ で、バイト数の比の 0.5 にも届いていない。要素数を揃えたまま型を小さくすると、1 回の DMA が運ぶバイト数も小さくなる。FP32 のタイルは 512 KiB だが、FP8 のタイルは 128 KiB しかない。命令の数は 3 つの型で同じ 64 回なので、DMA と VectorE の命令ごとの固定の費用は型を小さくしても減らない。FP32 のケースの帯域が 512 KiB でほぼ頭打ちになることから、FP8 の重みを読むカーネルでは、1 回の DMA で運ぶ要素数を増やして、1 回あたりのバイト数を 512 KiB 以上に保つ並べ方が有効と考えられる。FP8 は 1 要素が 1 バイトなので、1 回の DMA に $512 \times 1024 = 524{,}288$ 要素以上を載せることになる。
:::

# 結果の考察

この章の本質は、型を小さくすることが転送のバイト数には確実に効くが、その効果がそのまま時間の短縮に移るとは限らないということである。1 回のメモリとのやり取りが運ぶバイト数が小さくなるほど、やり取りそのものにかかる決まった費用の割合が増え、バイト数が縮んだ比率ほどには時間が縮まない。また、型を小さくしたときに演算が速くなるかどうかは、前の章と同じく、演算器がその型を専用の仕組みで受け止めるかで決まる。trn2 の演算器が受け止められるのは 8 ビットの型までで、32 要素ごとにスケールをまとめて持つ、さらに細かい型の行列積は次の世代のハードウェアからになる。次の章では、1 個のコアの中の話から離れて、複数のコアに仕事を分けたとき、時間がどれだけ縮むかを測る。
