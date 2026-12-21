---
title: "MoE の expert を NKI カーネルとして書く"
---

# はじめに

第 45 章 で、expert の時間の下限が重みのバイト数だけで決まり、SwiGLU の下限が ReLU² の 1.5 倍になることを見た。この章では、up の射影に続く活性化の分岐、transpose、down の射影を NKI のコードで書き、実際に測った時間がこの下限からどれだけ離れているかを確かめる。

# 1 つの PSUM のバンクに縮約を積む

up の射影の結果は $[T, I]$ の形になり、PSUM の 1 バンクに FP32 で入る 512 列ずつに切って作る。TensorE はバンクの中で部分和を足し込み続けられる。

```python
def _project(s, w, c, accumulate_into):
    """accumulate_into[T, 512] = sum_k s[:, k, :].T @ w[k*128:(k+1)*128, c*512:(c+1)*512]."""
    KB = s.shape[1]
    for k in range(KB):
        m = nl.ndarray((P, CW), dtype=w.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=m, src=w[k * P:(k + 1) * P, c * CW:(c + 1) * CW])
        nisa.nc_matmul(dst=accumulate_into, stationary=s[:, k, :], moving=m, accumulate=k > 0)
```

[512 列ぶんの射影](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L17-L23) は、縮約する 4096 行を 128 行ずつに分けて 32 回の行列積を重ねる。$k$ 回目のループは、重みの 128 行 × 512 列を 1 回の DMA で SBUF の `m` に読み、`nc_matmul` で `s[:, k, :]` を stationary、`m` を moving として掛けて $[T, 512]$ を PSUM に足す。`accumulate=k > 0` は 第 32 章 で見た、最初だけ上書きして残りを足す指定である。32 回が終わると、PSUM には $c$ 番目の 512 列が FP32 で残る。重みを読む DMA はこの関数の中にしかなく、1 回は $128 \times 512 \times 2$ バイト $= 128$ KiB である。ReLU² の up は 4 つの 512 列のそれぞれで 32 回、合わせて 128 回の DMA になる。

# 活性化の分岐が ReLU² と SwiGLU を分ける

2 つの expert の違いは、PSUM の結果を活性化の結果 $h$ を置く SBUF の `hb` に変える数行に集まっている。

```python
    for c in range(I // CW):
        pu = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
        _project(s, w_up, c, pu)
        if act == "relu2":
            r = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=r, op=nl.relu, data=pu)
            nisa.tensor_tensor(dst=hb[:, c * CW:(c + 1) * CW], data1=r, data2=r, op=nl.multiply, engine=nisa.engine.vector)
        else:
            pg = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
            _project(s, w_gate, c, pg)
            g = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=g, op=nl.silu, data=pg)
            nisa.tensor_tensor(dst=hb[:, c * CW:(c + 1) * CW], data1=g, data2=pu, op=nl.multiply, engine=nisa.engine.vector)
```

[活性化の分岐](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L40-L52) の ReLU² 側は、ScalarE の `activation` が PSUM の `pu` を直接読んで ReLU を当て、VectorE の `tensor_tensor` が同じ値どうしを掛けて 2 乗にする。2 乗の結果は BF16 の `hb` に書かれるので、FP32 から BF16 への変換もこの 1 命令で済む。PSUM から HBM へ戻さずに活性化を当てるところは、第 23 章 で見た形である。SwiGLU 側は `_project` をもう 1 回呼んで gate の 512 列を別の PSUM のバンク `pg` に作り、ScalarE が `pg` に SiLU を当て、VectorE が SiLU の結果と PSUM に残る up の結果 `pu` を掛ける。違いは、gate を読む DMA と行列積が 32 回ずつ増えることと、積の相手が `pu` になることの 2 点である。SwiGLU は `pu` と `pg` を同時に PSUM に置くので、up のステップで使う PSUM のバンクは ReLU² の 2 倍になる。

# transpose して down の縮約を partition に移す

down の射影の縮約する次元は中間の幅 $I$ である。ところが `hb` はトークンの数 $T$ を先に置いた $[T, I]$ で、partition に並んでいるのはトークンであり、$I$ は free の向きに並んでいる。そこで TensorE の transpose で $h^\top = [I, T]$ に直し、$I$ を partition の向きに移してから down の行列積に渡す。

```python
    hT = nl.ndarray((P, I // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(I // P):
        pt = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=pt, data=hb[:, j * P:(j + 1) * P], engine=nisa.engine.tensor)
        nisa.tensor_copy(dst=hT[:, j, :], src=pt, engine=nisa.engine.vector)
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    for c in range(H // CW):
        pd = nl.ndarray((T, CW), dtype=nl.float32, buffer=nl.psum)
        _project(hT, w_down, c, pd)
        nisa.tensor_copy(dst=y[:, c * CW:(c + 1) * CW], src=pd, engine=nisa.engine.vector)
```

[transpose と down の射影](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/models.py#L53-L62) は、$I = 2048$ を 128 列ずつ 16 回 transpose する。結果はいったん PSUM の `pt` に出るので VectorE で SBUF の `hT` に移す。down の射影は、隠れ層の幅 $H = 4096$ を 8 つの 512 列に切り、それぞれで 16 回の行列積を PSUM に積み、512 列ができるたびに SBUF の `y` に写す。down の DMA 回数は $8 \times 16 = 128$ 回で ReLU² と SwiGLU で同じである。重みを読む DMA をカーネル全体で数えると、ReLU² は up の 128 回と down の 128 回で 256 回、SwiGLU は gate の 128 回が足されて 384 回になる。どれも 128 KiB の DMA である。

# ワークショップ: T = 1 と T = 128 で測る

:::message alert
**目標**: ReLU² と SwiGLU のどちらも、測った時間が重みのバイト数で決まる下限の約 3 倍あることを実機で確かめる。
:::

:::message
**問い**: 第 45 章 で計算した下限と、4 つのケースの測った時間を比べるには、何を用意すればよいだろうか。
:::

:::details 答えの一例
`expert_relu2_t1`、`expert_relu2_t128`、`expert_swiglu_t1`、`expert_swiglu_t128` の測った時間を、それぞれ重みのバイト数で決まる下限で割れば、$T$ や活性化の違いによらず同じくらいの比になるかどうかが分かる。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。1 つ目のコマンドで 4 つのケースを実行し、結果の JSON を `/tmp/nkiw-18b.jsonl` に書く。2 つ目のコマンドで、その JSON から下限を計算し、実測と並べて表にする。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-18b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-18b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r expert_relu2_t1 expert_relu2_t128 expert_swiglu_t1 expert_swiglu_t128 2>/dev/null" | tee /tmp/nkiw-18b.jsonl
```

```bash
python3 - <<'EOF'
import json
H, I, BW = 4096, 2048, 407e9
mats = {"expert_relu2": 2, "expert_swiglu": 3}
print(f"H = {H}, I = {I}, BW = {BW / 1e9:.0f} GB/s")
print(f"{'case':20} {'correct':>7} {'mats':>5} {'bytes[MiB]':>11} {'bound[us]':>10} {'measured[us]':>13} {'measured/bound':>15}")
for line in open("/tmp/nkiw-18b.jsonl"):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    act = r["case"].rsplit("_", 1)[0]
    m = mats[act]
    b = m * H * I * 2
    bound = b / BW * 1e6
    t = r["device_us_mean"]
    print(f"{r['case']:20} {str(r['correct']):>7} {m:5d} {b / 2**20:11.1f} {bound:10.1f} {t:13.1f} {t / bound:15.2f}")
EOF
```
:::

コマンドの結果の一例を示す。1 行目は固定した値で、その下が 1 ケース 1 行の表である。`correct` が `True` なのは、デバイスの結果が NumPy の答えと相対誤差 $3 \times 10^{-2}$ の範囲で一致したことを表す。`mats` が読む重みの枚数、`bytes[MiB]` がそのバイト数、`bound` が帯域 407 GB/s で割った下限、`measured` がデバイスの時計で 20 回測った平均、最後の列が実測が下限の何倍かを表す。

```text
H = 4096, I = 2048, BW = 407 GB/s
case                 correct  mats  bytes[MiB]  bound[us]  measured[us]  measured/bound
expert_relu2_t1         True     2        32.0       82.4         239.6            2.91
expert_relu2_t128       True     2        32.0       82.4         244.4            2.96
expert_swiglu_t1        True     3        48.0      123.7         339.2            2.74
expert_swiglu_t128      True     3        48.0      123.7         344.4            2.78
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

$T = 1$ と $T = 128$ を比べると、`measured/bound` の差は［ア］。ReLU² と SwiGLU を比べると、`measured/bound` は［イ］のほうが小さい。4 つのケースとも `measured/bound` はおよそ［ウ］から［エ］の範囲に収まっている。
:::

:::details 答えと解説
［ア］は小さい、つまり $T$ を変えても比はほとんど動かない、［イ］は SwiGLU、［ウ］は 2.7、［エ］は 3.0 である。

$T$ による差が小さいのは、$T$ を変えても DMA と行列積の命令の数が変わらないからである。SwiGLU の比が ReLU² よりわずかに小さいことの中身は 第 47 章 で分ける。どちらの活性化でも比が 2.7〜3.0 に収まっていることから、重みのバイト数だけでは説明がつかない共通の差があると分かる。
:::

# 結果の考察

この章の本質は、NKI で書いた expert のカーネルで、実測の時間が重みのバイト数だけから出した下限から離れていることである。第 2 章 で見た単純な行列積と比べても、この下限からの離れ方は遠い。ReLU² でも SwiGLU でも同じように下限から離れるので、原因は活性化の式の選び方そのものではなく、ほかにあると考えられる。

次の章では、重みを読む DMA の出し方とトークンの数による違いを数字で分け、この差の中身を見ていく。
