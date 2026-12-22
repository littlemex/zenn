---
title: "64 個の論理コアを同時に動かす"
---

# はじめに

第 57 章 では、1 個の論理コアの中の 2 個の物理コアに仕事を分けると時間が縮むことを確かめた。trn2.48xlarge には、この論理コアが 64 個ある。1 個を速くする話と、64 個を同時に動かしたときにそれぞれがどれだけ遅くなるかという話は、別の問いである。たとえば、休憩室のコンロを 1 つ使うときと、台所の 64 個のコンロを全員が同時に使うときとでは、火の強さが同じでも、ガスの元栓の流量の取り合いで話が変わりうる。

この章では、trn2.48xlarge の 64 個の論理コアすべてで同じカーネルを同時に動かし、1 回あたりの時間が 1 コアだけのときの何倍になるかを測る。測った比が、次の章で見るコアのあいだの集団通信を考える出発点になる。

# 64 個の論理コアを同時に動かす仕組み

コンパイルしたカーネルのファイルである NEFF を、同じものを複数の論理コアに載せる。ホストのスレッドを 1 コアに 1 本ずつ立てて、一斉に繰り返し実行させる。そのための `cores` というサブコマンドを `workshop.py` に用意した。

```python
    nrtpy.configure(visible_cores=list(range(64)), logical_nc_config=2)
    neff = os.path.join(workdir, name, "kernel.neff")
    for text in sets:
        cs = _core_set(text)
        ms = [NrtpyModel.load_from_neff(neff, core_id=c) for c in cs]
        io = [({k: NrtpyTensor.from_numpy(_zeros(v), core_id=c) for k, v in m.input_tensors_info.items()},
               {k: NrtpyTensor.from_numpy(_zeros(v), core_id=c) for k, v in m.output_tensors_info.items()})
              for m, c in zip(ms, cs)]
        for m, (i, o) in zip(ms, io):
            for _ in range(3):
                m(i, o)
        bar, res = threading.Barrier(len(ms)), [0.0] * len(ms)

        def one(j):
            bar.wait()
            t = time.perf_counter()
            for _ in range(iters):
                ms[j](*io[j])
            res[j] = (time.perf_counter() - t) / iters * 1e3
```

[同時に動かすサブコマンド](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L288-L306)は、まず nrtpy に 64 個の論理コアを見せる。動かす論理コアの組は `0-63:4` のような文字列で指定し、[組を読む関数](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L269-L274)が番号の一覧に直す。論理コアの番号は 4 個ずつが 1 チップなので、`0-63:4` は 16 チップに 1 個ずつ、`0-3` は 1 チップの 4 個全部になる。

一覧の論理コアのそれぞれに NEFF を載せ、ゼロで埋めた入力と出力を、そのコアを指定して作り、ウォームアップとして 3 回ずつ実行する。そのあと、全部のスレッドがそろうまで待たせて一斉に進める `threading.Barrier` で開始をそろえる。各スレッドは自分のコアで同じ回数だけ実行し、ホストの時計で 1 回あたりの時間を出す。時間にはホストから起動する費用も入るので、絶対値ではなく、1 コアのときとの比で読む。

この比を、HBM から 1 GiB を読むカーネルと、行列積を続けるカーネルで測った。`stream_1g` は 1 GiB を `program_id` で分けて読み、`matmul_rate_bf16_long` は同じ行列積を 16,384 回繰り返す。それぞれを、grid を付けない 2 つの program と、`grid=1` の 1 つの program でビルドした。[測るケース](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L135-L141)は、どちらも 1 回の実行が 1 ms より長くなるように作ってある。1 回の実行が短いカーネルでは、64 本のホストのスレッドの起動が順番に並ぶ待ち時間が、1 回あたりの時間を決めてしまう。実行を長くしたのは、この順番待ちが時間を決めないようにするためである。

# ワークショップ: 1 個から 64 個の論理コアを同時に動かす

:::message
このワークショップは trn2.48xlarge が要る。付録の最初の `export INSTANCE_TYPE=trn2.48xlarge` で作ったクラスタで流す。ほかの章は trn2.3xlarge のクラスタのままでよい。
:::

:::message alert
**目標**: 64 個の論理コアを同時に動かしたとき、1 回あたりの時間が 1 コアだけのときの何倍に延びるかを実機で確かめる。
:::

:::message
**問い**: `cores` サブコマンドで、1、2、4、16、64 個の論理コアを同時に動かし、`stream_1g` と `matmul_rate_bf16_long` を program 2 つと program 1 つの両方の build で測れる。何を比べれば、同時実行で時間が延びるかを確かめられるだろうか。
:::

:::details 答えの一例
コアの数ごとに、いちばん遅かったコアの時間を、同じケースの 1 コアのときの時間で割った比を出す。TensorE も SBUF も PSUM もコアごとに別々にあるので、測る前の予想は、HBM をあまり使わない行列積は比が 1 に近いまま、HBM を使う 1 GiB の読み込みはコアが増えるほど比が上がる、というものである。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。nccom-test と同じく、nrtpy が論理コアを使うので、ほかのジョブと同時に流さないでほしい。`stream_1g_grid1` と `matmul_rate_bf16_long_grid1` が `grid=1` の 1 つの program の build、`stream_1g` と `matmul_rate_bf16_long` が grid を付けない 2 つの program の build である。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-ch21b && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-ch21b:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0-63 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py cores /r stream_1g stream_1g_grid1 matmul_rate_bf16_long matmul_rate_bf16_long_grid1 --sets 1,2,4,0-63:4,0-63 --iters 100 2>/dev/null" | tee /tmp/nkiw-ch21b.jsonl
```

```bash
python3 - <<'EOF'
import json
rows = [json.loads(l) for l in open("/tmp/nkiw-ch21b.jsonl") if l.startswith("{")]
base = {r["case"]: r["slowest_ms"] for r in rows if r["n_cores"] == 1}
rows.sort(key=lambda r: (r["case"], r["n_cores"]))
print(f"{'case':28} {'n_cores':>7} {'slowest[ms]':>11} {'ratio_vs_1core':>14}")
for r in rows:
    print(f"{r['case']:28} {r['n_cores']:7d} {r['slowest_ms']:11.3f} {r['slowest_ms'] / base[r['case']]:14.4f}")
EOF
```
:::

コマンドの結果の一例を示す。`n_cores` が同時に動かした論理コアの数、`slowest` がその中でいちばん遅かったコアの 1 回あたりの時間、`ratio_vs_1core` が同じケースの 1 コアのときとの比である。

```text
case                         n_cores slowest[ms] ratio_vs_1core
matmul_rate_bf16_long              1      10.570         1.0000
matmul_rate_bf16_long              2      10.576         1.0006
matmul_rate_bf16_long              4      10.578         1.0008
matmul_rate_bf16_long             16      10.599         1.0027
matmul_rate_bf16_long             64      10.648         1.0074
matmul_rate_bf16_long_grid1        1      10.558         1.0000
matmul_rate_bf16_long_grid1        2      10.565         1.0007
matmul_rate_bf16_long_grid1        4      10.566         1.0008
matmul_rate_bf16_long_grid1       16      10.581         1.0022
matmul_rate_bf16_long_grid1       64      10.606         1.0045
stream_1g                          1       1.618         1.0000
stream_1g                          2       1.627         1.0056
stream_1g                          4       1.627         1.0056
stream_1g                         16       1.632         1.0087
stream_1g                         64       1.710         1.0569
stream_1g_grid1                    1       2.636         1.0000
stream_1g_grid1                    2       2.642         1.0023
stream_1g_grid1                    4       2.642         1.0023
stream_1g_grid1                   16       2.647         1.0042
stream_1g_grid1                   64       2.687         1.0193
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

64 コアで比が最も大きかったのは［ア］のケースで、約［イ］だった。行列積の 2 つは、64 コアでもどちらも約［ウ］以内にとどまった。16 コアまでは、どのケースも比が約［エ］以内に収まっている。
:::

:::details 答えと解説
［ア］は `stream_1g`、［イ］は 1.057、［ウ］は 1.01、［エ］は 1.01 である。

![1 個から 64 個の論理コアを同時に動かしたときの、1 回あたりの時間の 1 コアに対する比。どのカーネルも 16 コアまでは 1.01 以内で、64 コアでは program 2 つで 1 GiB を読むカーネルが 1.057、ほかは 1.02 以内に収まる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/cores-scaling-ja.png)
*図 58-1: 1 個から 64 個の論理コアを同時に動かしたときの時間の比*

このカーネルの時間を帯域に直す。ホストの時計の時間は起動の費用を含むので、ここからの帯域はどれも下限の見積もりである。論理コア 1 個だけのときは $1\,\text{GiB} / 1.618\,\text{ms} \approx 664$ GB/s である。1 チップの 4 個の論理コアが同時に動くと、1 チップで $4 \times 1\,\text{GiB} / 1.627\,\text{ms} \approx 2.64$ TB/s になり、公開されている 1 チップの HBM の 2.9 TB/s の約 91 % にあたる。64 コアのときは、最も遅かったコアの時間から数えて、1 チップあたり少なくとも $4 \times 1\,\text{GiB} / 1.710\,\text{ms} \approx 2.51$ TB/s である。

64 コアでの延びを 1 コアのときとの差で見ると、1 GiB の読み込みが program 2 つで $1.710 - 1.618 = 0.092$ ms、program 1 つで 0.051 ms、行列積が program 2 つで 0.078 ms、program 1 つで 0.048 ms で、HBM をほとんど使わない行列積も同じ程度に延びている。したがって、この延びが HBM の取り合いによるとは言えず、比が最も大きいのは 1 回の実行が最も短いためでもある。原因がデバイスの側かホストの側かは、ホストの時計で測ったこの値からは分けられない。なお `matmul_rate_bf16_long` は `program_id` で仕事を分けていないので、2 つの program でも 2 個の物理コアが同じ仕事をしており、ここから TFLOPS は出さない。
:::

# 結果の考察

この章の本質は、仕事がコアごとに独立していれば、コアの数を増やしても 1 コアあたりのスループットはほとんど落ちず、trn2.48xlarge が持つすべてのコアをほぼ独立した計算機として同時に使えるということである。この章で測ったカーネルは、どれも他のコアの結果を必要とせず、コアごとに閉じた仕事をしていた。実際のモデルでは、1 つの行列積を複数のコアに分けて計算したら、どこかで部分ごとの結果を足し合わせたり、コアごとに分けて持っている結果を集めたりする必要がある。この合わせる作業にかかる時間を計算と同時に進められない場合、全体の時間は、コアごとの計算の時間に、合わせる作業の時間を足したものになる。次の章では、コアのあいだで値を合わせるこの作業を、Neuron のツールに含まれる nccom-test で測る。
