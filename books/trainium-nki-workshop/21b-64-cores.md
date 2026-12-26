---
title: "64 個の論理コアを同時に動かす"
---

# はじめに

第 57 章 では、1 個の論理コアの中の 2 個の物理コアに仕事を分けると時間が縮むことを確かめた。trn2.48xlarge にはこの論理コアが 64 個ある。全部を同時に動かしても 1 個だけのときと変わらずに動けるだろうか。

台所が 16 個ある建物を考える。どの台所にもコンロが 4 口あり、ガス管は台所ごとに 1 本引かれている。別の台所がいくら火を使ってもこちらの火は弱くならず、取り合いが起こるのは同じ台所の 4 口の合計が管の流せる量を超えたときだけである。台所がチップ、コンロが論理コア、ガス管が HBM にあたる。

この章では、64 個すべてで同じカーネルを同時に動かし、1 回あたりの時間が 1 コアだけのときの何倍になるかを測る。測った比が、次の章で見る集団通信を考える出発点になる。

# 64 個の論理コアを同時に動かす仕組み

コンパイルしたカーネルのファイルである NEFF を 1 つ用意し、同じものを複数の論理コアに載せる。ホストのスレッドを 1 コアに 1 本ずつ立てて、一斉に繰り返し実行させる [`cores` サブコマンド](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L288-L306)を `workshop.py` に用意した。まず nrtpy に 64 個の論理コアを見せ、動かす論理コアの組を `0-63:4` のような文字列で指定する。論理コアの番号は 4 個ずつが 1 チップなので、`0-63:4` は 16 チップに 1 個ずつ、`0-3` は 1 チップの 4 個全部になる。HBM はチップごとに別々にあるので、混み具合を決めるのは全体のコア数でなく 1 チップあたりのコア数である。

| 組 | 論理コア数 | チップ数 | 1 チップあたり |
|---|---|---|---|
| `0-3` | 4 | 1 | 4 |
| `0-63:4` | 16 | 16 | 1 |
| `0-63` | 64 | 16 | 4 |

`0-3` と `0-63` は 1 チップあたりの数が同じなので、差が出れば HBM 以外の原因を疑える。

一覧の論理コアそれぞれに NEFF を載せ、ゼロ埋めの入出力をコア指定で作り、3 回ウォームアップする。そのあと `threading.Barrier` で全スレッドの開始をそろえ、各スレッドは自分のコアで同じ回数実行してホストの時計で 1 回あたりの時間を出す。時間は起動費用を含むので、絶対値でなく 1 コアのときとの比で読む。

この比を、HBM から 1 GiB を読む `stream_1g` と、同じ行列積を 16,384 回繰り返す `matmul_rate_bf16_long` で測った。それぞれを、grid を付けない 2 つの program と `grid=1` の 1 つの program でビルドした。`stream_1g` は読む範囲を program で半分ずつ分けるので program を増やすと時間が縮むが、`matmul_rate_bf16_long` は仕事を分けず 2 個の物理コアが同じ計算を全部行うので縮まない。比べるのは build どうしの時間でなく、同じ build でコアを増やしたときの比である。

[測るケース](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/workshop.py#L135-L141)は、どちらも 1 回の実行が 1 ms より長くなるように作ってある。起動 1 回には 第 57 章 で測った約 14.4 µs の固定費がかかり、64 本が完全に順番待ちすると一巡 $64 \times 14.4\,\mu\text{s} \approx 0.92$ ms になる。これより短い実行では順番待ちを測りかねないため、1 ms より長くした。

# ワークショップ: 1 個から 64 個の論理コアを同時に動かす

:::message
このワークショップは trn2.48xlarge が要る。付録 A の「trn2.48xlarge を使う章の前に」の手順で作業用の Pod をそのノードに立て直してから流す。ほかの章は trn2.3xlarge のクラスタのままでよい。
:::

:::message alert
**目標**: 64 個の論理コアを同時に動かしたとき、1 回あたりの時間が 1 コアのときの何倍に延びるかを実機で確かめる。
:::

:::message
**問い**: `cores` サブコマンドで、1、2、4、16、64 個の論理コアを同時に動かし、`stream_1g` と `matmul_rate_bf16_long` を program 2 つと 1 つの両方の build で測れる。何を比べれば、同時実行で時間が延びるかを確かめられるだろうか。
:::

:::details 答えの一例
コアごとに、いちばん遅かったコアの時間を 1 コアのときの時間で割った比を出す。いちばん遅いコアで見るのは、分担した仕事は全員が終わるまで完成しないからである。

比は測る前に見積もれる。TensorE も SBUF も PSUM もコアごとに別々にあり、同じチップの論理コアが分け合うのは HBM である。1 コアの帯域を $B_1$、1 チップの HBM 帯域を $B_{HBM}$、同じチップで同時に動く論理コア数を $n$ とすると、

$$\text{比} \approx \max\left(1,\ \frac{n \times B_1}{B_{HBM}}\right)$$

で、要求の合計が HBM 帯域に届かなければ比は 1、超えた分だけ延びる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて端末からそのまま貼って流す。64 個の論理コアをすべて使うので、ほかのジョブと同時に流さないでほしい。`_grid1` が `grid=1` の 1 program build、`_griddefault` が grid なしの 2 program build である。`build` で 4 ケースをビルドしてから `cores` に 1 つずつ渡す。引数はケース名・1 コアでの繰り返し回数・動かす論理コアの組で、`0`、`0-1`、`0-3`、`0-63:4`、`0-63` が論理コア 1、2、4、16、64 個にあたる。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0-63; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py build /r stream_1g_griddefault stream_1g_grid1 matmul_rate_bf16_long_griddefault matmul_rate_bf16_long_grid1 > /dev/null 2>&1; for c in stream_1g_griddefault stream_1g_grid1 matmul_rate_bf16_long_griddefault matmul_rate_bf16_long_grid1; do python3 workshop.py cores /r \$c 100 0 0-1 0-3 0-63:4 0-63 2>/dev/null; done" | tee /tmp/nkiw-ch21b.jsonl
```

```bash
python3 - <<'EOF'
import json
rows = [json.loads(l) for l in open("/tmp/nkiw-ch21b.jsonl") if l.startswith("{")]
base = {r["case"]: r["max_ms"] for r in rows if len(r["cores"]) == 1}
rows.sort(key=lambda r: (r["case"], len(r["cores"])))
print(f"{'case':34} {'n_cores':>7} {'slowest[ms]':>11} {'ratio_vs_1core':>14}")
for r in rows:
    print(f"{r['case']:34} {len(r['cores']):7d} {r['max_ms']:11.3f} {r['max_ms'] / base[r['case']]:14.4f}")
EOF
```
:::

コマンドの結果の一例を示す。`n_cores` が同時に動かした論理コアの数、`slowest` がいちばん遅かったコアの 1 回あたりの時間、`ratio_vs_1core` が 1 コアのときとの比である。同じ測定を 2 回繰り返すと時間は最大で約 0.6 % 違い、比の差がこれより小さければばらつきの範囲として扱う。

```text
case                               n_cores slowest[ms] ratio_vs_1core
matmul_rate_bf16_long_grid1              1      10.555         1.0000
matmul_rate_bf16_long_grid1              2      10.562         1.0007
matmul_rate_bf16_long_grid1              4      10.563         1.0008
matmul_rate_bf16_long_grid1             16      10.580         1.0024
matmul_rate_bf16_long_grid1             64      10.597         1.0040
matmul_rate_bf16_long_griddefault        1      10.570         1.0000
matmul_rate_bf16_long_griddefault        2      10.577         1.0007
matmul_rate_bf16_long_griddefault        4      10.582         1.0012
matmul_rate_bf16_long_griddefault       16      10.594         1.0023
matmul_rate_bf16_long_griddefault       64      10.623         1.0050
stream_1g_grid1                          1       2.634         1.0000
stream_1g_grid1                          2       2.639         1.0019
stream_1g_grid1                          4       2.639         1.0018
stream_1g_grid1                         16       2.644         1.0036
stream_1g_grid1                         64       2.676         1.0160
stream_1g_griddefault                    1       1.623         1.0000
stream_1g_griddefault                    2       1.629         1.0041
stream_1g_griddefault                    4       1.629         1.0040
stream_1g_griddefault                   16       1.636         1.0079
stream_1g_griddefault                   64       1.696         1.0452
```

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

1 GiB を 2 つの program で読むケースで、1 チップの 4 コアを全部動かしたときの比は［ア］で、測定のばらつき約 0.6 % より［イ］。1 チップあたりのコア数が同じまま 64 コアに増やすと、比は［ウ］になった。1 コアからの延びをミリ秒で見ると、2 program の読み込みは 0.073 ms、2 program の行列積は［エ］ms である。
:::

:::details 答えと解説
［ア］は 1.0040、［イ］は小さい、［ウ］は 1.0452、［エ］は $10.623 - 10.570 = 0.053$ である。

![1 個から 64 個の論理コアを同時に動かしたときの、1 回あたりの時間の 1 コアに対する比。どのカーネルも 16 コアまでは 1.01 以内で、64 コアでは program 2 つで 1 GiB を読むカーネルが 1.045、ほかは 1.02 以内に収まる](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/cores-scaling-ja.png)
*図 58-1: 1 個から 64 個の論理コアを同時に動かしたときの時間の比*

この時間を帯域に直す。ホストの時計は起動費用を含むので、帯域はどれも下限の見積もりである。1 コアでは $1\,\text{GiB} / 1.623\,\text{ms} \approx 662$ GB/s、4 コア同時では $4 \times 1\,\text{GiB} / 1.629\,\text{ms} \approx 2.64$ TB/s で、公開されている 2.9 TB/s の約 91 % にあたる。$B_1 = 662$ GB/s とすると見積もり比は $\max(1, 4 \times 662 / 2900) = 1$ で、実測の 1.0040 とほぼ合う。64 コアでは少なくとも $4 \times 1\,\text{GiB} / 1.696\,\text{ms} \approx 2.53$ TB/s である。

64 コアでの延びを 1 コアとの差で見ると、読み込みは 2 program で 0.073 ms・1 つで 0.042 ms、行列積は 2 つで 0.053 ms・1 つで 0.042 ms である。1 チップあたりのコア数は変わらないのに延び、その大きさは HBM の量より program の数でよく分かれ、1 program どうしは 0.042 ms でそろう。原因がデバイスかホストかは、この値だけでは分けられない。
:::

# 結果の考察

この章の本質は、コアが増えて遅くなるかは、コアの数ではなく、コアどうしが何を共有し、その合計の要求が限界を超えるかで決まるということである。計算のエンジンはコアごとにあるので行列積はほかのコアの影響をほとんど受けず、HBM は同じチップのコアが共有するが、要求の合計が帯域の約 91 % に収まったので 4 コアでの取り合いはほとんど見えなかった。64 個すべてを動かすと、1 チップあたりのコア数は変わらないのにどのケースにもわずかな延びが現れ、延びの大きさは HBM の量よりも program の数でよく分かれるので、チップの中の HBM だけでは説明できない。遅くなったときは何を共有しているかを 1 つずつ挙げ、共有のしかたが違う組を比べて原因を絞る。

ただし、この章のカーネルはどれも他のコアの結果を必要としなかった。実際のモデルで 1 つの行列積を複数のコアに分けると、部分ごとの結果を足し合わせたり集めたりする作業が加わる。これを計算と同時に進められなければその時間がそのまま全体に足される。次の章では、コアのあいだで値を合わせるこの作業の時間を nccom-test で測る。
