---
title: "プロファイラの 2 つの階層と割合だけでは分からないこと"
---

# はじめに

食堂の厨房に、材料を運ぶ係と、焼く係がいる。ある 1 時間の記録を見ると、運ぶ係は 51 分、焼く係は 48 分働いていた。どちらも忙しい。では、どちらを速くすれば料理は早く出そろうだろうか。

働いた分数だけでは答えられない。焼く係が手を止めていた 12 分に、材料を待っていたのか皿が空くのを待っていたのかが、記録に書かれていないからである。材料を待っていたなら運ぶ係を速くすれば早く終わるが、皿を待っていたなら変わらない。

NeuronCore でも同じことが起きる。この章では、エンジンが働いていた割合という 1 種類の記録だけで、全体の時間を決めているエンジンが分かるかを実機で確かめる。

# プロファイラの 2 つの階層

プロファイラには、システムの側とデバイスの側の 2 つの階層がある。システムの側のプロファイラは、時間がどこへ行ったかを、ホストの CPU から見た視点で教える。記録されるのは主にホストが演算を送り出す手続きであり、NeuronCore の中のエンジンの動きまでは見えない。

デバイスの側のプロファイラは、NeuronCore の中でハードウェアが何をしていたかを、エンジンごとに教える。Trainium では、[neuron-explorer](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-explorer/index.html) が両方の階層の記録を扱う。この本では、そのうちデバイスの側の記録を使う。命令の 1 つずつが、どのエンジンで、いつ始まり、どれだけかかったかが記録される。

デバイスの側の記録は、コンパイル済みのカーネルである NEFF を 1 つ指定して取る。NEFF は、同じリポジトリの nki-roofline の `bench.py build` でカーネルをコンパイルして作る。記録に必要なのは、記録する `capture` と、読める形にする `view` の 2 つである。

```bash
neuron-explorer capture -n kernel.neff -s p.ntff
neuron-explorer view -n kernel.neff -s p.ntff --output-format summary-json > s.json
```

`capture` は NEFF を 1 回実行し、命令ごとの記録を NTFF という形式のファイル `p.ntff` に書く。`view` は、同じ NEFF と NTFF から実行全体の要約を 1 つの JSON `s.json` にする。この章のワークショップでは、この 3 つのコマンドを Pod の中で直接呼ぶ。多数のケースをまとめて記録する手順は、[nki-roofline の run.sh](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/run.sh#L64-L76) にある。

要約の JSON には多くの項目があるが、この章で使うのは次の 8 つである。名前に `percent` と付く項目の値は 0 から 1 の比なので、% で表すときは 100 を掛ける。

| 項目 | 意味 |
|---|---|
| `total_exec_time` | 1 回の実行の装置の時間で、単位は秒 |
| `hbm_read_bytes` と `hbm_write_bytes` | HBM から読んだバイト数と書いたバイト数 |
| `tensor_engine_active_time_percent` | 実行時間のうち TensorE が命令を処理していた割合 |
| `scalar_engine_active_time_percent` | 同じく ScalarE の割合 |
| `vector_engine_active_time_percent` | 同じく VectorE の割合 |
| `dma_active_time_percent` | 実行時間のうち DMA が転送していた割合 |
| `matmul_instruction_count` | 行列積の命令の数 |

`hbm_read_bytes` と `matmul_instruction_count` は、第 31 章 で述べた、命令の数とバイト数を期待した値と比べる確かめに使う。行列積の命令を数えるときは、1 回の `nc_matmul` が 2 つの命令になることに注意する。プロファイラの上では、stationary 側を読み込む命令と、moving 側を流して掛ける命令の [2 つに分かれて見える](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.nc_matmul.html)。

この章では、計算をする TensorE、ScalarE、VectorE と、データを運ぶ DMA を、まとめてエンジンと呼ぶ。この割合の分母は、起動の固定の時間も含む 1 回の実行時間である。そのため、計算の本体だけで見た割合より低めに出る。また、割合が 80% でも、最大の性能の 80% が出ているとは限らない。小さな行列を掛けていても、命令を処理している間は忙しいと数えるからである。

# ワークショップ: 割合だけで、全体の時間を決めるエンジンが分かるかを確かめる

:::message alert
**目標**: 1 回分の記録に出てくる、各エンジンの忙しい時間の割合だけでは、どのエンジンが全体の時間を決めているかを一意に決められない場合があることを実機で確かめる。
:::

:::message
**問い**: 1 つの記録のエンジンごとの割合を見るだけで、どのエンジンが全体の時間を決めているかを言い切れるだろうか。言い切れないとしたら、何が分かれば判断できるだろうか。
:::

:::details 答えの一例
nki-roofline の Expert のケースを 1 回記録し、要約の TensorE と DMA の割合を見る。Expert は、MoE の層にある Expert 1 個を、重みの行列を掛け、活性化関数を通し、もう 1 つの重みの行列を掛けるカーネルとして測ったものである。両方が高ければ、割合だけからは、どちらか一方を名指しすることはできないと判断する。時間の軸の上で各エンジンが働いていない区間を見比べると、待ちがいつ起きたかの手がかりは得られる。ただし、働いていない理由までは記録に書かれていないので、原因を確かめるには条件を変えた別の記録と比べる。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドは、同じリポジトリの nki-roofline の `bench.py` で Expert の 3 つのケースをビルドし、neuron-explorer の `capture` で記録して、`view` で要約の JSON の `s.json` を作る。3 つのケースは、重みを読まない `expert_relu2_i4096_tb128_noload`、重みは全部読んで行列積を細くした `expert_relu2_i4096_tb128_thin`、どちらも省かない `expert_relu2_i4096_tb128` で、表ではそれぞれ `noload`、`thin`、`full` と呼ぶ。続く 2 行で、3 つの `s.json` を手元の `/tmp/nkiw-ch13/` に取り出す。最後のコマンドで、その JSON から `full` の行だけを抜き出して表にする。この章で読むのは `full` だけで、`noload` と `thin` は次の章で `full` と比べるために、ここでまとめて記録しておく。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=2; mkdir -p /r/roofline; for n in expert_relu2_i4096_tb128_noload expert_relu2_i4096_tb128_thin expert_relu2_i4096_tb128; do python3 /w/micro-benchmarks/nki-roofline/bench.py build /r/roofline \$n > /r/roofline/\$n.build.log 2>&1 && cd /r/roofline/\$n && neuron-explorer capture -n kernel.neff -s p.ntff > capture.log 2>&1 && neuron-explorer view -n kernel.neff -s p.ntff --output-format summary-json 2> view.log > s.json && echo \"[OK] \$n\"; done" 2>/dev/null
mkdir -p /tmp/nkiw-ch13
kubectl exec nkiw-bench -- tar -C /r/roofline -cf - expert_relu2_i4096_tb128_noload/s.json expert_relu2_i4096_tb128_thin/s.json expert_relu2_i4096_tb128/s.json 2>/dev/null | tar -C /tmp/nkiw-ch13 -xf -
```

```bash
python3 - <<'EOF'
import json
CASES = {"noload": "expert_relu2_i4096_tb128_noload", "thin": "expert_relu2_i4096_tb128_thin", "full": "expert_relu2_i4096_tb128"}
d = {}
for label, case in CASES.items():
    s = json.load(open(f"/tmp/nkiw-ch13/{case}/s.json"))
    d[label] = next(v for k, v in s.items() if k.startswith("device_profile"))
r = d["full"]
t = r["total_exec_time"] * 1e6
te_pct = r["tensor_engine_active_time_percent"] * 100
dma_pct = r["dma_active_time_percent"] * 100
print(f"{'case':8} {'measured[us]':>12} {'TensorE[%]':>10} {'DMA[%]':>7}")
print(f"{'full':8} {t:12.1f} {te_pct:10.0f} {dma_pct:7.0f}")
EOF
```
:::

コマンドの結果の一例を示す。`TensorE[%]` と `DMA[%]` は、1 回の実行時間のうちそれぞれのエンジンが命令を処理していた割合である。

```text
case     measured[us] TensorE[%] DMA[%]
full            180.8         81     83
```

図は、横軸が時間、縦に並ぶ 4 本の行が 4 つのエンジンである。塗られた区間は働いていた時間、空白は働いていなかった時間を表す。TensorE と DMA の行は大部分が塗られているが、空白も残っている。たとえば DMA には、100 µs から 113 µs のあたりに途切れがある。

![ReLU² の Expert の 1 回の記録から描いた図。TensorE、ScalarE、VectorE、DMA の 4 本の行に、それぞれの忙しい時間の割合を並べた。TensorE と DMA の行は大部分を埋めるが空白も残り、DMA には 100 µs から 113 µs のあたりに途切れがある](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/expert-timeline-ja.png)
*図 32-1: ReLU² の Expert の 1 回の記録*

:::message
**穴埋め問題**: 結果の表から計算して、空欄を埋めよう。

全体の 180.8 µs のうち、TensorE が働いていない時間は約［ア］µs、DMA が働いていない時間は約［イ］µs である。2 つの割合を足すと 100% を超えるので、少なくとも全体の［ウ］% の間は、両方が同時に働いていた。TensorE の仕事を変えずに DMA の仕事だけを無くしたとき、全体の時間は、最も縮んでも約［エ］µs までで、まったく縮まないこともありうる。
:::

:::details 答えと解説
［ア］は 34、［イ］は 31、［ウ］は 64、［エ］は 146 である。

同じ 81% と 83% になる、2 つの場合を考えよう。全体の時間を 100 とすると、TensorE は 81 だけ働き、19 だけ止まっている。

場合 A では、TensorE が止まっている 19 は、すべて DMA がデータを届けるのを待つ時間である。DMA の仕事を無くすと待ちが消え、全体は 81 まで縮む。場合 B では、TensorE が止まっている 19 は、すべて ScalarE や VectorE の結果を待つ時間である。DMA の仕事を無くしても待ちは残り、全体は 100 のまま変わらない。

どちらの場合も、記録に出る割合は同じである。割合は働いた時間の長さだけを表し、止まっている間に何を待っていたかを表さない。だから、割合だけでは決まらない。働いていない区間からは、いつ待ちが起きたかは分かるが、何を待っていたかは推測にとどまる。推測を確かめるには、仕事の一部を取り除いた記録を別に取り、実行時間がどう変わるかを比べる。次の章で、その比べ方を見る。
:::

# 結果の考察

この章の本質は、忙しいことと、全体の時間を決めていることは違う、ということである。

プロファイラが教える割合は、それぞれのエンジンが働いた時間の長さである。ワークショップの Expert では、TensorE も DMA も、実行時間の大部分で働いていた。ここから、2 つが多くの時間で同時に働いていたことと、片方の仕事を無くしたときに縮む時間の限界は分かる。

しかし、実際にどれだけ縮むかは分からない。それを決めるのは、エンジンが止まっている間に何を待っていたかであり、割合はそれを記録していないからである。DMA を待っていたなら、DMA の仕事を減らせば全体が縮む。別のエンジンを待っていたなら、減らしても縮まない。

そこで、見る記録を増やすのではなく、条件を変えて比べる。仕事の一部を取り除いて全体が縮めば、その仕事は全体の時間を決めていた。縮まなければ、ほかの仕事の陰に隠れていた。第 33 章 では、この章で記録しておいた残りの 2 つのケースを使い、この比べ方を実際に行う。
