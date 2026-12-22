---
title: "プロファイラの 2 つの階層と割合だけでは分からないこと"
---

# はじめに

第 31 章 で、装置の時計で測り、固定の時間を引けば、数字そのものは信じてよいことを確かめた。しかし、信じてよい数字がひとつ出ただけでは、カーネルのどこを直せば時間が縮むかは分からない。実際のカーネルは、複数の演算器と DMA が同時に働いており、どれが全体の時間を決めているかを知る必要がある。

この章の目的は、プロファイラがシステムの側とデバイスの側の 2 つの階層を持つことと、デバイスの側の記録からエンジンごとの忙しい時間の割合を取り出す手順を身につけたうえで、1 回分の記録に出てくる割合だけでは、どの演算器が全体の時間を決めているかを決めきれない場合があることを、実機で確かめることである。

# プロファイラの 2 つの階層

プロファイラには、システムの側とデバイスの側の 2 つの階層がある。システムの側のプロファイラは、時間がどこへ行ったかを、ホストの CPU から見た視点で教える。記録されるのは主にホストが演算を送り出す手続きであり、NeuronCore の中のエンジンの動きまでは見えない。

デバイスの側のプロファイラは、NeuronCore の中でハードウェアが何をしていたかを、エンジンごとに教える。Trainium では [neuron-explorer](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/tools/neuron-explorer/index.html) がこの役割を持つ。命令の 1 つずつが、どのエンジンで、いつ始まり、どれだけかかったかが記録される。この本で扱うのは、デバイスの側の記録である。

デバイスの側の記録は、NEFF を 1 つ指定して取る。この本のリポジトリでは、[nki-roofline の run.sh](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/run.sh#L64-L76) が、全部のケースについて記録を取る手順を持っている。

```bash
    ( cd "$d" \
      && NEURON_RT_VISIBLE_CORES=$core timeout 600 "$NEURON_BIN/neuron-explorer" capture -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff > capture.log 2>&1 \
      && timeout 600 "$NEURON_BIN/neuron-explorer" view -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff --output-format summary-json 2> view-summary.log > s.json \
      && timeout 900 "$NEURON_BIN/neuron-explorer" view -n "$WORK_DIR/build/$n/kernel.neff" -s p.ntff --output-format json --output-file t.json > view-trace.log 2>&1 \
      && python3 "$BENCH/bench.py" extract . && rm -f t.json p.ntff ) || echo "[ERROR] run $k of $n failed; see $d" >&2 &
```

`capture` は NEFF を 1 回実行し、命令ごとの記録を NTFF という形式のファイル `p.ntff` に書く。`view` は、同じ NEFF と NTFF から 2 種類の出力を作る。`--output-format summary-json` は実行全体の要約を 1 つの JSON にし、`--output-format json` は命令と DMA の 1 つずつの記録を JSON にする。命令ごとの JSON は大きいので、[bench.py の extract](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-roofline/bench.py#L96-L126) が、エンジンごと、DMA のキューごとの忙しい区間だけを抜き出して `compact.json` に残す。

run.sh は trn2 のホストの上で直接流す作りで、Docker を使うので、作業用の Pod の中では使わない。この章のワークショップでは、同じ `capture` と `view` を Pod の中で直接呼ぶ。要約の JSON には多くの項目があるが、bench.py はこのうちの 7 つを `compact.json` に残す。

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

# ワークショップ: 1 回の記録の割合だけで律速が分かるかを確かめる

:::message alert
**目標**: 1 回分の記録に出てくる、各エンジンの忙しい時間の割合だけでは、どの演算器が全体の時間を決めているかを一意に決められない場合があることを実機で確かめる。
:::

:::message
**問い**: 1 つの記録のエンジンごとの割合を見るだけで、どの演算器が全体の時間を決めているかを言い切れるだろうか。言い切れないとしたら、何が分かれば判断できるだろうか。
:::

:::details 答えの一例
nki-roofline の Expert のケースを 1 回記録し、要約の TensorE と DMA の割合を見る。Expert は、LLM の Mixture of Experts にある層の 1 個を、重みの行列を掛け、活性化関数を通し、もう 1 つの重みの行列を掛けるカーネルとして測ったものである。両方が高ければ、割合だけからは、どちらか一方を名指しすることはできないと判断する。別の確かめ方として、同じ記録の中でエンジンごとの帯がいつ埋まり、いつ途切れるかを時間の軸の上で見比べる方法もある。
:::

:::details テストコマンド
付録の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。1 つ目のコマンドは、同じリポジトリの nki-roofline の `bench.py` で Expert の 3 つのケースをビルドし、neuron-explorer の `capture` で記録して、`view` で要約の JSON の `s.json` を作る。3 つのケースは、重みを読まない `expert_relu2_i4096_tb128_noload`、薄く読む `expert_relu2_i4096_tb128_thin`、全部読む `expert_relu2_i4096_tb128` で、表ではそれぞれ `noload`、`thin`、`full` と呼ぶ。続く 2 行で、3 つの `s.json` を手元の `/tmp/nkiw-ch13/` に取り出す。最後のコマンドで、その JSON から `full` の行だけを抜き出して表にする。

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
full            180.5         80     85
```

![ReLU² の Expert の 1 回の記録のモデル図。TensorE、ScalarE、VectorE、DMA の 4 本の帯に、それぞれの忙しい時間の割合を並べた。TensorE と DMA の帯がほぼ全体を埋め、DMA には 100 µs から 113 µs のあたりに途切れがある](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/expert-timeline-ja.png)
*図 32-1: ReLU² の Expert の 1 回の記録*

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

TensorE の割合は［ア］%、DMA の割合は［イ］% で、どちらも高い。この 1 回の記録だけから、TensorE と DMA のどちらが全体の時間を決めているかは［ウ］。
:::

:::details 答えと解説
［ア］は 80、［イ］は 85、［ウ］は決まらない、である。

図は、1 つの物理コアの記録から、エンジンごとに命令が動いていた区間を帯にしたモデルである。TensorE と DMA の帯はどちらもほぼ全体を埋めており、ScalarE と VectorE の帯は細かく、どちらも全体を埋めてはいない。TensorE と DMA の割合がどちらも高いという事実だけでは、片方だけが全体の時間を決めているのか、両方がほぼ同じ長さで、重なりきらずに全体の時間を押し上げているのかを区別できない。帯の途切れを探し、途切れている間にほかのエンジンが何をしているかを見ても、この 1 枚だけでは判断材料が足りない。どちらが全体の時間を決めているかを確かめるには、仕事の一部を取り除いた記録を別に取り、取り除く前後で実行時間がどう変わるかを比べる必要がある。次の章で、その比べ方を見る。
:::

# 結果の考察

この章の本質は、プロファイラの記録を正しく信じられるようになっただけでは、どこを直せば時間が縮むかはまだ分からないということである。デバイスの側のプロファイラは、エンジンごとに命令が動いていた時間の割合を教えてくれる。ワークショップでは、ある 1 回の記録で、2 つの演算器の割合がどちらも高いときに、その割合だけからはどちらが全体の時間を決めているかを言い切れないことを確かめた。

割合が高いという情報は、そのエンジンに時間が使われているという手がかりではあるが、全体の時間を決めている犯人を名指しする答えではない。複数のエンジンの割合が同時に高いとき、片方だけが遅れの原因なのか、両方の仕事がほぼ同じ長さで、互いを待つ分だけ全体が延びているのかは、この記録だけでは区別がつかない。

この区別をつけるには、記録を 1 回取るだけでは足りず、仕事の一部を取り除いた記録を別に取って比べる必要がある。次の章では、実際に仕事の一部を取り除いたケースを測り、どちらの演算器が全体の時間を決めているかを切り分ける。第 33 章
