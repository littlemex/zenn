---
title: "読み直しをなくす matmul_resident"
---

# はじめに

料理のたびに棚まで調味料を取りに行くと、調理より往復に時間がかかることがある。使う分を最初に調理台へ並べておけば往復は 1 回で済む。ただし調理台の広さには限りがあり、往復を無くしても調理そのものの時間は残る。

第 35 章 で測った `matmul_tiled` は、重みの行列 `b` を HBM という棚から何度も取りに行っていた。この章では `b` を最初に 1 回だけ SBUF という調理台へ運び置く `matmul_resident` を測る。往復を無くすと時間がどこまで縮み、その先は何が時間を決めるのかを、式で予想してから実機で確かめる。

# SBUF にどれだけ置けるか

`b` を置いたままにできるのは SBUF に収まる間だけである。`b` が partition あたりに使う量は $K \times N \times 2 / 128$ バイトで出せる。$K = N = 2048$ なら 64 KiB で `at` の 128 列分の 4 KiB を足しても partition あたり 224 KiB の SBUF に収まるが、$K = N = 4096$ なら `b` だけで 256 KiB になり収まらない。収まらないときは `b` を列の方向に分け置ける分だけを順に運ぶが、その場合は `at` を分けた数だけ読み直す。SBUF は出力のタイルや 第 41 章 の予備のタイルとも分け合うので、224 KiB の全部を `b` に使えるわけではない。

# 読み直しは、置いておく量と順番で決まる

`matmul_tiled` が運ぶ 152 MiB のうち、最小の量との差の 120 MiB は `b` の同じ小片の読み直し分だった。読み直しの回数はループの順番で変わる。`at` の 128 列分を置いたまま使い回す今の順番では `b` を $M / 128 = 16$ 回読む。順番を入れ替え `b` の 512 列分を置いたまま使い回すと、今度は `at` を $N / 512 = 4$ 回読み、転送量は `at` 32 MiB、`b` 8 MiB、出力 16 MiB の計 56 MiB になる。順番を変えるだけでも大きく減るが読み直しは残る。`b` の全体を SBUF に置けば、どちらの入力も 1 回読むだけで済む代わりに SBUF を多く使う。

読み直しを無くすと時間がどこまで縮むかを、`b` の全体を最初に 1 回だけ SBUF に読み込む `matmul_resident` で測る。`P` は partition の数の 128、`at` は $A$ を転置した $K \times M$ の形、`q` は DMA の命令を出すキューの選び方で、運ぶのはどちらも DMA エンジンである。

```python
    q = (nisa.engine.sync, nisa.engine.scalar)
    bs = nl.ndarray((P, K // P, N), dtype=b.dtype, buffer=nl.sbuf)
    for k in range(K // P):
        nisa.dma_copy(dst=bs[:, k, :], src=b[k * P:(k + 1) * P, :], dge_mode=nisa.dge_mode.hwdge, engine=q[k % 2])
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    for mi in range(M // P):
        s = nl.ndarray((P, K // P, P), dtype=at.dtype, buffer=nl.sbuf)
        for k in range(K // P):
            nisa.dma_copy(dst=s[:, k, :], src=at[k * P:(k + 1) * P, mi * P:(mi + 1) * P],
                          dge_mode=nisa.dge_mode.hwdge, engine=q[(k + 1) % 2])
        for ni in range(N // 512):
            ps = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for k in range(K // P):
                nisa.nc_matmul(dst=ps, stationary=s[:, k, :], moving=bs[:, k, ni * 512:(ni + 1) * 512], accumulate=k > 0)
```

[matmul_resident](https://github.com/littlemex/awsome-aws-neuron/blob/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/micro-benchmarks/nki-workshop/kernels/extras.py#L85-L98) の前半である。$K$、$M$、$N$ を取り出す行と、後半の PSUM から SBUF へのコピーと書き戻しは `matmul_tiled` と同じなので省いた。2〜4 行目で `b` の全体を `[128, K/128, N]` の形で SBUF に読み込む。$K$ の 128 行ずつが 1 回の DMA で 512 KiB を運び、`engine=q[k % 2]` で 2 つのキューに交互に出す。`b` は 8 MiB で partition あたり 64 KiB を使う。行列積の moving は HBM から読んだ小片ではなく SBUF の `bs` の一部である。

`matmul_resident` の転送量は `at` 8 MiB、`b` 8 MiB、出力 16 MiB の計 32 MiB で、答えに必要な最小の量そのものである。407 GB/s で運ぶと約 82 µs、固定費 14.4 µs を足すと約 97 µs になる。これが DMA の下限である。行列積の回数は `matmul_tiled` と同じ 1024 回なので、TensorE の下限は約 218 µs に固定費を足した約 233 µs のままである。転送と演算は重ねて進められるので全体の下限は長い方になり、ここでは TensorE の方が長いので TensorE が律速すると予想できる。

# ワークショップ: matmul_resident を測る

:::message alert
**目標**: 読み直しを無くすと、計算で出した下限を決める部品が DMA から TensorE に移ることを示し、`matmul_resident` の実測がその新しい下限に近いことを確かめる。
:::

:::message
**問い**: `matmul_resident_2048x2048x2048` を測り、前の章の `matmul_tiled_2048x2048x2048` と比べることで、何を確認すればよいだろうか。
:::

:::details 答えの一例
両方のケースについて、転送量から出した DMA の下限と、行列積の回数から出した TensorE の下限を計算し、どちらが長いかを見る。そのうえで、実測が自分のケースの長い方の下限にどれだけ近いかを比べる。もう 1 つの確かめ方として、カーネルのループの回数と 1 命令のバイト数を掛けて転送量を数え、32 MiB になるかを見てもよい。
:::

:::details テストコマンド
1 つ目のコマンドは `matmul_resident` を測る。2 つ目は、起動の固定費として `copy_f512` を同じクラスタで測り、`/tmp/nkiw-launch.jsonl` に書く。表のスクリプトは、固定費をこのファイルから読む。

```bash
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r matmul_resident_2048x2048x2048 2>/dev/null" | tee /tmp/nkiw-resident.jsonl
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null" > /tmp/nkiw-launch.jsonl
```

```bash
python3 - <<'EOF'
import json

STARTUP_US = next(json.loads(l)["device_us_mean"] for l in open("/tmp/nkiw-launch.jsonl") if l.startswith("{"))
CLOCK_HZ = 2.4e9
BW_BYTES_PER_US = 407e9 / 1e6
MATMULS = 1024
MATMUL_US = 512 / CLOCK_HZ * 1e6
TE_BOUND = MATMULS * MATMUL_US + STARTUP_US

cases = {
    "matmul_tiled_2048x2048x2048": {"transfer_mib": 152.0, "measured_us": 543.0, "correct": True},
}
with open("/tmp/nkiw-resident.jsonl") as f:
    for line in f:
        row = json.loads(line)
        cases[row["case"]] = {"transfer_mib": 32.0, "measured_us": row["device_us_mean"], "correct": row["correct"]}

print(f"{'case':<32}{'correct':>8}{'transfer[MiB]':>14}{'TE_bound[us]':>13}{'DMA_bound[us]':>14}{'bound[us]':>10}{'boundby':>9}{'measured[us]':>13}{'meas/bound':>11}")
for name, c in cases.items():
    dma_bound = c["transfer_mib"] * 2**20 / BW_BYTES_PER_US + STARTUP_US
    bound = max(TE_BOUND, dma_bound)
    boundby = "TensorE" if TE_BOUND >= dma_bound else "DMA"
    print(f"{name:<32}{str(c['correct']):>8}{c['transfer_mib']:>14.1f}{TE_BOUND:>13.1f}{dma_bound:>14.1f}{bound:>10.1f}{boundby:>9}{c['measured_us']:>13.1f}{c['measured_us']/bound:>11.2f}")
EOF
```
:::

結果の一例を示す。`transfer[MiB]` はカーネルのループから数えた転送量で測定値ではない。`TE_bound`/`DMA_bound` は行列積の回数と転送量から出した時間の下限、`bound` はその長い方、`boundby` は長い方の部品、`meas/bound` は実測が下限の何倍かを示す。`matmul_tiled` の行は 第 35 章 の実測を書き込んである。

```text
case                             correct transfer[MiB] TE_bound[us] DMA_bound[us] bound[us]  boundby measured[us] meas/bound
matmul_tiled_2048x2048x2048         True         152.0        232.9        406.0     406.0      DMA        543.0       1.34
matmul_resident_2048x2048x2048      True          32.0        232.9         96.9     232.9  TensorE        247.8       1.06
```

この比較では転送量と同時に DMA の出し方も変えている。下限が 406 µs から 233 µs に縮んだのは転送量の効果だが、実測が縮んだ分には DMA の出し方の効果も混ざる。

:::message
**穴埋め問題**: 結果の表を読んで、空欄を埋めよう。

`matmul_tiled` では［ア］の下限の方が長く、全体の下限を決めている。`matmul_resident` では転送量が 152 MiB から 32 MiB に減り、全体の下限を決める側が［イ］に入れ替わった。全体の下限は約 406 µs から約［ウ］µs に縮み、実測はその約［エ］倍である。転送量は 4.75 分の 1 になったのに、実測は約［オ］分の 1 にしかならない。転送が短くなっても、［カ］の回数は変わらないからである。
:::

:::details 答えと解説
［ア］は DMA、［イ］は TensorE、［ウ］は 233、［エ］は 1.06、［オ］は 2.2、［カ］は行列積である。

`matmul_resident` は転送量を最小の量まで減らしたので、DMA の下限は TensorE の約 233 µs より短い約 97 µs まで下がり、下限を決める側が DMA から TensorE に入れ替わった。実測の 247.8 µs は新しい下限との差が 6% ほどで、`matmul_tiled` のときの 34% という差より小さい。転送量が 4.75 分の 1 になったのに実測が約 2.2 分の 1 にしかならないのは、転送を減らしても行列積の回数は変わらず、演算にかかる時間が下限として残るためである。

![matmul_tiled と matmul_resident の 2048³ を、TensorE の下限、DMA の下限、実測で並べたもの。TensorE の下限はどちらも約 233 µs で変わらず、DMA の下限と実測だけが転送量に応じて縮む](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/resident-vs-tiled-ja.png)
*図 36-1: matmul_tiled と matmul_resident の下限と実測*

転送量を最小まで減らすと DMA の下限が TensorE の下限より短くなり律速する部品が入れ替わる。これは今回の大きさでの結果で、行列積が少なく転送量が多い形では、最小の転送量でも DMA が律速したままになる場合がある。

残る疑問は、`matmul_tiled` の実測 543 µs が DMA の下限 406 µs より約 137 µs 長い理由である。`matmul_tiled` は `b` を 1 命令 128 KiB で読み、`dge_mode` もキューも指定しないが、`matmul_resident` は `b` を 512 KiB の命令にまとめ 2 つのキューに交互に出す。`at` はどちらも同じ 1 命令 32 KiB で、命令の大きさが違うのは `b` だけである。下限に使った約 407 GB/s が 1 命令 1 MiB のときの帯域だとすれば、小さな命令では実際の帯域がそこまで届いていない可能性があるが、この値自体は 第 13 章 の実測に基づく未確認の仮定である。命令の大きさ、`dge_mode`、キュー、重なり方のどれがどれだけ効いたかは、この比較からは分けられない。
:::

# 結果の考察

この章の本質は、いちばん遅い部品を速くすると、次に遅い部品が全体の時間を決めるようになることである。`matmul_tiled` では同じデータを何度も運ぶ転送が下限を決めていた。`matmul_resident` は `b` を SBUF に置いたままにして読み直しを無くし、下限を決める部品が転送から演算に移った。実測もその新しい下限の近くにある。

転送量を大きく減らしても時間は同じ割合では縮まない。転送が演算より短くなった後は演算の時間が残るからである。さらに転送を減らしても効果はほとんど無く、次に見るべきは演算の回数や演算が待たされている時間である。だから工夫を始める前に今どの部品が時間を決めているかを確かめる。

読み直しを無くせたのは `b` が SBUF に収まったからでもある。手元の記憶をどう使うかが転送量を決める。次の 第 37 章 では、SBUF のデータをどの軸に沿って並べるかで同じ演算の時間が変わることを見る。
