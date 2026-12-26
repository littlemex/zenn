---
title: "DMA の命令と、起動の仕方による違い"
---

# はじめに

厨房の調理人は、倉庫まで材料を取りに行かない。運び手が倉庫から調理台へ材料を運び、できた料理を倉庫へ戻す。運び手は調理をしない代わりに、どこから、どこへ、どれだけ運ぶかを書いた伝票がないと動けない。その伝票は誰が、いつ書くのだろうか。開店前に全部書いておく、調理場の係がその場で書く、専門の伝票係がその場で書く、という 3 つのやり方がある。

チップでは、倉庫が HBM、調理台が SBUF、運び手が DMA エンジン、伝票が記述子に当たる。DMA は Direct Memory Access を略した名前である。TensorE、ScalarE、VectorE は HBM に直接手が届かないので、カーネルは DMA で入力を SBUF に運び、結果を HBM へ書き戻す。

第 12 章 で見た起動の費用には、カーネルの起動そのものと、DMA の命令ごとにかかる固定の時間が混ざっていた。この章では、伝票に当たる記述子を誰がいつ作るかで、何が得になり何が引き換えになるかを整理する。第 14 章 では、この整理をもとに、1 回の転送の大きさと起動のキューの数を変えて実際に時間を測る。

# DMA の命令と、それを組み立てる部品

NKI では、HBM と SBUF の間の転送を `nisa.dma_copy(dst=..., src=...)` という命令で書く。`dst` が書き込み先で、`src` が読み出し元である。同じ命令で SBUF の間も写せるが、その場合は演算器で写す `nisa.tensor_copy` のような命令も選べる。

データを運ぶ仕事そのものは演算器の手を借りない。実際に転送する回路を、この章では DMA エンジンと呼ぶ。DMA エンジンは、どこからどこへ何バイトを運ぶかを書いた、英語で descriptor と呼ぶ記述子を読んで転送する。ただし、運ぶ前の準備である記述子作りには、方式によって GpSimd という演算器が加わる。記述子を誰が作るかで [3 つの方式](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.dma_copy.html)があり、引数 `dge_mode` で選べる。DGE は Descriptor Generation Engine を略した名前で、記述子を作る部品を指す。`dge_mode` を書かないときの既定値は `unknown` で、どの方式を使うかはコンパイラが選ぶ。書かないことと `none` を選ぶことは同じではない。

| `dge_mode` | 記述子を作るもの | 作る時 | 良い点 | 引き換え |
|---|---|---|---|---|
| `none` | Neuron Runtime | カーネルの実行前 | 実行中に作る手間がない | 実行時に決まる場所には使えない |
| `swdge` | GpSimd | 命令の実行時 | 添字から場所を計算できる | GpSimd の時間を使う |
| `hwdge` | DGE の回路 | 命令の実行時 | GpSimd を使わず、起動のキューを選べる | DGE の数と、記述子を作る時間に縛られる |

`hwdge` を選ぶときは、引数 `engine` で、どちらの命令の列から DMA を起動するかを決める。`nisa.engine.sync` は DMA の起動や同期に使う Sync の命令の列で、`nisa.engine.scalar` は ScalarE の命令の列である。以下では、この命令の列を起動のキューと呼ぶ。

DMA エンジンは Trainium2 のチップに [128 個あり、NeuronCore-v3 1 個にはふつう 16 個が割り当てられる](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)。一方、[NeuronCore-v3 1 個が持つ DGE は 2 個で、DGE を使う DMA の命令 1 回の実行には約 600 ns かかる](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)。運ぶ回路は 16 個あるのに記述子を作る DGE は 2 個しかないので、小さな転送をたくさん出すと、運ぶ回路が空いていても記述子を待つことがありうる。DGE が記述子を順に作ると仮定すると、転送の回数を $N$、使う DGE の数を $Q$ として、記述子を作る時間は次のように見積もれる。

$$
T_{\mathrm{desc}} \approx \frac{N}{Q} \times 0.6\ \mu\mathrm{s}
$$

16 回の転送なら、DGE 1 個で約 9.6 µs、2 個で約 4.8 µs になる。実際には作業が重なって、これより短くなるかもしれない。この予想が合うかどうかは 第 14 章 で測る。

![記述子を作る 3 つの方式と DMA エンジン。none・swdge・hwdge のそれぞれが記述子をどこで作り DMA エンジンへ渡すかを示し、DMA エンジンが HBM と SBUF の間を読み書きする](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dma-engines-ja.png)
*図 13-1: 記述子を作る 3 つの方式と DMA エンジン*

SBUF と HBM の間で運ぶときは、[128 個のパーティションをすべて使い、パーティション 1 つあたり 4 KiB 以上をまとめて運ぶ](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)ことが勧められている。両方を満たすと、1 回の転送は $128 \times 4\ \mathrm{KiB} = 512\ \mathrm{KiB}$ 以上になる。転送ごとの固定の負担を、まとめて運ぶ量で薄めるのがその理由である。第 14 章 と 第 16 章 の測定は、この指針がどの程度効くかを数字で確かめる。

# ワークショップ: 記述子を作る方式をコードから数える

:::message alert
**目標**: この本のカーネルにある `dma_copy` を方式ごとに数え、`engine=` と `indirect_dim` がどの方式と一緒に使われているかを、自分で作った表から言えるようになる。
:::

:::message
**問い**: `engine=` と `indirect_dim` は、それぞれどの `dge_mode` と一緒に現れるだろうか。方式の表をもとに、先に予想を書いてみよう。また、`dma_copy` の呼び出しは複数の行にまたがることがある。行ごとに探す `grep` だけで数えると、何を見落とすだろうか。
:::

:::details 答えの一例
`engine=` は起動のキューを選ぶ引数なので `hwdge` と、`indirect_dim` は添字で場所を決める読み出しに使う引数なので `swdge` と一緒に現れると予想できる。確かめるには、`dge_mode=` という文字列を含む行を `kernels/*.py` から探し、`nisa.dge_mode.hwdge` と `nisa.dge_mode.swdge` のどちらであるかで数える。`dge_mode` を書いていない呼び出しは `unset` として別に数える。`dge_mode=` が `dma_copy` と違う行に書かれている呼び出しもあるので、grep だけでなく、`nisa.dma_copy(` の `(` から対応する `)` までを 1 つのまとまりとして読む必要がある。
:::

:::details テストコマンド
付録 A の準備が終わったクラスタに向けて、手元の端末からそのまま貼って流す。カーネルは動かさず、ソースコードだけを読む。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop
grep -c "dma_copy(" kernels/*.py
grep -n "dge_mode=" kernels/*.py
```

```bash
python3 - <<'EOF'
import glob, re

def extract_calls(text, name="nisa.dma_copy("):
    calls = []
    i = 0
    while True:
        i = text.find(name, i)
        if i == -1:
            break
        j = i + len(name)
        depth = 1
        while depth > 0:
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
            j += 1
        calls.append(text[i:j])
        i = j
    return calls

modes = ["hwdge", "swdge", "none", "unset"]
count, eng, ind = {}, {}, {}
for path in sorted(glob.glob("kernels/*.py")):
    for call in extract_calls(open(path).read()):
        m = re.search(r"dge_mode\s*=\s*([\w.]+)", call)
        mode = m.group(1).split(".")[-1] if m else "unset"
        count[mode] = count.get(mode, 0) + 1
        eng[mode] = eng.get(mode, 0) + ("engine=" in call)
        ind[mode] = ind.get(mode, 0) + ("indirect_dim" in call)
print(f"total dma_copy calls = {sum(count.values())}")
print(f"{'dge_mode':10} {'count':>5} {'with_engine':>12} {'with_indirect_dim':>18}")
for k in modes:
    print(f"{k:10} {count.get(k,0):5} {eng.get(k,0):12} {ind.get(k,0):18}")
EOF
```
:::

コマンドの結果の一例を示す。`total dma_copy calls` はこの本のカーネル全体の `dma_copy` の呼び出しの数、`count` は `dge_mode` ごとの件数、`with_engine` はそのうち `engine=` という引数が付いている件数、`with_indirect_dim` は `src` に渡す `.ap(...)` の中に `indirect_dim` という引数が付いている件数である。

```text
total dma_copy calls = 81
dge_mode    count with_engine with_indirect_dim
hwdge          11           11                   0
swdge           3            0                   3
none            0            0                   0
unset          67            0                   0
```

:::message
**穴埋め問題**: 結果を読んで、空欄を埋めよう。

方式を書いていない `unset` の呼び出しは［ア］件である。`engine=` が付いた呼び出しは［イ］件で、`hwdge` 以外の行では［ウ］件だから、この引数は `hwdge` だけで使われている。`indirect_dim` が付いた呼び出しは、すべて［エ］の行にある。添字の値は実行するまで分からないので、実行前に記述子を作る［オ］の方式は使えない。
:::

:::details 答えと解説
［ア］は 67、［イ］は 11、［ウ］は 0、［エ］は `swdge`、［オ］は `none` である。

キューを選ぶ `engine=` という引数は、`hwdge` の 11 件すべてに付いていて、ほかの方式には一度も現れない。`hwdge` は Sync か ScalarE の命令の列から DGE の回路を呼ぶ方式なので、どちらの列から呼ぶかを選べるのは道理に合う。一方、`indirect_dim` が付く 3 件はすべて `swdge` で、実行時に別のテンソルから読んだ添字をもとにアドレスを計算する読み出しである。読み出す場所が添字で決まるので、実行前に記述子を作っておく `none` は使えない。`hwdge` も実行時に記述子を作るが、この本では、添字を読んで場所を 1 つずつ計算する仕事を、プログラムを実行できる GpSimd に任せている。`unset` の呼び出しは、方式を指定していないことだけが分かり、実際に使われた方式はこの表からは分からない。
:::

# 結果の考察

データを運ぶ時間は、運ぶ量だけでは決まらない。DMA エンジンは、どこからどこへ何バイト運ぶかを書いた記述子を受け取って、はじめて動き出す。だから 1 回の転送には、データを流す時間のほかに、記述子を用意して起動する時間がかかる。

記述子の作り方には、それぞれ得意な場面がある。運ぶ場所が前もって決まっていれば、実行前に作っておける。場所が計算の途中で決まるなら、実行中に作るしかない。その仕事を汎用の演算器に任せれば複雑な場所の計算ができ、専用の回路に任せれば演算器の手をふさがずに済む。この本のカーネルでも、起動のキューを選ぶ指定と、添字で場所を決める指定は、それぞれ決まった方式と一緒に使われていた。

ただし、コードを読んで分かるのは、書き手が何を指定したかまでである。時間の違いは測らなければ分からない。小さな転送を何度も出すと、運ぶ時間より準備の時間が目立つはずである。第 14 章 では、転送の大きさと起動のキューの数を変えて、この予想を実機で確かめる。
