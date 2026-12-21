---
title: "DMA の命令と、起動の仕方による違い"
---

# はじめに

演算器は HBM を直接読めない。TensorE も ScalarE も VectorE も、読むのはチップの上の SBUF と PSUM だけである。そのため、どのカーネルも最初に HBM から SBUF へデータを運び、最後に SBUF から HBM へ結果を書き戻す。厨房の例えでは、運び手は倉庫から材料を取ってくるだけで、自分では調理をしない。チップでも同じで、HBM と SBUF の間を運ぶのは DMA という専用の係であり、計算をする演算器とは別の存在である。DMA は Direct Memory Access を略した名前で、演算器の手を借りずにメモリの間でデータを写す仕組みを指す。

第 12 章 で見た起動の費用には、カーネルの起動そのものと、DMA の命令ごとにかかる固定の時間が混ざっていた。この章では、DMA の命令がどんな部品で組み立てられているかを見て、起動の仕方によって何が変わるかを整理する。第 14 章 では、この整理をもとに、1 回の転送の大きさと起動のキューの数を変えて実際に時間を測る。

# DMA の命令と、それを組み立てる部品

NKI では、HBM と SBUF の間の転送も、SBUF と SBUF の間の転送も、`nisa.dma_copy(dst=..., src=...)` という 1 つの命令で書く。`dst` が書き込み先で、`src` が読み出し元である。

実際にデータを運ぶ回路を、この章では DMA エンジンと呼ぶ。DMA エンジンは、どこからどこへ何バイトを運ぶかを書いた、英語で descriptor と呼ぶ記述子を読んで転送する。記述子を誰が作るかで [3 つの方式](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.dma_copy.html)があり、引数 `dge_mode` で選べる。DGE は Descriptor Generation Engine を略した名前で、記述子を作る部品を指す。

| `dge_mode` | 記述子を作るもの | 作る時 |
|---|---|---|
| `none` | Neuron Runtime | カーネルを実行する前に作って HBM に置く |
| `swdge` | GpSimd という汎用の演算器 | `dma_copy` の命令を実行するとき |
| `hwdge` | Sync か ScalarE の命令の列から呼ばれる DGE の回路 | `dma_copy` の命令を実行するとき |

`hwdge` を選ぶときは、引数 `engine` で、どちらの命令の列から DMA を起動するかを決める。`nisa.engine.sync` は Sync という起動専用の命令の列で、`nisa.engine.scalar` は ScalarE の命令の列である。以下では、この命令の列を起動のキューと呼ぶ。

DMA エンジンは Trainium2 のチップに [128 個あり、NeuronCore-v3 1 個にはふつう 16 個が割り当てられる](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)。NeuronCore-v3 1 個は [DGE を 2 個持ち、DGE が記述子を作るのに約 600 ns かかる](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium2_arch.html)。この 2 個と 600 ns という数字が、あとの測定の読み方の鍵になる。

![記述子を作る 3 つの方式と DMA エンジン。none・swdge・hwdge のそれぞれが記述子をどこで作り DMA エンジンへ渡すかを示し、DMA エンジンが HBM と SBUF の間を読み書きする](https://raw.githubusercontent.com/littlemex/figures/refs/heads/zenn/books/trainium-nki-workshop/zenn/books/trainium-nki-workshop/dma-engines-ja.png)
*図 13-1: 記述子を作る 3 つの方式と DMA エンジン*

SBUF と HBM の間で運ぶときは、[パーティションの次元を理想的には 128 に、自由な次元を 4 KiB 以上にする](https://awsdocs-neuron.readthedocs-hosted.com/en/v2.33.1/nki/guides/architecture/trainium_inferentia2_arch.html)ことが勧められている。転送ごとの固定の負担を、まとめて運ぶ量で薄めるのがその理由である。第 14 章 と 第 16 章 の測定は、この指針がどの程度効くかを数字で確かめる。

# ワークショップ: 記述子を作る方式をコードから数える

:::message alert
**目標**: 起動のキューを選べる `engine=` という引数が `hwdge` の呼び出しにしか現れず、実行時に計算したアドレスを読む `dma_copy` には `swdge` が使われるという、この章で説明した使い分けを、この本のカーネルの実際のコードから確かめる。
:::

:::message
**問い**: `kernels/` の中の `dma_copy` の呼び出しを `dge_mode` ごとに数え、`engine=` という引数がどの `dge_mode` と一緒に現れるかを調べるには、何を grep すればよいだろうか。
:::

:::details 答えの一例
`dge_mode=` という文字列を含む行を `kernels/*.py` から探し、`nisa.dge_mode.hwdge` と `nisa.dge_mode.swdge` のどちらであるかで数える。`dge_mode` を書いていない呼び出しは、残りの数として引けば `none` にあたる数になる。そのうえで、`hwdge` の行に `engine=` が付いているか、`swdge` の行に間接アドレス用の `indirect_dim` という引数が付いているかを数える。`dge_mode=` が `dma_copy` と違う行に書かれている呼び出しもあるので、grep だけでなく、`nisa.dma_copy(` の `(` から対応する `)` までを 1 つのまとまりとして読む必要がある。
:::

:::details テストコマンド
付録の章の準備が終わった trn2.48xlarge の上で、そのまま貼って流す。カーネルは動かさず、ソースコードだけを読む。

```bash
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop
grep -c "dma_copy(" kernels/*.py
grep -n "dge_mode=" kernels/*.py
```

```bash
python3 - <<'EOF'
import glob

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

total = hwdge = swdge = none = 0
hwdge_with_engine = 0
swdge_with_indirect = 0
for path in sorted(glob.glob("kernels/*.py")):
    for call in extract_calls(open(path).read()):
        total += 1
        if "dge_mode=nisa.dge_mode.hwdge" in call:
            hwdge += 1
            hwdge_with_engine += "engine=" in call
        elif "dge_mode=nisa.dge_mode.swdge" in call:
            swdge += 1
            swdge_with_indirect += "indirect_dim" in call
        else:
            none += 1
print(f"total dma_copy calls = {total}")
print(f"{'dge_mode':10} {'count':>5} {'with_engine':>12} {'with_indirect_dim':>18}")
print(f"{'hwdge':10} {hwdge:5} {hwdge_with_engine:12} {'-':>18}")
print(f"{'swdge':10} {swdge:5} {'-':>12} {swdge_with_indirect:18}")
print(f"{'none':10} {none:5} {'-':>12} {'-':>18}")
EOF
```
:::

コマンドの結果の一例を示す。`total dma_copy calls` はこの本のカーネル全体の `dma_copy` の呼び出しの数、`count` は `dge_mode` ごとの件数、`with_engine` はそのうち `engine=` という引数が付いている件数、`with_indirect_dim` は `indirect_dim` という引数が付いている件数である。

```text
total dma_copy calls = 81
dge_mode    count with_engine with_indirect_dim
hwdge          11           11                  -
swdge           3            -                  3
none           67            -                  -
```

:::message
**穴埋め問題**: 結果を読んで、空欄を埋めよう。

`dge_mode` を明示していない呼び出しは全体の 81 件中［ア］件で、残りは `hwdge` が 11 件、`swdge` が［イ］件である。`engine=` という引数が付いている呼び出しは［ウ］件で、そのすべてが `dge_mode`［エ］の呼び出しである。`indirect_dim` という引数が付いている呼び出しは［オ］件で、そのすべてが `dge_mode`［カ］の呼び出しである。
:::

:::details 答えと解説
［ア］は 67、［イ］は 3、［ウ］は 11、［エ］は `hwdge`、［オ］は 3、［カ］は `swdge` である。

キューを選ぶ `engine=` という引数は、`hwdge` の 11 件すべてに付いていて、ほかの 2 つの方式には一度も現れない。`hwdge` は Sync か ScalarE の命令の列から DGE の回路を呼ぶ方式なので、どちらの列から呼ぶかを選べるのは道理に合う。一方、`indirect_dim` が付く 3 件はすべて `swdge` で、実行時に別のテンソルから読んだ添字をもとにアドレスを計算する読み出しである。このような読み出しは、カーネルを実行する前にアドレスを決めておけないので、GpSimd がそのつど記述子を作る `swdge` でなければ書けない。残りの 67 件は `dge_mode` を指定していない呼び出しで、アドレスが実行前から分かっている最も単純な読み書きがほとんどを占めている。
:::

# 結果の考察

この章の本質は、演算器が直接読めない HBM との間のデータのやり取りを、専用の運び役である DMA が一手に引き受けていて、その運び方にも選べる幅があるということである。DMA が実際に転送するには、どこからどこへ何バイト運ぶかを書いた記述子が要り、それを誰が、いつ作るかで DMA を起動する仕方が変わる。ハードウェアの回路に記述子を作らせる方式を選ぶと、起動そのものをどの命令の列から出すかも選べるようになり、列を増やせば記述子を作る仕事を分担できる。ワークショップで確かめたとおり、この本のカーネルでも、起動のキューを選ぶ引数は列から呼ぶ方式にしか付かず、実行時にしかアドレスが決まらない読み出しだけが別の方式を使っていて、使い分けはコードのうえでも一貫している。それでも、この選び方の違いが、同じ量を運ぶときの時間にどう効くかは、まだ数字では確かめていない。第 14 章 では、実際に転送の大きさと起動のキューの数を変えて測り、この選び方の違いがどんな場合に時間を左右するかを確かめる。
