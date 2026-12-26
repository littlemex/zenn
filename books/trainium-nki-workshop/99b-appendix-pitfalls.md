---
title: "付録 B: はまりどころ"
---

# はじめに

この付録は、NKI のカーネルを書いて動かすときと、PyTorch から FP8 を使おうとするときに、実機で実際に踏んだ失敗を集めたものである。エラーの文面から原因を読み違えやすいものと、コマンドが成功したように見えて結果が得られないものがある。1 つずつ、何をしたら何が起きたか、本当の原因は何か、どう直すかの順に書く。

確かめた環境は、trn2.3xlarge の 1 台で動かした、Neuron SDK 2.34.0 のコンテナのイメージ `public.ecr.aws/neuron/torch-neuronx:2.14.3.1-neuronx-py314-sdk2.34.0-ubuntu26.04` である。パッケージのバージョンは `nki` 0.8.0、`neuronx-cc` 2.29、`torch-neuronx` 2.14.3.1、`torchao-neuron` 0.18.0、`neuron-explorer` 2.34.0 である。バージョンが変わると、ここに書いた振る舞いも変わりうる。

# NKI を import する

古い資料には `import neuronxcc.nki as nki` と書いたものがある。この SDK でそう書くと、次のエラーで止まる。

```text
ModuleNotFoundError: No module named 'neuronxcc.nki'
```

NKI はコンパイラの `neuronxcc` の一部ではなくなり、`nki` という独立した pip のパッケージになった。この本のカーネルと同じく、トップレベルから import する。

```python
import nki
import nki.isa as nisa
import nki.language as nl
```

# タイルの型を変える

`nl.load` で読んだ FP32 のタイルを FP8 にしようとして、NumPy の配列と同じ感覚で `tile.astype(...)` と書くと、次のエラーになる。

```text
AttributeError: 'NkiTensor' object has no attribute 'astype'
```

NKI のタイルには `.astype()` のメソッドが無い。型を変えるときは、変えたい型で新しいタイルを確保し、`nisa.tensor_copy` でコピーする。コピー元とコピー先の型が違えば、コピーの途中で型が変わる。

```python
lhs = nl.ndarray(lhs_fp32.shape, dtype=nl.float8_e4m3, buffer=nl.sbuf)
nisa.tensor_copy(dst=lhs, src=lhs_fp32)
```

# nc_matmul は結果を返さない

`psum = nisa.nc_matmul(lhs, rhs)` のように、結果を受け取る形で 2 つの引数を渡すと、次のエラーになる。

```text
TypeError: nc_matmul() missing 1 required positional argument: 'moving'
```

`nc_matmul` の引数は `nc_matmul(dst, stationary, moving, ...)` の順である。`dst` は結果の書き込み先、`stationary` と `moving` は掛け合わせる 2 つの入力で、結果は戻り値ではなく、最初の引数の `dst` に書き込まれる。2 つだけ渡すと `lhs` が `dst` に、`rhs` が `stationary` に入り、`moving` が足りなくなる。PSUM に書き込み先のタイルを確保してから渡す。

```python
psum = nl.ndarray([m, n], dtype=nl.float32, buffer=nl.psum)
nisa.nc_matmul(dst=psum, stationary=lhs, moving=rhs)
```

PSUM の結果は、NKI のドキュメントの例と同じく、一度 SBUF にコピーしてから `nl.store` で HBM に書き出す。

# よく似た名前の FP8 の型

FP8 の E4M3 には、ここで区別の要る 2 つの形式があり、表せる範囲が違う。1 つは NKI の `nl.float8_e4m3` で、最大の値は 240 である。もう 1 つは業界の標準の OCP が決めた `float8_e4m3fn` で、最大の値は 448 である。PyTorch の `torch.float8_e4m3fn` は後者に当たる。ビット数は同じ 8 でも、ビットの読み方が違う別の型である。

trn2 の NeuronCore-v3 で `nc_matmul` に 3 つの FP8 の型を渡すと、`nl.float8_e4m3` と `float8_e5m2` は動き、`float8_e4m3fn` はコンパイルの前に次のエラーで拒否される。

```text
AssertionError: nc_matmul stationary dtype float8_e4m3fn not supported. Valid: ('float8_e4m3', 'float8_e5m2', 'bfloat16', 'float16', 'tfloat32', 'float32')
```

動いた 2 つが本当に FP8 のまま掛け算されているかは、`neuron-explorer` でコンパイル後の命令を見れば確かめられる。MATMUL の命令の入力の型が、`nl.float8_e4m3` では `fp8e4`、`float8_e5m2` では `fp8e5` になっていた。`nc_matmul` の命令には、FP8 の型のまま入力が渡っていた。

| 渡した型 | 結果 | 命令の入力の型 |
|---|---|---|
| `nl.float8_e4m3` | 動く | `fp8e4` |
| `float8_e5m2` | 動く | `fp8e5` |
| `float8_e4m3fn` | コンパイルの前に拒否 | なし |

NKI のドキュメントは、`float8_e4m3fn` を NeuronCore-v4 から使える型としている。trn2 で FP8 の行列積を使うときは `nl.float8_e4m3` か `float8_e5m2` を使う。第 55 章 の測定で NumPy の側に `ml_dtypes.float8_e4m3` を使ったのは、この理由による。

# nki.execute が「この環境では使えない」と言う

`nki.execute()` でカーネルを動かそうとすると、Neuron のデバイスが付いた amd64 の Linux の上なのに、次のエラーになることがある。

```text
ImportError: nki.runtime is not available on this platform. The Neuron Runtime (libnrt) is only shipped for amd64 Linux. Compile NKI kernels on any platform, but execute them on an amd64 Linux host with a Neuron accelerator attached.
```

文面とは違い、環境は対応している。`import nki.runtime` を直接試すと、本当の原因が出る。

```text
raise ImportError("WRONG PACKAGE. Please install the package from Neuron Repository - pip.repos.neuron.amazonaws.com")
```

`nki` は、カーネルを NeuronCore で動かすのに `nrtpy` というパッケージを使う。ところが公開の PyPI には、同じ名前の別のパッケージが置かれている。これは import されると上の例外を投げるだけのもので、pip がこちらを選ぶと、`nki.runtime` はその例外を「この環境では使えない」という文面に置き換えて返す。Neuron の pip のリポジトリを足して、本物を入れる。`--index-url` で置き換えると NumPy などの他の依存が見つからなくなるので、`--extra-index-url` で足す。

```bash
pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80
```

付録 A「ワークショップの環境を用意する」で Pod に `nrtpy` を入れているのは、このためである。

# neuron-explorer がコアを取れない

`nki.execute()` でカーネルを動かした Python のプロセスから、子プロセスとして `neuron-explorer capture` を呼ぶと、次のエラーで止まる。

```text
ERROR   NRT:nrt_allocate_neuron_cores   Logical Neuron Core(s) not available - Requested:4 Available:0 (cores busy, ret=-16)
```

`nki.execute()` を呼んだプロセスは、生きている間ずっと論理 NeuronCore をすべて握ったままでいる。その子プロセスの `capture` には、親が手放していないコアが回ってこない。カーネルを動かして NEFF を確かめるプロセスと、`neuron-explorer` でプロファイルを取るプロセスを分け、前のプロセスが終わってから次を起動する。

# プロファイルの中身が空になる

`neuron-explorer capture` に `--profile-nth-exec=1` を付けると、`capture` も、続く `view --ingest-only` も成功するのに、命令の表が書き出されない。1 回目の実行はウォームアップとして扱われ、プロファイルにほとんど何も残らないためである。同じ入力でカーネルを 2 回動かし、`--profile-nth-exec=2` で 2 回目を取る。

# 命令の表のファイル名

`neuron-explorer view --ingest-only` で取り込んだ後、ドキュメントにある `Instruction.parquet` を開こうとすると、ファイルが見つからない。このバージョンの `neuron-explorer` は、一部の表を `Instruction_0.parquet` のように番号の付いたファイル名で書き出し、`Flow` の表は `Flow_0.parquet` から `Flow_8.parquet` までの 9 つに分かれていた。`Summary.parquet` や `Metadata.parquet` は番号の無い 1 つのファイルだった。ファイル名を決め打ちせず、`Instruction*.parquet` に一致するファイルをすべて読んでつなげる。次のコードの `profile_dir` は、取り込んだプロファイルのディレクトリである。

```python
import glob
import pandas as pd

files = sorted(glob.glob(f"{profile_dir}/Instruction*.parquet"))
inst = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
```

# PyTorch から FP8 で学習しようとする

TensorE が FP8 のまま掛け算できるからといって、PyTorch から FP8 で学習できるとは限らない。torchao で FP8 の学習をする方法を trn2 で試すと、FP8 で掛け算する学習は 1 つも回らなかった。失敗の仕方はそれぞれ違う。

1 つ目は、torchao の `convert_to_float8_training` を既定の設定のまま使う方法である。`torch_neuronx` の `torch._scaled_mm` が、次のエラーで設定を拒否する。

```text
NotImplementedError: torch._scaled_mm on Neuron does not support this tensorwise or rowwise configuration (an unsupported fp8 dtype, out_dtype, scale dtype, or scale shape). Use float32 tensorwise or rowwise scales, or float8_e8m0fnu MXFP8 scales.
```

torchao の既定の設定は、順向きの計算の入力と重みを `float8_e4m3fn` にする。「よく似た名前の FP8 の型」の節で見たとおり、この形式は trn2 では使えないので、`torch_neuronx` の `_scaled_mm` が拒否する。FSDP2 で包んでも包まなくても、同じエラーになる。

1 つ目の方法は、型を `float8_e5m2` に変えても FP8 の掛け算にはならない。入力の型を `float8_e5m2` にし、エラーの文面が勧める FP32 のスケールを使うと、`_scaled_mm` は通る。ところが、通ったからといって FP8 で掛け算したわけではない。`torch_neuronx` は、この形の `_scaled_mm` を、FP8 の値を FP32 に戻してから FP32 で掛ける計算に置き換える。[ソースの置き換えの表](https://github.com/aws-neuron/torch-neuronx/blob/b3b0a823a6c4a0d33c3c01c425f38818b25a266d/torch_neuronx/neuron_dynamo_backend/decompositions.py#L13476-L13482)と、[掛け算の行](https://github.com/aws-neuron/torch-neuronx/blob/b3b0a823a6c4a0d33c3c01c425f38818b25a266d/torch_neuronx/neuron_dynamo_backend/decompositions.py#L13518)の `mat1.to(torch.float32) @ mat2.to(torch.float32)` がそれである。

torchao の入力、重み、勾配のすべてを `float8_e5m2` にした設定でも、学習はエラー無く回った。ただし、この学習で記録した `aten.mm`、`aten.addmm`、`aten.linear` は、どれも BF16 のテンソルの上で行われていた。

2 つ目は、torchao の `MXFP8Linear` を `kernel_preference="AUTO"` で使う方法で、`AssertionError: needs triton` で止まる。GPU 向けの Triton のカーネルに回ろうとし、Neuron の環境には Triton が無いためである。

3 つ目は、`MXFP8Linear` を `kernel_preference="NEURON"` で使う方法で、次のエラーで止まる。

```text
AttributeError: '_OpNamespace' 'neuron' object has no attribute 'fused_quantize_mx_scaled_mm_nki'
```

`torchao-neuron` は、チップが Trainium3 のときだけこのオペレーターを登録する。trn2 ではオペレーターそのものが存在しない。第 56 章 で見たとおり、MXFP8 の行列積は Trainium3 から使える。

| 使い方 | 止まる場所 | 原因と結果 |
|---|---|---|
| `convert_to_float8_training` の既定 | `torch_neuronx` の `_scaled_mm` | `float8_e4m3fn` は trn2 で使えない |
| すべてを `float8_e5m2` にした設定 | 止まらない | 記録した掛け算は BF16 のテンソルの上 |
| `MXFP8Linear` の `AUTO` | torchao の Triton のカーネル | Triton が無い |
| `MXFP8Linear` の `NEURON` | `torchao-neuron` のオペレーターの登録 | Trainium3 だけで登録される |

TensorE は `nl.float8_e4m3` と `float8_e5m2` を FP8 のまま掛けられるが、ここで試した PyTorch の使い方は、どれもその掛け算に届かなかった。trn2 で FP8 のまま掛けるには、この本のように NKI でカーネルを書き、`nl.float8_e4m3` か `float8_e5m2` を `nc_matmul` に渡す。同じ環境で、BF16 の学習と、FP32 の重みを保ちながら BF16 で計算する学習は、どちらも最後まで動いた。

# まとめ

この付録の失敗には、エラーの文面だけでは本当の原因が分からないものがあった。`nki.execute()` のエラーは pip の依存の取り違えから、FP8 の学習の失敗は形式の対応、Triton の不足、オペレーターの登録から来ていた。エラーの文面だけで「この環境では使えない」と決めず、関係するモジュールを直接 import して確かめる。逆向きの落とし穴もあり、エラーが出ずに回ったことは FP8 で計算した証拠にならない。エラーが出ないことだけで「使えた」と決めず、実際に何が動いたかを、呼ばれた演算の記録や命令の表で確かめる。
