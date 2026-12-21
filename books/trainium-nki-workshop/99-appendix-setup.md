---
title: "付録: ワークショップの環境を用意する"
---

# はじめに

各章のワークショップは、trn2.48xlarge のインスタンス 1 台の上で、折りたたんだテストコマンドを貼って流すだけで動くように書いてある。この付録は、その状態までを 1 回だけ用意する手順である。用意するのは、Neuron の Deep Learning AMI で起動したインスタンス、`~/awsome-aws-neuron` に置いたワークショップのコード、測定に使うコンテナのイメージの 3 つである。

インスタンスには受け付けるポートを開けず、AWS Systems Manager の Session Manager で入る。Session Manager は、インスタンスの中のエージェントが AWS へ外向きにつなぐ仕組みなので、セキュリティグループで SSH のポートを開ける必要がない。

# インスタンスを起動する

:::message alert
**目標**: trn2.48xlarge を 1 台起動し、Session Manager で入れる状態にする。
:::

手元の端末で、AWS CLI が使えて、EC2 と IAM のリソースを作れる権限があることを前提にする。リージョンは、trn2.48xlarge を提供しているリージョンを選ぶ。この本の測定は us-east-2 で行った。

:::details 起動のコマンド
1 つ目のブロックは、Session Manager のための IAM ロールとインスタンスプロファイルを作る。2 回目以降に流すと、すでにあるというエラーが出るが、そのまま次へ進んでよい。

```bash
export AWS_REGION=us-east-2
export NKIW_ROLE=nkiw-ssm-role
aws iam create-role --role-name "$NKIW_ROLE" --assume-role-policy-document '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name "$NKIW_ROLE" --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam create-instance-profile --instance-profile-name "$NKIW_ROLE"
aws iam add-role-to-instance-profile --instance-profile-name "$NKIW_ROLE" --role-name "$NKIW_ROLE"
```

2 つ目のブロックは、AMI の ID を SSM のパラメータから引き、trn2.48xlarge を提供している Availability Zone の既定のサブネットを選んで起動する。ルートのディスクは、イメージとコンパイルの結果を置くために 500 GiB にする。

```bash
export NKIW_AMI=$(aws ssm get-parameter --name /aws/service/neuron/dlami/multi-framework/ubuntu-24.04/latest/image_id --query Parameter.Value --output text)
export NKIW_AZ=$(aws ec2 describe-instance-type-offerings --location-type availability-zone --filters Name=instance-type,Values=trn2.48xlarge --query 'InstanceTypeOfferings[0].Location' --output text)
export NKIW_SUBNET=$(aws ec2 describe-subnets --filters Name=availability-zone,Values="$NKIW_AZ" Name=default-for-az,Values=true --query 'Subnets[0].SubnetId' --output text)
export NKIW_INSTANCE=$(aws ec2 run-instances --instance-type trn2.48xlarge --image-id "$NKIW_AMI" --subnet-id "$NKIW_SUBNET" --iam-instance-profile Name="$NKIW_ROLE" --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=500,VolumeType=gp3}' --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=nkiw}]' --query 'Instances[0].InstanceId' --output text)
echo "instance $NKIW_INSTANCE in $NKIW_AZ, AMI $NKIW_AMI"
aws ec2 wait instance-status-ok --instance-ids "$NKIW_INSTANCE" && aws ssm start-session --target "$NKIW_INSTANCE"
```
:::

起動が `InsufficientInstanceCapacity` で失敗するときは、その Availability Zone に空きがない。そのときは、[Capacity Blocks for ML](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/ec2-capacity-blocks.html) で期間を決めて容量を買い、`run-instances` にその予約を渡して起動する。

# ワークショップのコードとイメージを置く

:::message alert
**目標**: インスタンスの上に、各章のテストコマンドが前提にするコードとコンテナのイメージを置き、最小のケースが動くことを確かめる。
:::

:::details 準備のコマンド
Session Manager で入ったら、ubuntu のユーザーに切り替えてから流す。1 行目で切り替え、残りで NeuronCore が見えることの確認、コードの取得、イメージの取得、最小のケースの実行を順に行う。

```bash
sudo su - ubuntu
```

```bash
neuron-ls | head -20
git clone https://github.com/littlemex/awsome-aws-neuron.git ~/awsome-aws-neuron
cd ~/awsome-aws-neuron && git checkout 341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5
command -v docker >/dev/null || (sudo apt-get update -q && sudo apt-get install -y -q docker.io)
sudo usermod -aG docker ubuntu && newgrp docker <<'EOF'
docker pull public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b
cd ~/awsome-aws-neuron/micro-benchmarks/nki-workshop && mkdir -p /tmp/nkiw-setup && docker run --rm $(for d in /dev/neuron*; do echo --device=$d; done) -v "$PWD:/w:ro" -v /tmp/nkiw-setup:/r -v /opt/aws/neuron/lib:/opt/aws/neuron/lib:ro -e LD_LIBRARY_PATH=/opt/aws/neuron/lib -e NEURON_RT_VISIBLE_CORES=0 --entrypoint bash public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b -c "pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80 && python3 /w/workshop.py run /r copy_f512 2>/dev/null"
EOF
```
:::

結果の一例を示す。`neuron-ls` の表には、16 個の Trainium2 のデバイスが並ぶ。最後の 1 行が `copy_f512` の結果で、`correct` が `true` なら、コンパイル、デバイスでの実行、NumPy の答えとの照合、時間の計測がすべて通っている。`device_us_mean` はデバイスの時計で測った平均の時間で、約 16 µs はほぼ起動の時間である。

```text
{"case": "copy_f512", "chapter": "first-kernel", "correct": true, "max_rel_err": 0.0, "device_us_mean": 15.88, "device_us_min": 15.6, "iterations": 20}
```

ここまで通れば、各章のテストコマンドはそのまま貼って流せる。コマンドはどれも、コンテナの中で `workshop.py run` にその章のケースの名前を渡し、出てきた JSON を手元の Python で表に直す形になっている。

# 片付け

:::message alert
**目標**: ワークショップが終わったら、インスタンスを止めて課金を止める。
:::

:::details 片付けのコマンド
インスタンスを起動した手元の端末で流す。`NKIW_INSTANCE` は起動のときに設定した変数である。インスタンスを終了すると、ルートのディスクも一緒に消える。

```bash
aws ec2 terminate-instances --instance-ids "$NKIW_INSTANCE" && aws ec2 wait instance-terminated --instance-ids "$NKIW_INSTANCE" && echo terminated
```
:::
