---
title: "付録: ワークショップの環境を用意する"
---

# はじめに

各章のワークショップは、Amazon EKS のクラスタに立てた作業用の Pod に向けて、手元の端末から `kubectl exec` でコマンドを流す形で書いてある。この付録は、その状態までを 1 回だけ用意する手順である。用意するのは、Trainium のノードグループを持つ EKS クラスタと、ワークショップのコードとコンテナのイメージを持つ作業用の Pod の 2 つである。

クラスタとノードグループは、ワークショップと同じリポジトリの [architectures/amazon-eks](https://github.com/littlemex/awsome-aws-neuron/tree/341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5/architectures/amazon-eks) にある 2 本のスクリプトで作る。どちらも CloudFormation のスタックを作るだけなので、消すときもスタックを消せばよい。作業用の Pod は受け付けるポートを開けない。手元の端末からは `kubectl exec` だけで使う。

この付録のコマンドは、最初に決める 4 つの環境変数だけで動く。ほとんどの章は、1 チップの trn2.3xlarge で流せる。64 個の論理コアを同時に動かす 第 58 章 と、チップの間の集団通信を測る 第 59 章 と 第 60 章 だけが、16 チップの trn2.48xlarge が要る。その章の前に `INSTANCE_TYPE` を変えて、ノードグループと Pod を作り直す。

```bash
export AWS_REGION=ap-south-2
export CLUSTER_NAME=nkiw
export NODE_AZ=ap-south-2b
export INSTANCE_TYPE=trn2.3xlarge
```

# 空きを確かめる

:::message alert
**目標**: 選んだアベイラビリティーゾーンに、`INSTANCE_TYPE` のインスタンスの空きがあることを、クラスタを作る前に確かめる。
:::

手元の端末で AWS CLI と `kubectl` が使え、VPC、EKS、IAM、Lambda、CodeBuild、CloudFormation のリソースを作れる権限があることを前提にする。trn2.3xlarge を提供しているリージョンは少ない。1 つ目のコマンドで、そのリージョンのどのアベイラビリティーゾーンが trn2.3xlarge と trn2.48xlarge を提供しているかを確かめ、`NODE_AZ` を選ぶ。

```bash
aws ec2 describe-instance-type-offerings --region "$AWS_REGION" --location-type availability-zone --filters "Name=instance-type,Values=trn2.3xlarge,trn2.48xlarge" --query 'InstanceTypeOfferings[*].[InstanceType,Location]' --output table
```

提供していることと、今そこに空きがあることは別である。空きの無いアベイラビリティーゾーンでクラスタとノードグループを作ると、失敗に気づくまでに数十分かかる。2 つ目のコマンドは、1 台分の容量の予約を作れるかを試し、作れたらすぐに取り消す。予約は持っている間だけ料金がかかるので、すぐ取り消せばほとんどかからない。

```bash
RES_ID=$(aws ec2 create-capacity-reservation --region "$AWS_REGION" --instance-type "$INSTANCE_TYPE" --instance-platform Linux/UNIX --availability-zone "$NODE_AZ" --instance-count 1 --instance-match-criteria open --query 'CapacityReservation.CapacityReservationId' --output text 2>&1) && echo "[OK] capacity available: $RES_ID" && aws ec2 cancel-capacity-reservation --region "$AWS_REGION" --capacity-reservation-id "$RES_ID" || echo "[NG] no capacity in $NODE_AZ for $INSTANCE_TYPE: $RES_ID"
```

`[NG]` が出たら、別のアベイラビリティーゾーンか別のリージョンに変えて試す。`[OK]` が出たところでクラスタを作る。

# クラスタとノードグループを作る

:::message alert
**目標**: `INSTANCE_TYPE` のノードを 1 台持つ EKS クラスタを作る。
:::

:::details クラスタを作るコマンド
1 つ目のブロックで、リポジトリを手元に取得する。

```bash
git clone https://github.com/littlemex/awsome-aws-neuron.git ~/awsome-aws-neuron
cd ~/awsome-aws-neuron && git checkout 341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5
cd architectures/amazon-eks
```

2 つ目のブロックで、VPC とクラスタを作る。最後の 1 行は、あとで作業用の Pod に当てるネットワークポリシーを、クラスタのネットワークの部品である VPC CNI に守らせる設定である。

```bash
./0.deploy-cluster.sh
aws eks update-addon --cluster-name "$CLUSTER_NAME" --region "$AWS_REGION" --addon-name vpc-cni --configuration-values '{"enableNetworkPolicy":"true"}'
```

3 つ目のブロックで、`INSTANCE_TYPE` からノードグループの名前と、Pod に渡す Neuron のデバイスの数などを決める。`INSTANCE_TYPE` を変えたときは、このブロックから流し直す。

```bash
NODE_GROUP=neuron-${INSTANCE_TYPE//./-}
case "$INSTANCE_TYPE" in
  trn2.3xlarge) NEURON_DEVICES=1; POD_CPU=1; POD_MEMORY=2Gi; POD_DISK=20Gi ;;
  trn2.48xlarge) NEURON_DEVICES=16; POD_CPU=4; POD_MEMORY=8Gi; POD_DISK=40Gi ;;
esac
echo "$NODE_GROUP $NEURON_DEVICES"
```

4 つ目のブロックで、ノードを 1 台持つノードグループを作る。スポットの空きが無いときは、`CAPACITY_TYPE=ON_DEMAND` に変えて流し直す。trn2.48xlarge は Capacity Block で押さえて使うので、このブロックではなく、後の「trn2.48xlarge を使う章の前に」の手順で作る。

```bash
NODE_GROUP="$NODE_GROUP" INSTANCE_TYPE="$INSTANCE_TYPE" CAPACITY_TYPE=SPOT ./1.add-neuron-nodegroup.sh
```

コマンドの最後に、ノードの一覧が出る。`NEURON` の列が Pod に渡せる Neuron のデバイスの数で、`NEURON_DEVICES` と同じ数が出ればよい。
:::

# 作業用の Pod を立てる

:::message alert
**目標**: ワークショップのコードとコンテナのイメージを持つ作業用の Pod を立て、いちばん小さいケースが動くことを確かめる。
:::

:::details 作業用の Pod を立てるコマンド
1 つ目のブロックで、作業用の Pod `nkiw-bench` を立てる。最初に動く `fetch-repo` のコンテナが、コミットを固定してリポジトリを取得する。Pod の中では、取得したリポジトリが読み取り専用の `/w` に、各章の結果が `/r` に置かれる。`nodeSelector` で、`INSTANCE_TYPE` のノードにだけ載せる。

```bash
kubectl delete pod nkiw-bench --ignore-not-found
kubectl apply -f - <<EOF
apiVersion: v1
kind: Pod
metadata:
  name: nkiw-bench
  labels:
    app: nkiw-bench
spec:
  restartPolicy: Never
  nodeSelector:
    node.kubernetes.io/instance-type: $INSTANCE_TYPE
  tolerations:
    - key: aws.amazon.com/neuron
      operator: Exists
      effect: NoSchedule
  initContainers:
    - name: fetch-repo
      image: alpine/git@sha256:0d9a3a551058dba37ea77757955d3e834442ccf8540783671cc25c0d97957894
      command: ["sh", "-c", "git clone https://github.com/littlemex/awsome-aws-neuron.git /w-init && git -C /w-init checkout 341e35ee1bcbd8616a3bb1cf897b54ebfcd98ae5"]
      volumeMounts:
        - {name: repo, mountPath: /w-init}
  containers:
    - name: bench
      image: public.ecr.aws/neuron/pytorch-inference-vllm-neuronx@sha256:b9a9015b75a0fe6a2e46cce4c355f032979f507054ba33716e10b945d971e49b
      command: ["sleep", "infinity"]
      volumeMounts:
        - {name: repo, mountPath: /w, readOnly: true}
        - {name: results, mountPath: /r}
      resources:
        requests: {cpu: "$POD_CPU", memory: $POD_MEMORY, ephemeral-storage: $POD_DISK}
        limits: {aws.amazon.com/neuron: $NEURON_DEVICES}
  volumes:
    - {name: repo, emptyDir: {}}
    - {name: results, emptyDir: {}}
EOF
kubectl wait --for=condition=ready pod/nkiw-bench --timeout=10m
```

2 つ目のブロックで、Pod の中に nrtpy を 1 回だけ入れ、いちばん小さいケースの `copy_f512` を流す。nrtpy は、ビルドした NEFF を Python から NeuronCore に載せて実行するライブラリである。Pod を作り直したときは、このブロックも流し直す。

```bash
kubectl exec nkiw-bench -- pip install -q --no-deps --extra-index-url https://pip.repos.neuron.amazonaws.com nrtpy==2.36.47+16ab5d80
kubectl exec nkiw-bench -- bash -c "export NEURON_RT_VISIBLE_CORES=0; cd /w/micro-benchmarks/nki-workshop && python3 workshop.py run /r copy_f512 2>/dev/null"
```
:::

結果の一例を示す。trn2.48xlarge の Pod で流したときの出力である。`correct` が `true` なら、コンパイル、デバイスでの実行、NumPy の答えとの照合、時間の計測がすべて通っている。

```text
{"case": "copy_f512", "chapter": "first-kernel", "correct": true, "max_rel_err": 0.0, "device_us_mean": 14.42, "device_us_min": 14.15, "iterations": 20}
```

ここまで通れば、各章のテストコマンドをそのまま貼って流せる。どの章のコマンドも、`nkiw-bench` の中で `workshop.py` にその章のケースの名前を渡し、標準出力に出た JSON を手元の `/tmp` に `tee` で残してから、手元の Python で表に直す。Pod の中の neuron-ls、neuron-explorer、nccom-test は、コンテナのイメージに初めから入っている。

Pod には、ノードの `/opt/aws/neuron/lib` をマウントしない。EKS の Neuron 用の AMI には Neuron のランタイムのライブラリが入っていないので、マウントするとコンテナのイメージが持つライブラリが隠れ、nrtpy が `libnrt.so.1` を読めずに落ちる。

# 安全のための設定

:::message alert
**目標**: クラスタを立てている間、外から入られる口と、Pod からノードの権限を読まれる口を閉じておく。
:::

作業用の Pod は Service も Ingress も作らないので、外から Pod に入る口は無い。それでも、クラスタの API のエンドポイントは、既定ではどこからでも届く。1 つ目のコマンドで、手元の端末の IP アドレスからだけ届くように絞る。

```bash
export MY_CIDR="$(curl -s https://checkip.amazonaws.com)/32"
aws eks update-cluster-config --name "$CLUSTER_NAME" --region "$AWS_REGION" --resources-vpc-config endpointPublicAccess=true,endpointPrivateAccess=true,publicAccessCidrs="$MY_CIDR"
```

Pod の中からは、ノードのインスタンスメタデータの `169.254.169.254` に届き、そこからノードの IAM ロールの認証情報を読めてしまう。2 つ目のコマンドで、Pod から `169.254.169.254` への通信だけを塞ぐ。`pip install` のようなほかの外向きの通信は塞がない。このネットワークポリシーが効くのは、クラスタを作るときの最後の 1 行で VPC CNI の設定を変えてあるからである。

```bash
kubectl apply -f - <<'EOF'
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata:
  name: nkiw-bench-deny-imds
spec:
  podSelector:
    matchLabels:
      app: nkiw-bench
  policyTypes: ["Egress"]
  egress:
    - to:
        - ipBlock:
            cidr: 0.0.0.0/0
            except: ["169.254.169.254/32"]
EOF
kubectl exec nkiw-bench -- bash -c "curl -s -m 5 -o /dev/null -w 'imds %{http_code}\n' -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60'; true"
```

最後の行が `imds 000` なら、塞げている。`imds 200` なら、まだ届いている。

# trn2.48xlarge を使う章の前に

:::message alert
**目標**: 第 58 章、第 59 章、第 60 章 のために、trn2.48xlarge のノードグループを足し、作業用の Pod をそちらに立て直す。
:::

:::details trn2.48xlarge に切り替えるコマンド
1 つ目のブロックで、`INSTANCE_TYPE` を変え、「クラスタとノードグループを作る」の 3 つ目のブロックを流し直す。

```bash
export INSTANCE_TYPE=trn2.48xlarge
NODE_GROUP=neuron-${INSTANCE_TYPE//./-}
NEURON_DEVICES=16; POD_CPU=4; POD_MEMORY=8Gi; POD_DISK=40Gi
```

2 つ目のブロックで、24 時間の Capacity Block の候補を 1 つ探し、値段と開始の時刻を表示する。Capacity Block は、決まった時間だけインスタンスを先払いで押さえる仕組みである。

```bash
OFFER=$(aws ec2 describe-capacity-block-offerings --region "$AWS_REGION" --instance-type trn2.48xlarge --instance-count 1 --capacity-duration-hours 24 --query "CapacityBlockOfferings[?AvailabilityZone=='$NODE_AZ'] | [0].CapacityBlockOfferingId" --output text)
aws ec2 describe-capacity-block-offerings --region "$AWS_REGION" --instance-type trn2.48xlarge --instance-count 1 --capacity-duration-hours 24 --query "CapacityBlockOfferings[?CapacityBlockOfferingId=='$OFFER'].[AvailabilityZone,StartDate,UpfrontFee,CurrencyCode]" --output table
```

3 つ目のブロックで、ノードグループのテンプレートに trn2.48xlarge を足す。このコミットのテンプレートは、受け付けるインスタンスタイプを trn2.3xlarge だけにしてあるので、trn2.48xlarge と、そのデバイスの数の 16 を書き足す。

```bash
perl -pi -e 's/AllowedValues: \[trn2\.3xlarge\]/AllowedValues: [trn2.3xlarge, trn2.48xlarge]/; s/^(    trn2\.3xlarge: \{Devices: "1"\})$/$1\n    trn2.48xlarge: {Devices: "16"}/' assets/eks-add-neuron-nodegroup.yaml
git diff --stat
```

4 つ目のブロックで、表示された候補を買い、開始の時刻を過ぎてからノードグループを作る。買った時間の分の料金は先払いで、途中でやめても戻らない。また、EC2 は予約が終わる時刻の約 30 分前からインスタンスを止め始めるので、測定はその前に終える。

```bash
export CAPACITY_RESERVATION_ID=$(aws ec2 purchase-capacity-block --region "$AWS_REGION" --capacity-block-offering-id "$OFFER" --instance-platform Linux/UNIX --query 'CapacityReservation.CapacityReservationId' --output text)
NODE_GROUP="$NODE_GROUP" INSTANCE_TYPE="$INSTANCE_TYPE" CAPACITY_TYPE=CAPACITY_BLOCK CAPACITY_RESERVATION_ID="$CAPACITY_RESERVATION_ID" ./1.add-neuron-nodegroup.sh
```

ノードができたら、「作業用の Pod を立てる」の 2 つのブロックを上から流し直す。Pod の名前は同じ `nkiw-bench` なので、各章のコマンドは書き換えずに流せる。trn2.3xlarge のノードグループは、別の名前のスタックなので残してよい。
:::

第 58 章 と 第 59 章 と 第 60 章 のコマンドは、どれも 64 個の論理コアを全部使う。前のコマンドが終わる前に次を流すと、2 つが論理コアを取り合って測定が失敗する。`kubectl exec` の接続が途中で切れても、Pod の中の測定は動き続けるので、流し直す前に次のコマンドで何も残っていないことを確かめる。

```bash
kubectl exec nkiw-bench -- bash -c "ps aux | grep -E '[n]ccom-test|[n]euron-bench|[w]orkshop.py' || echo '[OK] nothing running'"
```

# 片付け

:::message alert
**目標**: ワークショップが終わったら、ノードグループ、クラスタ、VPC を消して課金を止める。
:::

:::details 片付けのコマンド
1 つ目のブロックで、trn2.48xlarge のノードグループを消す。trn2.48xlarge の章が終わったら、すぐに消してよい。

```bash
aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-neuron-trn2-48xlarge"
aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-neuron-trn2-48xlarge"
```

2 つ目のブロックで、本を読み終えたら、残りのノードグループ、クラスタ、VPC の順に消す。

```bash
aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-neuron-trn2-3xlarge"
aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-neuron-trn2-3xlarge"
aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$CLUSTER_NAME"
aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$CLUSTER_NAME"
aws cloudformation delete-stack --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-vpc"
aws cloudformation wait stack-delete-complete --region "$AWS_REGION" --stack-name "$CLUSTER_NAME-vpc"
```

3 つ目のブロックで、スタックが残っていないことを確かめる。何も表示されなければ片付いている。

```bash
aws cloudformation list-stacks --region "$AWS_REGION" --stack-status-filter CREATE_COMPLETE UPDATE_COMPLETE DELETE_FAILED --query "StackSummaries[?starts_with(StackName, '$CLUSTER_NAME')].[StackName,StackStatus]" --output text
```
:::
