#!/usr/bin/env bash
# A Docker host on EC2 for an RL run whose trainer, vLLM and harness sit on a rented GPU box (sandbox=vast_dock, ssh
# alias gm-dock on the GPU box), in any region. Renting costs money: the go and the spend cap are in
# docs/fast_step.md; terminate the host the moment its test ends.
#
# usage: bash training/verl_ext/env/ec2_dock.sh up <region> [type=c6a.16xlarge] [disk GB=1000]   SPOT=1 for spot,
#                                                                 SUBNET=subnet-... for one availability zone
#        bash training/verl_ext/env/ec2_dock.sh allow <region> <ip>          let one more address reach port 22
#        bash training/verl_ext/env/ec2_dock.sh down <region> <instance-id>  terminate (the volume goes with it)
#        bash training/verl_ext/env/ec2_dock.sh list <region>                our hosts there, with their volumes
# up: makes what the region lacks (key pair gm-fast = ~/.ssh/vast_rlbox.pub, security group gm-fast-dock with port 22
#   open to this machine's address only), launches the newest Ubuntu 24.04 AMI on a gp3 volume (16,000 IOPS,
#   1,000 MB/s, deleted on termination) tagged gm=fast-step, and lets root log in with the same key, so the rest is
#   the rented-VM path unchanged:
#       bash kits/swe-agent/remote/dock_setup.sh root@<ip> 22 <gpu user@host> <gpu port>
#   after `allow <region> <the GPU box's outbound address>`. AWS creds come from .env.
set -euo pipefail
cd "$(dirname "$0")/../../.."
set -a; . ./.env; set +a
CMD=${1:?up, allow, down or list}; R=${2:?region}
KEY=${SSH_KEY:-$HOME/.ssh/vast_rlbox}
sg() { aws ec2 describe-security-groups --region "$R" --filters Name=group-name,Values=gm-fast-dock \
         --query 'SecurityGroups[0].GroupId' --output text; }
allow() { aws ec2 authorize-security-group-ingress --region "$R" --group-id "$1" --protocol tcp --port 22 \
            --cidr "$2/32" --query Return --output text 2>&1 | grep -v InvalidPermission.Duplicate || true; }
case $CMD in
  up)
    T=${3:-c6a.16xlarge}; GB=${4:-1000}
    aws ec2 describe-key-pairs --region "$R" --key-names gm-fast >/dev/null 2>&1 || aws ec2 import-key-pair \
      --region "$R" --key-name gm-fast --public-key-material "fileb://$KEY.pub" --query KeyName --output text
    SG=$(sg)
    [ "$SG" != None ] || SG=$(aws ec2 create-security-group --region "$R" --group-name gm-fast-dock \
      --description "fast-step Docker host: ssh from our machines only" --query GroupId --output text)
    allow "$SG" "$(curl -s --max-time 10 https://checkip.amazonaws.com)"
    AMI=$(aws ec2 describe-images --region "$R" --owners 099720109477 --filters \
      'Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-amd64-server-*' Name=state,Values=available \
      --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
    MKT=(); [ "${SPOT:-0}" = 1 ] && MKT=(--instance-market-options \
      'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
    UD=$(mktemp); trap 'rm -f "$UD"' EXIT
    printf '%s\n' '#!/bin/bash' 'mkdir -p /root/.ssh && cp /home/ubuntu/.ssh/authorized_keys /root/.ssh/authorized_keys' \
      'touch /var/run/gm_ready' > "$UD"
    ID=$(aws ec2 run-instances --region "$R" --image-id "$AMI" --instance-type "$T" --key-name gm-fast \
      --security-group-ids "$SG" "${MKT[@]}" ${SUBNET:+--subnet-id "$SUBNET"} --user-data "file://$UD" \
      --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$GB,VolumeType=gp3,Iops=16000,Throughput=1000,DeleteOnTermination=true}" \
      --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=gm-fast-dock},{Key=gm,Value=fast-step}]' \
        'ResourceType=volume,Tags=[{Key=gm,Value=fast-step}]' --query 'Instances[0].InstanceId' --output text)
    echo "instance $ID ($T${SPOT:+ spot}, $GB GB) in $R, waiting"
    aws ec2 wait instance-running --region "$R" --instance-ids "$ID"
    IP=$(aws ec2 describe-instances --region "$R" --instance-ids "$ID" \
      --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
    until ssh -i "$KEY" -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new "root@$IP" \
      'test -f /var/run/gm_ready' 2>/dev/null; do sleep 10; done
    echo "ready: $ID at $IP ($(ssh -i "$KEY" "root@$IP" 'echo $(nproc) vCPU, $(free -g | awk "/Mem:/{print \$2}") GB RAM, $(df -h --output=avail / | tail -1) free'))"
    echo "terminate with: bash $0 down $R $ID" ;;
  allow)
    allow "$(sg)" "${3:?ip}"; echo "port 22 open to $3" ;;
  down)
    aws ec2 terminate-instances --region "$R" --instance-ids "${3:?instance id}" \
      --query 'TerminatingInstances[0].CurrentState.Name' --output text ;;
  list)
    aws ec2 describe-instances --region "$R" --filters Name=tag:gm,Values=fast-step \
      Name=instance-state-name,Values=pending,running,stopping,stopped \
      --query 'Reservations[].Instances[].[InstanceId,InstanceType,InstanceLifecycle,State.Name,PublicIpAddress,LaunchTime]' --output text
    aws ec2 describe-volumes --region "$R" --filters Name=tag:gm,Values=fast-step \
      --query 'Volumes[].[VolumeId,Size,State]' --output text ;;
  *) sed -n 2,16p "$0"; exit 2 ;;
esac
