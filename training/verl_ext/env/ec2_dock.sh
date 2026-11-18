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
#   A type with local NVMe disks (c6id, m6id, i4i, ...): the disks become one RAID 0 file system, and Docker's and
#   containerd's folders are put on it BEFORE Docker is installed, so images and containers never touch the EBS
#   volume (give it 200 GB then). fs5, 2026-11-16, on one gp3 volume: image unpacking held the volume at its 1,000
#   MB/s and the Docker daemon stopped answering for 8 min; fs6 on 4 local disks (5.2 TB): no stall, 889 containers.
#   The disks are empty again after a stop, which a one-time spot host never sees. The run reads its free disk from
#   Docker's folders (sandbox.DOCKER_DIRS). sshd takes 500 unauthenticated connections at once (16 agent-loop workers
#   x 8 tunnel links open theirs together; the default 10 drops the rest).
set -euo pipefail
cd "$(dirname "$0")/../../.."
set -a; . ./.env; set +a
CMD=${1:?up, allow, down or list}; R=${2:?region}
KEY=${SSH_KEY:-$HOME/.ssh/vast_rlbox}
sg() { aws ec2 describe-security-groups --region "$R" --filters Name=group-name,Values=gm-fast-dock \
         --query 'SecurityGroups[0].GroupId' --output text; }
allow() { aws ec2 authorize-security-group-ingress --region "$R" --group-id "$1" --protocol tcp --port 22 \
            --cidr "$2/32" --query Return --output text 2>&1 | grep -v InvalidPermission.Duplicate || true; }
host_prep() {       # on the new host, before Docker is installed
  ssh -i "$KEY" -o BatchMode=yes "root@$1" bash -s <<'PREP'
set -e
devs=$(lsblk -dn -o NAME,MODEL | awk '/Instance Storage/ {print "/dev/" $1}')
n=$(echo $devs | wc -w)
if [ "$n" -gt 0 ]; then
  command -v mdadm >/dev/null || { apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq mdadm; } >/dev/null 2>&1
  mdadm --create /dev/md0 --level=0 --raid-devices="$n" $devs --force --run >/dev/null 2>&1
  mkfs.ext4 -q -F -E lazy_itable_init=1,lazy_journal_init=1,nodiscard /dev/md0
  mkdir -p /mnt/nvme /var/lib/docker /var/lib/containerd
  mount -o noatime,discard /dev/md0 /mnt/nvme
  mkdir -p /mnt/nvme/docker /mnt/nvme/containerd
  mount --bind /mnt/nvme/docker /var/lib/docker
  mount --bind /mnt/nvme/containerd /var/lib/containerd
fi
# cgroupfs, not systemd: with the systemd driver, 512 tries starting at once timed out waiting for systemd to
# make each container's scope (e4b_small1, 2026-11-17: 463 of 512 failed). With cgroupfs, 400 started in 17 s.
# max-concurrent-downloads: Docker's default 3 is shared by ALL pulls on the host, so 96 pulls at once still fetched
# 3 layers at a time (e4b_small2, 2026-11-18: 12 images a minute at 200 MB/s; with 24, 40 a minute at 520 MB/s).
mkdir -p /etc/docker
echo '{"exec-opts": ["native.cgroupdriver=cgroupfs"], "max-concurrent-downloads": 24}' > /etc/docker/daemon.json
printf 'MaxStartups 500:30:1000\nMaxSessions 200\n' > /etc/ssh/sshd_config.d/90-gm.conf
systemctl reload ssh
PREP
}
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
    host_prep "$IP"
    echo "ready: $ID at $IP ($(ssh -i "$KEY" "root@$IP" 'echo $(nproc) vCPU, $(free -g | awk "/Mem:/{print \$2}") GB RAM, $(df -h --output=avail $(test -d /var/lib/docker && echo /var/lib/docker || echo /) | tail -1) free for Docker, $(lsblk -dn -o MODEL | grep -c "Instance Storage") local disks'))"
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
  *) sed -n 2,23p "$0"; exit 2 ;;
esac
