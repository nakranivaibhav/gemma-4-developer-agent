#!/usr/bin/env bash
# Runs ON a Vast VM instance as root. The Vast KVM image (vastai/kvm ubuntu_cli_22.04) ships NVIDIA's CLOSED kernel
# module; RTX 5090s need the OPEN one ("RmInitAdapter failed", load test 2026-10-31) and apt cannot swap it (Vast
# holds the packages). This builds NVIDIA open-gpu-kernel-modules at the exact installed driver version and replaces
# the .ko files (closed ones kept in /root/closed_ko). Idempotent: does nothing when every GPU already answers.
# usage: bash kits/swe-agent/remote/vm_nvidia_open.sh
set -euo pipefail
want=$(lspci | grep -ci 'nvidia.*\(vga\|3d\)' || true)
have=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
if [ "$have" -ge 1 ] && [ "$have" -ge "$want" ]; then echo "NVIDIA_OK $have GPU(s)"; exit 0; fi
V=$(modinfo -F version nvidia)
echo "NVIDIA_FIX driver $V: $have of $want GPUs answer; building the open module"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git build-essential gcc-12 > /dev/null
cd /root
[ -d open-gpu-kernel-modules ] || git clone -q --depth 1 --branch "$V" https://github.com/NVIDIA/open-gpu-kernel-modules
make -C open-gpu-kernel-modules modules -j"$(nproc)" CC=gcc-12 > /root/nvidia_open_build.log 2>&1
dir=$(dirname "$(modinfo -n nvidia)")
mkdir -p /root/closed_ko
for m in nvidia nvidia-uvm nvidia-modeset nvidia-drm nvidia-peermem; do
  [ -f "$dir/$m.ko" ] && cp -n "$dir/$m.ko" /root/closed_ko/
  [ -f "open-gpu-kernel-modules/kernel-open/$m.ko" ] && cp "open-gpu-kernel-modules/kernel-open/$m.ko" "$dir/$m.ko"
done
depmod -a
for m in nvidia_peermem nvidia_drm nvidia_modeset nvidia_uvm nvidia; do rmmod "$m" 2>/dev/null || true; done
modprobe nvidia && modprobe nvidia_uvm && modprobe nvidia_modeset && (modprobe nvidia_drm || true)
nvidia-smi -L
have=$(nvidia-smi -L | grep -c '^GPU')
[ "$have" -ge "$want" ] && echo "NVIDIA_OK $have GPU(s) on the open module" || { echo "NVIDIA_FIX_FAILED"; exit 1; }
