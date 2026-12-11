#!/usr/bin/env bash
# One-time setup of the EC2 VM (Ubuntu 24.04): swap, Docker, Java + Jenkins, Kaggle CLI.
# Run as the ubuntu user:   bash scripts/setup_vm.sh
set -euo pipefail

echo "== 4 GB swap (extra safety for docker build + Jenkins + app on one VM) =="
if ! swapon --show | grep -q /swapfile; then
  sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
  sudo mkswap /swapfile && sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
fi

echo "== base packages + Docker =="
sudo apt-get update
sudo apt-get install -y ca-certificates curl wget git python3 python3-venv python3-pip fontconfig openjdk-21-jre docker.io
sudo systemctl enable --now docker

echo "== Jenkins (LTS) =="
sudo mkdir -p /etc/apt/keyrings
if ! sudo wget -q -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key; then
  sudo wget -q -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2023.key
fi
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" \
  | sudo tee /etc/apt/sources.list.d/jenkins.list > /dev/null
sudo apt-get update
sudo apt-get install -y jenkins
sudo systemctl enable --now jenkins

echo "== let ubuntu and jenkins use docker =="
sudo usermod -aG docker ubuntu
sudo usermod -aG docker jenkins
sudo systemctl restart jenkins

echo "== Kaggle CLI in /opt/kaggle-venv (used by Jenkins too) =="
sudo python3 -m venv /opt/kaggle-venv
sudo /opt/kaggle-venv/bin/pip install --upgrade pip kaggle
sudo ln -sf /opt/kaggle-venv/bin/kaggle /usr/local/bin/kaggle

echo
echo "Done. Log out and SSH in again (so the docker group applies to you)."
echo "Jenkins initial admin password:"
sudo cat /var/lib/jenkins/secrets/initialAdminPassword
