#!/usr/bin/env bash
# launch.sh <i> <ip> <port>: a fresh 2xH200 pod -> repo (rd.tar + code.tgz), scripts, its task half, the HF token, then
# setup -> uploader -> collection waves (go.sh), source first2-s<i>.
S=$(dirname "$0"); i=$1; ip=$2; port=$3
SSH="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=30 -p $port root@$ip"
$SSH 'mkdir -p /workspace/logs' < /dev/null || exit 1
scp -o StrictHostKeyChecking=no -P $port -q $S/code.tgz $S/setup_pod.sh $S/collect_pod.sh $S/plan_wave.py $S/upload_hf.py $S/go.sh $S/rd.tar root@$ip:/workspace/ || exit 1
scp -P $port -q ${TASKS:-$S/tasks2_$i.json} root@$ip:/workspace/tasks.json
scp -P $port -q ~/.cache/huggingface/token root@$ip:/workspace/hf_token
$SSH "chmod 600 /workspace/hf_token; cd /workspace && tar xf rd.tar && rm rd.tar && (nohup bash go.sh 1 first2-s$i > /workspace/logs/go.log 2>&1 < /dev/null &); echo pod $i launched" < /dev/null
