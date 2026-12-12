#!/usr/bin/env bash
# every 20 min: refresh the OAuth HF token on this laptop (any authenticated call does) and copy it to every pod in pods_live.txt
S=$(dirname "$0")
while true; do
  /usr/local/bin/python3 -c "from huggingface_hub import HfApi; HfApi().whoami()" > /dev/null 2>&1 || echo "$(date +%H:%M) whoami failed"
  while read i ip port; do scp -o ConnectTimeout=20 -P $port -q ~/.cache/huggingface/token root@$ip:/workspace/hf_token < /dev/null || echo "$(date +%H:%M) token copy to pod $i failed"; done < $S/pods_live.txt
  sleep 1200
done
