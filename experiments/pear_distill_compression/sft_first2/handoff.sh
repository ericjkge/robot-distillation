#!/bin/bash
# on stage 1's end, stop sft_staged.sh (before stage 2 starts) and continue with sft_staged2.sh
S=/workspace/sft
until [ -e $S/stage1.done ]; do sleep 3; done
pg=$(ps -o pgid= -p "$(pgrep -f '[b]ash sft_staged.sh' | head -1)" | tr -d ' ')
[ -n "$pg" ] && kill -- -"$pg"
sleep 5; pkill -f '[t]orchrun'; sleep 5
echo "$(date -u +%T) stopped sft_staged.sh (pgid $pg); set2: $(ls -d $S/set2* 2>/dev/null)"
rm -rf $S/set2 $S/set2.part
nvidia-smi --query-gpu=memory.used --format=csv,noheader
setsid nohup bash $S/sft_staged2.sh >> $S/staged.log 2>&1 < /dev/null &
echo "$(date -u +%T) started sft_staged2.sh"
