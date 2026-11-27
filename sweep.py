import argparse, json, subprocess, sys
CONFIGS=[(8,8),(6,8),(6,6),(4,8),(4,6),(4,4),(3,6),(3,4),(2,4),(2,2)]
p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--wandb',action='store_true')
a=p.parse_args()
for wb,ab in CONFIGS:
    cmd=[sys.executable,'evaluate_compression.py','--checkpoint',a.checkpoint,
         '--weight-bits',str(wb),'--activation-bits',str(ab)]
    if a.wandb: cmd.append('--wandb')
    print('\nRUN',wb,ab); subprocess.run(cmd,check=True)
