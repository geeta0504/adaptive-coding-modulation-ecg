"""One command for everything:  python run_all.py --quick   or   python run_all.py --full"""
import argparse, subprocess, sys

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument('--quick', action='store_true', help='small run, a few minutes')
g.add_argument('--full', action='store_true', help='full-quality run')
a = ap.parse_args()
flag = ['--quick'] if a.quick else []
for script, extra in (('validate.py', []), ('characterize.py', ['--force']), ('simulate_amc.py', []), ('rl_agent.py', [])):
    print(f'\n=== {script} ===', flush=True)
    subprocess.run([sys.executable, script, *flag, *extra], check=True)
print('\nDone. Open the results/ folder (figures *.png, tables *.csv, key_conclusions.txt).')
