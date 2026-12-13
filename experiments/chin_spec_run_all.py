"""CHIN 사양 충실 재실행 : 본 실행 순서 구동기 (분리 프로세스용).
순서 repro → v3 → v2 → e19 → e13 → synth_v3 → synth_v2 → final. 단계가 실패하면 (rc ≠ 0) 멈춘다.
repro 는 E10 재현 실패 시 rc 2 로 끝나며, 그 경우 이후 단계를 돌리지 않는다 (계획서 : 실패하면 멈추고 보고).
상태 : outputs/chin_spec/logs/run_all_status.json, 단계별 로그 : outputs/chin_spec/logs/run_all_{part}.txt"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, 'outputs', 'chin_spec', 'logs')
os.makedirs(LOG, exist_ok=True)
PARTS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['repro', 'v3', 'v2', 'e19', 'e13', 'synth_v3', 'synth_v2', 'final']
status = {'pid': os.getpid(), 'parts': PARTS, 'done': [], 'running': None, 'failed': None, 'start': time.strftime('%Y-%m-%d %H:%M:%S')}


def save():
    with open(os.path.join(LOG, 'run_all_status.json'), 'w', encoding='utf-8') as f:
        json.dump(status, f, ensure_ascii=False, indent=1)


env = dict(os.environ, PYTHONIOENCODING='utf-8', LOKY_MAX_CPU_COUNT='8')
for p in PARTS:
    status['running'] = {'part': p, 'start': time.strftime('%Y-%m-%d %H:%M:%S')}
    save()
    t0 = time.time()
    with open(os.path.join(LOG, f'run_all_{p}.txt'), 'w', encoding='utf-8') as f:
        rc = subprocess.call([sys.executable, os.path.join(ROOT, 'experiments', 'chin_spec_experiment.py'), '--part', p, '--device', 'auto'],
                             cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    rec = {'part': p, 'rc': rc, 'sec': round(time.time() - t0), 'end': time.strftime('%Y-%m-%d %H:%M:%S')}
    status['running'] = None
    if rc != 0:
        status['failed'] = rec
        save()
        sys.exit(rc)
    status['done'].append(rec)
    save()
status['end'] = time.strftime('%Y-%m-%d %H:%M:%S')
save()
