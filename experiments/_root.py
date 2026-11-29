"""실험 스크립트 공통 : 프로젝트 루트를 import 경로·작업 디렉터리로 맞춘다.

experiments/ 의 스크립트는 루트 모듈(stuff_pipeline, hof_net ...)을 import 하고
'games_25_final.pkl', 'outputs/...' 같은 루트 기준 상대경로를 쓴다.
각 스크립트 맨 위의 `import _root` 가 어느 위치에서 실행하든 루트 기준으로 동작하게 한다.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)
