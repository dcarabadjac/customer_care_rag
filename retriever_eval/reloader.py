"""Development server supervisor for local code and evaluation-set changes."""
import os
from pathlib import Path
import subprocess
import sys
import time

ROOTS = ("retriever_eval", "retrieval", "generation", "embedding", "vector_store", "chunking")
DATASETS = ("eval/retriever_questions.jsonl", "eval/employee_noisy.jsonl",
            "eval/multi_evidence/pilot.jsonl")


def watched():
    paths = [p for root in ROOTS for p in Path(root).rglob("*.py")]
    paths += [Path(x) for x in DATASETS]
    return {str(p): (p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.is_file()}


def supervise():
    env = os.environ.copy()
    env["RETRIEVER_EVAL_CHILD"] = "1"
    command = [sys.executable, "-m", "retriever_eval", *sys.argv[1:]]
    child = None
    try:
        while True:
            initial = watched()
            child = subprocess.Popen(command, env=env)
            while child.poll() is None:
                time.sleep(1)
                if watched() != initial:
                    print("Обнаружены изменения. Сервер обновляется…", flush=True)
                    child.terminate()
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    break
            else:
                return child.returncode
    except KeyboardInterrupt:
        return 0
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()


if __name__ == "__main__":
    raise SystemExit(supervise())
