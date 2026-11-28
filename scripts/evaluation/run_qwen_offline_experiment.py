"""Start the isolated local runtime, run a new baseline, and release its process."""
import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import build_opener,ProxyHandler

ROOT=Path(__file__).resolve().parents[2]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True,help='A fresh directory, not an existing frozen evaluation')
    args=parser.parse_args();out=args.output_dir.resolve()
    if any((out/name).exists() for name in ['frozen-config.json','gold_gloss.json','recognized_gloss.json']):
        raise ValueError('Use a fresh output directory; existing experiment was not modified')
    runtime=ROOT/'.tools/llama-b11960-cuda124';model=ROOT/'pretrained/qwen3_1_7b_q8_90862c4/Qwen3-1.7B-Q8_0.gguf'
    if not model.is_file() or not (runtime/'llama-server.exe').is_file():raise ValueError('Verified local model/runtime must be present')
    with socket.socket() as check:
        if check.connect_ex(('127.0.0.1',18087))==0:raise ValueError('Local baseline port already occupied')
    out.mkdir(parents=True,exist_ok=True)
    command=[str(runtime/'llama-server.exe'),'-m',str(model),'--alias','qwen3-1.7b-q8','--host','127.0.0.1','--port','18087',
        '-c','2048','-b','128','-ub','128','-ngl','all','-np','1','-t','2','-fa','on','--jinja',
        '--chat-template-kwargs','{"enable_thinking":false}','--no-webui']
    started=time.perf_counter()
    with (out/'server-stdout.log').open('wb') as stdout,(out/'server-stderr.log').open('wb') as stderr:
        process=subprocess.Popen(command,cwd=runtime,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW if sys.platform=='win32' else 0)
        record=dict(pid=process.pid,executable=command[0],model=str(model),arguments=command[1:],host='127.0.0.1',port=18087)
        try:
            opener=build_opener(ProxyHandler({}))
            for _ in range(240):
                if process.poll() is not None:raise RuntimeError('Owned server exited; inspect its log')
                try:
                    with opener.open('http://127.0.0.1:18087/health',timeout=2) as response:health=json.load(response)
                    if health.get('status')=='ok':break
                except OSError:pass
                time.sleep(1)
            else:raise RuntimeError('Owned server startup timed out')
            record['ready_ms']=(time.perf_counter()-started)*1000
            (out/'server-process.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
            subprocess.run([sys.executable,'-X','utf8',str(ROOT/'scripts/evaluation/run_qwen_sentence_baseline.py'),'--output-dir',str(out)],cwd=ROOT,check=True)
        finally:
            if process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            (out/'owned-server-cleanup.json').write_text(json.dumps(dict(pid=process.pid,stopped=True),indent=2)+'\n',encoding='utf8')

if __name__=='__main__':main()
