from r2_base import *
import time
def run():
    batch=read(d/'round1.json')
    while any(not Path(j['path']).exists() for j in batch):
        if not subprocess.check_output(['tasklist','/FI','PID eq 19304']).count(b'19304'):raise RuntimeError('Round 1 interrupted')
        time.sleep(8)
    time.sleep(4)
    for f in ['r2_edit.py','r2_choose.py']:
        subprocess.run([sys.executable,'-B','-u',str(R/f)],check=True)
if __name__=='__main__':run()
