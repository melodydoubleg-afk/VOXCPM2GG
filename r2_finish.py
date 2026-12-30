import sys,subprocess
for args in [['r2_last_pick.py'],['r2_report.py'],['r2_render.py','mux']]:
    subprocess.run([sys.executable,'-B','-u',*args],check=True)
