from pathlib import Path
import subprocess,json
from playwright.sync_api import sync_playwright
D=Path('KhmerDub_Output/Fresh25').resolve()
for v in ['Chinese','A','B']:
    p=D/(v+'.mp4')
    streams=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(p)]))['streams']
    print(v,[s['duration'] for s in streams])
    assert all(abs(float(s['duration'])-1500)<.12 for s in streams)
    assert streams[1]['sample_rate']=='48000'
with sync_playwright() as lib:
    b=lib.chromium.launch(channel='msedge',headless=True)
    tab=b.new_page()
    tab.on('pageerror',lambda e:print('Error',e))
    tab.goto((D/'Listen.html').as_uri())
    tab.wait_for_function('vv.every(v=>v.readyState>=1)')
    tab.select_option('#jump',value='1200')
    tab.wait_for_function('vv[0].currentTime===1200&&!vv[0].seeking')
    for key in '231':
        tab.keyboard.press(key)
        tab.wait_for_function('vv[i].readyState>=2&&!vv[i].seeking')
        assert tab.evaluate('i')==int(key)-1 and abs(tab.evaluate('vv[i].currentTime')-1200)<.05
    tab.evaluate('vv[0].play()')
    for k in '23':
        tab.keyboard.press(k)
        tab.wait_for_function('!vv[i].paused&&!vv[i].seeking&&vv[i].readyState>=2')
        assert tab.evaluate('vv.filter(v=>!v.paused).length')==1
    for s in tab.locator('#scores select').all():s.select_option('4')
    assert tab.inner_text('#ta')==tab.inner_text('#tb')=='20'
    assert tab.is_hidden('#answer')
    tab.click('#reveal')
    assert tab.is_visible('#answer') and 'Original' in tab.inner_text('#answer')
    print('Blind, reveal, rating and sync tests passed')
    b.close()
for v in ['A','B']:
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(D/(v+'.mp4')),'-f','null','-'],check=True)
    print(v,'fully decoded')

