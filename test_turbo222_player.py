from pathlib import Path
from playwright.sync_api import sync_playwright
import json
out=Path('KhmerDub_Output/V222Turbo')
with sync_playwright() as api:
    browser=api.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1280,'height':800})
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.goto((out/'Compare.html').resolve().as_uri())
    page.wait_for_function("film.readyState>=2")
    page.locator('button[data-time="164"]').click()
    page.wait_for_function('film.currentTime===164&&!film.seeking')
    result=[]
    for key in range(1,page.locator('#tabs button').count()+1):
        page.keyboard.press(str(key))
        page.wait_for_function('i=>idx===i && !pending && !film.seeking && film.readyState>=2',arg=key-1)
        row=page.evaluate('[idx,film.duration,film.currentTime,film.videoWidth,film.videoHeight]')
        assert abs(row[2]-164)<.05 and abs(row[1]-300)<.1 and row[3]>0
        result.append(row)
    page.keyboard.press('Space')
    page.wait_for_function('film.currentTime>164.3')
    page.keyboard.press('1')
    page.wait_for_function('idx===0&&!pending&&!film.paused&&film.currentTime>164.6')
    assert not errors,errors
    print(result)
    (out/'player-test.json').write_text(json.dumps(result))
    browser.close()
