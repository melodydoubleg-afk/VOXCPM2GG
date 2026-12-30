const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = fs.readFileSync(require('node:path').join(__dirname, '..', 'cue_voice_studio.py'), 'utf8');
const script = source.split('<script>')[1].split('</script>')[0].replace(/^init\(\)\.catch\(.*$/m, '');
function setup() {
  const elements = new Map();
  const get = id => {
    if (!elements.has(id)) elements.set(id, {style:{}, value:'', textContent:'', disabled:false, paused:true, muted:false,
      addEventListener(){}, pause(){this.paused=true;}, focus(){}, append(){}, removeAttribute(){}, load(){}});
    return elements.get(id);
  };
  const storage = new Map();
  const ctx = vm.createContext({console, URLSearchParams, setTimeout:()=>0, clearTimeout(){},
    fetch:async()=>{throw Error('offline');}, Audio:class {pause(){}},
    localStorage:{setItem:(k,v)=>storage.set(k,v),getItem:k=>storage.get(k),removeItem:k=>storage.delete(k)},
    window:{addEventListener(){}}, document:{getElementById:get, addEventListener(){}, querySelectorAll:()=>[],querySelector:()=>get('query')}});
  vm.runInContext(script,ctx);
  vm.runInContext(`renderCueList=()=>{}; renderTimeline=()=>{}; renderCast=()=>{}; renderInspector=()=>{}; updateSubOverlay=()=>{};
    CURRENT.work_dir='test'; CURRENT.report_path='report'; CURRENT.source_video_path='video';
    CUES=[{id:1,voice_id:'OLD',character_id:'A',orig_character_id:'A',khmer_spoken:'text',tts_wav:'old.wav'},
          {id:2,voice_id:'OLD',character_id:'A',orig_character_id:'A',khmer_spoken:'second'}];
    CHARACTERS=[{character_id:'A',voice_id:'OLD'}]; SELECTED_CUE_ID=1;`,ctx);
  return {ctx,get,storage,run:code=>vm.runInContext(code,ctx)};
}
(async()=>{
  let t=setup();
  t.run(`LIVE_SWAP_MAP['1']={url:'old'}; onKmTextInput('new');`);
  assert.equal(t.run(`Object.keys(LIVE_SWAP_MAP).length`),0);
  assert.equal(t.run(`CUES[0].needs_regen`),true);
  assert.equal(t.storage.size,1);
  t.run(`undoEdit()`);
  assert.equal(t.run(`CUES[0].khmer_spoken`),'text');
  assert.equal(t.run(`hasChanges()`),false);
  t.run(`onKmTextInput('keep edited text'); setCharacterVoice('A','NEW')`);
  assert.equal(t.run(`CUES.every(c=>c.voice_id==='NEW' && c.needs_regen)`),true);
  assert.equal(t.run(`DIRTY_CUES[1].khmer_spoken`),'keep edited text');
  assert.equal(t.run(`Object.keys(DIRTY_CUES).length`),2);
  let calls=[];
  t.ctx.fetch=async url=>{calls.push(url);return {ok:false,status:400,json:async()=>({detail:'invalid'})};};
  await t.run(`triggerRender()`);
  assert.deepEqual(calls,['/api/save']);
  assert.equal(t.run(`hasChanges()`),true);
  assert.equal(t.run(`BUSY`),false);
  t.ctx.fetch=async()=>({ok:true,json:async()=>({ok:true})});
  assert.equal(await t.run(`saveAll()`),true);
  assert.equal(t.run(`hasChanges()`),false);
  assert.equal(t.storage.size,0);
  t=setup();
  t.run(`videoEl.muted=true; stopLiveSwapAudio()`);
  assert.equal(t.run(`videoEl.muted`),true);
  t.run(`swapMutedBefore=false; ACTIVE_SWAP_CUE_ID=1; stopLiveSwapAudio()`);
  assert.equal(t.run(`videoEl.muted`),false);
  console.log('PASS: draft/undo, bulk overrides, stale preview invalidation, failed-save render gating, save state, mute preservation');
})().catch(err=>{console.error(err);process.exitCode=1;});
