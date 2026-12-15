// Disposable real-package smoke test. Run through run_test_cycle.sh --command.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync, mkdirSync, rmSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
const repo = resolve(import.meta.dirname, '..');
const temp = mkdtempSync(join(tmpdir(),'pi-bootstrap-real-'));
const home = join(temp,'home'); mkdirSync(home);
const quote = s => `'${s.replaceAll("'", "'\\''")}'`;
// A fresh-machine environment, without this host's provider API credentials.
const env = {PATH:process.env.PATH,LANG:'C.UTF-8',TERM:'xterm-256color',HOME:home,MISE_DATA_DIR:join(temp,'mise-data'),MISE_CONFIG_DIR:join(temp,'mise-config'),MISE_CACHE_DIR:join(temp,'mise-cache'),MISE_YES:'1',ZDOTDIR:join(home,'zsh'),XDG_CONFIG_HOME:join(home,'config')};
try {
  const models = {providers:{'ds-local':{api:'openai-responses',baseUrl:'http://127.0.0.1:9/v1',apiKey:'ds-local',models:[{id:'current',name:'DeepSeek test config',reasoning:true,input:['text'],contextWindow:8192,maxTokens:4096}]}}};
  const defaults = {defaultProvider:'ds-local',defaultModel:'current',enabledModels:['ds-local/current']};
  const installer = join(temp,'pi.sh');
  writeFileSync(installer,readFileSync(join(repo,'crates/ds-server/web/pi.sh'),'utf8')
    .replaceAll('@@PI_VERSION@@','1.6.1').replaceAll('@@BUN_VERSION@@','1.4.5')
    .replace('@@MODELS_JSON@@',JSON.stringify(models,null,2)).replace('@@SETTINGS_JSON@@',JSON.stringify(defaults,null,2)));
  const run = (command,args,timeout=90000) => {
    const result = spawnSync(command,args,{env,cwd:temp,encoding:'utf8',timeout});
    process.stdout.write(result.stdout || ''); process.stderr.write(result.stderr || '');
    assert.equal(result.status,0,`${command}: ${result.error || result.stderr}`);
    return result.stdout;
  };
  run('/bin/bash',[installer]);
  const launcher = join(home,'.local/bin/pi-local');
  const catalog = run(launcher,['--list-models']);
  assert(catalog.includes('ds-local') && catalog.includes('current'));
  assert(!catalog.includes('anthropic') && !catalog.includes('huggingface'), 'Fresh isolated install should have only server models available');
  // The real one-liner runs on a PTY with its stdin still connected to a pipe.
  // --version makes this bounded and non-generative while exercising tty handoff.
  const output = run('/usr/bin/script',['-q','-e','-c',`${quote('/bin/bash')} ${quote(installer)} --version < /dev/null`,'/dev/null']);
  assert(!output.includes('No interactive terminal;'), 'Installer must reconnect to /dev/tty');
  assert(output.includes('1.6.1'));
  assert(!existsSync(join(home,'.pi')), 'Default Pi directory must not be touched');
  console.log(JSON.stringify({suite:'pi_bootstrap_real',status:'pass',pi:'1.6.1',bun:'1.4.5',package_install:'real',rerun:'pass',model_catalog:'pass',pty_handoff:'pass (--version)',real_inference:'not tested; no live server'}));
} finally { rmSync(temp,{recursive:true,force:true}); }
