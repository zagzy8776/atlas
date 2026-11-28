import os, subprocess, sys, re
env = dict(os.environ)
env['KAGGLE_API_TOKEN'] = open(os.path.join(os.environ['USERPROFILE'], '.kaggle', 'access_token')).read().strip()
env['PYTHONIOENCODING'] = 'utf-8'
env['PYTHONUTF8'] = '1'
r = subprocess.run(['kaggle', 'kernels', 'logs', 'amadiisdore/atlas-t4-ascent'],
                   capture_output=True, env=env)
out = (r.stdout or b'').decode('utf-8', 'replace') + (r.stderr or b'').decode('utf-8', 'replace')
plain = re.sub(r'\{"stream_name":"(stdout|stderr)","time":[0-9.]+,"data":"', '', out)
plain = plain.replace('\\n', '\n').replace('\\"', '"').replace('\\\\', '\\')
dst = r'e:\realssabot-main (1)\realssabot-main\t4_ascent\_kaggle_log.txt'
open(dst, 'w', encoding='utf-8').write(plain)
print('wrote', len(plain), 'chars; raw stderr head:', (r.stderr or b'')[:200])



