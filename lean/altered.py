"""Does Lean really check something?   Altered versions of LastStep.lean, in which a claim is slightly too good, a computed bound worse than it is, or an assumption missing, must be rejected.
python altered.py <folder of mathlib4> <folder with lake.exe>   -> ../results/log/lean_altered.txt     (about 8 seconds per version)"""
import os, subprocess, sys, tempfile, time
H = os.path.dirname(os.path.abspath(__file__)); S = open(os.path.join(H, 'LastStep.lean'), encoding='utf-8').read(); env = dict(os.environ, PATH=sys.argv[2] + os.pathsep + os.environ['PATH'])
V = [('unchanged file', None, None),
     ('any direction: 16.5 instead of 16.4 billion years', '|t| ≤ 16.4e9 *', '|t| ≤ 16.5e9 *'),
     ('any direction: nudge 1.69e-4 instead of 1.68e-4', "Nudged e e' 1.68e-4 x₀ v₀", "Nudged e e' 1.69e-4 x₀ v₀"),
     ('any direction: distance 0.0135 instead of 0.0136', 'Near e 0.0136 0.0019 x t', 'Near e 0.0135 0.0019 x t'),
     ('any direction: change of the approximate integral per step 1 per cent larger', '6.55526e-19 9.08651e-18', '6.55526e-19 9.18e-18'),
     ('any direction: the spin is not conserved', 'rw [next j hj, B.conserved _ hj]; simp', 'rw [next j hj]; simp'),
     ('one body: 42 instead of 40 billion years', '|t| ≤ 40e9 *', '|t| ≤ 42e9 *'),
     ('one body: moved by 5.98e-4 instead of 5.97e-4', "OneMoved e e' 5.97e-4 x₀ v₀", "OneMoved e e' 5.98e-4 x₀ v₀"),
     ('one body: change of the approximate integral per step 1 per cent larger', '2.98312e-18', '3.02e-18'),
     ('plane: 180 instead of 178 billion years', '|t| ≤ 178e9 *', '|t| ≤ 180e9 *'),
     ('plane: distance 0.0110 instead of 0.0111', 'Near e 0.0111 0.003 x t', 'Near e 0.0110 0.003 x t'),
     ('plane: nudges that give the system spin', ' (spinless : planeSpin x₀ v₀ = 0) :', ' :'),
     ('plane: change of the approximate integral per step 60 per cent larger (up to 50 per cent fits)', 'deltaPlane : ℝ := 4.9618e-19', 'deltaPlane : ℝ := 7.94e-19')]
out = []
for name, a, b in V:
    s = S
    if a: assert s.count(a) >= 1, name; s = s.replace(a, b)
    f = tempfile.NamedTemporaryFile('w', suffix='.lean', delete=False, encoding='utf-8', newline='\n'); f.write(s); f.close(); t = time.time(); r = subprocess.run(['lake', 'env', 'lean', f.name], cwd=sys.argv[1], env=env, capture_output=True, text=True, encoding='utf-8', shell=True); os.unlink(f.name)
    err = [l for l in (r.stdout + r.stderr).splitlines() if ': error' in l]; ok = r.returncode == 0 and not err; out.append('%-94s %s   [%.0f s]%s' % (name, 'ACCEPTED' if ok else 'rejected', time.time() - t, '' if ok else '   ' + err[0].split('error', 1)[1][:90] if err else '')); print(out[-1], flush=True)
open(os.path.join(H, '..', 'results', 'log', 'lean_altered.txt'), 'w', encoding='utf-8', newline='\n').write('\n'.join(out) + '\n')
