"""Runs the checks of this repository.

python check_all.py                quick checks (one to two minutes); the output is also written to check_output.txt
python check_all.py again KEY ...  recomputes data from scratch in the folder again/ and compares them with results/
     KEY = eight      figure-eight, plane: maps by methods A and B, normal form, laps, way in and out        (about 15 minutes)
           space      figure-eight, any direction: map in seven variables, integrals, laps, way in and out   (about 16 minutes)
           moth1 moth2 butterfly3 bumblebee h9 h10 m97_80 m31_16     one of the other orbits                 (5 to 30 minutes each)
     KEY:3 starts with the third program of the chain, if the first two have run before.
The times are for a laptop with 14 cores; the programs use up to 11 of them."""
import glob, json, os, pickle, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); M3 = 'map3_n16_8_9.npz'; ORB = 'eight moth1 moth2 butterfly3 bumblebee h9 h10 m97_80 m31_16'.split()
ENV = dict(os.environ, OPENBLAS_NUM_THREADS='1', PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONWARNINGS='ignore', PYTHONUNBUFFERED='1')

QUICK = [('Conditions (C1)-(C12) of the exponential theorem for all nine orbits, second program, interval arithmetic', 'check', 'conditions.py'),
         ('One statement per orbit (Theorems 1 and 3)', 'src', 'combine.py'),
         ('Twist of all nine orbits from the data of method B alone', 'check', 'twist.py ' + ' '.join(ORB)),
         ('The same numbers against intervals published in 2017 by other authors', 'check', 'published.py'),
         ('Fixed point, frame and rotation numbers of the figure-eight', 'src', 'section.py'), ('Frame for the spin', 'src3d', 'frame.py'),
         ('Map of the figure-eight recomputed at degree 8', 'src', 'eightmap.py 8 44 1e-27 6 compare'),
         ('Map of the figure-eight against integrations with 50 digits', 'check', 'points.py 3 21 G'),
         ('Normal form of the figure-eight at random points', 'check', 'nf_points.py test G 6 6'),
         ('Any direction: laps and all numbers that enter the last step (Theorem 4)', 'src3d', 'lean_numbers.py %s 14 18' % M3),
         ('One body moved: the same (Corollary 17)', 'src3d', 'lean_numbers_one.py %s 14 18' % M3),
         ('Any direction: map in seven variables and change of the integrals against integrations with 50 digits', 'check', 'points3.py ../results/%s 3 3 1.575e-3 1.665e-3 8.79e-4 ../results/J3_n16.npz 14' % M3),
         ('Numbers in the Lean file', 'lean', 'make_numbers.py'), ('Numbers and tables of the paper', 'src', 'tables.py')]


def chain(k):
    """programs that compute the data of k from scratch, and the files they write"""
    if k == 'eight': return [('src', 'eightmap.py 20 48 1e-29 7', ['G_n20.npz']), ('src', 'orbits.py 10 eight', ['orbit_eight.pkl']), ('src', 'maprun.py 10 12 6 eight:6', ['P_eight_n12.npz']),
                             ('src', 'jets.py 11 eight', ['jet_eight.pkl']), ('src', 'certify.py G 20 20 8', ['nf_G_20.pkl']), ('src', 'certify.py eight 12 12 8', ['nf_eight_12.pkl']),
                             ('src', 'laps.py G 20 20 8', ['laps_G.pkl']), ('src', 'sweep.py 8', ['sweep_G.pkl']), ('src', 'final.py eight', ['final.json']), ('src', 'combine.py eight', ['statement.json']),
                             ('src', 'physical.py 2.5e-4 2.8e-3 8', ['physical.json']), ('src', 'lean_numbers_plane.py 8', ['last_step_plane.json'])]
    if k == 'space': return [('src3d', 'map3.py 16 8 9 9 30 1e-25', [M3]), ('src3d', 'final3.py J %s 9' % M3, ['J3_n16.npz']), ('src3d', 'final3.py main %s 9 14 18' % M3, ['main3_n16_14_18.npz']),
                             ('src3d', 'final3.py laps %s 14 18 1.6e-4 1.68e-4 1.72e-4' % M3, ['laps3_n16_14_18.json']), ('src3d', 'phys3.py in 1.68e-4 80 10', []), ('src3d', 'phys3.py out 1.59e-3 1.69e-3 8.9e-4', []),
                             ('src3d', 'one3.py in q 5.97e-4 80 10', ['one3_in.json']), ('src3d', 'step_time.py', ['step_time.json']), ('src3d', 'lean_numbers.py %s 14 18' % M3, ['last_step_any.json']),
                             ('src3d', 'lean_numbers_one.py %s 14 18' % M3, ['last_step_one.json'])]
    n, D0 = (8, 5) if k == 'bumblebee' else (12, 6)
    return [('src', 'orbits.py 10 %s' % k, ['orbit_%s.pkl' % k]), ('src', 'maprun.py 10 %d %d %s' % (n, D0, k), ['P_%s_n%d.npz' % (k, n)]), ('src', 'jets.py 11 %s' % k, ['jet_%s.pkl' % k]),
            ('src', 'certify.py %s %d 18 8' % (k, n), ['nf_%s_18.pkl' % k]), ('src', 'laps.py %s %d %d 8' % (k, n, n), ['laps_%s.pkl' % k]), ('src', 'final.py %s' % k, ['final.json']), ('src', 'combine.py %s' % k, ['statement.json'])]


def gap(a, b):
    """largest difference between two results of the same structure, relative to the largest entry of the array in which it occurs"""
    if isinstance(a, dict): return max([gap(a[k], b[k]) for k in a if k in b and k not in ('cpu', 'steps', 'log', 'time', 'defect')] or [0.])
    if a is None or isinstance(a, bool): return 0. if a == b else np.inf
    if isinstance(a, str):
        from mpmath import mpf
        try: x, y = mpf(a), mpf(b); return float(abs(x - y) / max(abs(x), abs(y), mpf(10) ** -300))
        except ValueError: return 0. if a == b else np.inf
    try: x, y = np.asarray(a, float), np.asarray(b, float)                                         # numbers and regular lists of numbers
    except (ValueError, TypeError): x = y = None
    if x is not None: return np.inf if x.shape != y.shape else float(np.abs(x - y).max() / max(np.abs(x).max(), np.abs(y).max(), 1e-300)) if x.size else 0.
    return np.inf if len(a) != len(b) else max([gap(u, v) for u, v in zip(a, b)] or [0.])


def compare(f, new, old, k=None):
    p, q = os.path.join(new, f), os.path.join(old, f)
    if f.endswith('.json'): a, b = json.load(open(p)), json.load(open(q)); a = {k: a[k] for k in a if k in b} if isinstance(a, dict) else a
    elif f.endswith('.pkl'):
        a, b = pickle.load(open(p, 'rb')), pickle.load(open(q, 'rb'))
        if 'shift' in b:                                                                          # a map of method B: integer coefficients, one error bound per component; 'shift' only says how far the approximate centre was from the periodic point
            e = np.array(a['e'], float) / np.array(b['e'], float); return 'coefficients: largest relative difference %.1e; periodic point: %.1e; the new error bounds are %.2f to %.2f times the stored ones' % (gap(a['c'], b['c']), gap(a['X0'], b['X0']), e.min(), e.max())
    else:
        a, b = np.load(p), np.load(q)
        if 'er' in a.files:                                                                       # an enclosed map: the coefficients must agree within the two error bounds
            d = np.abs((a['h'] - b['h']) + (a['l'] - b['l'])); e = (a['er'] + b['er']).sum(axis=1); return 'map: largest difference of a coefficient %.1e; sum of the differences below the sum of the two error bounds: %s; the new error bounds are %.2f to %.2f times the stored ones' % (d.max(), bool((d.sum(axis=1) <= e).all()), np.min(a['er'] / np.maximum(b['er'], 1e-300)), np.max(a['er'] / np.maximum(b['er'], 1e-300)))
        a, b = {k: a[k] for k in a.files}, {k: b[k] for k in b.files}
    if f.startswith('nf_'):                                                                       # a normal form: coefficients Nc of the twist Hamiltonian with their error bounds Nr
        d, r, o = np.abs(np.asarray(a[0]['Nc']) - np.asarray(b[0]['Nc'])), np.asarray(a[0]['Nr']), np.asarray(b[0]['Nr']); w = o > 1e-200
        return 'coefficients: largest difference %.1e, all within the error bounds: %s; the new error bounds are %.2f to %.2f times the stored ones' % (d.max(), bool((d <= r + o).all()), (r[w] / o[w]).min(), (r[w] / o[w]).max())
    if f.startswith(('laps_', 'sweep_')):                                                         # certified numbers of laps (lower bounds)
        x, y = [np.concatenate([np.ravel(v) for v in ([z['N']] if 'N' in z else [z[m][k] for m in ('float', 'exact') for k in sorted(b[m])])]) for z in (a, b)]; w = y > 0; r = x[w] / y[w]
        return 'certified numbers of laps: %.3f to %.3f times the stored ones' % (r.min(), r.max())
    if f == 'statement.json' and k in a and k in b:                                               # the theorem for one orbit
        a, b = a[k], b[k]; return 'r_max, c and C the same: %s; largest relative difference of all quantities in the conditions %.1e' % (all(a[q] == b[q] for q in ('rmax', 'c', 'C')), gap(a, b))
    g = gap(a, b); return 'identical' if g == 0 else 'largest relative difference %.1e' % g


def main():
    out = open(os.path.join(H, 'check_output.txt'), 'w', encoding='utf-8', newline='\n') if len(sys.argv) == 1 else None

    def say(*a):
        s = ' '.join(map(str, a)); print(s, flush=True)
        if out: out.write(s + '\n')

    def run(folder, cmd, base=H, show=True):
        t = time.time(); r = subprocess.run([sys.executable] + cmd.split(), cwd=os.path.join(base, folder), env=ENV, capture_output=True, text=True, encoding='utf-8', errors='replace')
        if show: say(r.stdout.rstrip())
        if r.returncode: say('FAILED', r.stderr[-1500:])
        return r, time.time() - t

    if len(sys.argv) == 1:
        say('Output of check_all.py. Python %s, numpy %s' % (sys.version.split()[0], np.__version__)); t0 = time.time(); fail = 0
        watch = [os.path.join(H, f) for f in ['results/statement.json', 'results/last_step_any.json', 'results/last_step_one.json', 'lean/LastStep.lean', 'paper/numbers.tex']] + sorted(glob.glob(os.path.join(H, 'paper', 'tab_*.tex')))
        text = lambda f: open(f, encoding='utf-8').read(); old = {f: text(f) for f in watch}
        with ThreadPoolExecutor(3) as pool:                                                        # three at a time; the last two need the files written by the others
            wait = [pool.submit(run, folder, cmd, H, False) for _, folder, cmd in QUICK[:-2]]
            for i, (name, folder, cmd) in enumerate(QUICK):
                r, s = wait[i].result() if i < len(wait) else run(folder, cmd, show=False); fail += r.returncode != 0
                say('\n%d. %s\n   $ cd %s; python %s' % (i + 1, name, folder, cmd)); say(r.stdout.rstrip() if cmd != 'tables.py' else '   (the tables are in paper/tab_*.tex)'); say('   [exit code %d, %.0f s]' % (r.returncode, s), r.stderr[-1500:] if r.returncode else '')
        say('\nFiles that were computed again just now, compared with the stored ones:')
        for f in watch:                                                                            # on another processor the last digits of a .json file may differ; the tables must be the same
            new = text(f); d = 0. if new == old[f] else gap(json.loads(new), json.loads(old[f])) if f.endswith('.json') else np.inf; fail += d > 1e-6
            say('  %-28s %s' % (os.path.relpath(f, H).replace(os.sep, '/'), 'unchanged' if new == old[f] else 'same up to a relative difference of %.0e' % d if d <= 1e-6 else 'CHANGED'))
        say('\n%s (%.0f s)' % ('All checks passed.' if not fail else '%d PROBLEMS' % fail, time.time() - t0)); return fail

    A = os.path.join(H, 'again'); start = ['section_eight.npz', 'frame3d.npz', 'physical3.json']; fail = 0
    for d in ('src', 'src3d', 'check', 'lean', 'results', 'paper'): os.makedirs(os.path.join(A, d), exist_ok=True)
    for f in glob.glob(os.path.join(H, 'src*', '*.py')) + glob.glob(os.path.join(H, 'check', '*.py')): shutil.copy(f, os.path.join(A, os.path.relpath(f, H)))
    for f in start: shutil.copy(os.path.join(H, 'results', f), os.path.join(A, 'results', f))
    log = open(os.path.join(A, 'log.txt'), 'a', encoding='utf-8')
    for k in sys.argv[2:]:
        k, _, first = k.partition(':')
        for folder, cmd, files in chain(k)[int(first or 1) - 1:]:
            r, s = run(folder, cmd, A, show=False); log.write('$ cd %s; python %s\n%s\n%s[exit code %d, %.0f s]\n\n' % (folder, cmd, r.stdout, r.stderr[-1500:] if r.returncode else '', r.returncode, s)); log.flush(); fail += r.returncode != 0
            say('%-10s %-46s %5.0f s  %s' % (k, cmd, s, 'FAILED' if r.returncode else '; '.join('%s %s' % (f, compare(f, os.path.join(A, 'results'), os.path.join(H, 'results'), k)) for f in files) or r.stdout.strip().split('\n')[-1][:200]))
            if r.returncode: break
    say('finished, %d problems; full output in again/log.txt' % fail); return fail


if __name__ == '__main__': sys.exit(1 if main() else 0)
