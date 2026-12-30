"""All numbers and tables of the paper, taken from results/*.pkl|json and check/*.txt :  python tables.py  -> paper/numbers.tex, paper/tab_*.tex
Rounding is always in the safe direction (lower bounds down, upper bounds up)."""
import os, re, json, math, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '..', 'results'); PAP = os.path.join(HERE, '..', 'paper'); CHK = os.path.join(HERE, '..', 'check')
load = lambda f: pickle.load(open(os.path.join(R, f), 'rb')); js = lambda f: json.load(open(os.path.join(R, f)))
NAMES = ['eight', 'moth1', 'moth2', 'butterfly3', 'bumblebee', 'h9', 'h10', 'm97_80', 'm31_16']
LAB = dict(eight='figure-eight', moth1='moth I', moth2='moth II', butterfly3='butterfly III', bumblebee='bumblebee', h9='orbit 9', h10='orbit 10', m97_80='$m=97/80$', m31_16='$m=31/16$')
MASS = dict(m97_80='97/80', m31_16='31/16'); KC = dict(eight=3, moth1=8, moth2=14, butterfly3=12, bumblebee=33, h9=24, h10=24, m97_80=8, m31_16=7)
T6_ = 1.0543189971543656; AGE = 13.8e9; AU = 1.495978707e8; VEL = 29.7847; TL = 6.325913982917769983656 / (2 * math.pi)       # km, km/s, years per lap


def rd(x, d, way):
    """(mantissa string, exponent) with d digits, rounded down (way<0), up (way>0) or to nearest (0)"""
    e = math.floor(math.log10(abs(x))); m = abs(x) / 10 ** e * 10 ** (d - 1)
    m = {-1: math.floor(m * (1 + 1e-13)), 1: math.ceil(m * (1 - 1e-13)), 0: round(m)}[way]
    if m >= 10 ** d: m = 10 ** (d - 1) if m == 10 ** d else m // 10; e += 1
    s = str(m); return ('-' if x < 0 else '') + (s[0] + ('.' + s[1:] if d > 1 else '')), e


def tex(x, d=2, way=0, plain=(-2, 4)):
    m, e = rd(x, d, way)
    if plain[0] <= e <= plain[1]:
        v = float(m) * 10.0 ** e; return '%.*f' % (max(0, d - 1 - e), v)
    return m + r'\cdot10^{%d}' % e


def table(name, spec, head, rows, cap, size=''):
    s = '\\begin{table}[ht]\\centering%s\n\\caption{%s}\\label{tab:%s}\n\\begin{tabular}{%s}\\toprule\n%s\\\\\\midrule\n' % (size, cap, name, spec, ' & '.join(head))
    s += '\n'.join(' & '.join(r) + r'\\' for r in rows) + '\n\\bottomrule\\end{tabular}\n\\end{table}\n'
    open(os.path.join(PAP, 'tab_%s.tex' % name), 'w', encoding='utf-8', newline='\n').write(s)


st, fin, ph = js('statement.json'), js('final.json'), js('physical.json'); sw = load('sweep_G.pkl'); LG = load('laps_G.pkl')
done = [n for n in NAMES if n in st]; miss = [n for n in NAMES if n not in st]; M = lambda s: '$' + s + '$'


def best(L):
    out = []
    for i, r in enumerate(L['Rs']):
        c = [(a[i], k, md) for md in ('exact', 'float') for k, a in L[md].items()]; out.append(max(c, key=lambda t: t[0]))
    return out


# ---- figure-eight
bg = best(LG); want = [1e-4, 3e-4, 5e-4, 1e-3, 1.5e-3, 2e-3, 2.5e-3, 3e-3, 3.5e-3, 4e-3, 5e-3, 6e-3, 7e-3]; ix = [int(np.argmin(abs(LG['Rs'] - w))) for w in want]
table('eight', 'l' + 'r' * 3, ['$R$', 'laps', 'years (stars)', 'order $k$'],
      [[M(tex(LG['Rs'][i], 2, 0, (-3, 3)) if LG['Rs'][i] > 9e-4 else tex(LG['Rs'][i], 1)), M(tex(bg[i][0], 2, -1)), M(tex(bg[i][0] * TL, 2, -1)), str(bg[i][1])] for i in ix],
      'Figure-eight: certified number of laps during which every point with $|z|\\le R/2$ stays in $|z|\\le R$. Third column: the same in years for three solar masses and the astronomical unit as unit of length, counting $1.0068$ years per lap (laps of a nudged motion can be up to $2$ per cent shorter).')
i0 = ix[0]; k0 = max((a[i0], k) for k, a in LG['exact'].items())
# ---- the exponential bound
al = {}
for n in NAMES:
    o = load('orbit_%s.pkl' % n); al[n] = [float(x) for x in o['rot']]
rows = []
for n in NAMES:
    a = al[n]; b = [LAB[n], str(KC[n]), M('%.6f' % a[0]), M('%.6f' % a[1])]
    if n in st:
        q = st[n]; b += ['definite' if q['definite'] else 'indefinite', M(tex(q['rmax'], 3, -1, (-2, 3))), M(tex(q['c'], 3, -1, (0, 3))), M(tex(q['C'], 3, 1, (0, 3)))]
    else: b += [{'butterfly3': 'definite*', 'h9': 'indefinite*'}.get(n, '--'), '--', '--', '--']
    rows.append(b)
table('nine', 'lrrrlrrr', ['orbit', '$K$', r'$\alpha_1$', r'$\alpha_2$', 'twist', r'$r_{\max}$', '$c$', '$C$'], rows,
      'The nine orbits. $\\alpha_1,\\alpha_2$: rotation numbers of $P^K$ in turns. Twist: whether the quadratic part of $\\mathcal N$ has a fixed sign on the quadrant $I_1,I_2\\ge0$ (definite) or not. For $0<r\\le r_{\\max}$ every point with $|z|\\le r$ stays in $|z|\\le\\max(2r,Cr^{1/3})$ for at least $\\exp(c\\,r^{-2/3})$ laps.' + (' *: numerical value, not certified; a dash means that no exponential bound was certified.' if miss else ''), '\\small')
# ---- polynomial bounds, other orbits
rows = []
for n in done[1:]:
    L = load('laps_%s.pkl' % n); b = best(L); big = [i for i in range(len(L['Rs'])) if b[i][0] >= 1e6]; i = big[-1]; X = L['exact']; kk = max(X)
    j = [i for i in range(len(L['Rs'])) if X[kk][i] >= 1e6][-1]
    j = min(j, max(0, i - 2)); rows.append([LAB[n], M(tex(L['Rs'][i], 2, -1)), M(tex(b[i][0], 2, -1)), M(tex(L['Rs'][j], 2, -1)), M(tex(X[kk][j], 2, -1)), str(kk - 1)])
table('poly', 'lrrrrr', ['orbit', '$R_1$', '$N(R_1/2,R_1)$', '$R_0$', '$N_0=N(R_0/2,R_0)$', '$p$'], rows,
      'Other orbits: certified laps at two radii. For $R\\le R_0$ one has $N(R/2,R)\\ge N_0(R_0/R)^p$.')
# ---- twist
rows = []
for n in done:
    nf = load(fin[n]['nf']) if n != 'eight' else load('nf_eight_12.pkl'); r, sc = nf[0], nf[1]; F = sc * r['rho']; c = lambda a, b: r['Nc'][a, b] / F ** (2 * (a + b) - 2)
    v = [c(2, 0), c(1, 1), c(0, 2)]; w = [c(3, 0), c(2, 1), c(1, 2), c(0, 3)]
    e = lambda a, b: (r['Nr'][a, b] / F ** (2 * (a + b) - 2)) + 1e-12 * abs(c(a, b))
    def show(a, b, nd):
        x, q = c(a, b), e(a, b); d = min(nd, math.floor(math.log10(abs(x) / q)) if abs(x) > q else 0)      # certified digits only
        if d < 1: return M('|\\cdot|<' + tex(abs(x) + q, 1, 1))
        t = tex(x, d, 0, (-4, 5)); return M(t)
    rows.append([LAB[n]] + [show(2, 0, 7), show(1, 1, 7), show(0, 2, 7)] + [show(3, 0, 5), show(2, 1, 5), show(1, 2, 5), show(0, 3, 5)])
table('twist', 'lrrrrrrr', ['orbit'] + ['$\\mathcal N_{%s}$' % s for s in ('20', '11', '02', '30', '21', '12', '03')], rows,
      'Quadratic and cubic coefficients of the twist $\\mathcal N(I)=\\sum\\mathcal N_{jk}I_1^jI_2^k$ of $P^K$, in turns, rounded; only digits that are certified are shown.', '\\small')
# ---- parameters
rows = []
for n in done:
    f = fin[n]; p = f['par']; g = lambda x: M('%g' % x); ind = lambda x: '--' if f['definite'] else g(x)
    n0 = load(f['nf'])[0]['n0']; rows.append([LAB[n], str(n0), str(f['K0']), M(tex(f['kap'], 3, -1, (0, 3))), g(p['lam']), g(p['g']), g(p['se']), g(p['t1']), g(p['Lam']), ind(p['sig']), ind(p['sf']), ind(p['vs']), ind(p['th']), ind(p['ew']), ind(float('%.3g' % p['bz']))])
table('param', 'lrrr' + 'r' * 11, ['orbit', '$n_0$', '$K_0$', r'$\kappa_*$', r'$\lambda$', '$g$', r'$\delta_e$', '$t_1$', r'$\Lambda$', r'$\sigma$', r'$\tau$', '$v$', r'$\theta$', '$w$', '$b_z$'], rows,
      'Parameters for which (C1)--(C12) were verified for all $K\\ge K_0$, with $a=2/3$. (The values of $b_z$ are rounded.)', '\\footnotesize')
# ---- checks
pts = {}
for f in ('pts_G.txt', 'pts_all.txt'):
    for l in open(os.path.join(CHK, f), encoding='utf-8'):
        m = re.match(r'(\S+)\s+point.*difference (\S+)\s+claimed bound (\S+)\s+(ok|VIOLATED)', l)
        if m:
            assert m[4] == 'ok'; pts.setdefault(m[1], []).append((float(m[2]), float(m[3])))
rows = []
for n in done:
    j = load('jet_%s.pkl' % n); nf = load('nf_eight_12.pkl' if n == 'eight' else fin[n]['nf']); ag = float(nf[4]['agreement']); q = max(pts[n if n != 'eight' else 'G'], key=lambda t: t[0] / t[1])
    rows.append([LAB[n], str(j['steps']), M(tex(max(j['e']), 1, 1)), M(tex(ag, 1, 1)), M(tex(max(a for a, b in pts[n if n != 'eight' else 'G']), 1, 1)), M(tex(q[0] / q[1], 1, 1))])
table('checks', 'lrrrrr', ['orbit', 'steps (B)', 'error (B)', 'A against B', 'direct integration', '$\\ldots$ relative to bound'], rows,
      'Checks of the return maps. Error (B): bound of the error of all coefficients up to degree $5$ in method B, in scaled variables. A against B: largest difference of a coefficient divided by its error bound in method A. Direct integration: largest difference at random points between the polynomial map and a 50-digit integration in Cartesian coordinates, absolute (in scaled variables) and divided by the claimed bound.')
# ---- nudges in any direction
stp = js('step_time.json'); years = lambda laps, key, sc: laps * 6 * stp[key]['tmin'] / (2 * math.pi) * (1 + sc) ** -1.5 * (1 - 1e-9)      # certified: every step takes at least tmin (after rescaling)
p3 = js('physical3.json'); IN, OU, mn = p3['IN'], p3['OUT'], p3['main']; e3 = p3['eps']; sc3 = IN['E'] * e3; up_ = lambda x, d: math.ceil(x * 10 ** d * (1 - 1e-12)) / 10 ** d; sep = lambda x: '{:,}'.format(int(x)).replace(',', '\\,')
C3 = [mn['r1'] / e3, mn['r2'] / e3, mn['s0'] / e3]; assert all(IN[k] <= up_(IN[k], 2) <= c + 1e-9 for k, c in zip(('z1', 'z2', 'lam'), C3)) and mn['R1'] <= OU['R1'] and mn['R2'] <= OU['R2'] and mn['s'] <= OU['s'], C3
rows = []
for r in p3['rows']:
    if r['eps'] > e3 * (1 + 1e-9): continue
    assert abs(r['r1'] / r['eps'] - C3[0]) < 1e-9 and abs(r['r2'] / r['eps'] - C3[1]) < 1e-9 and abs(r['s0'] / r['eps'] - C3[2]) < 1e-9
    rows.append([M(tex(r['eps'], 3, 0)), M(sep(math.floor(r['eps'] * AU / 10) * 10)), M('%.2f' % (math.floor(r['eps'] * VEL * 1e5) / 100)), M(tex(r['R1'] * 1e3, 3, 1)), M(tex(r['R2'] * 1e3, 3, 1)), M(tex(r['s'] * 1e3, 3, 1)), M(tex(r['laps'], 3, -1))])
table('any', 'rrrrrrr', [r'$\varepsilon$', 'km', 'm/s', r'$10^3R_1$', r'$10^3R_2$', r'$10^3s$', 'laps'], rows,
      'Nudges in any direction: certified number of laps during which $|z_1|\\le R_1$, $|z_2|\\le R_2$, $|\\lambda|\\le s$ at all crossings, after every body has been displaced by at most $\\varepsilon$ and its velocity changed by at most $\\varepsilon$. The second and third column give $\\varepsilon$ for three solar masses and the astronomical unit as unit of length. $R_1,R_2,s$ are rounded up.')
er3 = float(np.load(os.path.join(R, 'map3_n16_8_9.npz'))['er'].sum(axis=1).max())
any_ = dict(epsAny=tex(e3, 3), NudgeKmAny=sep(math.floor(e3 * AU / 10) * 10), NudgeMsAny='%.1f' % (math.floor(e3 * VEL * 1e4) / 10), NlapsAny=tex(p3['laps'], 4, -1), NyearsAny=tex(years(p3['laps'], 'any', sc3), 3, -1), NyearsAnyBn='%d' % math.floor(years(p3['laps'], 'any', sc3) / 1e9), StayAny='%.4f' % up_(OU['pos'] + 5e-6, 4), StayAnyPct='%.1f' % up_((OU['pos'] + 5e-6) * (1 + sc3) * 100, 1), VelAny='%.4f' % up_(OU['vel'] + 5e-6, 4),
            ScaleAnyPct='%.2f' % up_(100 * sc3 / (1 - sc3), 2), ScaleAnyE='%.5f' % up_(sc3, 5), CinA='%.2f' % up_(IN['z1'], 2), CinB='%.2f' % up_(IN['z2'], 2), CinS='%.2f' % up_(IN['lam'], 2), CinRa='%.2f' % C3[0], CinRb='%.2f' % C3[1], CinRs='%.3f' % C3[2], OutRa=tex(OU['R1'], 3), OutRb=tex(OU['R2'], 3), OutS=tex(OU['s'], 2), KappaAny='%.4f' % up_(max(r.get('kappa', 0) for r in [mn]), 4), AnyMapErr=tex(er3, 2, 1))
assert years(p3['laps'], 'any', sc3) > AGE * 1.15
# ---- only one body moved
o1 = js('last_step_one.json'); oi = js('one3_in.json'); e1 = float(o1['eps']); w1 = [float(o1[k]) / e1 for k in ('r1', 'r2', 's0')]; lp1 = math.floor(float(o1['laps']) / 1e7) * 1e7; yr1 = years(lp1, 'any', oi['E'])
assert oi['kind'] == 'q' and oi['d'] >= e1 and all(oi[k] <= w for k, w in zip(('z1', 'z2', 'lam'), w1)) and oi['E'] <= sc3 and float(o1['R1']) <= OU['R1'] and float(o1['R2']) <= OU['R2'] and float(o1['s']) <= OU['s'] and e1 * AU >= 7 * 12756.28 and yr1 > 40e9
any_.update(epsOne=tex(e1, 3), NudgeKmOne=sep(math.floor(e1 * AU / 100) * 100), NlapsOne=tex(lp1, 3, -1), NyearsOne=tex(yr1, 3, -1), NyearsOneBn='%d' % math.floor(yr1 / 1e9), ConeA='%.2f' % up_(w1[0], 2), ConeB='%.3f' % up_(w1[1], 3), ConeS='%.2f' % up_(w1[2], 2), EnergyOne='%.5f' % up_(oi['E'], 5),
            RoneA=tex(float(o1['R1']), 3, 1), RoneB=tex(float(o1['R2']), 3, 1), RoneS=tex(float(o1['s']), 3, 1), DoneA=tex(float(o1['d1']), 2, 1), DoneB=tex(float(o1['d2']), 2, 1))
# ---- numbers in the text
a = list(sw['ratios']).index(.85); b = int(np.argmin(abs(sw['Rs'] - 2.8e-3))); Nm = float(sw['N'][a, b]); rm = .85 * 2.8e-3
assert ph['eps'] == 2.5e-4 and abs(ph['R'] - 2.8e-3) < 1e-12 and ph['c_in'] * ph['eps'] <= rm, (ph, rm)
E = st['eight']; sig = max(float(load(fin[n]['nf'])[4]['sig']) for n in done); scale = ph['c_E'] * ph['eps']; stay = ph['c_out'] * ph['R']
yr = years(Nm, 'plane', scale); Nd = float('%s' % (float(rd(Nm, 2, -1)[0]) * 10.0 ** rd(Nm, 2, -1)[1]))
word = ['none', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'all nine'][len(done)]
cr = js('cross.json')
json.dump(dict(N=Nm, years=yr, r=rm, R=ph['R'], eps=ph['eps']), open(os.path.join(HERE, '..', 'results', 'main_laps.json'), 'w', newline='\n'))      # used by animate.py
num = dict(CrossR=tex(cr['cross'], 1), CrossDigits='%d' % (round(cr['digits'] / 10) * 10), EightC=tex(E['C'], 3, 1), Eightc=tex(E['c'], 3, -1), EightRmax=tex(E['rmax'], 3, -1, (-3, 3)), EightRzero=tex(E['r0'], 2, 0), MarginEight='%d' % math.floor(E['margin']), NzeroEight=str(load(fin['eight']['nf'])[0]['n0']),
           rMain='%g' % rm, RMain='%g' % ph['R'], NlapsMain=tex(Nm, 2, -1), NyearsMain=tex(yr, 3, -1), StepAny='%.4f' % (math.floor(stp['any']['tmin'] * 1e4) / 1e4), StepMain='%.4f' % (math.floor(stp['plane']['tmin'] * 1e4) / 1e4), StepSix='%.4f' % T6_, LapMinPct='%d' % math.floor(100 * min(stp['any']['tmin'] * (1 + sc3) ** -1.5, stp['plane']['tmin'] * (1 + scale) ** -1.5) / T6_), NageUniverse='%d' % math.floor(yr / AGE), NyearsBn='%d' % math.floor(yr / 1e9),
           epsStar=tex(ph['eps'], 2), NudgeKm='{:,}'.format(int(math.floor(ph['eps'] * AU / 100) * 100)).replace(',', '\\,'), NudgeMs='%.1f' % (math.floor(ph['eps'] * VEL * 1e4) / 10), StayUnits='%.4f' % (math.ceil(stay * 1e4) / 1e4),
           StayPct='%.1f' % (math.ceil(stay * (1 + scale) * 1e3) / 10), ScalePct='%.1f' % (math.ceil(scale * 1e3) / 10), ScaleE='%.4f' % (math.ceil(scale * 1e4) / 1e4), Cin='%.2f' % (math.ceil(ph['c_in'] * 100) / 100), Cout='%.2f' % (math.ceil(ph['c_out'] * 100) / 100),
           PhasePieces='80', MaxS=tex(sig, 1, 1), NexpOf=(word + ' of the nine') if len(done) < 9 else 'all nine', TinyR=tex(LG['Rs'][i0], 1), TinyN=tex(k0[0], 2, -1), TinyP=str(k0[1] - 1), TinyK=str(k0[1]))
num.update(any_)
txt = ''.join('\\newcommand{\\%s}{\\ensuremath{%s}}\n' % (k, v) if k not in ('NexpOf',) else '\\newcommand{\\%s}{%s}\n' % (k, v) for k, v in num.items())
miss_txt = {1: '%s is', 0: ''}.get(len(miss), '%s are')
names = [LAB[n] for n in miss]; lst = names[0] if len(names) == 1 else ', '.join(names[:-1]) + ' and ' + names[-1] if names else ''
txt += '\\newcommand{\\Missing}{%s}\n' % lst
open(os.path.join(PAP, 'numbers.tex'), 'w', encoding='utf-8', newline='\n').write(txt)
print(txt); print('done', done, 'missing', miss)
for f in ('any',): print(open(os.path.join(PAP, 'tab_%s.tex' % f), encoding='utf-8').read())
