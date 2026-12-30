"""Writes section 6 of LastStep.lean (the computed numbers) from the result files of the programs.   python make_numbers.py
results/last_step_any.json (src3d/lean_numbers.py), last_step_plane.json (src/lean_numbers_plane.py), step_time.json (src3d/step_time.py), physical3.json, physical.json"""
import json, math, os, re
from decimal import Decimal as Dc, ROUND_CEILING, ROUND_FLOOR
H = os.path.dirname(os.path.abspath(__file__)); js = lambda f: json.load(open(os.path.join(H, '..', 'results', f), encoding='utf-8'))
up = lambda x, d: Dc(repr(float(x))).quantize(Dc(1).scaleb(-d), ROUND_CEILING); dn = lambda x, d: Dc(repr(float(x))).quantize(Dc(1).scaleb(-d), ROUND_FLOOR)


def lit(x):
    """a decimal as Lean reads it"""
    x = Dc(str(x)).normalize(); m, e = '{:e}'.format(x).lower().split('e'); return format(x, 'f') if -5 < int(e) < 7 else m + 'e' + str(int(e))


A, P, T, p3, ph = js('last_step_any.json'), js('last_step_plane.json'), js('step_time.json'), js('physical3.json'), js('physical.json'); I, O = p3['IN'], p3['OUT']; out = []; w = out.append
F = ['r1', 'r2', 's0', 'R1', 'R2', 's', 'κ', 'g1', 'g2', 'δ1', 'δ2', 'h1', 'h2', 'k1', 'k2']; key = dict(zip(F, ['r1', 'r2', 's0', 'R1', 'R2', 's', 'kappa', 'g1', 'g2', 'd1', 'd2', 'h1', 'h2', 'hh1', 'hh2']))
main = max(A, key=lambda q: float(q['eps'])); assert float(main['eps']) == p3['eps']
w('/-- The numbers for nudges of size `ε`, one structure for each row of Table 6 of the paper. -/')
w('noncomputable def nudge (ε : ℝ) (R1 R2 s κ g1 g2 δ1 δ2 h1 h2 k1 k2 : ℝ) : Numbers :=\n  { r1 := %s * ε, r2 := %s * ε, s0 := %s * ε, R1, R2, s, κ, g1, g2, δ1, δ2, h1, h2, k1, k2 }\n' % tuple(lit(Dc(main[k]) / Dc(main['eps'])) for k in ('r1', 'r2', 's0')))
for q in A:
    n = 'nudgeMain' if q is main else 'nudge%d' % round(float(q['eps']) * 1e6); laps = Dc(q['laps']); d = laps.adjusted() - (3 if q is main else 2); N = int(laps.scaleb(-d)) * 10 ** d
    for k in ('r1', 'r2', 's0'): assert Dc(q[k]) / Dc(q['eps']) == Dc(main[k]) / Dc(main['eps'])
    w('noncomputable def %s : Numbers :=\n  nudge %s %s' % (n, lit(q['eps']), ' '.join(lit(q[key[f]]) for f in F[3:])))
    if q is main: w('\n/-- %s laps; one lap is six crossings. -/\ndef lapsMain : ℕ := 6 * %d\n' % (format(Dc(N).normalize(), 'E'), N))
    w('/-- Table 6, row `ε = %s`: %.3g laps. -/' % (lit(q['eps']), N) if q is not main else '/-- Table 6, last row. -/')
    w('theorem good%s : %s.Good %s := by\n  constructor <;> norm_num [%s, nudge%s]\n' % (n[5:], n, 'lapsMain' if q is main else '(6 * %d)' % N, n, ', lapsMain' if q is main else ''))
e = Dc(main['eps']); sc = I['E'] * float(e); step = dn(T['any']['tmin'] * (1 + sc) ** -1.5 * (1 - 1e-9), 4); assert T['any']['R1'] >= O['R1'] and T['any']['R2'] >= O['R2'] and T['any']['s'] >= O['s']
w('-- Proposition 16 for `ε = %s`: way in, way out, distance, change of scale, shortest time between two crossings' % lit(e))
for n, v in (('epsAny', e), ('inAny1', up(I['z1'], 2) * e), ('inAny2', up(I['z2'], 2) * e), ('inAnyS', up(I['lam'], 2) * e), ('outAny1', O['R1']), ('outAny2', O['R2']), ('outAnyS', O['s']), ('stayAny', up((O['pos'] + 5e-6) / (1 - sc), 4)), ('scaleAny', up(sc / (1 - sc), 4)), ('stepAny', step)): w('noncomputable def %s : ℝ := %s' % (n, lit(v)))
# only one body moved
B = js('last_step_one.json'); WAYONE = (2.5067, 1.9703, 1.2742); SCONE = 1.733e-3; laps = Dc(B['laps']); N1 = int(laps.scaleb(-7)) * 10 ** 7; e1 = Dc(B['eps']); assert SCONE <= sc and Dc(B['R1']) <= Dc(repr(O['R1'])) and Dc(B['R2']) <= Dc(repr(O['R2'])) and Dc(B['s']) <= Dc(repr(O['s']))
w('\n/-- The numbers for one body moved by at most `5.97e-4`, the two others and all velocities unchanged (Corollary 17 of the paper). -/')
w('noncomputable def nudgeOne : Numbers :=\n  { r1 := %s, r2 := %s, s0 := %s, %s }\n' % (*(lit(B[key[f]]) for f in F[:3]), ', '.join('%s := %s' % (f, lit(B[key[f]])) for f in F[3:])))
w('/-- %.4g laps. -/\ndef lapsOne : ℕ := 6 * %d\n' % (N1, N1))
w('theorem goodOne : nudgeOne.Good lapsOne := by\n  constructor <;> norm_num [nudgeOne, lapsOne]\n')
for n, v in (('epsOne', e1), ('inOne1', up(WAYONE[0], 3) * e1), ('inOne2', up(WAYONE[1], 3) * e1), ('inOneS', up(WAYONE[2], 3) * e1)): w('noncomputable def %s : ℝ := %s' % (n, lit(v)))
# plane
c = {int(k): v for k, v in P['c'].items()}; ep = Dc(repr(ph['eps'])); sp = ph['c_E'] * ph['eps']; stp = dn(T['plane']['tmin'] * (1 + sp) ** -1.5 * (1 - 1e-9), 4); assert T['plane']['R1'] >= ph['R'] == float(P['R']); assert (up(ph['c_in'], 2) * ep) <= Dc(P['r'])
w('\n/-- `c_d`: bound of the part of degree `d` of the approximate integral on the unit sphere. -/\nnoncomputable def coeffPlane : ℕ → ℝ\n' + '\n'.join('  | %d => %s' % (k, lit(c[k])) for k in sorted(c)) + '\n  | _ => 0\n')
w('def orderPlane : ℕ := %d' % P['k'])
for n, v in (('epsPlane', ep), ('inPlane', up(ph['c_in'], 2) * ep), ('radiusPlane', P['R']), ('sizePlane', P['R1']), ('deltaPlane', P['delta']), ('stayPlane', up(ph['c_out'] * ph['R'] / (1 - sp), 4)), ('scalePlane', up(sp / (1 - sp), 3)), ('stepPlane', stp)): w('noncomputable def %s : ℝ := %s' % (n, lit(v)))
R, r, de = Dc(P['R']), up(ph['c_in'], 2) * ep, Dc(P['delta']); lp = (R ** 2 - r ** 2 - sum(Dc(c[k]) * (R ** k + r ** k) for k in c)) / de / 6; r_ = Dc(P['r']); lp_ = (R ** 2 - r_ ** 2 - sum(Dc(c[k]) * (R ** k + r_ ** k) for k in c)) / de / 6; N = int(lp_ / 10 ** 9) * 10 ** 9
w('\n/-- %.3g laps. -/\ndef lapsPlane : ℕ := 6 * %d\n' % (N, N))
w('theorem coeff_nonneg : ∀ d, 0 ≤ coeffPlane d := by\n  intro d\n  unfold coeffPlane\n  split <;> norm_num\n')
sums = 'norm_num [orderPlane, coeffPlane, Finset.sum_Icc_succ_top'
w('theorem slopePlane : ∑ d ∈ Icc 3 orderPlane, d * coeffPlane d * sizePlane ^ (d - 1) ≤ radiusPlane := by\n  %s, sizePlane, radiusPlane]\n' % sums)
w('theorem roomPlane : lapsPlane * deltaPlane ≤ radiusPlane ^ 2 - inPlane ^ 2 - ∑ d ∈ Icc 3 orderPlane, coeffPlane d * (radiusPlane ^ d + inPlane ^ d) := by\n  %s, lapsPlane, deltaPlane, radiusPlane, inPlane]' % sums)
f = os.path.join(H, 'LastStep.lean'); s = open(f, encoding='utf-8').read(); a = re.search(r'-- BEGIN NUMBERS[^\n]*\n', s).end(); b = s.index('-- END NUMBERS'); s = s[:a] + '\n' + '\n'.join(out) + '\n\n' + s[b:]; open(f, 'w', encoding='utf-8', newline='\n').write(s)
sy = lambda st, N: N * 6 * float(st) / (2 * math.pi); print('any: step %s, years %.5g   plane: step %s, laps %.4e (r=0.00238) %.4e (way in), years %.5g' % (step, sy(step, 1.652e10), stp, lp_, lp, sy(stp, N)))
