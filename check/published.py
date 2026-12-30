"""Comparison with published intervals.  T. Kapela, C. Simo, Rigorous KAM results around arbitrary periodic orbits for Hamiltonian
systems, Nonlinearity 30 (2017), section 5.2 (arXiv:1105.3235), prove enclosures for the figure-eight: the distance q1 of the outer bodies at a
crossing, the energy h, the eigenvalues of the return map, and the matrix d of the twist, z_j -> z_j exp(2 pi i (alpha_j + d_j1 |z_1|^2 + d_j2 |z_2|^2)).
Their orbit is the same curve drawn at the scale mu = q1/2.  There |z_j|^2 is the action I_j, so d11 = 2 N02, d12 = N11, d22 = 2 N20 (their first
mode is our second), and all d scale like 1/action, that is like mu^(-1/2).  Eigenvalues do not depend on the scale.      python published.py"""
import os
import numpy as np
from mpmath import mp, mpf, iv
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results'); mp.prec = iv.prec = 200; I = iv.mpf
mu = I(['1.9909837699178052', '1.9909837699178053']) / 2; s = 1 / iv.sqrt(mu); ok = []
L = open(os.path.join(RES, 'log', 'twist.txt')).read().split('\n'); i = [k for k, l in enumerate(L) if l.startswith('eight')][0]
a1, a2 = [2 * iv.pi * I(x) for x in L[i].split('numbers')[1].split('(')[0].split()]; N = {p.split('=')[0]: I(p.split('=')[1]) for p in L[i + 1].split()}


def show(what, ours, a, b):
    a, b = min(mpf(a), mpf(b)), max(mpf(a), mpf(b)); good = a <= mpf(ours.a) and mpf(ours.b) <= b; ok.append(good)
    print('%-34s ours %-21s published [%s, %s]   %s' % (what, mp.nstr(mpf(ours.mid), 18), mp.nstr(a, 16), mp.nstr(b, 16), 'inside' if good else 'NOT INSIDE'))


show('mode 2: real part of eigenvalue', iv.cos(a2), '0.9985999820920383', '0.9985999820920384')
show('        imaginary part', iv.sin(a2), '0.0528968407920606', '0.0528968407920607')
show('mode 1: real part of eigenvalue', iv.cos(a1), '-0.2975966675187130', '-0.2975966675187129')
show('        imaginary part', -iv.sin(a1), '0.9546916902758484', '0.9546916902758485')
show('d11 = 2 N02 / sqrt(mu)', 2 * N['N02'] * s, '-37.610', '-37.609')
show('d12 = N11 / sqrt(mu)', N['N11'] * s, '3.510', '3.511')
show('d22 = 2 N20 / sqrt(mu)', 2 * N['N20'] * s, '0.081', '0.082')
show('d11 d22 - d12^2', (4 * N['N20'] * N['N02'] - N['N11'] ** 2) / mu, '-15.373', '-15.372')
E = mpf(float(np.load(os.path.join(RES, 'section_eight.npz'))['E'])) / mpf(mu.mid); print('%-34s ours %-21s published %s' % ('energy at their scale', mp.nstr(E, 11), '-1.2929708570')); ok.append(abs(E + mpf('1.2929708570')) < mpf('1e-9'))
print('all agree' if all(ok) else 'MISMATCH'); assert all(ok)
