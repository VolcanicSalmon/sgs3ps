import sys
import math
import argparse
import numpy as np

# e^2 / (4 pi eps_0)
COUL = 138.935458
R_GAS = 8.31446261815324e-3          # kJ/mol/K
NA = 6.02214076e23

EPS_AH = 0.8368                      # kJ/mol
RC_AH = 2.0                          # nm
RC_DH = 4.0                          # nm
BOND_K = 8033.0                      # kJ/mol/nm^2
BOND_R0 = 0.38                       # nm

# name: (mass amu, charge e, sigma nm, lambda)
TESEI2021 = {
    'ARG': (156.19,  1.0, 0.656, 0.7249915947715212),
    'ASP': (115.09, -1.0, 0.558, 0.029182123776349763),
    'ASN': (114.10,  0.0, 0.568, 0.43832729970272843),
    'GLU': (129.11, -1.0, 0.592, 0.006100281608649786),
    'LYS': (128.17,  1.0, 0.636, 0.058617173158697924),
    'HIS': (137.14,  0.0, 0.608, 0.46519480823469783),
    'GLN': (128.13,  0.0, 0.602, 0.3268188050525212),
    'SER': (87.08,   0.0, 0.518, 0.46485701300656046),
    'CYS': (103.14,  0.0, 0.548, 0.610362354303913),
    'GLY': (57.05,   0.0, 0.450, 0.7012713677972457),
    'THR': (101.11,  0.0, 0.562, 0.5379777613307019),
    'ALA': (71.07,   0.0, 0.504, 0.0011162643859539204),
    'MET': (131.20,  0.0, 0.618, 0.7458993420826714),
    'TYR': (163.18,  0.0, 0.646, 0.9950108229594323),
    'VAL': (99.13,   0.0, 0.586, 0.41850068525598694),
    'TRP': (186.22,  0.0, 0.678, 0.9844235478393931),
    'LEU': (113.16,  0.0, 0.618, 0.5563020305733198),
    'ILE': (113.16,  0.0, 0.618, 0.6075268330845265),
    'PRO': (97.12,   0.0, 0.556, 0.37296418535993475),
    'PHE': (147.18,  0.0, 0.636, 0.9216959832175945),
}

HPS_URRY = {
    'ARG': (156.19,  1.0, 0.656, 0.479), 'ASP': (115.09, -1.0, 0.558, 0.214),
    'ASN': (114.10,  0.0, 0.568, 0.508), 'GLU': (129.11, -1.0, 0.592, -0.080),
    'LYS': (128.17,  1.0, 0.636, 0.302), 'HIS': (137.14,  0.0, 0.608, 0.685),
    'GLN': (128.13,  0.0, 0.602, 0.479), 'SER': (87.08,   0.0, 0.518, 0.508),
    'CYS': (103.14,  0.0, 0.548, 0.567), 'GLY': (57.05,   0.0, 0.450, 0.494),
    'THR': (101.11,  0.0, 0.562, 0.508), 'ALA': (71.07,   0.0, 0.504, 0.523),
    'MET': (131.20,  0.0, 0.618, 0.596), 'TYR': (163.18,  0.0, 0.646, 0.817),
    'VAL': (99.13,   0.0, 0.586, 0.585), 'TRP': (186.22,  0.0, 0.678, 0.920),
    'LEU': (113.16,  0.0, 0.618, 0.641), 'ILE': (113.16,  0.0, 0.618, 0.626),
    'PRO': (97.12,   0.0, 0.556, 0.679), 'PHE': (147.18,  0.0, 0.636, 0.744),
}

HPS_KR = {
    'ALA': (71.08, 0.0, 0.504, 0.730), 'ARG': (156.20, 1.0, 0.656, 0.000),
    'ASN': (114.10, 0.0, 0.568, 0.432), 'ASP': (115.10, -1.0, 0.558, 0.378),
    'CYS': (103.10, 0.0, 0.548, 0.595), 'GLN': (128.10, 0.0, 0.602, 0.514),
    'GLU': (129.10, -1.0, 0.592, 0.459), 'GLY': (57.05, 0.0, 0.450, 0.649),
    'HIS': (137.10, 0.5, 0.608, 0.514), 'ILE': (113.20, 0.0, 0.618, 0.973),
    'LEU': (113.20, 0.0, 0.618, 0.973), 'LYS': (128.20, 1.0, 0.636, 0.514),
    'MET': (131.20, 0.0, 0.618, 0.838), 'PHE': (147.20, 0.0, 0.636, 1.000),
    'PRO': (97.12, 0.0, 0.556, 1.000), 'SER': (87.08, 0.0, 0.518, 0.595),
    'THR': (101.10, 0.0, 0.562, 0.676), 'TRP': (186.20, 0.0, 0.678, 0.946),
    'TYR': (163.20, 0.0, 0.646, 0.865), 'VAL': (99.07, 0.0, 0.586, 0.892),
}

SETS = {'tesei2021': TESEI2021, 'hps-urry': HPS_URRY, 'hps-kr': HPS_KR}

ONE2THREE = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS', 'Q': 'GLN',
    'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'L': 'LEU', 'K': 'LYS',
    'M': 'MET', 'F': 'PHE', 'P': 'PRO', 'S': 'SER', 'T': 'THR', 'W': 'TRP',
    'Y': 'TYR', 'V': 'VAL',
}



def eps_r(T=298.0):
    """Temperature-dependent relative permittivity of water (CALVADOS Eq. 5)."""
    return (5321.0 / T + 233.76 - 0.9297 * T + 1.417e-3 * T ** 2
            - 8.292e-7 * T ** 3)


def bjerrum(T=298.0):
    """nm. B = e^2 / (4 pi eps_0 eps_r kB T)."""
    return COUL / (eps_r(T) * R_GAS * T)


def debye(ionic=0.15, T=298.0):
    rho = ionic * NA / 1e24
    return math.sqrt(1.0 / (8.0 * math.pi * bjerrum(T) * rho))



def u_lj(r, sigma, eps=EPS_AH):
    s = sigma / r
    return 4.0 * eps * (s ** 12 - s ** 6)


def u_ah(r, sigma, lam, eps=EPS_AH, rc=RC_AH):
    """Ashbaugh-Hatch """
    r = np.asarray(r, dtype=float)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), r.shape)
    lam = np.broadcast_to(np.asarray(lam, dtype=float), r.shape)
    out = np.zeros_like(r)
    rmin = 2.0 ** (1.0 / 6.0) * sigma
    ulj_rc = u_lj(rc, sigma, eps)
    a = r <= rmin
    b = (r > rmin) & (r <= rc)
    out[a] = (u_lj(r[a], sigma[a], eps) - lam[a] * ulj_rc[a]
              + eps * (1.0 - lam[a]))
    out[b] = lam[b] * (u_lj(r[b], sigma[b], eps) - ulj_rc[b])
    return out


def f_ah(r, sigma, lam, eps=EPS_AH, rc=RC_AH):
    """-du/dr. The shift is constant, so it does not enter the force."""
    r = np.asarray(r, dtype=float)
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), r.shape)
    lam = np.broadcast_to(np.asarray(lam, dtype=float), r.shape)
    out = np.zeros_like(r)
    rmin = 2.0 ** (1.0 / 6.0) * sigma

    def dlj(x, sg):
        return 24.0 * eps * (2.0 * sg ** 12 / x ** 13 - sg ** 6 / x ** 7)

    a = r <= rmin
    b = (r > rmin) & (r <= rc)
    out[a] = dlj(r[a], sigma[a])
    out[b] = lam[b] * dlj(r[b], sigma[b])
    return out


def u_dh(r, zz, ionic=0.15, T=298.0, rc=RC_DH):
    """Debye-Huckel, truncated and shifted at rc (CALVADOS Eq. 4)."""
    r = np.asarray(r, dtype=float)
    zz = np.broadcast_to(np.asarray(zz, dtype=float), r.shape)
    D = debye(ionic, T)
    pre = COUL / eps_r(T)
    out = np.zeros_like(r)
    m = r <= rc
    out[m] = pre * zz[m] * (np.exp(-r[m] / D) / r[m]
                            - math.exp(-rc / D) / rc)
    return out


def f_dh(r, zz, ionic=0.15, T=298.0, rc=RC_DH):
    r = np.asarray(r, dtype=float)
    zz = np.broadcast_to(np.asarray(zz, dtype=float), r.shape)
    D = debye(ionic, T)
    pre = COUL / eps_r(T)
    out = np.zeros_like(r)
    m = r <= rc
    out[m] = (pre * zz[m] * np.exp(-r[m] / D)
              * (1.0 / r[m] ** 2 + 1.0 / (D * r[m])))
    return out


def pair_table(sigma, lam, zz, rmin, rcut, n=1000, ionic=0.15, T=298.0):
    """(U, F) on hoomd.md.pair.Table's grid: n points on [rmin, rcut]"""
    r = np.linspace(rmin, rcut, n)
    U = u_ah(r, sigma, lam) + u_dh(r, zz, ionic, T)
    F = f_ah(r, sigma, lam) + f_dh(r, zz, ionic, T)
    return U, F



if __name__ == '__main__':
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--set', default='tesei2021', choices=sorted(SETS))
    p.add_argument('--show', action='store_true')
    p.add_argument('--debye', type=float)
    p.add_argument('--temp', type=float, default=298.0)
    if a.debye is not None:
        print(f"  T = {a.temp:g} K, I = {a.debye:g} M")
        print(f"  eps_r   = {eps_r(a.temp):.2f}")
        print(f"  Bjerrum = {bjerrum(a.temp):.3f} nm")
        print(f"  Debye   = {debye(a.debye, a.temp):.3f} nm")
        raise SystemExit(0)
    if a.show:
        t = SETS[a.set]
        print(f"  {a.set}  ({len(t)} residues)")
        print(f"  {'res':<5s}{'mass':>9s}{'charge':>8s}{'sigma':>8s}"
              f"{'lambda':>9s}")
        for k in sorted(t, key=lambda k: -t[k][3]):
            m, q, s, l = t[k]
            print(f"  {k:<5s}{m:9.2f}{q:8.1f}{s:8.3f}{l:9.4f}")
        raise SystemExit(0)
    raise SystemExit(__doc__)
