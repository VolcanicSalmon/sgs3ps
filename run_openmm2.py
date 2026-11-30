import os
import sys
import json
import math
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
import hps_params as HP

TWO16 = 2.0 ** (1.0 / 6.0)

# Ashbaugh-Hatch
AH_EXPR = (
    "select(step(r - {t}*sg), lam*(lj - ljrc), lj - lam*ljrc + eps*(1-lam));"
    "lj = 4*eps*((sg/r)^12 - (sg/r)^6);"
    "ljrc = 4*eps*((sg/rcah)^12 - (sg/rcah)^6);"
    "sg = 0.5*(sigma1 + sigma2);"
    "lam = 0.5*(lambda1 + lambda2)"
).format(t=TWO16)

DH_EXPR = ("pre*q1*q2*(exp(-r/dlen)/r - exp(-rcdh/dlen)/rcdh)")


def read_chain(path):
    """(types, typeid, mass, charge, pos nm, bonds, bond_r0) """
    import gsd.hoomd
    with gsd.hoomd.open(name=path, mode='r') as t:
        f = t[0]
        types = list(f.particles.types)
        typeid = np.array(f.particles.typeid, dtype=int)
        mass = np.array(f.particles.mass, dtype=float)
        charge = np.array(f.particles.charge, dtype=float)
        pos = np.array(f.particles.position, dtype=float)
        bonds = np.array(f.bonds.group, dtype=int)
        btype = np.array(f.bonds.typeid, dtype=int)
        bnames = list(f.bonds.types)
    return types, typeid, mass, charge, pos, bonds, btype, bnames


def bond_lengths(pos, bonds, btype, bnames, meta):
    """Per-bond (k, r0). The network r0 comes from the STRUCTURE, not from
    the binned bond type - OpenMM takes it per bond, so use the exact one."""
    bp = meta['bond_params']
    k = np.empty(len(bonds))
    r0 = np.empty(len(bonds))
    for i, (ij, t) in enumerate(zip(bonds, btype)):
        nm = bnames[t]
        kk, _ = bp[nm]
        k[i] = kk
        r0[i] = (HP.BOND_R0 if nm == 'chain'
                 else float(np.linalg.norm(pos[ij[0]] - pos[ij[1]])))
    return k, r0


def replicate(pos, n_copy, spacing):
    """n_copy copies of one chain on the most cubic lattice."""
    best, top = None, int(round(n_copy ** (1 / 3))) + 3
    for nx in range(1, top + 1):
        for ny in range(nx, top + 1):
            nz = -(-n_copy // (nx * ny))
            tot = nx * ny * nz
            if tot < n_copy:
                continue
            asp = max(nx, ny, nz) / min(nx, ny, nz)
            s = (asp > 2.0, tot - n_copy, asp)
            if best is None or s < best[0]:
                best = (s, (nx, ny, nz))
    nx, ny, nz = best[1]
    c = pos - pos.mean(axis=0)
    out = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if len(out) == nx * ny * nz:
                    break
                out.append(c + spacing * np.array([i, j, k]))
    return np.vstack(out), nx * ny * nz, (nx, ny, nz)


def build_system(types, typeid, mass, charge, bonds, bk, br0, n_copy,
                 box, a):
    """an OpenMM System for n_copy chains."""
    import openmm
    from openmm import unit

    tbl = HP.SETS[a.set]
    n1 = len(mass)
    sysm = openmm.System()
    for _ in range(n_copy):
        for m in mass:
            sysm.addParticle(m * unit.amu)
    # box is a 3x3 of box VECTORS; its rows are what OpenMM wants.
    # np.diag() would hand back three scalars instead.
    sysm.setDefaultPeriodicBoxVectors(*[openmm.Vec3(*v) * unit.nanometer
                                        for v in box])

    # --- bonds, with per-bond r0 (no binning)
    bf = openmm.HarmonicBondForce()
    bf.setUsesPeriodicBoundaryConditions(True)
    for c in range(n_copy):
        off = c * n1
        for (i, j), k, r0 in zip(bonds, bk, br0):
            bf.addBond(int(i) + off, int(j) + off,
                       float(r0) * unit.nanometer,
                       float(k) * unit.kilojoule_per_mole/ unit.nanometer ** 2)
    bf.setForceGroup(0)
    sysm.addForce(bf)

    sig = np.array([tbl[types[t]][2] for t in typeid])
    lam = np.array([tbl[types[t]][3] for t in typeid])

    ah = openmm.CustomNonbondedForce(AH_EXPR)
    ah.addPerParticleParameter('sigma')
    ah.addPerParticleParameter('lambda')
    ah.addGlobalParameter('eps', HP.EPS_AH)
    ah.addGlobalParameter('rcah', a.rc_ah)
    ah.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    ah.setCutoffDistance(a.rc_ah * unit.nanometer)

    dh = openmm.CustomNonbondedForce(DH_EXPR)
    dh.addPerParticleParameter('q')
    dh.addGlobalParameter('pre', HP.COUL / HP.eps_r(a.temp))
    dh.addGlobalParameter('dlen', HP.debye(a.ionic, a.temp))
    dh.addGlobalParameter('rcdh', a.rc_dh)
    dh.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    dh.setCutoffDistance(a.rc_dh * unit.nanometer)

    for _ in range(n_copy):
        for s, l, q in zip(sig, lam, charge):
            ah.addParticle([float(s), float(l)])
            dh.addParticle([float(q)])

   
    for c in range(n_copy):
        off = c * n1
        for i, j in bonds:
            ah.addExclusion(int(i) + off, int(j) + off)
            dh.addExclusion(int(i) + off, int(j) + off)
    ah.setForceGroup(1)
    dh.setForceGroup(2)
    sysm.addForce(ah)
    sysm.addForce(dh)
    return sysm, ah, dh


def make_topology(types, typeid, n_chain, box):
    from openmm import app, unit
    top = app.Topology()
    for _ in range(n_chain):
        ch = top.addChain()
        for t in typeid:
            res = top.addResidue(types[t], ch)
            top.addAtom('CA', app.element.carbon, res)
    top.setUnitCellDimensions(tuple(np.diag(box)) * unit.nanometer)
    return top


def cube_side(n_chain, n_res, rho_mgml):
    vol = n_chain * n_res * 110.0 * 1e3 / (rho_mgml * HP.NA * 1e-21)
    return vol ** (1 / 3)


def min_box(a):
    return 2.0 * max(a.rc_ah, a.rc_dh)


def rescale(sim, factor, box):
    import openmm
    from openmm import unit
    st = sim.context.getState(getPositions=True)
    p = np.array(st.getPositions().value_in_unit(unit.nanometer))
    sim.context.setPositions(p * factor)
    nb = box * factor
    sim.context.setPeriodicBoxVectors(*[openmm.Vec3(*v) * unit.nanometer for v in nb])
    return nb


def closest_pair(p, box, sample=4000, seed=0):
    from scipy.spatial import cKDTree
    if len(p) > sample:
        p = p[np.random.default_rng(seed).choice(len(p), sample, False)]
    q = p - box * np.floor(p / box)
    t = cKDTree(q, boxsize=box)
    d, _ = t.query(q, k=2)
    return float(d[:, 1].min())


def main(a):
    import openmm
    from openmm import app, unit

    meta_path = a.gsd.replace('.gsd', '.json')
    if not os.path.exists(meta_path):
        print(f"  !! {meta_path} not found (build_hps.py writes it)")
        return 1
    meta = json.load(open(meta_path))
    types, typeid, mass, charge, pos, bonds, btype, bnames = \
        read_chain(a.gsd)
    bk, br0 = bond_lengths(pos, bonds, btype, bnames, meta)
    n1 = len(mass)
    print(f"  {a.gsd}: {n1} residues, {len(bonds)} bonds, "
          f"net charge {charge.sum():+.0f} e")
    print(f"  per-bond r0 taken from the structure "
          f"(no 0.01 nm binning): "
          f"{br0.min():.3f}-{br0.max():.3f} nm")
    if br0.min() < 0.3:
        bad = int((br0 < 0.3).sum())
        print(f"  !! {bad} restraint(s) shorter than 0.3 nm, the shortest "
              f"{br0.min():.3f} nm.\n"
              f"     Two Ca atoms cannot be that close in a real structure - "
              f"check the input\n"
              f"     PDB. Restraining a pair at that separation against an "
              f"Ashbaugh-Hatch wall\n"
              f"     that wants them ~0.5 nm apart will fight itself.")

    ext = float((pos.max(0) - pos.min(0)).max())
    spacing = ext + 2.0
    allpos, n_chain, grid = replicate(pos, a.n, spacing)
    L0 = spacing * max(grid)
    print(f"  replicate {grid[0]}x{grid[1]}x{grid[2]} = {n_chain} chains, "
          f"{len(allpos)} particles in a {L0:.1f} nm box")
    box = np.eye(3) * L0
    allpos = allpos - allpos.mean(axis=0) + L0 / 2

    sysm, ah, dh = build_system(types, typeid, mass, charge, bonds, bk, br0,
                                n_chain, box, a)
    print(f"  forces: bonds grp0, AH r_c {a.rc_ah} nm grp1, "
          f"DH r_c {a.rc_dh} nm grp2")
    print(f"  Debye {HP.debye(a.ionic, a.temp):.3f} nm, "
          f"eps_r {HP.eps_r(a.temp):.1f}, "
          f"kT {HP.R_GAS*a.temp:.4f} kJ/mol")
    groups = {}
    for f in sysm.getForces():
        rc = (f.getCutoffDistance().value_in_unit(unit.nanometer)
              if hasattr(f, 'getCutoffDistance') else None)
        groups.setdefault(f.getForceGroup(), set()).add(rc)
    bad = [g for g, c in groups.items() if len({x for x in c if x}) > 1]
    if bad:
        print(f"  !! force group(s) {bad} mix cutoffs; CUDA will refuse this")
        return 1

    integ = openmm.LangevinMiddleIntegrator(
        a.temp * unit.kelvin, a.friction / unit.picosecond,
        a.dt * unit.picosecond)
    plat = openmm.Platform.getPlatformByName(a.platform) if a.platform \
        else None
    top = make_topology(types, typeid, n_chain, box)
    sim = app.Simulation(top, sysm, integ, plat)
    sim.context.setPositions(allpos * unit.nanometer)
    print(f"  platform: {sim.context.getPlatform().getName()}")

    def energy():
        return sim.context.getState(getEnergy=True).getPotentialEnergy() \
            .value_in_unit(unit.kilojoule_per_mole)

    print(f"  E i: {energy():.3e} kJ/mol")
    sim.minimizeEnergy(maxIterations=a.min_steps)
    print(f"  E o: {energy():.3e} kJ/mol")

    if a.benchmark:
        Lc = cube_side(n_chain, n1, a.rho)
        floor = min_box(a)
        if Lc < floor:
            print(f"\n  !! the dense cube would be {Lc:.1f} nm, but OpenMM "
                  f"needs every box side\n"
                  f"     >= 2x the largest cutoff = {floor:.1f} nm "
                  f"(Debye-Huckel is {a.rc_dh:g} nm).\n"
                  f"     Use more chains (cost is linear in N, and the "
                  f"density is fixed by\n"
                  f"     the physics), or a shorter --rc-dh. "
                  f"{int(np.ceil(n_chain * (floor/Lc)**3))} chains would "
                  f"reach it.")
            return 1
        sim.step(100)
        t0 = time.time()
        sim.step(a.benchmark)
        dil = a.benchmark * a.dt / 1000.0 / ((time.time() - t0) / 86400.0)
        print(f"\n  compressing to {Lc:.1f} nm ({a.rho:g} mg/mL) to time "
              f"the density that matters")
        nb = box
        steps = 40
        f = (Lc / L0) ** (1.0 / steps)
        for _ in range(steps):
            nb = rescale(sim, f, nb)
            sim.step(a.bench_compress // steps)
        p = np.array(sim.context.getState(getPositions=True).getPositions()
                     .value_in_unit(unit.nanometer))
        print(f"  [dense] box {nb[0,0]:.1f} nm, closest pair "
              f"{closest_pair(p, np.diag(nb)):.3f} nm")
        sim.step(100)
        t0 = time.time()
        sim.step(a.benchmark)
        den = a.benchmark * a.dt / 1000.0 / ((time.time() - t0) / 86400.0)
        print(f"\n  BENCHMARK on {sim.context.getPlatform().getName()}")
        print(f"    dilute : {dil:9.1f} ns/day   (not representative)")
        print(f"    dense  : {den:9.1f} ns/day   <- plan from this")
        for us in (0.5, 1.0, 2.0):
            print(f"    {us:g} us: {1000*us/den:.1f} day(s)")
        if abs(n_chain * n1 - 40000) < 4000 and a.rc_dh > 3.5:
            print(f"\n  reference: HOOMD CPU gave 1.00 ns/day for this "
                  f"system at these cutoffs.")
        return 0
    Lc = cube_side(n_chain, n1, a.rho)
    floor = min_box(a)
    if Lc < floor or a.lz < floor:
        print(f"  !! box would be {Lc:.1f} x {Lc:.1f} x {a.lz:g} nm but "
              f"every side must be >= {floor:.1f} nm")
        return 1
    if a.disperse:
        rho_avg = (n_chain * n1 * 110.0 * 1e3
                   / (Lc * Lc * a.lz * HP.NA * 1e-21))
        print(f"\n  DISPERSED start: straight to "
              f"{Lc:.1f} x {Lc:.1f} x {a.lz:g} nm, no compression")
        print(f"  mean density {rho_avg:.0f} mg/mL "
              f"({100*rho_avg/a.rho:.0f}% of the dense phase) - the chains "
              f"must find each other")
        if a.lz > 200:
            print(f"  ! z = {a.lz:g} nm is a long way to diffuse. A shorter "
                  f"box (120 nm) condenses\n"
                  f"    in reachable time, and coexistence densities are "
                  f"intensive, so the two\n"
                  f"    starts do not have to share a box.")
        nb, steps = box, a.compress_stages
        tgt = np.diag([Lc, Lc, a.lz])
        for k in range(steps):
            f = ((tgt[0, 0] / L0) ** (1.0 / steps),
                 (tgt[1, 1] / L0) ** (1.0 / steps),
                 (tgt[2, 2] / L0) ** (1.0 / steps))
            st = sim.context.getState(getPositions=True)
            pp = np.array(st.getPositions().value_in_unit(unit.nanometer))
            sim.context.setPositions(pp * np.array(f))
            nb = nb * np.diag(f)
            sim.context.setPeriodicBoxVectors(
                *[openmm.Vec3(*v) * unit.nanometer for v in nb])
            sim.step(a.compress_steps // steps)
        p = np.array(sim.context.getState(getPositions=True).getPositions()
                     .value_in_unit(unit.nanometer))
        print(f"  [dispersed] box {nb[0,0]:.1f} x {nb[1,1]:.1f} x "
              f"{nb[2,2]:.1f} nm, closest pair "
              f"{closest_pair(p, np.diag(nb)):.3f} nm")
    else:
        print(f"\n  dense cube {Lc:.1f} nm at {a.rho:g} mg/mL, "
              f"then slab {Lc:.1f} x {Lc:.1f} x {a.lz:g} nm")

    #compress
    if a.disperse:
        pass
    else:
      nb, steps = box, a.compress_stages
      f = (Lc / L0) ** (1.0 / steps)
      for _ in range(steps):
        nb = rescale(sim, f, nb)
        sim.step(a.compress_steps // steps)
      p = np.array(sim.context.getState(getPositions=True).getPositions()
                   .value_in_unit(unit.nanometer))
      print(f"  [compressed] {nb[0,0]:.1f} nm, closest pair "
            f"{closest_pair(p, np.diag(nb)):.3f} nm, E {energy():.3e} kJ/mol")

      # extend z: do NOT scale positions. Enlarging the box in z while
      # leaving the chains where they are is what turns the cube into a
      # slab - scaling would stretch the dense phase into a dilute one.
      p = p - p.mean(axis=0) + np.array([Lc / 2, Lc / 2, a.lz / 2])
      sim.context.setPositions(p * unit.nanometer)
      slab = np.diag([Lc, Lc, a.lz])
      sim.context.setPeriodicBoxVectors(*[openmm.Vec3(*v) * unit.nanometer
                                          for v in slab])
      print(f"  [extended] {Lc:.1f} x {Lc:.1f} x {a.lz:g} nm, "
            f"slab fills {100*Lc/a.lz:.0f}% of z")

    # a .gro of the system, so slab_density.py can read the trajectory
    gro = a.out + '.gro'
    with open(gro, 'w') as fh:
        fh.write(f"{n_chain} x {n1} residues, HPS slab\n{len(p):d}\n")
        for k, c in enumerate(p):
            ch, i = divmod(k, n1)
            rid = ch * n1 + i + 1
            fh.write(f"{rid % 100000:5d}{types[typeid[i]][:5]:<5s}"
                     f"{'CA':>5s}{(k+1) % 100000:5d}"
                     f"{c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}\n")
        fh.write(f"{Lc:10.5f}{Lc:10.5f}{a.lz:10.5f}\n")
    print(f"  -> {gro}")
    # The PDB is a convenience for PyMOL/ChimeraX, not part of the
    # simulation. An old build_hps.py without write_cg_pdb must not kill a
    # run that is otherwise ready to go - gro_to_pdb.py can make it later
    # from the .gro, which is written above regardless.
    try:
        from build_hps import write_cg_pdb
    except ImportError:
        write_cg_pdb = None
    if write_cg_pdb is None:
        print(f"  ! build_hps.py has no write_cg_pdb (old copy), so no "
              f"PDB written.\n"
              f"    Harmless - the run continues. Afterwards:\n"
              f"      python3 gro_to_pdb.py {gro} --nres {n1} "
              f"-o {a.out}.pdb")
    else:
        pdb = a.out + '.pdb'
        write_cg_pdb(pdb, [types[t] for t in typeid], p, n1,
                     title=f"{n_chain} chains, HPS slab",
                     box=(Lc, Lc, a.lz))
        print(f"  -> {pdb}  (open this, then load the dcd onto it)")

    sim.step(a.eq_steps)
    print(f"  equilibrated {a.eq_steps} steps, E {energy():.3e} kJ/mol")

    sim.topology.setUnitCellDimensions((Lc, Lc, a.lz) * unit.nanometer)
    sim.reporters.append(app.DCDReporter(a.out + '_md.dcd', a.dump_every))
    sim.reporters.append(app.StateDataReporter(
        a.out + '_md.log', a.dump_every, step=True, time=True,
        potentialEnergy=True, temperature=True, speed=True))
    t0 = time.time()
    sim.step(a.steps)
    w = time.time() - t0
    print(f"  production {a.steps} steps = {a.steps*a.dt/1000:.1f} ns "
          f"in {w/3600:.1f} h")
    print(f"  -> {a.out}_md.dcd ({a.steps//a.dump_every} frames), "
          f"{a.out}_md.log")
    print(f"\n  python3 slab_density.py {gro} {a.out}_md.dcd \\")
    print(f"      --box {Lc:.1f} {Lc:.1f} {a.lz:g} "
          f"-o dens_{a.out}.csv --plot dens_{a.out}.png")
    return 0


# ------------------------------------------------------------------ selftest

def selftest():
    ok = True

    def check(m, g, x=''):
        nonlocal ok
        ok &= bool(g)
        print(f"  {m}: {'ok' if g else 'FAIL'} {x}")

    import openmm
    from openmm import unit

    class A:
        set = 'tesei2021'
        rc_ah = HP.RC_AH
        rc_dh = HP.RC_DH
        temp = 298.0
        ionic = 0.15
    a = A()

    tbl = HP.SETS['tesei2021']
    for pair in (('TRP', 'TRP'), ('ALA', 'GLU'), ('ARG', 'GLU'),
                 ('ARG', 'ARG'), ('GLY', 'TYR')):
        ta, tb = pair
        sysm = openmm.System()
        sysm.addParticle(1.0 * unit.amu)
        sysm.addParticle(1.0 * unit.amu)
        ahf = openmm.CustomNonbondedForce(AH_EXPR)
        ahf.addPerParticleParameter('sigma')
        ahf.addPerParticleParameter('lambda')
        ahf.addGlobalParameter('eps', HP.EPS_AH)
        ahf.addGlobalParameter('rcah', a.rc_ah)
        ahf.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffNonPeriodic)
        ahf.setCutoffDistance(a.rc_ah * unit.nanometer)
        dhf = openmm.CustomNonbondedForce(DH_EXPR)
        dhf.addPerParticleParameter('q')
        dhf.addGlobalParameter('pre', HP.COUL / HP.eps_r(a.temp))
        dhf.addGlobalParameter('dlen', HP.debye(a.ionic, a.temp))
        dhf.addGlobalParameter('rcdh', a.rc_dh)
        dhf.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffNonPeriodic)
        dhf.setCutoffDistance(a.rc_dh * unit.nanometer)
        for t in (ta, tb):
            ahf.addParticle([tbl[t][2], tbl[t][3]])
            dhf.addParticle([tbl[t][1]])
        sysm.addForce(ahf)
        sysm.addForce(dhf)
        ctx = openmm.Context(sysm, openmm.VerletIntegrator(0.001),
                             openmm.Platform.getPlatformByName('Reference'))
        sij = 0.5 * (tbl[ta][2] + tbl[tb][2])
        lij = 0.5 * (tbl[ta][3] + tbl[tb][3])
        zz = tbl[ta][1] * tbl[tb][1]
        worst = 0.0
        for r in (0.35, 0.5, 0.7, 0.9, 1.2, 1.8, 2.5, 3.5):
            ctx.setPositions([[0, 0, 0], [r, 0, 0]] * unit.nanometer)
            got = ctx.getState(getEnergy=True).getPotentialEnergy() \
                .value_in_unit(unit.kilojoule_per_mole)
            want = (float(HP.u_ah(np.array([r]), sij, lij, rc=a.rc_ah)[0])
                    + float(HP.u_dh(np.array([r]), zz, a.ionic, a.temp,
                                    rc=a.rc_dh)[0]))
            worst = max(worst, abs(got - want))
        check(f"OpenMM {ta}-{tb} matches hps_params to 1e-6 kJ/mol",
              worst < 1e-6, f"worst {worst:.2e}")

    # the expression must vanish at and beyond both cutoffs
    check("AH_EXPR has no energy-shift bug: it is written shifted",
          'lam*ljrc' in AH_EXPR and 'eps*(1-lam)' in AH_EXPR)
    check("DH_EXPR is written shifted",
          'exp(-rcdh/dlen)/rcdh' in DH_EXPR)

    # per-bond r0 
    import tempfile
    import gsd.hoomd
    d = tempfile.mkdtemp()
    g = os.path.join(d, 'c.gsd')
    rng = np.random.default_rng(1)
    p = np.cumsum(rng.normal(0, 0.38, (6, 3)), axis=0)
    fr = gsd.hoomd.Frame()
    fr.particles.N = 6
    fr.particles.types = ['GLY', 'TRP']
    fr.particles.typeid = [0, 0, 1, 1, 0, 0]
    fr.particles.mass = [57.05] * 2 + [186.22] * 2 + [57.05] * 2
    fr.particles.charge = [0.0] * 6
    fr.particles.position = p
    fr.configuration.box = [50, 50, 50, 0, 0, 0]
    fr.bonds.N = 6
    fr.bonds.types = ['chain', 'net0.55']
    fr.bonds.group = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [1, 4]]
    fr.bonds.typeid = [0, 0, 0, 0, 0, 1]
    with gsd.hoomd.open(name=g, mode='w') as t:
        t.append(fr)
    ty, ti, ms, ch, ps, bd, bt, bn = read_chain(g)
    meta = dict(bond_params={'chain': [HP.BOND_K, HP.BOND_R0],
                             'net0.55': [700.0, 0.55]})
    bk, br0 = bond_lengths(ps, bd, bt, bn, meta)
    check("chain bonds keep r0 = 0.38 exactly",
          bool(np.allclose(br0[:5], HP.BOND_R0)), f"{br0[:5]}")
    true_len = float(np.linalg.norm(ps[1] - ps[4]))
    check("the network bond uses the EXACT structural distance, "
          "not the 0.55 bin",
          abs(br0[5] - true_len) < 1e-12 and abs(br0[5] - 0.55) > 1e-6,
          f"{br0[5]:.6f} vs bin 0.55, true {true_len:.6f}")
    check("network k comes from the metadata", abs(bk[5] - 700.0) < 1e-9)
    check("chain k is 8033", abs(bk[0] - HP.BOND_K) < 1e-9)

    # replicate
    out, n, grid = replicate(p, 64, 5.0)
    check("replicate 64 -> 4x4x4", grid == (4, 4, 4) and n == 64,
          f"{grid}")
    check("replicate produces n*N particles", len(out) == 64 * 6)
    d0 = np.linalg.norm(out[1] - out[0])
    d1 = np.linalg.norm(out[7] - out[6])
    check("every copy is rigid (same internal distances)",
          abs(d0 - d1) < 1e-12)
    check("a prime target is not a line",
          max(replicate(p, 61, 5.0)[2]) / min(replicate(p, 61, 5.0)[2])
          <= 2.0, f"{replicate(p, 61, 5.0)[2]}")

    # force groups: CUDA refuses a group whose members disagree on the
    # cutoff. The CPU platform does not, so this is asserted rather than
    # discovered on a GPU.
    class B(A):
        set = 'tesei2021'
    bb = B()
    sysm2, ah2, dh2 = build_system(
        ['GLY', 'TRP'], np.array([0, 1, 0]), np.array([57.05, 186.22, 57.05]),
        np.array([0.0, 0.0, 0.0]), np.array([[0, 1], [1, 2]]),
        np.array([HP.BOND_K] * 2), np.array([0.38, 0.38]), 1,
        np.eye(3) * 20.0, bb)
    gs = {}
    for f in sysm2.getForces():
        rc = (f.getCutoffDistance().value_in_unit(unit.nanometer)
              if hasattr(f, 'getCutoffDistance') else None)
        gs.setdefault(f.getForceGroup(), set()).add(rc)
    check("AH and DH are in different force groups",
          ah2.getForceGroup() != dh2.getForceGroup(),
          f"AH grp{ah2.getForceGroup()}, DH grp{dh2.getForceGroup()}")
    check("no force group mixes two cutoffs (CUDA refuses that)",
          all(len({x for x in c if x}) <= 1 for c in gs.values()),
          f"{ {g: sorted(x for x in c if x) for g, c in gs.items()} }")
    check("the two cutoffs are the ones asked for",
          abs(ah2.getCutoffDistance().value_in_unit(unit.nanometer)
              - HP.RC_AH) < 1e-9
          and abs(dh2.getCutoffDistance().value_in_unit(unit.nanometer)
                  - HP.RC_DH) < 1e-9)

    check("cube_side round-trips the density",
          abs(cube_side(64, 625, 400.0) - 26.34) < 0.05,
          f"{cube_side(64, 625, 400.0):.2f}")

    print(f"\n  {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == '__main__':
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('gsd', nargs='?')
    p.add_argument('-n', type=int, default=64)
    p.add_argument('-o', '--out', default='slab')
    p.add_argument('--rho', type=float, default=400.0)
    p.add_argument('--lz', type=float, default=400.0)
    p.add_argument('--temp', type=float, default=298.0)
    p.add_argument('--ionic', type=float, default=0.15)
    p.add_argument('--set', default='tesei2021', choices=sorted(HP.SETS))
    p.add_argument('--dt', type=float, default=0.01, help='ps')
    p.add_argument('--friction', type=float, default=0.01, help='1/ps')
    p.add_argument('--rc-ah', type=float, default=HP.RC_AH)
    p.add_argument('--rc-dh', type=float, default=HP.RC_DH)
    p.add_argument('--platform', help='CUDA, OpenCL, CPU, Reference')
    p.add_argument('--min-steps', type=int, default=5000)
    p.add_argument('--benchmark', type=int)
    p.add_argument('--disperse', action='store_true')
    p.add_argument('--bench-compress', type=int, default=20000)
    p.add_argument('--compress-steps', type=int, default=200000)
    p.add_argument('--compress-stages', type=int, default=40)
    p.add_argument('--eq-steps', type=int, default=500000)
    p.add_argument('--steps', type=int, default=100000000)
    p.add_argument('--dump-every', type=int, default=50000)
    p.add_argument('--selftest', action='store_true')
    a = p.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    if not a.gsd:
        raise SystemExit(__doc__)
    raise SystemExit(main(a))
