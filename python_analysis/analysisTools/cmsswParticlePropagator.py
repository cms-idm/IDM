"""
Port of CMSSW BaseParticlePropagator::propagate() and ::propagateToEcalEntrance()
(CommonTools/BaseParticlePropagator, CMSSW_14_0_21). Units: cm, GeV, tesla.
Decay time and time coordinate are not ported; they do not affect the propagated position.
"""
import numpy as np
import numba as nb
import awkward as ak

C_LIGHT = 299.792458  # mm/ns, BaseParticlePropagator::c_light()


@nb.njit(error_model='numpy')
def propagate(q, x, y, z, px, py, pz, rCyl, zCyl, bField, firstLoop, success):
    """BaseParticlePropagator::propagate(). Returns (done, success, x, y, z, px, py)."""
    rCyl2 = rCyl * rCyl
    rPos2 = x * x + y * y

    if abs(rPos2 - rCyl2) < 0.00001 * rCyl and abs(z) <= zCyl:
        return True, 1, x, y, z, px, py
    if abs(abs(z) - zCyl) < 0.00001 and rPos2 <= rCyl2:
        return True, 2, x, y, z, px, py

    # Neutral particle or no field
    if abs(q) < 1E-12 or bField < 1E-12:
        pT2 = px * px + py * py
        b2 = rCyl2 * pT2
        ac = abs(x * py - y * px)
        ac2 = ac * ac
        if ac2 > b2:
            return False, success, x, y, z, px, py
        delta = np.sqrt(b2 - ac2)
        tplus = -(x * px + y * py) + delta
        tminus = -(x * px + y * py) - delta
        solution = tplus / pT2 if tminus < 0 else tminus / pT2
        if solution < 0.:
            return False, success, x, y, z, px, py
        zProp = z + pz * solution
        if abs(zProp) > zCyl:
            tplus = (zCyl - z) / pz
            tminus = (-zCyl - z) / pz
            solution = tplus if tminus < 0 else tminus
            if solution < 0.:
                return False, success, x, y, z, px, py
            success = 2
        else:
            success = 1
        xProp = x + px * solution
        yProp = y + py * solution
        zProp = z + pz * solution
        if success == 2 and xProp * xProp + yProp * yProp > rCyl2:
            return True, -1, x, y, z, px, py
        return True, success, xProp, yProp, zProp, px, py

    # Charged particle in field
    pT = np.sqrt(px * px + py * py)
    radius = -pT / (C_LIGHT * 1e-5 * bField * q)
    phi0 = 0.0 if (px == 0.0 and py == 0.0) else np.arctan2(py, px)
    xC = x - radius * np.sin(phi0)
    yC = y + radius * np.cos(phi0)
    dist = np.sqrt(xC * xC + yC * yC)

    if abs(abs(radius) - dist) > rCyl:
        return False, success, x, y, z, px, py
    if z * pz > zCyl * abs(pz):
        return True, -2, x, y, z, px, py

    rProp = min(abs(radius) + dist - 0.000001, rCyl)
    sinPhiProp = (rProp * rProp - radius * radius - dist * dist) / (2. * dist * radius)

    deltaPhi = 1E99
    # Taylor expansion for large momenta
    if 1. - abs(sinPhiProp) < 1E-9:
        cphi0 = np.cos(phi0)
        sphi0 = np.sin(phi0)
        r0 = (x * cphi0 + y * sphi0) / radius
        q0 = (x * sphi0 - y * cphi0) / radius
        rcyl2 = (rCyl2 - x * x - y * y) / (radius * radius)
        delta = r0 * r0 + rcyl2 * (1. - q0)
        if radius > 0:
            deltaPhi = (-r0 + np.sqrt(delta)) / (1. - q0)
        else:
            deltaPhi = (-r0 - np.sqrt(delta)) / (1. - q0)

    if abs(deltaPhi) > 1E-3:
        phiProp = np.arcsin(sinPhiProp)
        # on-surface cases returned above, so CMSSW's (inside || onSurface) reduces to inside
        inside = rPos2 < rCyl2 - 0.00001 * rCyl and abs(z) < zCyl - 0.00001
        phiC = 0.0 if (xC == 0.0 and yC == 0.0) else np.arctan2(yC, xC)
        phiProp = phiC + (phiProp if inside else np.pi - phiProp)
        if abs(phiProp - phi0) > 2. * np.pi:
            phiProp += -2. * np.pi if phiProp > phi0 else 2. * np.pi
        if (phiProp - phi0) * radius < 0.0:
            phiProp += 2. * np.pi if radius > 0.0 else -2. * np.pi
    else:
        phiProp = phi0 + deltaPhi

    zProp = z + (phiProp - phi0) * pz * radius / pT
    if abs(zProp) > zCyl:
        zProp = zCyl * abs(pz) / pz
        phiProp = phi0 + (zProp - z) / radius * pT / pz
        success = 2
    elif rProp < rCyl:
        if firstLoop or abs(pz) / pT < 1E-10:
            success = 0
        else:
            zProp = zCyl * abs(pz) / pz
            phiProp = phi0 + (zProp - z) / radius * pT / pz
            success = 2
    else:
        success = 1

    sProp = np.sin(phiProp)
    cProp = np.cos(phiProp)
    xProp = xC + radius * sProp
    yProp = yC - radius * cProp
    if success == 2 and xProp * xProp + yProp * yProp > rCyl2:
        return True, -1, x, y, z, px, py
    return True, success, xProp, yProp, zProp, pT * cProp, pT * sProp


@nb.njit(error_model='numpy')
def propagateToEcalEntrance(q, x, y, z, px, py, pz, bField, first):
    """BaseParticlePropagator::propagateToEcalEntrance(first). Returns (success, x, y, z)."""
    done, success, x, y, z, px, py = propagate(q, x, y, z, px, py, pz,
                                               129.0, 320.9, bField, first, 0)
    # Barrel cut corner, eta > 1.479
    if done and z * z / (x * x + y * y + z * z) > 0.81230 and success == 1:
        done, success, x, y, z, px, py = propagate(q, x, y, z, px, py, pz,
                                                   152.6, 320.9, bField, first, success)
    # Outside ECAL acceptance, eta > 3
    if z * z / (x * x + y * y + z * z) > 0.99014:
        success = 0
    return success, x, y, z


@nb.njit(error_model='numpy')
def _ecalEntranceLoop(q, px, py, pz, vx, vy, vz, bField, first):
    n = q.shape[0]
    eta = np.full(n, np.nan)
    phi = np.full(n, np.nan)
    success = np.zeros(n, dtype=np.int32)
    for i in range(n):
        s, x, y, z = propagateToEcalEntrance(q[i], vx[i], vy[i], vz[i],
                                             px[i], py[i], pz[i], bField, first)
        success[i] = s
        if s > 0:
            phi[i] = np.arctan2(y, x)
            eta[i] = np.arcsinh(z / np.sqrt(x * x + y * y))
    return eta, phi, success


def ecalEntranceEtaPhi(charge, px, py, pz, vx, vy, vz, bField=3.8, first_loop=False):
    """
    Eta/phi (seen from the origin) of a gen or reco particle at the ECAL entrance.
    Inputs (scalars, numpy or jagged awkward arrays): charge (e), px/py/pz (GeV) and
    vx/vy/vz (cm) at the production vertex. first_loop is propagateToEcalEntrance's `first`.
    Returns (eta, phi, success); success is getSuccess() (1 barrel, 2 endcap, <=0 no ECAL
    hit), and eta/phi are NaN where success <= 0.
    """
    args = (charge, px, py, pz, vx, vy, vz)

    def run(flat):
        flat = [np.ascontiguousarray(a, dtype=np.float64) for a in flat]
        return _ecalEntranceLoop(*flat, float(bField), bool(first_loop))

    if any(isinstance(a, ak.Array) for a in args):
        def leaf(layouts, **kwargs):
            if all(l.is_numpy for l in layouts):
                return tuple(ak.contents.NumpyArray(o) for o in run([l.data for l in layouts]))
        return ak.transform(leaf, *args)

    arrs = np.broadcast_arrays(*[np.asarray(a, dtype=np.float64) for a in args])
    out = run([a.ravel() for a in arrs])
    if arrs[0].ndim == 0:
        return float(out[0][0]), float(out[1][0]), int(out[2][0])
    return tuple(o.reshape(arrs[0].shape) for o in out)
