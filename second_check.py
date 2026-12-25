"""Second check of the paper "Numerical ranges of products of normal matrices: order three suffices".
It shares no code with verify.py and works in another way.

usage: python3 second_check.py      (Python 3.8 or later, no packages)

A. Random complex normal matrices of order 4 to 8 and random unit vectors x. The three eigenvalues are not looked
   up among all triples: weights are moved along directions that keep the sum and the mean and do not make the
   variance smaller, until at most three are left. B1 is diagonal and B2 is written down with an explicit unitary
   matrix. That z lies in W(B1 B2) is tested from outside: for 120 directions the largest eigenvalue of the
   Hermitian part of the turned matrix has to reach z.
B. The same if only A1 is normal: B1 is normal, B2 is not.
C. The example: -1/2 against 2 x 2 normal matrices, by random search over the eigenvalues and the angle between
   the eigenvectors. The distance from -1/2 to the ellipse W(B1 B2) is computed with the support function.
D. The same smallest distance from a closed formula for the largest variance in a triangle, on a fine grid.
E. Products of 2 to 7 matrices, some of them normal and some not: the matrices of order three are built factor by factor
   as in the proof of the theorem. The value z, normality and the inclusions of the numerical ranges are tested.
F. Three matrices of order two with numerical ranges in the unit disc, by random search: their product does not reach
   the value 8, which three matrices of order three reach.
"""
import cmath
import math
import random

rng = random.Random(8491)


def inner(x, y):
    return sum(a.conjugate() * b for a, b in zip(x, y))


def norm(x):
    return math.sqrt(sum(abs(a) ** 2 for a in x))


def gauss_vector(n):
    return [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]


def orthonormal(vectors, n):
    """orthonormal basis of C^n that begins with the given orthonormal vectors"""
    basis = [list(v) for v in vectors]
    while len(basis) < n:
        v = gauss_vector(n)
        for _ in range(2):
            for b in basis:
                c = inner(b, v)
                v = [p - c * q for p, q in zip(v, b)]
        s = norm(v)
        if s > 1e-3:
            basis.append([p / s for p in v])
    return basis


def matrix_from(basis, eig):
    n = len(eig)
    return [[sum(basis[k][i] * eig[k] * basis[k][j].conjugate() for k in range(n)) for j in range(n)] for i in range(n)]


def times(A, x):
    return [sum(p * q for p, q in zip(row, x)) for row in A]


def adj(A):
    return [[A[i][j].conjugate() for i in range(len(A))] for j in range(len(A[0]))]


def prod(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]


def kernel_direction(rows, ncol):
    """a nonzero real vector t with rows * t = 0 (three rows, four columns)"""
    M = [r[:] for r in rows]
    piv, r = [], 0
    for c in range(ncol):
        if r == len(M):
            break
        p = max(range(r, len(M)), key=lambda i: abs(M[i][c]))
        if abs(M[p][c]) < 1e-9:
            continue
        M[r], M[p] = M[p], M[r]
        q = M[r][c]
        M[r] = [v / q for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        piv.append(c)
        r += 1
    free = [c for c in range(ncol) if c not in piv][0]
    t = [0.0] * ncol
    t[free] = 1.0
    for i, c in enumerate(piv):
        t[c] = -M[i][free]
    return t


def reduce_weights(eig, s):
    """move weights until at most three are left; the mean stays and the variance does not go down"""
    s = list(s)
    while True:
        on = [k for k in range(len(s)) if s[k] > 0]
        if len(on) <= 3:
            return on, [s[k] for k in on]
        four = on[:4]
        t = kernel_direction([[1.0] * 4, [eig[k].real for k in four], [eig[k].imag for k in four]], 4)
        if sum(a * abs(eig[k]) ** 2 for a, k in zip(t, four)) < 0:
            t = [-a for a in t]
        step, out = min((s[k] / -a, k) for a, k in zip(t, four) if a < 0)
        for a, k in zip(t, four):
            s[k] = max(0.0, s[k] + step * a)
        s[out] = 0.0


def largest_eigenvalue3(H):
    """largest eigenvalue of a Hermitian 3 x 3 matrix (trigonometric formula)"""
    q = (H[0][0] + H[1][1] + H[2][2]).real / 3
    off = abs(H[0][1]) ** 2 + abs(H[0][2]) ** 2 + abs(H[1][2]) ** 2
    d = [H[i][i].real - q for i in range(3)]
    p = math.sqrt((d[0] ** 2 + d[1] ** 2 + d[2] ** 2 + 2 * off) / 6)
    if p < 1e-15:
        return q
    det = (d[0] * d[1] * d[2] + 2 * (H[0][1] * H[1][2] * H[2][0]).real
           - d[0] * abs(H[1][2]) ** 2 - d[1] * abs(H[0][2]) ** 2 - d[2] * abs(H[0][1]) ** 2)
    r = max(-1.0, min(1.0, det / (2 * p ** 3)))
    return q + 2 * p * math.cos(math.acos(r) / 3)


def deficit(P, z, directions=120):
    """largest amount by which z sticks out of the numerical range of the 3 x 3 matrix P"""
    worst = -1e9
    for k in range(directions):
        w = cmath.exp(-2j * math.pi * k / directions)
        H = [[(w * P[i][j] + (w * P[j][i]).conjugate()) / 2 for j in range(3)] for i in range(3)]
        worst = max(worst, (w * z).real - largest_eigenvalue3(H))
    return worst


def unit(v):
    s = norm(v)
    return [a / s for a in v], s


def three_by_three(c, p, d, q, w):
    """B1 = diag(c) and a normal B2 with eigenvalues d such that y1* B1 B2 y1 = m1 m2 + w, y1 = (sqrt p)"""
    c, d = list(c) + [c[0]] * (3 - len(c)), list(d) + [d[0]] * (3 - len(d))
    y1 = [complex(math.sqrt(t)) for t in p] + [0j] * (3 - len(p))
    y2 = [complex(math.sqrt(t)) for t in q] + [0j] * (3 - len(q))
    m1, m2 = sum(t * a for t, a in zip(p, c)), sum(t * a for t, a in zip(q, d))
    r1 = [(a - m1).conjugate() * t for a, t in zip(c, y1)]
    r2 = [(a - m2) * t for a, t in zip(d, y2)]
    s1, s2 = norm(r1), norm(r2)
    b1 = orthonormal([y1, unit(r1)[0]] if s1 > 1e-9 else [y1], 3)
    b2 = orthonormal([y2, unit(r2)[0]] if s2 > 1e-9 else [y2], 3)
    zeta = w / (s1 * s2) if s1 * s2 > 1e-12 else 0j
    assert abs(zeta) < 1 + 1e-7
    zeta /= max(1.0, abs(zeta))
    rest = math.sqrt(max(0.0, 1 - abs(zeta) ** 2))
    target = [zeta * a + rest * b for a, b in zip(b1[1], b1[2])]
    other = [rest * a - zeta.conjugate() * b for a, b in zip(b1[1], b1[2])]
    img = [y1, target, other]                          # W sends y2, b2[1], b2[2] to these three vectors
    W = [[sum(img[k][i] * b2[k][j].conjugate() for k in range(3)) for j in range(3)] for i in range(3)]
    B1 = [[c[i] if i == j else 0j for j in range(3)] for i in range(3)]
    B2 = prod(prod(W, [[d[i] if i == j else 0j for j in range(3)] for i in range(3)]), adj(W))
    return B1, B2


def eigenvalues_for(n, kind):
    if kind == 0:
        return gauss_vector(n)
    if kind == 1:
        return [cmath.exp(1j * rng.uniform(0, 2 * math.pi)) for _ in range(n)]           # unitary
    if kind == 2:
        return [complex(rng.uniform(-1, 1)) for _ in range(n)]                          # Hermitian
    return [complex(rng.randint(0, 2), rng.randint(0, 2)) for _ in range(n)]            # points of a grid


def part_a(cases):
    worst = -1.0
    for c in range(cases):
        n = 4 + c % 5
        x, _ = unit(gauss_vector(n))
        es = [eigenvalues_for(n, (c + j) % 4) for j in range(2)]
        bases = [orthonormal([], n) for _ in range(2)]
        if c % 3 == 0:                                      # a vector close to the boundary of the numerical range
            x, _ = unit([a + 3 * b for a, b in zip(x, bases[0][0])])
        A = [matrix_from(b, e) for b, e in zip(bases, es)]
        z = inner(x, times(A[0], times(A[1], x)))
        m = [inner(x, times(M, x)) for M in A]
        red = []
        for j in range(2):
            s = [abs(inner(b, x)) ** 2 for b in bases[j]]
            old = sum(t * abs(a) ** 2 for t, a in zip(s, es[j]))
            on, w = reduce_weights(es[j], s)
            assert len(on) <= 3 and abs(sum(w) - 1) < 1e-7
            assert abs(sum(t * es[j][k] for t, k in zip(w, on)) - m[j]) < 1e-7
            assert sum(t * abs(es[j][k]) ** 2 for t, k in zip(w, on)) > old - 1e-7
            red.append(([es[j][k] for k in on], w))
        B1, B2 = three_by_three(red[0][0], red[0][1], red[1][0], red[1][1], z - m[0] * m[1])
        com = max(abs(p - q) for r, t in zip(prod(B2, adj(B2)), prod(adj(B2), B2)) for p, q in zip(r, t))
        assert com < 1e-9, "B2 is not normal"
        worst = max(worst, deficit(prod(B1, B2), z))
    assert worst < 1e-6
    print("A. %d pairs of normal matrices of order 4 to 8: z never sticks out of W(B1 B2), largest value %.1e" % (cases, worst))


def part_b(cases):
    worst = -1.0
    for c in range(cases):
        n = 4 + c % 3
        x, _ = unit(gauss_vector(n))
        e, b = eigenvalues_for(n, c % 4), orthonormal([], n)
        A1, A2 = matrix_from(b, e), [gauss_vector(n) for _ in range(n)]
        z = inner(x, times(A1, times(A2, x)))
        m1, m2 = inner(x, times(A1, x)), inner(x, times(A2, x))
        on, p = reduce_weights(e, [abs(inner(q, x)) ** 2 for q in b])
        cc = [e[k] for k in on] + [e[on[0]]] * (3 - len(on))
        y = [complex(math.sqrt(t)) for t in p] + [0j] * (3 - len(p))
        r, s1 = unit([(a - m1).conjugate() * t for a, t in zip(cc, y)])
        f = orthonormal([y, r], 3)
        v, s2 = unit([a - m2 * t for a, t in zip(times(A2, x), x)])
        # compression of A2 to the span of x and v, and m2 in the third direction
        C = [[inner(p1, times(A2, p2)) for p2 in (x, v)] for p1 in (x, v)]
        zeta = (z - m1 * m2) / (s1 * s2)
        rest = math.sqrt(max(0.0, 1 - abs(zeta) ** 2))
        g = [y, [zeta * a + rest * t for a, t in zip(f[1], f[2])], [rest * a - zeta.conjugate() * t for a, t in zip(f[1], f[2])]]
        core = [[C[0][0], C[0][1], 0], [C[1][0], C[1][1], 0], [0, 0, m2]]
        G = [[g[k][i] for k in range(3)] for i in range(3)]
        B1 = [[cc[i] if i == j else 0j for j in range(3)] for i in range(3)]
        B2 = prod(prod(G, core), adj(G))
        worst = max(worst, deficit(prod(B1, B2), z))
    assert worst < 1e-6
    print("B. %d pairs with only A1 normal: largest value %.1e" % (cases, worst))


VERT = (0j, complex(1.5, math.sqrt(0.75)), complex(1.5, -math.sqrt(0.75)))


def in_triangle(t):
    """point of the triangle from two numbers in [0, 1]"""
    a, b = t
    r = math.sqrt(a)
    return (1 - r) * VERT[0] + r * (1 - b) * VERT[1] + r * b * VERT[2]


def distance_2x2(t):
    """distance of -1/2 from W(B1 B2) for the 2 x 2 normal matrices given by nine numbers in [0, 1]"""
    c1, c2, d1, d2 = in_triangle(t[0:2]), in_triangle(t[2:4]), in_triangle(t[4:6]), in_triangle(t[6:8])
    a = t[8] * math.pi / 2
    co, si = math.cos(a), math.sin(a)
    B2 = [[d1 * co * co + d2 * si * si, (d1 - d2) * co * si], [(d1 - d2) * co * si, d1 * si * si + d2 * co * co]]
    P = [[c1 * B2[0][0], c1 * B2[0][1]], [c2 * B2[1][0], c2 * B2[1][1]]]
    tr, f2 = P[0][0] + P[1][1], sum(abs(v) ** 2 for r in P for v in r)
    det = P[0][0] * P[1][1] - P[0][1] * P[1][0]
    root = cmath.sqrt(tr * tr / 4 - det)
    foc = 2 * abs(root) ** 2 + abs(tr) ** 2 / 2          # |l1|^2 + |l2|^2
    minor = max(0.0, f2 - foc)                           # square of the minor axis
    centre = tr / 2 + 0.5                                # centre seen from -1/2
    def out(x):                                          # by how much -1/2 sticks out in one direction
        w = cmath.exp(1j * x)
        return (w * centre).real - math.sqrt((w * root).real ** 2 + minor / 4)
    step = 2 * math.pi / 48
    k = max(range(48), key=lambda j: out(j * step))
    lo, hi = (k - 1) * step, (k + 1) * step
    for _ in range(14):
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if out(a) < out(b):
            lo = a
        else:
            hi = b
    return max(out(k * step), out((lo + hi) / 2))


def part_c(starts):
    # a phase between the eigenvectors can be removed by a diagonal unitary matrix, so one angle is enough
    best = 9.0
    for _ in range(starts):
        t = [rng.random() for _ in range(9)]
        cur, h = distance_2x2(t), 0.3
        while h > 1e-4:
            hit = False
            for _ in range(60):
                n = [min(1.0, max(0.0, v + h * rng.gauss(0, 1) * (rng.random() < 0.5))) for v in t]
                val = distance_2x2(n)
                if val < cur - 1e-9:
                    cur, t, hit = val, n, True
            if not hit:
                h /= 2
        best = min(best, cur)
    print("C. random search over 2 x 2 normal matrices: smallest distance of W(B1 B2) from -1/2: %.4f" % best)
    return best


def variance_max(m):
    """largest variance of two eigenvalues in the triangle with mean m: the best segment ends in a vertex"""
    a, b = m.real / 1.5, m.imag / math.sqrt(0.75)
    t = (1 - a, (a + b) / 2, (a - b) / 2)
    if min(t) < -1e-12:
        return None
    return max(ti * abs(m - v) ** 2 / (1 - ti) if ti < 1 else 0.0 for ti, v in zip(t, VERT))


def part_d():
    def points(centre, h, k):
        res = []
        for i in range(-k, k + 1):
            for j in range(-k, k + 1):
                m = centre + complex(i * h, j * h)
                s = variance_max(m)
                if s is not None:
                    res.append((m, math.sqrt(max(0.0, s))))
        return res

    P = points(0.75 + 0j, 0.05, 18)
    ranked = sorted(((abs(p * q + 0.5) - s * t, k) for k, ((p, s), (q, t)) in enumerate((x, y) for x in P for y in P)))[:300:60]
    best = 9.0
    for _, k in ranked:
        p, q = P[k // len(P)][0], P[k % len(P)][0]
        h, cur = 0.03, 9.0
        while h > 1e-6:
            val = None
            for (a, s) in points(p, h, 2):
                for (b, t) in points(q, h, 2):
                    v = abs(a * b + 0.5) - s * t
                    if val is None or v < val[0]:
                        val = (v, a, b)
            if val[0] < cur - 1e-12:
                cur, p, q = val
            else:
                h /= 2
        best = min(best, cur)
    print("D. the same distance from the formula for the largest variance: %.4f" % best)
    return best


def like_normal(eig, s, y1, r1):
    """normal 3 x 3 matrix B with numerical range in the convex hull of eig and B y1 = m y1 + r1, where m is the mean
    of eig with weights s, |y1| = 1, r1 is orthogonal to y1 and |r1|^2 is the variance"""
    on, p = reduce_weights(eig, s)                      # three eigenvalues with at least the same variance
    c = [eig[k] for k in on]
    m = sum(a * b for a, b in zip(p, c))
    var = sum(a * abs(b - m) ** 2 for a, b in zip(p, c))
    f = norm(r1) / math.sqrt(var) if var > 1e-18 else 0.0
    assert f < 1 + 1e-7
    c = [m + f * (a - m) for a in c]                    # moved towards the mean until the variance is right
    c, p = c + [m] * (3 - len(c)), p + [0.0] * (3 - len(p))
    y = [complex(math.sqrt(a)) for a in p]
    t = [(a - m) * b for a, b in zip(c, y)]
    if norm(t) > 1e-9:
        left, right = orthonormal([y1, unit(r1)[0]], 3), orthonormal([y, unit(t)[0]], 3)
    else:
        left, right = orthonormal([y1], 3), orthonormal([y], 3)
    Q = [[sum(left[k][i] * right[k][j].conjugate() for k in range(3)) for j in range(3)] for i in range(3)]
    B = prod([[Q[i][j] * c[j] for j in range(3)] for i in range(3)], adj(Q))
    assert max(abs(p - q) for a, b in zip(prod(B, adj(B)), prod(adj(B), B)) for p, q in zip(a, b)) < 1e-8
    return B


def like_general(A, y, r, y1, r1):
    """3 x 3 matrix B with W(B) in W(A) and B y1 = m y1 + r1, from the compression of A to a plane with y and r"""
    n = len(A)
    left, right = orthonormal([y1, unit(r1)[0]], 3), orthonormal([y, unit(r)[0]], n)[:2]
    C = [[inner(a, times(A, b)) for b in right] for a in right]
    core = [[C[0][0], C[0][1], 0j], [C[1][0], C[1][1], 0j], [0j, 0j, C[0][0]]]
    G = [[left[k][i] for k in range(3)] for i in range(3)]
    return prod(prod(G, core), adj(G))


def inside(B, A, directions=12):
    """test W(B) in W(A): in no direction is W(A) smaller than W(B) by more than 1e-6"""
    n = len(A)
    for d in range(directions):
        w = cmath.exp(-2j * math.pi * d / directions)
        top = largest_eigenvalue3([[(w * B[i][j] + (w * B[j][i]).conjugate()) / 2 for j in range(3)] for i in range(3)])
        H = [[(top - 1e-6 if i == j else 0) - (w * A[i][j] + (w * A[j][i]).conjugate()) / 2 for j in range(n)] for i in range(n)]
        L, positive = [[0j] * n for _ in range(n)], True
        for i in range(n):
            for j in range(i + 1):
                s = H[i][j] - sum(L[i][k] * L[j][k].conjugate() for k in range(j))
                if i > j:
                    L[i][j] = s / L[j][j]
                elif s.real <= 0:
                    positive = False
                    break
                else:
                    L[i][i] = complex(math.sqrt(s.real))
            if not positive:
                break
        if positive:
            return False
    return True


def part_e(cases):
    worst, normal = 0.0, 0
    for case in range(cases):
        k, n = 2 + case % 6, 4 + case % 4
        x, _ = unit(gauss_vector(n))
        A, data = [], []
        for j in range(k):
            if rng.random() < 0.7:                          # a normal factor
                eig, b = eigenvalues_for(n, rng.randrange(4)), orthonormal([], n)
                A.append(matrix_from(b, eig))
                data.append((eig, b))
                normal += 1
            else:
                A.append([[t / 2 for t in gauss_vector(n)] for _ in range(n)])
                data.append(None)

        def factor(j, star, y, y1, r1):
            """the matrix of order three for A[j], or for its adjoint"""
            M = adj(A[j]) if star else A[j]
            if data[j] is None:
                m = inner(y, times(M, y))
                return like_general(M, y, [a - m * b for a, b in zip(times(M, y), y)], y1, r1)
            eig, b = data[j]
            return like_normal([a.conjugate() if star else a for a in eig], [abs(inner(v, y)) ** 2 for v in b], y1, r1)
        e = unit(gauss_vector(3))[0]
        p = times(adj(A[0]), x)
        mc = inner(x, p)
        u1 = orthonormal([e], 3)[1]
        size = norm([a - mc * b for a, b in zip(p, x)])
        B = [None] * k
        B[0] = adj(factor(0, True, x, e, [size * a for a in u1]))
        p1 = times(adj(B[0]), e)
        ys, y3 = x, e
        for j in range(k - 1, 0, -1):                       # the factors A_k, ..., A_2
            y, size = unit(ys)
            y1 = [a / size for a in y3]
            nxt = times(A[j], y)
            m = inner(y, nxt)
            r = [a - m * b for a, b in zip(nxt, y)]
            c = inner(y1, p1)
            q, lq = unit([a - c * b for a, b in zip(p1, y1)])
            f = inner(p, r) / lq
            g = orthonormal([y1, q], 3)[2]
            rest = math.sqrt(max(0.0, norm(r) ** 2 - abs(f) ** 2))
            r1 = [f * a + rest * b for a, b in zip(q, g)]
            B[j] = factor(j, False, y, y1, r1)
            ys, y3 = [size * a for a in nxt], times(B[j], y3)
            assert abs(norm(ys) - norm(y3)) < 1e-7 * (1 + norm(ys)) and abs(inner(p, ys) - inner(p1, y3)) < 1e-7 * (1 + norm(ys) * norm(p))
        z, v = inner(p, ys), e
        for M in B[::-1]:
            v = times(M, v)
        worst = max(worst, abs(inner(e, v) - z) / (1 + abs(z)))
        assert all(inside(b, a) for a, b in zip(A, B))
    assert worst < 1e-6
    print("E. %d products of 2 to 7 matrices of order 4 to 7 (%d factors normal), replaced by matrices of order 3:" % (cases, normal))
    print("   largest relative error of z %.1e, and the numerical ranges do not become larger" % worst)


def part_f():
    """three factors that are not normal: with matrices of order two the value 8 is not reached"""
    best = 0.0
    for _ in range(4):
        t = [rng.gauss(0, 1) for _ in range(24)]

        def value(t):
            mats = []
            for j in range(3):
                s = t[8 * j:8 * j + 8]
                M = [[complex(s[0], s[1]), complex(s[2], s[3])], [complex(s[4], s[5]), complex(s[6], s[7])]]
                w = 0.0
                for d in range(24):                          # numerical radius
                    q = cmath.exp(2j * math.pi * d / 24)
                    a, c = (q * M[0][0]).real, (q * M[1][1]).real
                    o = abs(q * M[0][1] + (q * M[1][0]).conjugate()) / 2
                    w = max(w, (a + c) / 2 + math.sqrt((a - c) ** 2 / 4 + o * o))
                mats.append([[v / w for v in row] for row in M])
            P = prod(prod(mats[0], mats[1]), mats[2])
            a, c, o = P[0][0], P[1][1], 0.0
            for d in range(24):
                q = cmath.exp(2j * math.pi * d / 24)
                x, y = (q * a).real, (q * c).real
                h = abs(q * P[0][1] + (q * P[1][0]).conjugate()) / 2
                o = max(o, (x + y) / 2 + math.sqrt((x - y) ** 2 / 4 + h * h))
            return o
        cur, h = value(t), 1.0
        while h > 1e-3:
            hit = False
            for _ in range(60):
                n = [a + h * rng.gauss(0, 1) * (rng.random() < 0.3) for a in t]
                v = value(n)
                if v > cur + 1e-9:
                    cur, t, hit = v, n, True
            if not hit:
                h /= 2
        best = max(best, cur)
    print("F. three matrices of order 2 with numerical ranges in the unit disc: largest value found %.3f (order 3 gives 8)" % best)
    assert 4 < best < 7.9




if __name__ == "__main__":
    part_a(400)
    part_b(150)
    c, d = part_c(6), part_d()
    assert min(c, d) > 0.04 and abs(c - d) < 0.0005, "the two values do not agree"
    part_e(120)
    part_f()
    print("CONFIRMED")
