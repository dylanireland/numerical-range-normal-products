"""First check of the paper "Numerical ranges of products of normal matrices: order three suffices".

usage: python3 verify.py      (Python 3.8 or later, no packages)

Part 1 works with exact Gaussian rationals. It makes random normal matrices A1, A2 of order 1 to 7 and random
unit vectors x, takes z = x* A1 A2 x, and finds for each of the two matrices three of its eigenvalues and
weights as in Lemma 2.1, by looking at all triples. The inequalities of the proof of Theorem 1.2 are tested
without rounding. The eigenvalues are chosen in five ways, among them eigenvalues on a line, on a circle, and
repeated ones. Then the 3 x 3 matrices B1, B2 are written down (here square roots are needed, so this step uses
floating point numbers) and it is tested that they are normal, that they have the right eigenvalues, and that
z = e* B1 B2 e.
Part 2 checks the example of Theorem 1.3 with whole numbers.
Part 3 looks for the 2 x 2 normal matrices that come closest to the point -1/2 of the example.
"""
import math
import random
from fractions import Fraction as Fr
from itertools import combinations


# ---------------------------------------------------------------- exact complex numbers
class G:
    """a + b i with rational a and b"""
    __slots__ = ("a", "b")

    def __init__(self, a, b=0):
        self.a, self.b = Fr(a), Fr(b)

    def __add__(self, o):
        return G(self.a + o.a, self.b + o.b)

    def __sub__(self, o):
        return G(self.a - o.a, self.b - o.b)

    def __mul__(self, o):
        return G(self.a * o.a - self.b * o.b, self.a * o.b + self.b * o.a)

    def __eq__(self, o):
        return self.a == o.a and self.b == o.b

    def conj(self):
        return G(self.a, -self.b)

    def times(self, r):
        return G(self.a * r, self.b * r)

    def sq(self):
        return self.a * self.a + self.b * self.b

    def fl(self):
        return complex(float(self.a), float(self.b))


ZERO, ONE = G(0), G(1)


def mul(A, B):
    return [[sum((A[i][k] * B[k][j] for k in range(len(B))), ZERO) for j in range(len(B[0]))] for i in range(len(A))]


def star(A):
    return [[A[i][j].conj() for i in range(len(A))] for j in range(len(A[0]))]


def dot(x, y):
    """x* y"""
    return sum((p.conj() * q for p, q in zip(x, y)), ZERO)


def apply(A, x):
    return [sum((A[i][k] * x[k] for k in range(len(x))), ZERO) for i in range(len(A))]


def random_unitary(rng, n):
    """product of reflections I - 2 v v* / (v* v)"""
    U = [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    for _ in range(2 if n > 4 else 3):
        while True:
            v = [G(rng.randint(-2, 2), rng.randint(-2, 2)) for _ in range(n)]
            if dot(v, v).a:
                break
        r = Fr(2) / dot(v, v).a
        w = [sum((v[i].conj() * U[i][j] for i in range(n)), ZERO) for j in range(n)]
        U = [[U[i][j] - (v[i] * w[j]).times(r) for j in range(n)] for i in range(n)]
    return U


def random_eigenvalues(rng, n, kind):
    if kind == 0:                                              # anywhere
        return [G(Fr(rng.randint(-9, 9), 3), Fr(rng.randint(-9, 9), 3)) for _ in range(n)]
    if kind == 1:                                              # on a line
        p, d = G(rng.randint(-2, 2), rng.randint(-2, 2)), G(rng.randint(1, 3), rng.randint(-2, 2))
        return [p + d.times(Fr(rng.randint(-6, 6), 3)) for _ in range(n)]
    if kind == 2:                                              # on a circle
        c, res = G(rng.randint(-1, 1), rng.randint(-1, 1)), []
        for _ in range(n):
            t = Fr(rng.randint(-12, 12), rng.randint(1, 6))
            res.append(c + G((1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)))
        return res
    if kind == 3:                                              # few different ones
        few = [G(rng.randint(-2, 2), rng.randint(-2, 2)) for _ in range(3)]
        return [rng.choice(few) for _ in range(n)]
    return [G(rng.randint(-1, 1), rng.randint(-1, 1)) for _ in range(n)]      # on a small grid


# ---------------------------------------------------------------- the lemma on three eigenvalues
def barycentric(m, pts):
    """nonnegative weights of m on one, two or three points in general position, or None"""
    if len(pts) == 1:
        return [Fr(1)] if m == pts[0] else None
    if len(pts) == 2:
        p, q = pts
        d, e = q - p, m - p
        if d.a * e.b != d.b * e.a:
            return None
        t = (d.a * e.a + d.b * e.b) / d.sq()
        return [1 - t, t] if 0 <= t <= 1 else None
    p, q, r = pts
    d, e, f = q - p, r - p, m - p
    det = d.a * e.b - d.b * e.a
    if det == 0:
        return None
    s, t = (f.a * e.b - f.b * e.a) / det, (d.a * f.b - d.b * f.a) / det
    return [1 - s - t, s, t] if s >= 0 and t >= 0 and s + t <= 1 else None


def best_three(eig, m):
    """at most three eigenvalues and weights with mean m and the largest variance, by looking at all of them"""
    diff = []
    for a in eig:
        if not any(a == b for b in diff):
            diff.append(a)
    best = None
    for size in (1, 2, 3):
        for pts in combinations(diff, size):
            w = barycentric(m, pts)
            if w is None:
                continue
            var = sum(t * p.sq() for t, p in zip(w, pts)) - m.sq()
            if best is None or var > best[0]:
                best = (var, pts, w)
    return best


def disc_contains_all(eig, pts, m, var):
    """Remark on the circle: the circle through the three points contains all eigenvalues, var = R^2 - |m - o|^2"""
    p, q, r = pts
    d, e = q - p, r - p
    det = 2 * (d.a * e.b - d.b * e.a)
    o = p + G((d.sq() * e.b - e.sq() * d.b) / det, (e.sq() * d.a - d.sq() * e.a) / det)
    R2 = (p - o).sq()
    assert (q - o).sq() == R2 and (r - o).sq() == R2
    assert all((a - o).sq() <= R2 for a in eig), "an eigenvalue outside of the circle"
    assert var == R2 - (m - o).sq()


# ---------------------------------------------------------------- 3 x 3 matrices in floating point
def fmul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def fstar(A):
    return [[A[i][j].conjugate() for i in range(3)] for j in range(3)]


def small(A, tol):
    return all(abs(x) < tol for row in A for x in row)


def fsub(A, B):
    return [[A[i][j] - B[i][j] for j in range(3)] for i in range(3)]


def normal_with_vector(pts, w, adjoint, target):
    """3 x 3 normal matrix B with eigenvalues pts such that the part of B e (or of B* e) orthogonal to e = e_1
    is the vector target in the span of e_2, e_3"""
    pts = [p.fl() for p in pts] + [pts[0].fl()] * (3 - len(pts))
    y = [math.sqrt(float(t)) for t in w] + [0.0] * (3 - len(w))
    # V: real reflection that exchanges e_1 and y (or the identity)
    h = [y[0] - 1.0, y[1], y[2]]
    hh = sum(t * t for t in h)
    V = [[(1.0 if i == j else 0.0) - (2 * h[i] * h[j] / hh if hh > 1e-30 else 0.0) for j in range(3)] for i in range(3)]
    B = [[sum(V[k][i] * pts[k] * V[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    col = [B[0][i].conjugate() for i in range(3)] if adjoint else [B[i][0] for i in range(3)]
    a = col[1:]
    la, lt = math.sqrt(sum(abs(t) ** 2 for t in a)), math.sqrt(sum(abs(t) ** 2 for t in target))
    assert abs(la - lt) < 1e-9
    if la > 1e-12:
        a, b = [t / la for t in a], [t / lt for t in target]
        ap, bp = [-a[1].conjugate(), a[0].conjugate()], [-b[1].conjugate(), b[0].conjugate()]
        M = [[1, 0, 0]] + [[0] + [b[i] * a[j].conjugate() + bp[i] * ap[j].conjugate() for j in range(2)] for i in range(2)]
        B = fmul(fmul(M, B), fstar(M))
    P = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for p in pts:
        P = fmul(P, [[B[i][j] - (p if i == j else 0) for j in range(3)] for i in range(3)])
    assert small(P, 1e-8), "wrong eigenvalues"
    assert abs(sum(B[i][i] for i in range(3)) - sum(pts)) < 1e-9
    assert small(fsub(fmul(B, fstar(B)), fmul(fstar(B), B)), 1e-9), "not normal"
    return B


def part1(cases):
    rng = random.Random(20261224)
    worst, circles, four = 0.0, 0, 0
    for c in range(cases):
        n = 1 + c % 7
        eigs, data = [], []
        X = random_unitary(rng, n)
        x = [X[i][0] for i in range(n)]
        assert dot(x, x) == ONE
        mats = []
        for j in range(2):
            eig = random_eigenvalues(rng, n, (c // 7 + 2 * j + c) % 5)
            U = random_unitary(rng, n)
            D = [[eig[i] if i == k else ZERO for k in range(n)] for i in range(n)]
            A = mul(mul(U, D), star(U))
            assert mul(A, star(A)) == mul(star(A), A)
            weights = [t.sq() for t in apply(star(U), x)]
            mats.append(A)
            eigs.append(eig)
            data.append(weights)
        z = dot(x, apply(mul(mats[0], mats[1]), x))
        p1, p2 = apply(star(mats[0]), x), apply(mats[1], x)
        m = [dot(x, apply(mats[0], x)), dot(x, p2)]
        u = [s - m[0].conj() * t for s, t in zip(p1, x)]
        v = [s - m[1] * t for s, t in zip(p2, x)]
        assert z == m[0] * m[1] + dot(u, v)
        found = []
        for j, vec in ((0, u), (1, v)):
            s, eig = data[j], eigs[j]
            assert sum(s) == 1 and sum((a.times(t) for a, t in zip(eig, s)), ZERO) == m[j]
            own = sum(t * a.sq() for a, t in zip(eig, s)) - m[j].sq()
            assert own == dot(vec, vec).a
            var, pts, w = best_three(eig, m[j])
            assert var >= own, "the lemma on three eigenvalues fails"
            four += sum(1 for t in s if t) > 3
            if len(pts) == 3:
                disc_contains_all(eig, pts, m[j], var)
                circles += 1
            found.append((var, pts, w))
        w = z - m[0] * m[1]
        assert w.sq() <= found[0][0] * found[1][0]
        S1, S2 = math.sqrt(float(found[0][0])), math.sqrt(float(found[1][0]))
        zeta = w.fl() / (S1 * S2) if S1 * S2 > 1e-12 else 0.0
        zeta = zeta / max(1.0, abs(zeta))
        B1 = normal_with_vector(found[0][1], found[0][2], True, [S1 + 0j, 0j])
        B2 = normal_with_vector(found[1][1], found[1][2], False,
                                [S2 * zeta, S2 * math.sqrt(max(0.0, 1 - abs(zeta) ** 2)) + 0j])
        worst = max(worst, abs(fmul(B1, B2)[0][0] - z.fl()))
    assert worst < 1e-9
    print("part 1: %d pairs of normal matrices of order 1 to 7; more than three eigenvectors in x: %d times;" % (cases, four))
    print("        z = e* B1 B2 e with 3 x 3 matrices, largest error %.1e; circle of the remark tested %d times" % (worst, circles))


def part2():
    A1 = [[1, -1, 0], [0, 1, -1], [-1, 0, 1]]
    A2 = [[1, -1, 0], [0, 1, 1], [1, 0, 1]]
    T = lambda A: [list(r) for r in zip(*A)]
    M = lambda A, B: [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    for A in (A1, A2):
        assert M(A, T(A)) == M(T(A), A)
        minors = sum(A[i][i] * A[j][j] - A[i][j] * A[j][i] for i, j in ((0, 1), (0, 2), (1, 2)))
        det = sum(A[0][i] * (A[1][(i + 1) % 3] * A[2][(i + 2) % 3] - A[1][(i + 2) % 3] * A[2][(i + 1) % 3]) for i in range(3))
        # characteristic polynomial w^3 - 3 w^2 + 3 w, that is, eigenvalues 0 and (3 +- i sqrt 3)/2
        assert (A[0][0] + A[1][1] + A[2][2], minors, det) == (3, 3, 0)
    P = M(A1, A2)
    x = (1, 1, 0)
    val = sum(x[i] * P[i][j] * x[j] for i in range(3) for j in range(3))
    assert P == [[1, -2, -1], [-1, 1, 0], [0, 1, 1]] and Fr(val, 2) == Fr(-1, 2)
    # the Hermitian part of A1 A2 + 1/2 is positive semidefinite: -1/2 is the smallest real part in W(A1 A2)
    H = [[P[i][j] + P[j][i] + (1 if i == j else 0) for j in range(3)] for i in range(3)]
    assert all(H[i][i] >= 0 for i in range(3))
    assert all(H[i][i] * H[j][j] - H[i][j] ** 2 >= 0 for i, j in ((0, 1), (0, 2), (1, 2)))
    assert [sum(H[i][j] * x[j] for j in range(3)) for i in range(3)] == [0, 0, 0]
    print("part 2: the example of Theorem 1.3: both matrices are normal with eigenvalues 0, (3 +- i sqrt 3)/2,")
    print("        x* A1 A2 x = -1/2 for x = (1, 1, 0)/sqrt 2, and no point of W(A1 A2) has a smaller real part")


def chord(m, k=720):
    """largest product |m - c1| |c2 - m| for a segment [c1, c2] through m in the triangle T: this is the largest
    variance that a normal 2 x 2 matrix with W(B) in T can have in a unit vector with mean m"""
    lines = ((complex(-0.5, -math.sqrt(0.75)), 0.0), (complex(-0.5, math.sqrt(0.75)), 0.0), (1 + 0j, 1.5))
    dist = [b - (n.real * m.real + n.imag * m.imag) for n, b in lines]
    if min(dist) < -1e-12:
        return None

    def f(t):
        d = complex(math.cos(t), math.sin(t))
        l1 = l2 = 1e9
        for (n, _), h in zip(lines, dist):
            s = n.real * d.real + n.imag * d.imag
            if s > 1e-12:
                l1 = min(l1, max(h, 0.0) / s)
            elif s < -1e-12:
                l2 = min(l2, max(h, 0.0) / -s)
        return l1 * l2
    step = math.pi / k
    i = max(range(k), key=lambda j: f(j * step))
    lo, hi = (i - 1) * step, (i + 1) * step
    for _ in range(40):
        a, b = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        if f(a) < f(b):
            lo = a
        else:
            hi = b
    return max(f((lo + hi) / 2), f(i * step))


def part3():
    """distance of -1/2 from the union of all W(B1 B2), B1 and B2 normal of order 2 with W(Bj) in T"""
    grid = []
    N = 24
    for i in range(N + 1):
        for j in range(-N, N + 1):
            m = complex(1.5 * i / N, math.sqrt(0.75) * j / N)
            s = chord(m, 90)
            if s is not None:
                grid.append((m, math.sqrt(s)))
    val = lambda p, q: abs(p[0] * q[0] + 0.5) - p[1] * q[1]
    start = sorted(((val(p, q), p, q) for p in grid for q in grid), key=lambda t: t[0])
    best = 9.0
    for _, p, q in start[:400:80]:
        cur, h = val(p, q), 0.05
        while h > 1e-7:
            better = False
            for k in range(8):
                d = h * complex(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4))
                for which in (0, 1):
                    m = (q if which else p)[0] + d
                    s = chord(m, 90)
                    if s is None:
                        continue
                    new = (m, math.sqrt(s))
                    c = val(p, new) if which else val(new, q)
                    if c < cur - 1e-12:
                        cur, better = c, True
                        if which:
                            q = new
                        else:
                            p = new
            if not better:
                h /= 2
        best = min(best, cur)
    print("part 3: 2 x 2 normal matrices with numerical ranges in the triangle: the smallest distance of")
    print("        W(B1 B2) from -1/2 that was found is %.4f" % best)
    assert 0.04 < best < 0.05
    return best


if __name__ == "__main__":
    part1(350)
    part2()
    part3()
    print("CONFIRMED")
