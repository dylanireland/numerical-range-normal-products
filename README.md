# Numerical ranges of products of normal matrices: order three suffices

By Dylan Ireland, December 2026. Not peer reviewed. Corrections are welcome: please open an issue.

The paper is on Hexagon: [hexagon:2612.10714](https://hexagonmath.org/2612.10714).

In 2024 S. Drury asked whether 3 x 3 matrices are enough to describe a certain property of products of two
matrices of any size [1]. The answer is yes, and for two matrices it follows from a theorem that Drury proved in 1999 [2].
The paper in this repository, [paper.tex](paper.tex), gives a direct proof, and shows that the answer is also yes for
products of more than two matrices and that 2 x 2 matrices are not enough.

**The author of the question knew the answer.** Stephen Drury wrote on 25 December 2026 that he had already found it himself. The proof here was found independently.

## The question

Take a square matrix A with complex entries. Every vector x of length 1 gives a complex number x\* A x. All these
numbers together form the numerical range W(A). It is a region in the plane without dents and holes.

A matrix is normal if it commutes with its conjugate transpose. For a normal matrix W(A) is a polygon (or a
segment, or a point), and its corners are eigenvalues of A.

Now let A1 and A2 be two normal matrices of the same size, perhaps very large, and let z be a point of the
numerical range of their product A1 A2. Are there always two normal 3 x 3 matrices B1 and B2 such that z is
also in the numerical range of B1 B2, and such that W(B1) is a part of W(A1) and W(B2) is a part of W(A2)?

## The answer

Yes, always. The eigenvalues of B1 can even be taken from those of A1, and the eigenvalues of B2 from those of A2.

The same is true for products of three, four or any number of normal matrices: 3 x 3 matrices suffice, with W(Bj) a
part of W(Aj) for every factor.

With 2 x 2 matrices this is not always possible. Here is an example that can be checked by hand:

         1  -1   0            1  -1   0
    A1 = 0   1  -1       A2 = 0   1   1
        -1   0   1            1   0   1

For x = (1, 1, 0)/sqrt(2) one gets x\* A1 A2 x = -1/2. The numerical ranges of A1 and A2 are the same triangle with the
corners 0, (3 + i sqrt 3)/2 and (3 - i sqrt 3)/2. The paper shows on half a page that two normal 2 x 2 matrices
whose numerical ranges lie in this triangle never give the point -1/2.

## The idea of the proof

Multiply the vector x by the matrices one after the other, and follow only two things: the length of the vector that one
has reached, and its inner product with one fixed vector. A 3 x 3 matrix can imitate each step. It has to give the
right mean value of the eigenvalues, weighted by the vector, and the right spread around the mean. For a given
mean the largest spread is reached with only three eigenvalues, because the weights have to satisfy three linear
equations. And in three dimensions there are still two free directions at every step, which is enough to give the inner product any
value that it can have in the large space. In two dimensions there is only one.

## Check it

    python3 verify.py

This needs Python 3.8 or later and no other packages, and it takes about 15 seconds. The last line has to be
CONFIRMED. The program takes 350 pairs of normal matrices with up to 7 rows and with rational entries, tests the
inequalities of the proof without rounding, writes down the 3 x 3 matrices, and checks the example.

    python3 second_check.py

This takes less than a minute. It shares no code with the first program, finds the three eigenvalues in another way,
tests the statement from outside, and builds the 3 x 3 matrices for products of up to seven matrices. Both programs also look
for 2 x 2 matrices that come close to the point -1/2 of the example. The smallest distance they find is about 0.045.

The programs only test examples. That the statement holds for all matrices rests on the proof, which does not use
them.

## Earlier work

- Drury [1] showed that 2 x 2 matrices suffice for two factors if B1 and B2 do not have to be normal, and asked the question for
  normal matrices. For two factors the answer can also be put together from the theorems 2, 8, 18 and 21 in that paper. The paper
  here gives a direct proof that works for any number of factors.
- An earlier paper of Drury [2] describes exactly which points occur for two normal matrices with given
  eigenvalues. According to its review in zbMATH the theorem there says that three eigenvalues of each matrix are enough.
  This answers the question for two factors. The first version of the paper here did not mention that.
- For one normal matrix C. Davis reduced a related problem, an inequality of Kantorovich, to pairs of eigenvalues in 1980
  [3].

How the work was made is stated in the Acknowledgments of the paper.

1. S. Drury, [The numerical range of matrix products](https://doi.org/10.13001/ela.2024.8491), *Electronic Journal of
   Linear Algebra* 40 (2024), 307-321.
2. S. W. Drury, [The numerical range of products of normal
   matrices](https://doi.org/10.1016/S0024-3795(98)10224-0), *Linear Algebra and its Applications* 288 (1999), 283-292.
3. C. Davis, [Extending the Kantorovic inequality to normal matrices](https://doi.org/10.1016/0024-3795(80)90217-7),
   *Linear Algebra and its Applications* 31 (1980), 173-177.

## License and citation

Programs: MIT License. Paper and text: CC BY 4.0. See [LICENSE](LICENSE) and
[LICENSE-TEXT.md](LICENSE-TEXT.md). To cite this work, use [CITATION.cff](CITATION.cff) or the "Cite this
repository" button on GitHub.
