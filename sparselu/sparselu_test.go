package sparselu

import (
	"math"
	"math/rand"
	"testing"
)

// ============================================================================
// Test Helpers
// ============================================================================

const epsilon = 1e-9

// floatsAlmostEqual checks if two slices are equal within a small tolerance.
func floatsAlmostEqual(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Abs(a[i]-b[i]) > epsilon {
			return false
		}
	}
	return true
}

// simpleCSC creates a CSC matrix from a dense 2D slice for easier test setup.
// Input is row-major: data[row][col].
func simpleCSC(rows, cols int, data [][]float64) *CSCMatrix {
	values := []float64{}
	rowIdx := []int{}
	colPtr := make([]int, cols+1)

	colPtr[0] = 0
	for j := 0; j < cols; j++ {
		for i := 0; i < rows; i++ {
			val := data[i][j]
			if math.Abs(val) > 1e-15 {
				values = append(values, val)
				rowIdx = append(rowIdx, i)
			}
		}
		colPtr[j+1] = len(values)
	}

	return NewCSCMatrix(rows, cols, colPtr, rowIdx, values)
}

// ============================================================================
// Unit Tests
// ============================================================================

// Test 1: Identity Matrix
// Verifies that I * x = x.
func TestIdentityMatrix(t *testing.T) {
	// Identity 3x3
	A := simpleCSC(3, 3, [][]float64{
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
	})

	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatalf("Factorize failed on identity: %v", err)
	}

	b := []float64{10, 20, 30}
	x := make([]float64, 3)
	copy(x, b)

	if err := solver.Solve(x, x); err != nil {
		t.Fatalf("Solve failed: %v", err)
	}

	if !floatsAlmostEqual(x, b) {
		t.Errorf("Identity solve failed. Got %v, want %v", x, b)
	}
}

// Test 2: Diagonal Matrix (Scaling)
// Verifies solving a system with simple scaling factors.
func TestDiagonalMatrix(t *testing.T) {
	A := simpleCSC(3, 3, [][]float64{
		{2, 0, 0},
		{0, 4, 0},
		{0, 0, 0.5},
	})
	solver := NewSparseLU()
	_ = solver.Factorize(A)

	b := []float64{4, 8, 1}
	expected := []float64{2, 2, 2}

	if err := solver.Solve(b, b); err != nil {
		t.Fatalf("Solve failed: %v", err)
	}

	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Diagonal solve failed. Got %v, want %v", b, expected)
	}
}

// Test 3: Dense 2x2 Matrix
// Verifies general dense arithmetic on a small scale.
func TestDense2x2(t *testing.T) {
	// A = [[2, 1], [1, 3]]
	A := simpleCSC(2, 2, [][]float64{
		{2, 1},
		{1, 3},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatalf("Factorize failed: %v", err)
	}

	// b = [3, 4] -> x should be [1, 1]
	b := []float64{3, 4}
	expected := []float64{1, 1}

	if err := solver.Solve(b, b); err != nil {
		t.Fatal(err)
	}

	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Dense 2x2 failed. Got %v, want %v", b, expected)
	}
}

// Test 4: Pivot Requirement (Permutation)
// A = [[0, 1], [1, 0]]. Without pivoting, this would divide by zero.
func TestPivotingRequired(t *testing.T) {
	A := simpleCSC(2, 2, [][]float64{
		{0, 1},
		{1, 0},
	})

	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatalf("Factorize should succeed with pivoting, but failed: %v", err)
	}

	b := []float64{2, 5}
	// A*x = b -> y=2, x=5
	expected := []float64{5, 2}

	if err := solver.Solve(b, b); err != nil {
		t.Fatal(err)
	}

	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Pivoting solve failed. Got %v, want %v", b, expected)
	}
}

// Test 5: Upper Triangular Matrix
// Verifies that backward substitution works correctly.
func TestUpperTriangular(t *testing.T) {
	A := simpleCSC(3, 3, [][]float64{
		{1, 2, 3},
		{0, 1, 4},
		{0, 0, 1},
	})
	solver := NewSparseLU()
	_ = solver.Factorize(A)

	// x = [1, 1, 1]
	// b = A*x = [1+2+3, 1+4, 1] = [6, 5, 1]
	b := []float64{6, 5, 1}
	expected := []float64{1, 1, 1}

	solver.Solve(b, b)
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Upper triangular failed. Got %v, want %v", b, expected)
	}
}

// Test 6: Lower Triangular Matrix
// Verifies that forward substitution works correctly.
func TestLowerTriangular(t *testing.T) {
	A := simpleCSC(3, 3, [][]float64{
		{1, 0, 0},
		{2, 1, 0},
		{3, 4, 1},
	})
	solver := NewSparseLU()
	_ = solver.Factorize(A)

	// x = [1, 1, 1]
	// b = A*x = [1, 2+1, 3+4+1] = [1, 3, 8]
	b := []float64{1, 3, 8}
	expected := []float64{1, 1, 1}

	solver.Solve(b, b)
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Lower triangular failed. Got %v, want %v", b, expected)
	}
}

// Test 7: Singular Matrix (Zero Row)
// Factorize should detect singularity and return error.
func TestSingularZeroRow(t *testing.T) {
	A := simpleCSC(3, 3, [][]float64{
		{1, 2, 3},
		{0, 0, 0}, // Zero row
		{4, 5, 6},
	})
	solver := NewSparseLU()
	err := solver.Factorize(A)
	if err == nil {
		t.Error("Factorize should fail for singular matrix (zero row), but returned nil")
	}
}

// Test 8: Singular Matrix (Dependent Columns)
// Factorize should detect singularity numerically.
func TestSingularDependent(t *testing.T) {
	A := simpleCSC(2, 2, [][]float64{
		{1, 2},
		{2, 4}, // Row 2 is 2 * Row 1
	})
	solver := NewSparseLU()
	err := solver.Factorize(A)
	if err == nil {
		t.Error("Factorize should fail for dependent rows, but returned nil")
	}
}

// Test 9: Non-Square Matrix Input
// API should reject non-square matrices.
func TestNonSquareMatrix(t *testing.T) {
	A := simpleCSC(2, 3, [][]float64{
		{1, 0, 0},
		{0, 1, 0},
	})
	solver := NewSparseLU()
	err := solver.Factorize(A)
	if err == nil {
		t.Error("Factorize should reject non-square matrix")
	}
}

// Test 10: Solve Dimension Mismatch
// Solve should check vector length against matrix size.
func TestSolveDimensionMismatch(t *testing.T) {
	A := simpleCSC(2, 2, [][]float64{{1, 0}, {0, 1}})
	solver := NewSparseLU()
	_ = solver.Factorize(A)

	b := []float64{1, 2, 3} // Too long
	err := solver.Solve(b, b)
	if err == nil {
		t.Error("Solve should reject dimension mismatch")
	}
}

// Test 11: SolveTransposed Basic
// Verifies A^T * x = b.
func TestSolveTransposed(t *testing.T) {
	// A = [[1, 2], [0, 1]]
	// A^T = [[1, 0], [2, 1]]
	A := simpleCSC(2, 2, [][]float64{
		{1, 2},
		{0, 1},
	})
	solver := NewSparseLU()
	_ = solver.Factorize(A)

	// x = [1, 1]
	// b = A^T * x = [1, 3]
	b := []float64{1, 3}
	expected := []float64{1, 1}

	if err := solver.SolveTransposed(b, b); err != nil {
		t.Fatal(err)
	}

	if !floatsAlmostEqual(b, expected) {
		t.Errorf("SolveTransposed failed. Got %v, want %v", b, expected)
	}
}

// Test 12: SolveTransposed with Permutation
// Ensures P is handled correctly in transpose solve.
func TestSolveTransposedPermutation(t *testing.T) {
	// A = [[0, 1], [1, 0]]
	// A^T = A
	A := simpleCSC(2, 2, [][]float64{
		{0, 1},
		{1, 0},
	})
	solver := NewSparseLU()
	_ = solver.Factorize(A)

	b := []float64{5, 2}
	expected := []float64{2, 5} // A * [2, 5] = [5, 2]

	solver.SolveTransposed(b, b)
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("SolveTransposed with permutation failed. Got %v, want %v", b, expected)
	}
}

// Test 13: Arrowhead Matrix (Sparse Structure)
// Tests structure preservation (mostly implicitly by checking correctness).
func TestArrowheadStructure(t *testing.T) {
	// 4x4 Arrowhead: diagonal + last row + last col
	A := simpleCSC(4, 4, [][]float64{
		{2, 0, 0, 1},
		{0, 2, 0, 1},
		{0, 0, 2, 1},
		{1, 1, 1, 4},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}

	b := []float64{3, 3, 3, 7} // x = [1, 1, 1, 1]
	expected := []float64{1, 1, 1, 1}

	solver.Solve(b, b)
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Arrowhead solve failed. Got %v, want %v", b, expected)
	}
}

// Test 14: Solver Reset and Reuse
// Verifies that Reset() cleans up correctly for a new factorization.
func TestSolverReuse(t *testing.T) {
	solver := NewSparseLU()

	// Problem 1: 2x2 Identity
	A1 := simpleCSC(2, 2, [][]float64{{1, 0}, {0, 1}})
	solver.Factorize(A1)
	b1 := []float64{10, 20}
	solver.Solve(b1, b1)
	if b1[0] != 10 {
		t.Error("First usage failed")
	}

	// Problem 2: 2x2 Scaled
	// Reuse the SAME solver instance
	A2 := simpleCSC(2, 2, [][]float64{{2, 0}, {0, 2}})
	if err := solver.Factorize(A2); err != nil {
		t.Fatal("Second factorization failed")
	}

	b2 := []float64{10, 20}
	solver.Solve(b2, b2) // Should be [5, 10]
	if math.Abs(b2[0]-5.0) > epsilon {
		t.Errorf("Reuse failed. Got %v, want [5, 10]", b2)
	}
}

// Test 15: Tridiagonal Matrix
// Common sparse pattern.
func TestTridiagonal(t *testing.T) {
	// 1 2 0
	// 2 1 2
	// 0 2 1
	A := simpleCSC(3, 3, [][]float64{
		{1, 2, 0},
		{2, 1, 2},
		{0, 2, 1},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}

	// x = [1, 1, 1]
	// b = [3, 5, 3]
	b := []float64{3, 5, 3}
	expected := []float64{1, 1, 1}

	solver.Solve(b, b)
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Tridiagonal solve failed. Got %v", b)
	}
}

// Test 16: Fill-in Generation
// A matrix where LU decomposition creates non-zeros where A had zeros.
func TestFillIn(t *testing.T) {
	// 1 0 1
	// 1 1 0
	// 0 1 1
	// L will likely have fill-in depending on ordering.
	A := simpleCSC(3, 3, [][]float64{
		{1, 0, 1},
		{1, 1, 0},
		{0, 1, 1},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}

	b := []float64{2, 2, 2}
	expected := []float64{1, 1, 1}

	solver.Solve(b, b)
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Fill-in matrix solve failed. Got %v", b)
	}
}

// Test 17: Negative Values
// Verifies arithmetic handles signs correctly.
func TestNegativeValues(t *testing.T) {
	A := simpleCSC(2, 2, [][]float64{
		{-1, 0},
		{0, -2},
	})
	solver := NewSparseLU()
	_ = solver.Factorize(A)

	b := []float64{1, 4}
	expected := []float64{-1, -2}

	solver.Solve(b, b)
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Negative values failed. Got %v, want %v", b, expected)
	}
}

// Test 18: Zero Diagonal but Full Rank (Requires complicated pivot)
func TestZeroDiagonalFullRank(t *testing.T) {
	// 0 1 1
	// 1 0 1
	// 1 1 0
	A := simpleCSC(3, 3, [][]float64{
		{0, 1, 1},
		{1, 0, 1},
		{1, 1, 0},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatalf("Factorize failed on zero-diagonal full rank matrix: %v", err)
	}

	// x = [1, 2, 3]
	// b = [5, 4, 3]
	b := []float64{5, 4, 3}
	expected := []float64{1, 2, 3}

	solver.Solve(b, b)
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Zero diagonal solve failed. Got %v, want %v", b, expected)
	}
}

// Test 19: Large Randomized Matrix (Stress Test)
// Generates a larger random matrix to ensure no index out of bounds panics.
func TestRandomMatrix(t *testing.T) {
	n := 50
	rand.Seed(42)

	// Create a random dense matrix (simplest way to ensure non-singularity mostly)
	// and convert to CSC.
	// To ensure diagonal dominance (and thus non-singularity without pivoting issues), add n to diagonal.

	values := []float64{}
	rowIdx := []int{}
	colPtr := make([]int, n+1)
	colPtr[0] = 0

	denseX := make([]float64, n)
	for i := range denseX {
		denseX[i] = 1.0
	}
	denseB := make([]float64, n) // To calculate expected b

	for j := 0; j < n; j++ {
		for i := 0; i < n; i++ {
			// 20% sparsity
			if i == j || rand.Float64() < 0.2 {
				val := rand.Float64()
				if i == j {
					val += float64(n) // Diagonally dominant
				}
				values = append(values, val)
				rowIdx = append(rowIdx, i)

				// Calculate A*x manually
				denseB[i] += val * denseX[j]
			}
		}
		colPtr[j+1] = len(values)
	}

	A := NewCSCMatrix(n, n, colPtr, rowIdx, values)
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatalf("Random matrix factorization failed: %v", err)
	}

	solver.Solve(denseB, denseB)

	if !floatsAlmostEqual(denseB, denseX) {
		t.Errorf("Random matrix solve failed. Max error likely exceeded tolerance.")
	}
}

// Test 20: In-place Buffer Safety
// Explicitly checks that using the same buffer for factorizing A and B works if Reset isn't called manually
// (though Reset is usually internal or explicit, Factorize calls Reset internally).
func TestImplicitReset(t *testing.T) {
	solver := NewSparseLU()
	A1 := simpleCSC(2, 2, [][]float64{{1, 0}, {0, 1}})
	solver.Factorize(A1)

	// Immediately factorize a different size matrix
	A2 := simpleCSC(3, 3, [][]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}})
	if err := solver.Factorize(A2); err != nil {
		t.Fatalf("Resizing factorization failed: %v", err)
	}

	if solver.L.N != 3 {
		t.Errorf("Solver did not resize internal dimensions correctly.")
	}
}

// ============================================================================
// Additional Helper Functions
// ============================================================================

// checkAxEqualsb verifies that A*x is approximately equal to b.
// This allows verifying solutions for random matrices where we don't know x ahead of time.
func checkAxEqualsb(t *testing.T, A *CSCMatrix, x, b []float64, name string) {
	n := A.N
	ax := make([]float64, n)

	// Compute A*x
	for j := 0; j < n; j++ {
		start := A.ColPtr[j]
		end := A.ColPtr[j+1]
		for p := start; p < end; p++ {
			row := A.RowIdx[p]
			val := A.Values[p]
			ax[row] += val * x[j]
		}
	}

	if !floatsAlmostEqual(ax, b) {
		t.Errorf("%s: A*x does not equal b.\nGot A*x: %v\nWant b:  %v", name, ax, b)
	}
}

// ============================================================================
// 21-50. Additional Unit Tests
// ============================================================================

// Test 21: 1x1 Matrix
// The smallest valid case.
func Test1x1Matrix(t *testing.T) {
	A := simpleCSC(1, 1, [][]float64{{5.0}})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}
	b := []float64{10.0}
	solver.Solve(b, b)
	if math.Abs(b[0]-2.0) > epsilon {
		t.Errorf("1x1 failed. Got %v, want 2.0", b[0])
	}
}

// Test 22: Block Diagonal Matrix
// Tests if the solver handles independent blocks correctly.
func TestBlockDiagonal(t *testing.T) {
	// [ 2 1 0 0 ]
	// [ 1 2 0 0 ]
	// [ 0 0 3 0 ]
	// [ 0 0 0 4 ]
	A := simpleCSC(4, 4, [][]float64{
		{2, 1, 0, 0},
		{1, 2, 0, 0},
		{0, 0, 3, 0},
		{0, 0, 0, 4},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}
	b := []float64{3, 3, 3, 4} // x should be [1, 1, 1, 1]
	solver.Solve(b, b)
	expected := []float64{1, 1, 1, 1}
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Block diagonal failed. Got %v", b)
	}
}

// Test 23: Anti-Diagonal Matrix
// Forces maximum row permutation (Pivoting).
func TestAntiDiagonal(t *testing.T) {
	// 0 0 1
	// 0 1 0
	// 1 0 0
	A := simpleCSC(3, 3, [][]float64{
		{0, 0, 1},
		{0, 1, 0},
		{1, 0, 0},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}
	b := []float64{1, 2, 3} // x should be [3, 2, 1]
	solver.Solve(b, b)
	expected := []float64{3, 2, 1}
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Anti-diagonal failed. Got %v", b)
	}
}

// Test 24: Checkerboard Pattern
// High structure, potentially causing fill-in if not ordered,
// though Gilbert-Peierls handles this naturally.
func TestCheckerboard(t *testing.T) {
	// 4x4 Checkerboard (5s on occupied spots)
	// 5 0 5 0
	// 0 5 0 5
	// 5 0 5 0 -> Singular if exact duplicate. Let's vary values.
	// 5 0 2 0
	// 0 5 0 2
	// 1 0 5 0
	// 0 1 0 5
	A := simpleCSC(4, 4, [][]float64{
		{5, 0, 2, 0},
		{0, 5, 0, 2},
		{1, 0, 5, 0},
		{0, 1, 0, 5},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}

	// Let x = [1, 1, 1, 1]
	// b = [7, 7, 6, 6]
	b := []float64{7, 7, 6, 6}
	expected := []float64{1, 1, 1, 1}
	solver.Solve(b, b)
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Checkerboard failed. Got %v", b)
	}
}

// Test 25: Ill-Conditioned Matrix (Near Singular)
// Tests numerical stability.
func TestIllConditioned(t *testing.T) {
	// [1, 1]
	// [1, 1 + 1e-8]
	delta := 1e-8
	A := simpleCSC(2, 2, [][]float64{
		{1, 1},
		{1, 1 + delta},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}

	// b = [2, 2+delta] -> x = [1, 1]
	b := []float64{2, 2 + delta}
	solver.Solve(b, b)
	expected := []float64{1, 1}
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Ill-conditioned solve failed. Got %v", b)
	}
}

// Test 26: Large Scale Difference
// Matrix with very large and very small numbers.
func TestLargeScaleDifference(t *testing.T) {
	big := 1e10
	small := 1e-5
	// big 0
	// 0   small
	A := simpleCSC(2, 2, [][]float64{
		{big, 0},
		{0, small},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}
	b := []float64{big, small} // x=[1,1]
	solver.Solve(b, b)

	if math.Abs(b[0]-1.0) > 1e-5 || math.Abs(b[1]-1.0) > 1e-5 {
		t.Errorf("Large scale difference failed. Got %v", b)
	}
}

// Test 27: Full Dense 3x3 Forced Pivoting
// [ 1 2 3 ]
// [ 4 5 6 ]
// [ 7 8 10 ] (Changed 9 to 10 to be non-singular)
// This requires row swaps at every step to pick largest pivot (7, then ...).
func TestDense3x3FullPivot(t *testing.T) {
	A := simpleCSC(3, 3, [][]float64{
		{1, 2, 3},
		{4, 5, 6},
		{7, 8, 10}, // Nonsingular
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}

	// x=[1,1,1] -> b=[6, 15, 25]
	b := []float64{6, 15, 25}
	solver.Solve(b, b)
	expected := []float64{1, 1, 1}
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Dense 3x3 pivot failed. Got %v", b)
	}
}

// Test 28: Permuted Lower Triangular
// Matrix that is Lower Triangular only after permutation.
// [ 0 1 ]
// [ 1 1 ]
func TestPermutedLower(t *testing.T) {
	A := simpleCSC(2, 2, [][]float64{
		{0, 1},
		{1, 1},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}
	b := []float64{1, 2} // x=[1, 1]
	solver.Solve(b, b)
	expected := []float64{1, 1}
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Permuted lower failed. Got %v", b)
	}
}

// Test 29: NNZ Count
// Check if NNZ reporting seems correct (non-zero).
func TestNNZCount(t *testing.T) {
	A := simpleCSC(3, 3, [][]float64{
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
	})
	solver := NewSparseLU()
	solver.Factorize(A)

	// Identity: L has 0 off-diagonals (implicit diagonal), U has 3 diagonal elements.
	// Implementation detail: L stores only off-diagonal? Or full?
	// Our code: L stores strict lower, U stores full upper (including diagonal).
	// Identity: L=empty, U=3 diag. NNZ=3.
	if solver.NNZ() != 3 {
		t.Errorf("NNZ for identity should be 3, got %d", solver.NNZ())
	}
}

// Test 30: Random 50x50 Sparse Matrix
// Larger functional test.
func TestRandomSparse50x50(t *testing.T) {
	n := 50
	rand.Seed(123)

	// Build random diagonal dominant matrix
	vals := []float64{}
	rows := []int{}
	colPtr := make([]int, n+1)
	colPtr[0] = 0

	for j := 0; j < n; j++ {
		for i := 0; i < n; i++ {
			if i == j {
				vals = append(vals, 10.0) // Diagonal
				rows = append(rows, i)
			} else if rand.Float64() < 0.1 { // 10% sparsity
				vals = append(vals, rand.Float64())
				rows = append(rows, i)
			}
		}
		colPtr[j+1] = len(vals)
	}
	A := NewCSCMatrix(n, n, colPtr, rows, vals)

	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatalf("Random 50x50 failed: %v", err)
	}

	// Generate random b
	b := make([]float64, n)
	xOrig := make([]float64, n) // The 'true' x
	for i := range xOrig {
		xOrig[i] = rand.Float64()
	}

	// Calculate b = A * xOrig manually to have ground truth
	// Or use checkAxEqualsb with the solved x.
	// Let's use checkAxEqualsb approach.
	// We need a specific b. Let's make b random and check A*x_sol = b
	for i := range b {
		b[i] = rand.Float64()
	}
	bCopy := make([]float64, n)
	copy(bCopy, b)

	solver.Solve(b, b) // b now holds x

	checkAxEqualsb(t, A, b, bCopy, "Random50x50")
}

// Test 31: Symmetric Positive Definite (SPD)
// Ensure LU handles symmetric matrices (even though it's not Cholesky).
func TestSPD(t *testing.T) {
	// 2 -1
	// -1 2
	A := simpleCSC(2, 2, [][]float64{
		{2, -1},
		{-1, 2},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}
	b := []float64{1, 1} // x=[1,1]
	solver.Solve(b, b)
	expected := []float64{1, 1}
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("SPD failed. Got %v", b)
	}
}

// Test 32: Transposed Consistency
// Checks if SolveTransposed(A^T, b) gives the same result as mathematical derivation.
func TestTransposedConsistency(t *testing.T) {
	// A = [1 2; 0 1]
	A := simpleCSC(2, 2, [][]float64{{1, 2}, {0, 1}})
	solver := NewSparseLU()
	solver.Factorize(A)

	b := []float64{1, 3}
	// A^T x = b => [1 0; 2 1] x = [1 3]
	// x1 = 1
	// 2*x1 + x2 = 3 => 2 + x2 = 3 => x2 = 1.

	x := make([]float64, 2)
	solver.SolveTransposed(x, b)

	if x[0] != 1 || x[1] != 1 {
		t.Errorf("Transposed consistency failed. Got %v", x)
	}
}

// Test 33: Repeated Factorize (Growing)
// Reuse solver with increasing matrix size.
func TestRepeatedFactorizeGrowing(t *testing.T) {
	solver := NewSparseLU()

	// Size 2
	A1 := simpleCSC(2, 2, [][]float64{{1, 0}, {0, 1}})
	solver.Factorize(A1)

	// Size 4
	A2 := simpleCSC(4, 4, [][]float64{
		{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1},
	})
	if err := solver.Factorize(A2); err != nil {
		t.Fatal("Growing factorization failed")
	}

	if solver.L.N != 4 {
		t.Error("Internal dimension did not grow")
	}
}

// Test 34: Repeated Factorize (Shrinking)
// Reuse solver with decreasing matrix size.
func TestRepeatedFactorizeShrinking(t *testing.T) {
	solver := NewSparseLU()
	A1 := simpleCSC(3, 3, [][]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}})
	solver.Factorize(A1)

	A2 := simpleCSC(1, 1, [][]float64{{1}})
	if err := solver.Factorize(A2); err != nil {
		t.Fatal("Shrinking factorization failed")
	}
	if solver.L.N != 1 {
		t.Error("Internal dimension did not shrink")
	}
}

// Test 35: Singular Column (Middle)
// Identify which column is singular.
func TestSingularColumnZero(t *testing.T) {
	// 1 0 0
	// 0 0 0  <-- Column 1 is all zeros
	// 0 0 1
	A := simpleCSC(3, 3, [][]float64{
		{1, 0, 0},
		{0, 0, 0},
		{0, 0, 1},
	})
	solver := NewSparseLU()
	err := solver.Factorize(A)
	if err == nil {
		t.Fatal("Should fail on zero column")
	}

	singErr, ok := err.(*SingularityError)
	if !ok {
		t.Fatal("Error should be of type SingularityError")
	}
	// Column 1 is zero.
	if singErr.ColIndex != 1 {
		t.Errorf("Expected singularity at col 1, got %d", singErr.ColIndex)
	}
}

// Test 36: Singular Row (Middle)
func TestSingularRowZeroMiddle(t *testing.T) {
	// 1 0 0
	// 0 0 0
	// 0 0 1
	// Transpose of above test, but in CSC, row zero means we can't pivot.
	// Effectively same as col zero if symmetric, but here Row 1 is empty.
	// Since we iterate by columns, when we process Column 1 (index), we look for pivot in Row 1.
	// Wait, matrix above:
	// Col 0: [1, 0, 0]
	// Col 1: [0, 0, 0] -> Pivot is 0.
	// Col 2: [0, 0, 1]

	// Let's try:
	// 1 0 0
	// 1 0 1
	// 1 0 1
	// Col 1 is all zero.
	A := simpleCSC(3, 3, [][]float64{
		{1, 0, 0},
		{1, 0, 1},
		{1, 0, 1},
	})
	solver := NewSparseLU()
	err := solver.Factorize(A)
	if err == nil {
		t.Fatal("Should fail")
	}
	if err.(*SingularityError).ColIndex != 1 {
		t.Errorf("Wrong singular col index")
	}
}

// Test 37: Singular Last Pivot
// Singularity happens at the very end.
func TestSingularLastPivot(t *testing.T) {
	A := simpleCSC(2, 2, [][]float64{
		{1, 1},
		{1, 1}, // Dependent
	})
	// k=0: pivot=1.
	// k=1: x = [1] - L*val ... becomes 0.
	solver := NewSparseLU()
	err := solver.Factorize(A)
	if err == nil {
		t.Fatal("Should fail")
	}
	if err.(*SingularityError).ColIndex != 1 {
		t.Errorf("Expected singularity at last column (1), got %d", err.(*SingularityError).ColIndex)
	}
}

// Test 38: CSC Helper Construction
func TestCSCConstructionHelper(t *testing.T) {
	// Verify NewCSCMatrix doesn't panic and sets fields.
	m := NewCSCMatrix(2, 2, []int{0, 1, 2}, []int{0, 1}, []float64{1.0, 1.0})
	if m.M != 2 || m.N != 2 {
		t.Error("Dimensions wrong")
	}
	if len(m.Values) != 2 {
		t.Error("Values wrong")
	}
}

// Test 39: Zero Size Matrix
// 0x0 matrix is technically valid in some contexts (trivial solution).
func TestZeroSizeMatrix(t *testing.T) {
	A := NewCSCMatrix(0, 0, []int{0}, []int{}, []float64{})
	solver := NewSparseLU()
	// Should not panic
	if err := solver.Factorize(A); err != nil {
		t.Fatalf("0x0 factorization failed: %v", err)
	}

	x := []float64{}
	solver.Solve(x, x) // No-op
}

// Test 40: Banded Matrix (Tridiagonal is a subset, this is wider)
// Width 2 band.
func TestBandedMatrix(t *testing.T) {
	// 2 1 0 0
	// 1 2 1 0
	// 1 1 2 1
	// 0 1 1 2
	A := simpleCSC(4, 4, [][]float64{
		{2, 1, 0, 0},
		{1, 2, 1, 0},
		{1, 1, 2, 1},
		{0, 1, 1, 2},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}
	b := []float64{3, 4, 5, 4} // x=[1,1,1,1]
	solver.Solve(b, b)
	if !floatsAlmostEqual(b, []float64{1, 1, 1, 1}) {
		t.Errorf("Banded failed. Got %v", b)
	}
}

// Test 41: Upper Hessenberg
// Nearly triangular but with one subdiagonal.
func TestUpperHessenberg(t *testing.T) {
	// Matrix structure:
	// 1 1 1
	// 1 2 1
	// 0 1 1
	// Pivot needed at col 0 (1 vs 1).
	A := simpleCSC(3, 3, [][]float64{
		{1, 1, 1},
		{1, 2, 1},
		{0, 1, 1},
	})

	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}

	// If x=[1,1,1], then:
	// Row 0: 1+1+1 = 3
	// Row 1: 1+2+1 = 4
	// Row 2: 0+1+1 = 2
	b := []float64{3, 4, 2}
	solver.Solve(b, b)

	if !floatsAlmostEqual(b, []float64{1, 1, 1}) {
		t.Errorf("Hessenberg failed. Got %v", b)
	}
}

// Test 42: Star Graph (Dense Row/Col)
// Center node (0) connected to 1, 2, 3.
// 1 1 1 1
// 1 2 0 0
// 1 0 2 0
// 1 0 0 2
func TestStarGraph(t *testing.T) {
	A := simpleCSC(4, 4, [][]float64{
		{1, 1, 1, 1},
		{1, 2, 0, 0},
		{1, 0, 2, 0},
		{1, 0, 0, 2},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}
	// x=[1...1] -> b=[4, 3, 3, 3]
	b := []float64{4, 3, 3, 3}
	solver.Solve(b, b)
	if !floatsAlmostEqual(b, []float64{1, 1, 1, 1}) {
		t.Errorf("Star graph failed. Got %v", b)
	}
}

// Test 43: Cycle Graph
// Structure:
// 4 1 0 1
// 1 4 1 0
// 0 1 4 1
// 1 0 1 4
// Note: The previous version (with 2 on diagonal) was singular because Row1+Row3 = Row2+Row4.
// We increased diagonal values to 4 to ensure diagonal dominance and non-singularity.
func TestCycleGraph(t *testing.T) {
	A := simpleCSC(4, 4, [][]float64{
		{4, 1, 0, 1},
		{1, 4, 1, 0},
		{0, 1, 4, 1},
		{1, 0, 1, 4},
	})
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}

	// x = [1, 1, 1, 1]
	// b = A*x
	// Row 0: 4+1+0+1 = 6
	// Row 1: 1+4+1+0 = 6
	// ... all 6
	b := []float64{6, 6, 6, 6}
	solver.Solve(b, b)

	expected := []float64{1, 1, 1, 1}
	if !floatsAlmostEqual(b, expected) {
		t.Errorf("Cycle graph failed. Got %v", b)
	}
}

// Test 44: Singularity Error Message
func TestSingularityErrorMessage(t *testing.T) {
	A := simpleCSC(1, 1, [][]float64{{0}})
	solver := NewSparseLU()
	err := solver.Factorize(A)
	if err == nil {
		t.Fatal("Expected error")
	}
	if err.Error() != "sparselu: singular matrix at column 0" {
		t.Errorf("Unexpected error message: %s", err.Error())
	}
}

// Test 45: Large Sparse Functional
func TestLargeSparseFunctional(t *testing.T) {
	if testing.Short() {
		t.Skip("Skipping large test in short mode")
	}
	n := 200
	rand.Seed(42)

	// Create diagonal dominant sparse
	vals := []float64{}
	rows := []int{}
	colPtr := make([]int, n+1)
	colPtr[0] = 0

	for j := 0; j < n; j++ {
		// Diagonal
		vals = append(vals, 10.0)
		rows = append(rows, j)

		// 2 random off-diagonals per col
		for k := 0; k < 2; k++ {
			r := rand.Intn(n)
			if r != j {
				vals = append(vals, rand.Float64())
				rows = append(rows, r)
			}
		}
		colPtr[j+1] = len(vals)
	}

	A := NewCSCMatrix(n, n, colPtr, rows, vals)
	solver := NewSparseLU()
	if err := solver.Factorize(A); err != nil {
		t.Fatal(err)
	}

	b := make([]float64, n)
	for i := range b {
		b[i] = 1.0
	}
	bCopy := make([]float64, n)
	copy(bCopy, b)

	solver.Solve(b, b)
	checkAxEqualsb(t, A, b, bCopy, "LargeSparse200")
}

// Test 46: Benchmark (Performance Test)
// This serves as the requested "Performance Test" as a standard Benchmark.
func BenchmarkFactorize1000x1000(b *testing.B) {
	// Setup a 1000x1000 sparse matrix (Tridiagonal-ish)
	n := 1000
	vals := make([]float64, 0, n*3)
	rows := make([]int, 0, n*3)
	colPtr := make([]int, n+1)
	colPtr[0] = 0

	for j := 0; j < n; j++ {
		// Upper
		if j > 0 {
			vals = append(vals, -1)
			rows = append(rows, j-1)
		}
		// Diag
		vals = append(vals, 4)
		rows = append(rows, j)
		// Lower
		if j < n-1 {
			vals = append(vals, -1)
			rows = append(rows, j+1)
		}
		colPtr[j+1] = len(vals)
	}
	A := NewCSCMatrix(n, n, colPtr, rows, vals)
	solver := NewSparseLU()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if err := solver.Factorize(A); err != nil {
			b.Fatal(err)
		}
	}
}

// Test 47: Solve with nil result slice (API Misuse check)
// Although signature is (x, b), check if it panics if slices are nil.
// It should return dimension mismatch error.
func TestSolveNilInput(t *testing.T) {
	A := simpleCSC(1, 1, [][]float64{{1}})
	solver := NewSparseLU()
	solver.Factorize(A)
	if err := solver.Solve(nil, nil); err == nil {
		t.Error("Should fail with nil input")
	}
}

// Test 48: Reset Logic Explicit
// Verify that Reset really clears data to avoid contamination.
func TestResetLogicExplicit(t *testing.T) {
	solver := NewSparseLU()
	A := simpleCSC(2, 2, [][]float64{{1, 2}, {3, 4}})
	solver.Factorize(A)

	solver.Reset()
	if solver.L.N != 0 || len(solver.L.Values) != 0 {
		t.Error("Reset did not clear L")
	}
	// Factorize new smaller matrix
	A2 := simpleCSC(1, 1, [][]float64{{1}})
	if err := solver.Factorize(A2); err != nil {
		t.Fatal(err)
	}
	// Ensure no stale data
	if solver.L.N != 1 {
		t.Error("New factorization has wrong size")
	}
}

// Test 49: High Precision
// Check error bound strictly.
func TestPrecision(t *testing.T) {
	A := simpleCSC(2, 2, [][]float64{
		{1.23456789, 0},
		{0, 9.87654321},
	})
	solver := NewSparseLU()
	solver.Factorize(A)
	b := []float64{1.23456789, 9.87654321}
	solver.Solve(b, b)

	if math.Abs(b[0]-1.0) > 1e-14 {
		t.Errorf("Precision error too high: %.18f", b[0])
	}
}

// Test 50: Reuse Workspace (Internal consistency)
// Factorize A, Solve, Factorize A again, Solve.
// Ensures workspace cleaning inside Factorize is correct.
func TestReuseWorkspaceConsistency(t *testing.T) {
	A := simpleCSC(2, 2, [][]float64{{2, 1}, {1, 2}})
	solver := NewSparseLU()

	// Round 1
	solver.Factorize(A)
	b1 := []float64{3, 3}
	solver.Solve(b1, b1)

	// Round 2
	solver.Factorize(A)
	b2 := []float64{3, 3}
	solver.Solve(b2, b2)

	if b1[0] != b2[0] || b1[1] != b2[1] {
		t.Error("Results inconsistent across re-factorization")
	}
}
