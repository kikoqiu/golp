package golp

import (
	"gonum.org/v1/gonum/mat"

	"github.com/kikoqiu/golp/sparselu"
)

// ============================================================================
// ADAPTER FOR GONUM SOLVER
// ============================================================================

// gonumAdapter wraps gonum/mat.LU to satisfy the sparselu.LinearSolver interface.
// This allows the engine to switch between sparse and dense backends easily.
type gonumAdapter struct {
	lu       *mat.LU
	denseBuf *mat.Dense    // Reusable buffer for dense matrix construction
	workVec  *mat.VecDense // Added for RHS isolation to prevent bad region panic
	m        int
}

func newGonumAdapter(m int) *gonumAdapter {
	return &gonumAdapter{
		lu:       new(mat.LU),
		denseBuf: mat.NewDense(m, m, nil),
		workVec:  mat.NewVecDense(m, nil), // Allocate storage
		m:        m,
	}
}

func (g *gonumAdapter) Reset() {
	g.denseBuf.Zero()
	g.lu.Reset()
}

// Factorize converts the CSC matrix to dense and uses Gonum LU.
func (g *gonumAdapter) Factorize(A *sparselu.CSCMatrix) error {
	// 1. Clear dense buffer
	g.denseBuf.Zero()

	// 2. Expand CSC to Dense
	for j := 0; j < A.N; j++ {
		start := A.ColPtr[j]
		end := A.ColPtr[j+1]
		for p := start; p < end; p++ {
			g.denseBuf.Set(A.RowIdx[p], j, A.Values[p])
		}
	}

	// 3. Dense Factorization
	g.lu.Factorize(g.denseBuf)
	// Gonum LU doesn't return an explicit singularity error here immediately in void signature,
	// but we assume success or runtime panic on zero pivot if not checked.
	// To comply with interface: assume valid. Solving will reveal issues.
	return nil
}

func (g *gonumAdapter) Solve(x, b []float64) error {
	// FIX: panic: mat: bad region: identical
	// Copy b into internal workspace to avoid aliasing issues if x and b share memory.
	rhsWrapper := mat.NewVecDense(g.m, b)
	g.workVec.CopyVec(rhsWrapper)

	dst := mat.NewVecDense(g.m, x)

	// Solve A * x = workVec
	err := g.lu.SolveVecTo(dst, false, g.workVec)
	return err
}

func (g *gonumAdapter) SolveTransposed(x, b []float64) error {
	// FIX: panic: mat: bad region: identical
	// Copy b into internal workspace to avoid aliasing issues if x and b share memory.
	rhsWrapper := mat.NewVecDense(g.m, b)
	g.workVec.CopyVec(rhsWrapper)

	dst := mat.NewVecDense(g.m, x)

	// Solve A^T * x = workVec
	err := g.lu.SolveVecTo(dst, true, g.workVec)
	return err
}

func (g *gonumAdapter) NNZ() int {
	// For a dense solver, NNZ is effectively full.
	// Return a large number to disable sparse refactoring heuristics.
	return g.m * g.m
}
