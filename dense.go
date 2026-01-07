package golp

import (
	"math"
)

// DenseProblem defines a Linear Programming problem using dense arrays.
// Suitable for small-scale problems or when dense data is already available.
//
// Minimize:
//
//	c^T * x
//
// Subject to:
//
//	A_ub * x <= b_ub  (Inequality Constraints)
//	A_eq * x == b_eq  (Equality Constraints)
//	Lower <= x <= Upper (Variable Bounds)
//
// Matrices A_ub and A_eq are flattened in row-major order.
type DenseProblem struct {
	C      []float64 // Coefficients of the objective function (size n)
	A_ub   []float64 // Inequality constraint matrix (flattened row-major)
	M_ub   int       // Number of inequality constraints (rows in A_ub)
	B_ub   []float64 // RHS for inequality constraints
	A_eq   []float64 // Equality constraint matrix (flattened row-major)
	M_eq   int       // Number of equality constraints (rows in A_eq)
	B_eq   []float64 // RHS for equality constraints
	Bounds []Bounds  // Variable bounds (size n). If nil, defaults to [0, +Inf)
}

// NewDenseProblem constructs a DenseProblem instance with sanity checks and default bounds.
// If bounds are not provided for a variable, they default to [0, +Inf).
func NewDenseProblem(c []float64, aUb []float64, bUb []float64, aEq []float64, bEq []float64, bounds []Bounds) DenseProblem {
	n := len(c)
	finalBounds := make([]Bounds, n)

	// Copy provided bounds
	for i := 0; i < len(bounds) && i < n; i++ {
		finalBounds[i] = bounds[i]
	}

	// Set defaults for remaining variables
	for i := len(bounds); i < n; i++ {
		finalBounds[i] = Bounds{Lower: 0, Upper: math.Inf(1)}
	}

	// Calculate row counts automatically if valid arrays are provided
	mUb := 0
	if len(aUb) > 0 && n > 0 {
		mUb = len(aUb) / n
	}
	mEq := 0
	if len(aEq) > 0 && n > 0 {
		mEq = len(aEq) / n
	}

	return DenseProblem{
		C:      c,
		A_ub:   aUb,
		M_ub:   mUb,
		B_ub:   bUb,
		A_eq:   aEq,
		M_eq:   mEq,
		B_eq:   bEq,
		Bounds: finalBounds,
	}
}

// ToSparse converts a DenseProblem to a SparseProblem efficiently.
func (p DenseProblem) ToSparse() SparseProblem {
	n := len(p.C)

	// Estimate capacity using a heuristic (e.g., 20% density)
	estUb := len(p.A_ub) / 5
	if estUb < p.M_ub {
		estUb = p.M_ub
	}
	aUbSparse := make([]Entry, 0, estUb)

	for r := 0; r < p.M_ub; r++ {
		for c := 0; c < n; c++ {
			val := p.A_ub[r*n+c]
			if math.Abs(val) > 1e-15 {
				aUbSparse = append(aUbSparse, Entry{Row: r, Col: c, Val: val})
			}
		}
	}

	estEq := len(p.A_eq) / 5
	if estEq < p.M_eq {
		estEq = p.M_eq
	}
	aEqSparse := make([]Entry, 0, estEq)

	for r := 0; r < p.M_eq; r++ {
		for c := 0; c < n; c++ {
			val := p.A_eq[r*n+c]
			if math.Abs(val) > 1e-15 {
				aEqSparse = append(aEqSparse, Entry{Row: r, Col: c, Val: val})
			}
		}
	}

	return SparseProblem{
		C:      p.C,
		A_ub:   aUbSparse,
		M_ub:   p.M_ub,
		B_ub:   p.B_ub,
		A_eq:   aEqSparse,
		M_eq:   p.M_eq,
		B_eq:   p.B_eq,
		Bounds: p.Bounds,
	}
}

// Solve is the convenience entry point for dense problems.
// It converts the dense representation to sparse and delegates execution.
func SolveDense(p DenseProblem) (*Solution, error) {
	return SolveSparse(p.ToSparse())
}
