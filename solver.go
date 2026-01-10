// Package main provides a robust and high-performance Linear Programming (LP) solver.
//
// It implements the Revised Simplex Method combined with advanced numerical techniques
// commonly found in commercial solvers, including:
//  1. Sparse Matrix Storage: Compressed Sparse Column (CSC) format for memory efficiency.
//  2. Product Form of the Inverse (PFI): O(NNZ) basis updates using Eta vectors.
//  3. Robustness: Geometric Mean Scaling to reduce condition number and Harris Two-Pass Ratio Test to handle degeneracy.
//  4. Efficiency: Multiple Pricing and Steepest Edge Approximation (Devex) for faster convergence.
//  5. Presolving: Singleton row detection and bound tightening to reduce problem size.
//  6. Memory Management: Custom arena allocator for Eta vectors to minimize GC pressure.
//  7. Crash Basis: Heuristic to construct a triangular initial basis for feasible starts.
package golp

import (
	"errors"
	"fmt"
	"math"
	"math/rand"
	"sort"

	"gonum.org/v1/gonum/mat"

	"github.com/kikoqiu/golp/sparselu"
)

// ============================================================================
// GLOBAL CONFIGURATION
// ============================================================================

const (
	// Tolerance is the epsilon used for floating point comparisons (primal/dual feasibility).
	Tolerance = 1e-9

	// RefactorInterval defines the number of iterations between full basis factorizations (LU).
	// Frequent refactorization maintains numerical stability and shrinks the Eta chain.
	RefactorInterval = 60

	// HarrisTolerance is the allowed boundary violation during the ratio test.
	// This technique helps the solver navigate through degenerate bases without cycling.
	HarrisTolerance = 1e-7

	// ScalingPasses defines the number of iterations for the equilibration algorithm.
	ScalingPasses = 5

	// SparsityEpsilon is the threshold below which values in Eta vectors are treated as zero.
	SparsityEpsilon = 1e-13

	// PartialPricingBlock defines the chunk size for column scanning.
	// This improves CPU cache locality by processing columns in blocks.
	PartialPricingBlock = 1024

	// DynamicRefactorThreshold defines the growth factor of non-zeros in L/U
	// that triggers an early refactorization.
	DynamicRefactorThreshold = 5.0
)

// ============================================================================
// PUBLIC DATA STRUCTURES
// ============================================================================

// Bounds represents the domain [Lower, Upper] for a variable.
// Use math.Inf(-1) for negative infinity and math.Inf(1) for positive infinity.
type Bounds struct {
	Lower, Upper float64
}

// Entry represents a single non-zero element in a sparse matrix (Triplet/COO format).
// It denotes that Matrix[Row][Col] = Val.
type Entry struct {
	Row, Col int
	Val      float64
}

// SparseProblem defines a Linear Programming problem using sparse matrices.
// Suitable for large-scale problems.
type SparseProblem struct {
	C      []float64 // Coefficients of the objective function (size n)
	A_ub   []Entry   // Inequality constraint matrix elements (Triplet format)
	M_ub   int       // Number of inequality constraints
	B_ub   []float64 // RHS for inequality constraints
	A_eq   []Entry   // Equality constraint matrix elements (Triplet format)
	M_eq   int       // Number of equality constraints
	B_eq   []float64 // RHS for equality constraints
	Bounds []Bounds  // Variable bounds (size n). If nil, defaults to [0, +Inf)
}

// NewSparseProblem constructs a SparseProblem instance.
// Unlike NewDenseProblem, row counts (mUb, mEq) must be provided explicitly.
func NewSparseProblem(c []float64, aUb []Entry, mUb int, bUb []float64, aEq []Entry, mEq int, bEq []float64, bounds []Bounds) SparseProblem {
	n := len(c)
	finalBounds := make([]Bounds, n)

	for i := 0; i < len(bounds) && i < n; i++ {
		finalBounds[i] = bounds[i]
	}
	for i := len(bounds); i < n; i++ {
		finalBounds[i] = Bounds{Lower: 0, Upper: math.Inf(1)}
	}

	return SparseProblem{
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

// Solution contains the result of the optimization.
type Solution struct {
	X          []float64    // Optimal variable values
	ObjValue   float64      // Optimal objective function value
	StatusCode SolverStatus // Internal solver status code
}

// SolverStatus represents the internal state of the simplex engine.
type SolverStatus int

const (
	StatusOptimal SolverStatus = iota
	StatusUnbounded
	StatusInfeasible
	StatusDidNotConverge
)

func (s *Solution) Status() string {
	return s.StatusCode.String()
}

func (s SolverStatus) String() string {
	return []string{"Optimal", "Unbounded", "Infeasible", "DidNotConverge"}[s]
}

// ============================================================================
// MAIN SOLVER API
// ============================================================================

// SolveSparse is the main entry point for the solver.
// It accepts a SparseProblem, converts it to standard form, and solves it.
func SolveSparse(p SparseProblem) (*Solution, error) {
	// 0. Presolve: Reduce problem size by removing singleton rows and tightening bounds.
	// This updates p by removing redundant rows and fixing variables.
	pProcessed, err := simplePresolve(p)
	if err != nil {
		// Detect obvious infeasibility during presolve
		return &Solution{StatusCode: StatusInfeasible}, nil
	}

	// 1. Preprocessing: Convert to Standard Form (Minimize c'x s.t. Ax=b, x>=0)
	// This efficiently handles sparse inputs, inequality constraints (slacks),
	// bounded variables (shifts/splits), and fixed variables (removed columns).
	std, mapping, offset, err := toStandardFormSparse(pProcessed)
	if err != nil {
		return nil, fmt.Errorf("standardization failed: %w", err)
	}

	// 2. Scaling: Apply Geometric Mean Scaling.
	_, colScales := std.equilibrate()

	// Handle trivial case with no constraints.
	if std.A.m == 0 {
		for _, val := range std.c {
			if val < -Tolerance {
				return &Solution{StatusCode: StatusUnbounded}, nil
			}
		}
		// If bounded below by 0 and all costs >= 0, optimal is 0 vector.
		xStd := make([]float64, std.A.n)
		xOrig := reconstructSolution(xStd, mapping, len(p.C))
		return &Solution{X: xOrig, ObjValue: offset, StatusCode: StatusOptimal}, nil
	}

	// Backup original RHS to ensure final result accuracy
	bOrig := make([]float64, len(std.b))
	copy(bOrig, std.b)

	// Apply random perturbation to RHS to prevent cycling/degeneracy.
	var rand_ = rand.New(rand.NewSource(int64(std.A.m)))
	for i := range std.b {
		std.b[i] += Tolerance * 0.1 * (0.5 + rand_.Float64())
	}

	solver := newSimplex(std.c, std.A, std.b)
	var basis []int

	// 3. Phase I Setup
	needsPhaseOne := p.M_eq > 0

	// Check standard check for b < 0
	if !needsPhaseOne {
		for _, val := range std.b {
			if val < -Tolerance {
				needsPhaseOne = true
				break
			}
		}
	}

	if needsPhaseOne {
		// Classic Phase I
		var phaseOneStatus SolverStatus
		basis, phaseOneStatus = solver.phaseOne()
		if phaseOneStatus != StatusOptimal {
			return &Solution{StatusCode: phaseOneStatus}, nil
		}
	} else {
		// Heuristic Crash Basis
		basis = solver.generateCrashBasis()

		// Validate that the Crash Basis is actually feasible.
		// Crash Basis heuristic assumes structural independence but does not guarantee
		// that B^-1 * b >= 0 when dense rows are involved.
		// If verification fails, we MUST fall back to Phase I.

		isFeasible := true

		// Temporarily apply basis to check x values
		// We manually perform the first step of optimization logic here
		solver.basis = make([]int, len(basis))
		copy(solver.basis, basis)

		// We need to refactor to be able to solve
		if err := solver.refactorize(); err != nil {
			isFeasible = false
		} else {
			rhsVec := mat.NewVecDense(solver.m, std.b)
			if err := solver.solvePrimal(rhsVec, solver.vecX); err != nil {
				isFeasible = false
			} else {
				// Check for negativity in the computed solution
				xVals := solver.vecX.RawVector().Data
				for _, v := range xVals {
					if v < -Tolerance {
						isFeasible = false
						break
					}
				}
			}
		}

		if !isFeasible {
			// Crash Basis failed. Fallback to Phase I which guarantees finding a feasible start.
			var phaseOneStatus SolverStatus
			basis, phaseOneStatus = solver.phaseOne()
			if phaseOneStatus != StatusOptimal {
				return &Solution{StatusCode: phaseOneStatus}, nil
			}
		}
	}

	// 4. Phase II: Core Optimization using Revised Simplex.
	xStd, val, status, err := solver.optimize(basis)
	if err != nil {
		fmt.Println(err)
		return &Solution{StatusCode: StatusDidNotConverge}, err
	}
	if status != StatusOptimal {
		return &Solution{StatusCode: status}, nil
	}

	// Cleanup: Remove perturbation effects from the final solution.
	// We restore the original B, re-solve for x, and re-calculate objective value.
	if status == StatusOptimal {
		copy(solver.b, bOrig) // Restore original RHS
		rhsVec := mat.NewVecDense(solver.m, bOrig)

		// Re-solve system Bx = b_orig using the optimal basis
		if errClean := solver.solvePrimal(rhsVec, solver.vecX); errClean == nil {
			xBasis := solver.vecX.RawVector().Data

			// Update xStd and val with clean values
			for i := range xStd {
				xStd[i] = 0
			}
			val = 0.0
			for i, colIdx := range solver.basis {
				if colIdx < solver.n {
					v := math.Max(0, xBasis[i])
					xStd[colIdx] = v
					val += v * std.c[colIdx]
				}
			}
		}
	}

	// 5. Postsolve: Unscale and map variables back to original space.
	// Formula: x_real = x_std * colScale
	for i := 0; i < len(xStd); i++ {
		xStd[i] *= colScales[i]
	}

	xOrig := reconstructSolution(xStd, mapping, len(p.C))

	return &Solution{
		X:          xOrig,
		ObjValue:   val + offset,
		StatusCode: StatusOptimal,
	}, nil
}

// simplePresolve performs lightweight reductions on the problem.
// It detects singleton rows (rows with 1 variable) and uses them to tighten bounds
// or fix variables, effectively removing the row from the problem.
func simplePresolve(p SparseProblem) (SparseProblem, error) {
	// Create a shallow copy to modify bounds and constraints
	newP := p
	newP.Bounds = make([]Bounds, len(p.Bounds))
	copy(newP.Bounds, p.Bounds)

	// Note: B arrays will be replaced by compacted versions in processConstraints

	// Helper to analyze and compact constraints
	processConstraints := func(entries []Entry, m int, isEq bool, rhs []float64) ([]Entry, int, []float64, error) {
		counts := make([]int, m)
		lastCol := make([]int, m)
		lastVal := make([]float64, m)

		// 1. Count non-zeros per row
		for _, e := range entries {
			if e.Row < m {
				counts[e.Row]++
				lastCol[e.Row] = e.Col
				lastVal[e.Row] = e.Val
			}
		}

		rowsToRemove := make(map[int]bool)

		// 2. Identify singletons
		for r := 0; r < m; r++ {
			if counts[r] == 1 {
				col := lastCol[r]
				val := lastVal[r]
				target := rhs[r]
				b := newP.Bounds[col]

				if math.Abs(val) < 1e-15 {
					// 0 * x = target. Infeasible if target != 0
					if math.Abs(target) > Tolerance {
						return nil, 0, nil, errors.New("presolve: zero row infeasibility")
					}
					// 0 = 0, remove redundant row
					rowsToRemove[r] = true
					continue
				}

				limit := target / val

				if isEq {
					// Equality: a*x = b -> x = b/a
					// Tighten both bounds to fixed value. Check for conflict.
					if limit < b.Lower-Tolerance || limit > b.Upper+Tolerance {
						return nil, 0, nil, errors.New("presolve: fixed variable out of bounds")
					}
					newP.Bounds[col].Lower = math.Max(b.Lower, limit)
					newP.Bounds[col].Upper = math.Min(b.Upper, limit)
				} else {
					// Inequality: a*x <= b
					if val > 0 {
						// x <= b/a. Update Upper Bound.
						newP.Bounds[col].Upper = math.Min(b.Upper, limit)
					} else {
						// x >= b/a (flip sign). Update Lower Bound.
						newP.Bounds[col].Lower = math.Max(b.Lower, limit)
					}
					// Check feasibility
					if newP.Bounds[col].Lower > newP.Bounds[col].Upper+Tolerance {
						return nil, 0, nil, errors.New("presolve: bounds infeasibility")
					}
				}
				// Singleton constraints are now fully encoded in bounds, remove the row.
				rowsToRemove[r] = true
			}
		}

		// 3. Compact rows if any were removed
		if len(rowsToRemove) > 0 {
			newM := 0
			rowMap := make([]int, m)
			newRhs := make([]float64, 0, m-len(rowsToRemove))

			// Build mapping and compact RHS
			for r := 0; r < m; r++ {
				if rowsToRemove[r] {
					rowMap[r] = -1
				} else {
					rowMap[r] = newM
					newRhs = append(newRhs, rhs[r])
					newM++
				}
			}

			filteredEntries := make([]Entry, 0, len(entries)-len(rowsToRemove))
			for _, e := range entries {
				if !rowsToRemove[e.Row] {
					// Critical Update: Map old row index to new compact index
					e.Row = rowMap[e.Row]
					filteredEntries = append(filteredEntries, e)
				}
			}
			return filteredEntries, newM, newRhs, nil
		}

		// No changes needed
		return entries, m, rhs, nil
	}

	var err error
	// Process Inequality Constraints
	// We pass a copy of B_ub because processConstraints might logically modify it (though now it returns a new slice)
	bUbCopy := make([]float64, len(p.B_ub))
	copy(bUbCopy, p.B_ub)
	newP.A_ub, newP.M_ub, newP.B_ub, err = processConstraints(p.A_ub, p.M_ub, false, bUbCopy)
	if err != nil {
		return p, err
	}

	// Process Equality Constraints
	bEqCopy := make([]float64, len(p.B_eq))
	copy(bEqCopy, p.B_eq)
	newP.A_eq, newP.M_eq, newP.B_eq, err = processConstraints(p.A_eq, p.M_eq, true, bEqCopy)
	if err != nil {
		return p, err
	}

	return newP, nil
}

// ============================================================================
// SPARSE MATRIX INFRASTRUCTURE (CSC)
// ============================================================================

// cscMatrix implements the Compressed Sparse Column format.
// This format is optimal for the Simplex method which frequently accesses columns.
type cscMatrix struct {
	values []float64 // Non-zero values
	rowIdx []int     // Row indices corresponding to values
	colPtr []int     // Column pointers (start index of each column)
	m, n   int       // Dimensions (Rows, Columns)
}

// DotCol calculates the dot product of a dense vector 'vec' with column 'c' of the sparse matrix.
// Complexity: O(NNZ of column c).
func (sm *cscMatrix) DotCol(c int, vec []float64) float64 {
	dot := 0.0
	for i := sm.colPtr[c]; i < sm.colPtr[c+1]; i++ {
		dot += vec[sm.rowIdx[i]] * sm.values[i]
	}
	return dot
}

// At returns the element at (r, c).
// Implementation uses Binary Search because row indices are sorted during construction.
func (sm *cscMatrix) At(r, c int) float64 {
	start := sm.colPtr[c]
	end := sm.colPtr[c+1]

	idx := sort.Search(end-start, func(i int) bool {
		return sm.rowIdx[start+i] >= r
	})

	if idx < end-start && sm.rowIdx[start+idx] == r {
		return sm.values[start+idx]
	}
	return 0
}

// ============================================================================
// PREPROCESSING & STANDARD FORM
// ============================================================================

// standardForm holds the LP problem in the form: min c'x s.t. Ax=b, x>=0.
type standardForm struct {
	c []float64
	A *cscMatrix
	b []float64
}

// equilibrate implements Geometric Mean Scaling.
// It iteratively scales rows and columns to make non-zero elements closer to 1.0.
// Returns rowScales and colScales for solution reconstruction.
func (sf *standardForm) equilibrate() ([]float64, []float64) {
	m, n := sf.A.m, sf.A.n
	rowScale := make([]float64, m)
	colScale := make([]float64, n)
	for i := range rowScale {
		rowScale[i] = 1.0
	}
	for i := range colScale {
		colScale[i] = 1.0
	}

	rowMin := make([]float64, m)
	rowMax := make([]float64, m)

	for k := 0; k < ScalingPasses; k++ {
		// 1. Calculate Row Statistics
		for i := range rowMin {
			rowMin[i] = math.Inf(1)
			rowMax[i] = 0.0
		}
		for j := 0; j < n; j++ {
			for ptr := sf.A.colPtr[j]; ptr < sf.A.colPtr[j+1]; ptr++ {
				r := sf.A.rowIdx[ptr]
				val := math.Abs(sf.A.values[ptr])
				if val > 1e-15 {
					if val < rowMin[r] {
						rowMin[r] = val
					}
					if val > rowMax[r] {
						rowMax[r] = val
					}
				}
			}
		}

		// 2. Apply Row Scaling
		for r := 0; r < m; r++ {
			if rowMax[r] > 1e-15 && rowMin[r] > 1e-15 && !math.IsInf(rowMin[r], 1) {
				delta := 1.0 / math.Sqrt(rowMin[r]*rowMax[r])
				sf.b[r] *= delta
				rowScale[r] *= delta
			}
		}
		// Update Matrix values in-place
		for j := 0; j < n; j++ {
			for ptr := sf.A.colPtr[j]; ptr < sf.A.colPtr[j+1]; ptr++ {
				r := sf.A.rowIdx[ptr]
				if rowMax[r] > 1e-15 && rowMin[r] > 1e-15 && !math.IsInf(rowMin[r], 1) {
					delta := 1.0 / math.Sqrt(rowMin[r]*rowMax[r])
					sf.A.values[ptr] *= delta
				}
			}
		}

		// 3. Calculate Column Statistics
		for j := 0; j < n; j++ {
			minVal, maxVal := math.Inf(1), 0.0
			for ptr := sf.A.colPtr[j]; ptr < sf.A.colPtr[j+1]; ptr++ {
				val := math.Abs(sf.A.values[ptr])
				if val > 1e-15 {
					if val < minVal {
						minVal = val
					}
					if val > maxVal {
						maxVal = val
					}
				}
			}

			// 4. Apply Column Scaling
			if maxVal > 1e-15 && minVal > 1e-15 && !math.IsInf(minVal, 1) {
				delta := 1.0 / math.Sqrt(minVal*maxVal)
				colScale[j] *= delta
				sf.c[j] *= delta
				for ptr := sf.A.colPtr[j]; ptr < sf.A.colPtr[j+1]; ptr++ {
					sf.A.values[ptr] *= delta
				}
			}
		}
	}
	return rowScale, colScale
}

// varMap tracks how original variables are transformed (shifted, split, or fixed).
type varMap struct {
	isFree  bool    // True if x is free (unbounded) -> x = x' - x''
	isFixed bool    // True if x is fixed -> column removed, constant propagated
	lower   float64 // Shift value or Fixed value
	idx1    int     // Index of primary variable (or x')
	idx2    int     // Index of secondary variable (x'') if isFree
}

// toStandardFormSparse converts the SparseProblem to Standard Form.
// It efficiently builds the sparse matrix using a triplet buffer.
func toStandardFormSparse(p SparseProblem) (*standardForm, []varMap, float64, error) {
	nOrig := len(p.C)
	nUpper := 0 // Count upper bound constraints
	for _, b := range p.Bounds {
		if !math.IsInf(b.Upper, 1) {
			nUpper++
		}
	}

	totalRows := p.M_ub + p.M_eq + nUpper
	mapping := make([]varMap, nOrig)
	colCount := 0

	// Handle Variable Bounds logic
	for i := 0; i < nOrig; i++ {
		b := p.Bounds[i]
		if math.Abs(b.Upper-b.Lower) < Tolerance {
			// Fixed Variable: Do not create a column. Treat as constant.
			mapping[i] = varMap{isFixed: true, lower: b.Lower}
		} else if math.IsInf(b.Lower, -1) {
			// Free variable: split into x' - x''
			mapping[i] = varMap{isFree: true, idx1: colCount, idx2: colCount + 1}
			colCount += 2
		} else {
			// Bounded below: x = x' + lower
			mapping[i] = varMap{lower: b.Lower, idx1: colCount}
			colCount++
		}
	}

	nSlacks := p.M_ub + nUpper
	totalCols := colCount + nSlacks
	cStd := make([]float64, totalCols)
	bStd := make([]float64, totalRows)
	offset := 0.0

	// Initialize bStd with RHS from problem (will be adjusted by shifts)
	copy(bStd[:p.M_ub], p.B_ub)
	// Upper bound constraints are handled in the loop below
	copy(bStd[p.M_ub+nUpper:], p.B_eq)

	// Helper for sparse matrix construction
	type triplet struct {
		r, c int
		v    float64
	}
	estNNZ := len(p.A_ub) + len(p.A_eq) + nUpper*2 + nSlacks
	triplets := make([]triplet, 0, estNNZ)

	addEntry := func(r, c int, v float64) {
		if math.Abs(v) > 1e-15 {
			triplets = append(triplets, triplet{r, c, v})
		}
	}

	// 1. Build Objective Function
	for i := 0; i < nOrig; i++ {
		coef, m := p.C[i], mapping[i]
		if m.isFixed {
			offset += coef * m.lower
		} else if m.isFree {
			cStd[m.idx1], cStd[m.idx2] = coef, -coef
		} else {
			cStd[m.idx1] = coef
			offset += coef * m.lower
		}
	}

	// 2. Process Inequality Constraints (A_ub * x <= b_ub)
	// Iterate through sparse entries of A_ub
	for _, e := range p.A_ub {
		if e.Row >= p.M_ub || e.Col >= nOrig {
			continue
		}
		m := mapping[e.Col]
		if m.isFixed {
			// Move constant term to RHS
			bStd[e.Row] -= e.Val * m.lower
		} else if m.isFree {
			addEntry(e.Row, m.idx1, e.Val)
			addEntry(e.Row, m.idx2, -e.Val)
		} else {
			addEntry(e.Row, m.idx1, e.Val)
			bStd[e.Row] -= e.Val * m.lower
		}
	}
	// Add Slack Variables for inequalities
	for r := 0; r < p.M_ub; r++ {
		addEntry(r, colCount+r, 1.0)
	}

	currRow := p.M_ub
	// 3. Process Upper Bound Constraints (x <= Upper)
	slackIdx := colCount + p.M_ub
	for i := 0; i < nOrig; i++ {
		b := p.Bounds[i]
		if !math.IsInf(b.Upper, 1) {
			// If fixed, we skip adding this constraint entirely as it's trivial (L=U)
			// or handled by checking conflicts in presolve.
			if mapping[i].isFixed {
				continue
			}
			rhs, m := b.Upper, mapping[i]
			if m.isFree {
				addEntry(currRow, m.idx1, 1.0)
				addEntry(currRow, m.idx2, -1.0)
			} else {
				addEntry(currRow, m.idx1, 1.0)
				rhs -= m.lower
			}
			addEntry(currRow, slackIdx, 1.0) // Slack
			bStd[currRow] = rhs
			slackIdx++
			currRow++
		}
	}

	// 4. Process Equality Constraints (A_eq * x == b_eq)
	// Iterate through sparse entries of A_eq
	eqStartRow := p.M_ub + nUpper
	for _, e := range p.A_eq {
		if e.Row >= p.M_eq || e.Col >= nOrig {
			continue
		}
		absRow := eqStartRow + e.Row
		m := mapping[e.Col]
		if m.isFixed {
			bStd[absRow] -= e.Val * m.lower
		} else if m.isFree {
			addEntry(absRow, m.idx1, e.Val)
			addEntry(absRow, m.idx2, -e.Val)
		} else {
			addEntry(absRow, m.idx1, e.Val)
			bStd[absRow] -= e.Val * m.lower
		}
	}

	// 5. Finalize CSC Matrix
	// Sort triplets by column, then row to ensure CSC invariant.
	sort.Slice(triplets, func(i, j int) bool {
		if triplets[i].c == triplets[j].c {
			return triplets[i].r < triplets[j].r
		}
		return triplets[i].c < triplets[j].c
	})

	nnz := len(triplets)
	sm := &cscMatrix{
		m: totalRows, n: totalCols,
		colPtr: make([]int, totalCols+1),
		values: make([]float64, nnz),
		rowIdx: make([]int, nnz),
	}

	currentCol := -1
	for idx, t := range triplets {
		for c := currentCol + 1; c <= t.c; c++ {
			sm.colPtr[c] = idx
		}
		currentCol = t.c
		sm.values[idx] = t.v
		sm.rowIdx[idx] = t.r
	}
	for c := currentCol + 1; c <= totalCols; c++ {
		sm.colPtr[c] = nnz
	}

	return &standardForm{cStd, sm, bStd}, mapping, offset, nil
}

// reconstructSolution maps standard form solution back to original variables.
func reconstructSolution(xStd []float64, mapping []varMap, nOrig int) []float64 {
	x := make([]float64, nOrig)
	for i, m := range mapping {
		if m.isFixed {
			x[i] = m.lower
		} else if m.isFree {
			v1, v2 := 0.0, 0.0
			if m.idx1 < len(xStd) {
				v1 = xStd[m.idx1]
			}
			if m.idx2 < len(xStd) {
				v2 = xStd[m.idx2]
			}
			x[i] = v1 - v2
		} else {
			v := 0.0
			if m.idx1 < len(xStd) {
				v = xStd[m.idx1]
			}
			x[i] = v + m.lower
		}
	}
	return x
}

// ============================================================================
// REVISED SIMPLEX ENGINE (OPTIMIZED)
// ============================================================================

type revisedSimplex struct {
	c     []float64
	A     *cscMatrix
	b     []float64
	m, n  int
	basis []int // Indices of columns currently in the basis

	// Linear Algebra State
	// Uses Generic LinearSolver interface to support SparseLU with PFI Update.
	solver sparselu.LinearSolver

	// Buffer for the Basis matrix in sparse format.
	// Used to construct the basis before factorization.
	basisMat *sparselu.CSCMatrix

	// Initial Non-Zeros in factorization (for dynamic refactoring heuristics)
	baseNNZ int

	// Optimization State
	isBasic         []bool    // Lookup table: isBasic[col] == true
	pricingScanHead int       // Cursor for Partial Pricing
	colWeights      []float64 // Weights for Devex Pricing (Steepest Edge)

	// Pre-allocated Dense Vectors (reused to avoid allocation in loops)
	vecPi, vecCb, vecD, vecX, vecTmp, vecAj *mat.VecDense
}

func newSimplex(c []float64, A *cscMatrix, b []float64) *revisedSimplex {
	// Initialize the appropriate solver backend based on configuration
	solver := sparselu.NewSparseLU()

	s := &revisedSimplex{
		c: c, A: A, b: b, m: A.m, n: A.n,
		solver: solver,
		// Pre-allocate basis matrix structure (using sparselu.CSCMatrix)
		basisMat:   sparselu.NewCSCMatrix(A.m, A.m, make([]int, 0), make([]int, 0), make([]float64, 0)),
		vecPi:      mat.NewVecDense(A.m, nil),
		vecCb:      mat.NewVecDense(A.m, nil),
		vecD:       mat.NewVecDense(A.m, nil),
		vecX:       mat.NewVecDense(A.m, nil),
		vecTmp:     mat.NewVecDense(A.m, nil),
		vecAj:      mat.NewVecDense(A.m, nil),
		isBasic:    make([]bool, A.n),
		colWeights: make([]float64, A.n),
	}
	s.computeInitialWeights()
	return s
}

// computeInitialWeights initializes weights for Devex pricing.
// Default weight is 1.0 + ||col||^2.
func (s *revisedSimplex) computeInitialWeights() {
	for j := 0; j < s.n; j++ {
		normSq := 0.0
		for ptr := s.A.colPtr[j]; ptr < s.A.colPtr[j+1]; ptr++ {
			val := s.A.values[ptr]
			normSq += val * val
		}
		if normSq < 1e-6 {
			normSq = 1e-6
		}
		s.colWeights[j] = 1.0 + normSq
	}
}

// refactorize performs a full LU decomposition of the current basis.
// It constructs the sparse basis matrix and delegates to the backend solver.
// It implicitly resets any accumulated updates.
func (s *revisedSimplex) refactorize() error {
	// 1. Reconstruct the Basis Matrix in Sparse CSC Format
	// Reuse slices to avoid allocation overhead
	s.basisMat.Values = s.basisMat.Values[:0]
	s.basisMat.RowIdx = s.basisMat.RowIdx[:0]
	s.basisMat.ColPtr = s.basisMat.ColPtr[:0]
	s.basisMat.M, s.basisMat.N = s.m, s.m

	// Add initial 0 to ColPtr
	s.basisMat.ColPtr = append(s.basisMat.ColPtr, 0)

	for i, colIdx := range s.basis {
		// --- Robustness Check: Track max value in column ---
		maxVal := 0.0

		if colIdx < s.n {
			// Copy column from the main constraint matrix A
			start := s.A.colPtr[colIdx]
			end := s.A.colPtr[colIdx+1]

			for k := start; k < end; k++ {
				val := s.A.values[k]
				s.basisMat.Values = append(s.basisMat.Values, val)
				s.basisMat.RowIdx = append(s.basisMat.RowIdx, s.A.rowIdx[k])
				if math.Abs(val) > maxVal {
					maxVal = math.Abs(val)
				}
			}
		} else {
			// Artificial variable (Slack/Logical)
			// Represents unit vector e_k where k = colIdx - n.
			row := colIdx - s.n
			if row >= 0 && row < s.m {
				s.basisMat.Values = append(s.basisMat.Values, 1.0)
				s.basisMat.RowIdx = append(s.basisMat.RowIdx, row)
				maxVal = 1.0
			}
		}

		// --- Pre-emptive Singularity Detection ---
		// If a column is empty or effectively zero, report it immediately as singular.
		// This allows the repair mechanism to swap it out without calling the expensive LU solver.
		if maxVal < 1e-15 {
			return &sparselu.SingularityError{ColIndex: i}
		}

		s.basisMat.ColPtr = append(s.basisMat.ColPtr, len(s.basisMat.Values))
	}

	// 2. Perform Factorization
	if err := s.solver.Factorize(s.basisMat); err != nil {
		// Identify if it's a singularity issue to allow specific handling
		var singErr *sparselu.SingularityError
		if errors.As(err, &singErr) {
			return singErr // Return typed error for higher-level handling
		}
		return err
	}

	// Record baseline sparsity statistics
	s.baseNNZ = s.solver.NNZ()
	if s.baseNNZ == 0 {
		s.baseNNZ = 1
	}

	return nil
}

// solvePrimal computes x = B^-1 * v using the solver backend.
func (s *revisedSimplex) solvePrimal(v *mat.VecDense, target *mat.VecDense) error {
	// Map Gonum vectors to raw slices (zero-copy)
	in := v.RawVector().Data
	out := target.RawVector().Data

	// Delegate to solver which handles L, U and Updates
	return s.solver.Solve(out, in)
}

// solveDual computes pi = B^-T * c using the solver backend.
func (s *revisedSimplex) solveDual(c *mat.VecDense, target *mat.VecDense) error {
	in := c.RawVector().Data
	out := target.RawVector().Data

	// Delegate to solver which handles L, U and Updates (transposed)
	return s.solver.SolveTransposed(out, in)
}

// repairSingularBasis handles the case where the basis matrix is singular at a specific column.
// It replaces the problematic column with a logical (artificial) variable corresponding
// to the row index, effectively inserting a unit vector to guarantee independence.
func (s *revisedSimplex) repairSingularBasis(basisIndex int) {
	oldVar := s.basis[basisIndex]

	// 1. Mark the old variable as non-basic (if it's a structural variable)
	if oldVar < s.n {
		s.isBasic[oldVar] = false
	}

	// 2. Determine the replacement artificial variable.
	// Convention: Artificials start at s.n.
	// The artificial variable for basis position 'k' corresponds to the unit vector e_k.
	newVar := s.n + basisIndex

	isDuplicate := false
	for _, bVar := range s.basis {
		if bVar == newVar {
			isDuplicate = true
			break
		}
	}

	if isDuplicate {
		// Heuristic: Find the first artificial variable NOT in the basis.
		for r := 0; r < s.m; r++ {
			candidate := s.n + r
			inBasis := false
			for _, bVar := range s.basis {
				if bVar == candidate {
					inBasis = true
					break
				}
			}
			if !inBasis {
				newVar = candidate
				break
			}
		}
	}

	// 3. Update Basis
	s.basis[basisIndex] = newVar
}

// attemptRefactorWithRepair tries to refactor the basis matrix.
// If the basis is singular (and we are using the SparseLU solver), it identifies
// the singular column, replaces it with an artificial variable, and retries.
func (s *revisedSimplex) attemptRefactorWithRepair() error {
	// We allow up to 'm' repairs, though typically 1 or 2 suffice.
	for attempt := 0; attempt <= s.m; attempt++ {
		err := s.refactorize()
		if err == nil {
			return nil // Success
		}

		// Check if the error is a specific SingularityError from SparseLU.
		var singErr *sparselu.SingularityError
		if errors.As(err, &singErr) {
			// REPAIR STRATEGY: Swap the singular column with an artificial variable.
			s.repairSingularBasis(singErr.ColIndex)
			// Retry refactorize with the new basis
			continue
		}

		// If it's not a SingularityError (e.g. generic error from GonumAdapter),
		// we cannot repair it automatically.
		return err
	}

	return errors.New("failed to repair singular basis after multiple attempts")
}

// generateCrashBasis constructs a heuristic initial basis.
// It prioritizes structural columns that are sparse and have large coefficients
// to create a near-triangular basis, filling gaps with slacks.
// IMPORTANT: This heuristic is strictly valid for cases where b >= 0,
// and it only selects pivots with positive coefficients to ensure primal feasibility.
func (s *revisedSimplex) generateCrashBasis() []int {
	basis := make([]int, s.m)
	rowCovered := make([]bool, s.m)

	// Initialize with -1
	for i := 0; i < s.m; i++ {
		basis[i] = -1
	}

	// 1. Analyze Structural Columns (0 to n-m)
	// We prioritize columns with fewer non-zeros (Singletons > Doubletons > ...)
	// This encourages a triangular basis matrix which is easier to factorize.
	type colInfo struct {
		id    int
		count int
	}
	structuralCols := s.n - s.m // Assuming last m are slacks in Standard Form (or mapped artificials)
	// Safety check if s.n < s.m (should not happen in proper Standard Form)
	if structuralCols < 0 {
		structuralCols = 0
	}

	cols := make([]colInfo, 0, structuralCols)
	for j := 0; j < structuralCols; j++ {
		cnt := s.A.colPtr[j+1] - s.A.colPtr[j]
		if cnt > 0 {
			cols = append(cols, colInfo{id: j, count: cnt})
		}
	}

	// Stable sort by sparsity (ascending NNZ)
	sort.Slice(cols, func(i, j int) bool {
		return cols[i].count < cols[j].count
	})

	// 2. Greedy Selection
	// Iterate through columns and assign them to a row if they are a good pivot.
	for _, c := range cols {
		bestRow := -1
		maxVal := 0.0

		// Find the row with the largest coefficient for this column.
		for ptr := s.A.colPtr[c.id]; ptr < s.A.colPtr[c.id+1]; ptr++ {
			r := s.A.rowIdx[ptr]
			if !rowCovered[r] {
				v := s.A.values[ptr] // Keep sign info

				// Critical Check: Only pick POSITIVE values.
				// Since we invoke this when b >= 0, choosing a positive Pivot A_ij
				// ensures x_j = b_i / A_ij >= 0 (Primal Feasibility).
				// Choosing a negative pivot would create an infeasible start.
				if v > 1e-3 && v > maxVal {
					maxVal = v
					bestRow = r
				}
			}
		}

		if bestRow != -1 {
			basis[bestRow] = c.id
			rowCovered[bestRow] = true
		}
	}

	// 3. Fill gaps with Slack/Artificial variables
	// We assume logical variables start at (s.n - s.m) for the solver context.
	slackStart := s.n - s.m
	for r := 0; r < s.m; r++ {
		if basis[r] == -1 {
			// Use the slack/artificial variable corresponding to this row
			basis[r] = slackStart + r
		}
	}

	return basis
}

// optimize executes the simplex iterations (Phase II).
func (s *revisedSimplex) optimize(initialBasis []int) ([]float64, float64, SolverStatus, error) {
	// Maximum iterations safety break. Initialized based on problem size.
	// This will double if convergence fails or errors occur.
	currentMaxIter := s.m*10 + 1000

	// Helper to update isBasic lookup table
	updateIsBasic := func() {
		for i := range s.isBasic {
			s.isBasic[i] = false
		}
		for _, bIdx := range s.basis {
			if bIdx < s.n {
				s.isBasic[bIdx] = true
			}
		}
	}

	rhsVec := mat.NewVecDense(s.m, s.b)
	perm := make([]int, s.n)
	for i := 0; i < s.n; i++ {
		perm[i] = i
	}

	var lastErr error

	// Retry loop for robustness against timeouts (max iterations) or numerical errors.
	// Attempts up to 10 times, doubling the max iterations each time.
	for attempt := 0; attempt < 10; attempt++ {
		// Reset state for this attempt
		s.basis = make([]int, len(initialBasis))
		copy(s.basis, initialBasis)
		updateIsBasic()

		// --- Initial Refactor with Fallback Logic ---
		// Try to factorize the heuristic Crash Basis.
		if err := s.attemptRefactorWithRepair(); err != nil {
			// Optimization: If the Crash Basis is irreparably singular (e.g., structural rank deficiency),
			// discard it and fallback to a Full Slack Basis (Identity Matrix).
			// Since standard form ensures b >= 0, a slack basis (x = b) is feasible.
			s.basis = s.generateSlackBasis()
			updateIsBasic()

			// Retry with the safe basis
			if errFallback := s.attemptRefactorWithRepair(); errFallback != nil {
				return nil, 0, StatusInfeasible, fmt.Errorf("fallback basis singular: %v", errFallback)
			}
		}
		s.computeInitialWeights()

		// Initialize pricing random seed based on currentMaxIter to ensure different paths on retries.
		var rng = rand.New(rand.NewSource(int64(currentMaxIter)))

		// -------------------------------------
		// Core Simplex Loop
		// -------------------------------------
		converged := false
		for iter := 0; iter < currentMaxIter; iter++ {
			// --- Dynamic Refactoring Logic ---
			shouldRefactor := false

			// 1. Fixed interval check
			if iter > 0 && iter%RefactorInterval == 0 {
				shouldRefactor = true
			}
			// 2. Heuristic check: If fill-in is too high
			if !shouldRefactor && iter > 10 {
				currentNNZ := s.solver.NNZ()
				if float64(currentNNZ) > float64(s.baseNNZ)*DynamicRefactorThreshold {
					shouldRefactor = true
				}
			}

			if shouldRefactor {
				if err := s.attemptRefactorWithRepair(); err != nil {
					lastErr = fmt.Errorf("refactor failed at iter %d: %v", iter, err)
					break // Break inner loop to retry outer loop
				}
				s.computeInitialWeights() // Reset Devex weights
			}

			// Step 1: Solve for Primal Solution (x = B^-1 * b)
			if err := s.solvePrimal(rhsVec, s.vecX); err != nil {
				// If numerical instability occurs, try immediate refactor
				if errRef := s.attemptRefactorWithRepair(); errRef != nil {
					lastErr = errRef
					break // Break inner loop to retry
				}
				s.computeInitialWeights()
				if err = s.solvePrimal(rhsVec, s.vecX); err != nil {
					lastErr = fmt.Errorf("singular basis: %v", err)
					break // Break inner loop to retry
				}
			}

			// Step 2: Solve for Dual Solution (pi = c_B * B^-1)
			for i, colIdx := range s.basis {
				cost := 0.0
				if colIdx < len(s.c) {
					cost = s.c[colIdx]
				}
				s.vecCb.SetVec(i, cost)
			}
			if err := s.solveDual(s.vecCb, s.vecPi); err != nil {
				lastErr = fmt.Errorf("singular dual: %v", err)
				break // Break inner loop to retry
			}

			// Step 3: Pricing (Select Entering Variable)
			// Uses Partial Pricing with Randomized Permutation + Devex Steepest Edge
			piData := s.vecPi.RawVector().Data
			enteringCol := -1
			bestScore := -1.0

			scannedCount := 0    // Total columns visited (basic + non-basic)
			candidateChecks := 0 // Actual RC calculations performed (non-basic only)
			foundCandidateInBlock := false

			rng.Shuffle(s.n, func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })
			totalChecks := s.n - s.m // Total non-basic columns
			// Scan through the randomized permutation
			for scannedCount < s.n {
				// Retrieve the actual column index from the permutation
				currIdx := perm[scannedCount]

				if !s.isBasic[currIdx] {
					candidateChecks++ // Only count non-basic columns towards the block limit

					// Reduced Cost: rc_j = c_j - pi^T * A_j
					rc := s.c[currIdx] - s.A.DotCol(currIdx, piData)

					if rc < -Tolerance {
						weight := s.colWeights[currIdx]
						score := (rc * rc) / weight // Steepest Edge score

						if score > bestScore {
							bestScore = score
							enteringCol = currIdx
							foundCandidateInBlock = true
						}
					}
				}

				// Advance permutation cursor
				scannedCount++ // Always increment to ensure loop termination

				// Break early if we checked enough non-basic columns AND found a candidate.
				if PartialPricingBlock > 0 && candidateChecks >= PartialPricingBlock && candidateChecks >= totalChecks/2 && foundCandidateInBlock {
					break
				}
			}

			if enteringCol == -1 {
				// No negative reduced costs found -> Optimal Solution
				fullX := make([]float64, s.n)
				xBasis := s.vecX.RawVector().Data
				for i, colIdx := range s.basis {
					if colIdx < s.n {
						fullX[colIdx] = math.Max(0, xBasis[i])
					}
				}
				return fullX, mat.Dot(s.vecCb, s.vecX), StatusOptimal, nil
			}

			// Step 4: Compute Direction (d = B^-1 * A_entering)
			for k := 0; k < s.m; k++ {
				s.vecAj.SetVec(k, 0)
			}
			// Construct entering column vector A_j
			for ptr := s.A.colPtr[enteringCol]; ptr < s.A.colPtr[enteringCol+1]; ptr++ {
				s.vecAj.SetVec(s.A.rowIdx[ptr], s.A.values[ptr])
			}
			_ = s.solvePrimal(s.vecAj, s.vecD)

			// Step 5: Ratio Test (Select Leaving Variable)
			// Uses Harris Two-Pass method for numerical robustness
			dData := s.vecD.RawVector().Data
			xData := s.vecX.RawVector().Data
			leavingIdx := -1
			minTheta := math.Inf(1)

			// Pass 1: Find numerical limit for theta
			for i := 0; i < s.m; i++ {
				if dData[i] > Tolerance {
					theta := (xData[i] + HarrisTolerance) / dData[i]
					if theta < minTheta {
						minTheta = theta
					}
				}
			}

			if math.IsInf(minTheta, 1) {
				return nil, 0, StatusUnbounded, nil
			}

			// Pass 2: Select pivot with largest denominator (d) within tolerance
			maxPivot := 0.0
			for i := 0; i < s.m; i++ {
				if dData[i] > Tolerance {
					theta := (xData[i] + HarrisTolerance) / dData[i]
					if theta <= minTheta {
						if dData[i] > maxPivot {
							maxPivot = dData[i]
							leavingIdx = i
						}
					}
				}
			}

			if leavingIdx == -1 {
				return nil, 0, StatusUnbounded, nil
			}

			// Step 6: Update State (Basis & Weights)
			oldCol := s.basis[leavingIdx]
			if oldCol < s.n {
				s.isBasic[oldCol] = false
			}
			s.basis[leavingIdx] = enteringCol
			s.isBasic[enteringCol] = true

			// Devex: Exact weight update for the leaving variable position.
			if oldCol < s.n {
				// Compute B^-T * e_p (where p = leavingIdx)
				for k := 0; k < s.m; k++ {
					if k == leavingIdx {
						s.vecAj.SetVec(k, 1.0)
					} else {
						s.vecAj.SetVec(k, 0.0)
					}
				}
				if err := s.solveDual(s.vecAj, s.vecPi); err == nil {
					piTmp := s.vecPi.RawVector().Data
					sumSq := 0.0
					for _, val := range piTmp {
						sumSq += val * val
					}
					if sumSq > 1e-6 {
						s.colWeights[oldCol] = sumSq
					}
				}
			}

			// Apply Basis Update.
			// We pass the already computed d = B^-1 * A_entering to the solver.
			// The solver uses this to append a new Eta vector to the basis inverse.
			// If numerical error is too high (small pivot), we refactor immediately.
			if err := s.solver.Update(leavingIdx, dData); err != nil {
				if err := s.attemptRefactorWithRepair(); err != nil {
					lastErr = err
					break // Break inner loop to retry
				}
				s.computeInitialWeights()
			}
		}

		if converged {
			break
		}
		// If loop finished or broke due to error, double max iterations and retry
		currentMaxIter = currentMaxIter * 3 / 2
	}

	return nil, 0, StatusDidNotConverge, lastErr
}

// phaseOne constructs and solves an auxiliary problem to find an initial feasible basis.
func (s *revisedSimplex) phaseOne() ([]int, SolverStatus) {
	nAux := s.n + s.m
	bAux := make([]float64, s.m)
	rowFlips := make([]float64, s.m)
	type pair struct {
		r int
		v float64
	}
	tempCols := make([][]pair, nAux)

	// 1. Force RHS >= 0 by flipping rows, and add Artificial Variables
	for r := 0; r < s.m; r++ {
		rowFlips[r] = 1.0
		if s.b[r] < 0 {
			rowFlips[r] = -1.0
		}
		bAux[r] = s.b[r] * rowFlips[r]
		// Add artificial variable (Identity column)
		tempCols[s.n+r] = append(tempCols[s.n+r], pair{r, 1.0})
	}

	// 2. Adjust original matrix A coefficients
	for j := 0; j < s.n; j++ {
		for ptr := s.A.colPtr[j]; ptr < s.A.colPtr[j+1]; ptr++ {
			r, v := s.A.rowIdx[ptr], s.A.values[ptr]
			tempCols[j] = append(tempCols[j], pair{r, v * rowFlips[r]})
		}
	}

	// 3. Build Auxiliary Sparse Matrix
	cscAux := &cscMatrix{m: s.m, n: nAux, colPtr: make([]int, nAux+1)}
	for j := 0; j < nAux; j++ {
		cscAux.colPtr[j] = len(cscAux.values)
		for _, e := range tempCols[j] {
			cscAux.values = append(cscAux.values, e.v)
			cscAux.rowIdx = append(cscAux.rowIdx, e.r)
		}
	}
	cscAux.colPtr[nAux] = len(cscAux.values)

	// 4. Objective: Minimize Sum of Artificial Variables
	cAux := make([]float64, nAux)
	for i := 0; i < s.m; i++ {
		cAux[s.n+i] = 1.0
	}

	auxSolver := newSimplex(cAux, cscAux, bAux)

	// Start with full artificial basis (Identity Matrix).
	// This is guaranteed to be feasible (x = bAux >= 0) for Phase I.
	// We cannot use Crash Basis here because it might generate an infeasible start.
	initialBasis := make([]int, s.m)
	for i := 0; i < s.m; i++ {
		initialBasis[i] = s.n + i
	}

	_, obj, status, _ := auxSolver.optimize(initialBasis)

	if status != StatusOptimal || obj > 1e-5 {
		return nil, StatusInfeasible
	}

	// 5. Cleanup: Remove Artificial Variables from Basis
	// If artificial vars remain with value 0, pivot them out to get a basis of original vars.
	basis := auxSolver.basis
	rowsToFix := make(map[int]bool)
	hasArtificial := false
	for i, bIdx := range basis {
		if bIdx >= s.n {
			rowsToFix[i] = true
			hasArtificial = true
		}
	}

	if !hasArtificial {
		return basis, StatusOptimal
	}

	// Identify available original columns to pivot in
	auxIsBasic := make([]bool, s.n)
	for _, bIdx := range basis {
		if bIdx < s.n {
			auxIsBasic[bIdx] = true
		}
	}

	vecAj := mat.NewVecDense(s.m, nil)
	vecD := mat.NewVecDense(s.m, nil)

	for j := 0; j < s.n; j++ {
		if auxIsBasic[j] {
			continue
		}
		// Compute d = B^-1 * A_j
		for k := 0; k < s.m; k++ {
			vecAj.SetVec(k, 0)
		}
		for ptr := cscAux.colPtr[j]; ptr < cscAux.colPtr[j+1]; ptr++ {
			vecAj.SetVec(cscAux.rowIdx[ptr], cscAux.values[ptr])
		}
		if err := auxSolver.solvePrimal(vecAj, vecD); err != nil {
			continue
		}

		dData := vecD.RawVector().Data
		// Check if we can pivot at any row that needs fixing
		for row := range rowsToFix {
			if math.Abs(dData[row]) > 1e-3 {
				basis[row] = j
				auxIsBasic[j] = true
				delete(rowsToFix, row)
				goto NextColumn
			}
		}
	NextColumn:
		if len(rowsToFix) == 0 {
			break
		}
	}

	return basis, StatusOptimal
}

// generateSlackBasis creates a fail-safe basis consisting entirely of logical variables.
// This corresponds to the Identity matrix, which is guaranteed to be non-singular.
func (s *revisedSimplex) generateSlackBasis() []int {
	basis := make([]int, s.m)
	// Logical variables start at s.n (columns 0 to n-1 are structural)
	// We assume variables s.n ... s.n + s.m - 1 are the slacks/artificials for rows 0 ... m-1
	for i := 0; i < s.m; i++ {
		basis[i] = s.n + i
	}
	return basis
}
