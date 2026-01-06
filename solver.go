// Package main provides a robust and high-performance Linear Programming (LP) solver.
//
// It implements the Revised Simplex Method combined with advanced numerical techniques
// commonly found in commercial solvers, including:
//  1. Sparse Matrix Storage: Compressed Sparse Column (CSC) format for memory efficiency.
//  2. Product Form of the Inverse (PFI): O(NNZ) basis updates using Eta vectors.
//  3. Robustness: Geometric Mean Scaling to reduce condition number and Harris Two-Pass Ratio Test to handle degeneracy.
//  4. Efficiency: Partial Pricing and Steepest Edge Approximation (Devex) for faster convergence.
//  5. Memory Management: Custom arena allocator for Eta vectors to minimize GC pressure.
package golp

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"gonum.org/v1/gonum/mat"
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
	PartialPricingBlock = 256
)

// ============================================================================
// PUBLIC DATA STRUCTURES
// ============================================================================

// Bounds represents the domain [Lower, Upper] for a variable.
// Use math.Inf(-1) for negative infinity and math.Inf(1) for positive infinity.
type Bounds struct {
	Lower, Upper float64
}

// Problem defines a Linear Programming problem in the general form.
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
type Problem struct {
	C      []float64 // Coefficients of the objective function (size n)
	A_ub   []float64 // Inequality constraint matrix (flattened row-major)
	M_ub   int       // Number of inequality constraints (rows in A_ub)
	B_ub   []float64 // RHS for inequality constraints
	A_eq   []float64 // Equality constraint matrix (flattened row-major)
	M_eq   int       // Number of equality constraints (rows in A_eq)
	B_eq   []float64 // RHS for equality constraints
	Bounds []Bounds  // Variable bounds (size n). If nil, defaults to [0, +Inf)
}

// NewProblem constructs a Problem instance with sanity checks and default bounds.
// If bounds are not provided for a variable, they default to [0, +Inf).
func NewProblem(c []float64, aUb []float64, bUb []float64, aEq []float64, bEq []float64, bounds []Bounds) Problem {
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

	return Problem{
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

// Solve is the main entry point. It converts the problem to standard form,
// solves it using the Revised Simplex Method, and reconstructs the solution.
func Solve(p Problem) (*Solution, error) {
	// 1. Preprocessing: Convert to Standard Form (Minimize c'x s.t. Ax=b, x>=0)
	// This handles inequality constraints (slacks) and bounded variables (shifts/splits).
	std, mapping, offset, err := toStandardFormSparse(p)
	if err != nil {
		return nil, fmt.Errorf("standardization failed: %w", err)
	}

	// 2. Scaling: Apply Geometric Mean Scaling to improve numerical condition.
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

	solver := newSimplex(std.c, std.A, std.b)
	var basis []int

	// 3. Phase I: Find an initial feasible basis.
	// If the origin (slack variables) is not feasible (negative RHS), we solve an auxiliary problem.
	needsPhaseOne := p.M_eq > 0
	for _, val := range std.b {
		if val < -Tolerance {
			needsPhaseOne = true
			break
		}
	}

	if needsPhaseOne {
		var phaseOneStatus SolverStatus
		basis, phaseOneStatus = solver.phaseOne()
		if phaseOneStatus != StatusOptimal {
			// If Phase I cannot drive artificial variables to zero, the problem is infeasible.
			return &Solution{StatusCode: phaseOneStatus}, nil
		}
	} else {
		// Default basis: Use the slack variables (last m columns).
		basis = make([]int, solver.m)
		for i := 0; i < solver.m; i++ {
			basis[i] = solver.n - solver.m + i
		}
	}

	// 4. Phase II: Core Optimization using Revised Simplex.
	xStd, val, status, err := solver.optimize(basis)
	if err != nil {
		return &Solution{StatusCode: StatusDidNotConverge}, err
	}
	if status != StatusOptimal {
		return &Solution{StatusCode: status}, nil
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

// varMap tracks how original variables are transformed (shifted or split).
type varMap struct {
	isFree bool    // True if x is free (unbounded) -> x = x' - x''
	lower  float64 // Shift value: x = x' + lower
	idx1   int     // Index of primary variable (or x')
	idx2   int     // Index of secondary variable (x'') if isFree
}

// toStandardFormSparse converts the general Problem to Standard Form.
// It efficiently builds the sparse matrix using a triplet buffer.
func toStandardFormSparse(p Problem) (*standardForm, []varMap, float64, error) {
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
		if math.IsInf(b.Lower, -1) {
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

	// Helper for sparse matrix construction
	type triplet struct {
		r, c int
		v    float64
	}
	estNNZ := (p.M_ub + p.M_eq) * 4
	if estNNZ < 1024 {
		estNNZ = 1024
	}
	triplets := make([]triplet, 0, estNNZ)

	addEntry := func(r, c int, v float64) {
		if math.Abs(v) > 1e-15 {
			triplets = append(triplets, triplet{r, c, v})
		}
	}

	// 1. Build Objective Function
	for i := 0; i < nOrig; i++ {
		coef, m := p.C[i], mapping[i]
		if m.isFree {
			cStd[m.idx1], cStd[m.idx2] = coef, -coef
		} else {
			cStd[m.idx1] = coef
			offset += coef * m.lower
		}
	}

	currRow := 0
	// 2. Process Inequality Constraints (A_ub * x <= b_ub)
	for r := 0; r < p.M_ub; r++ {
		rhs := p.B_ub[r]
		for c := 0; c < nOrig; c++ {
			val, m := p.A_ub[r*nOrig+c], mapping[c]
			if m.isFree {
				addEntry(currRow, m.idx1, val)
				addEntry(currRow, m.idx2, -val)
			} else {
				addEntry(currRow, m.idx1, val)
				rhs -= val * m.lower
			}
		}
		addEntry(currRow, colCount+r, 1.0) // Add Slack Variable
		bStd[currRow] = rhs
		currRow++
	}

	// 3. Process Upper Bound Constraints (x <= Upper)
	slackIdx := colCount + p.M_ub
	for i := 0; i < nOrig; i++ {
		b := p.Bounds[i]
		if !math.IsInf(b.Upper, 1) {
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
	for r := 0; r < p.M_eq; r++ {
		rhs := p.B_eq[r]
		for c := 0; c < nOrig; c++ {
			val, m := p.A_eq[r*nOrig+c], mapping[c]
			if m.isFree {
				addEntry(currRow, m.idx1, val)
				addEntry(currRow, m.idx2, -val)
			} else {
				addEntry(currRow, m.idx1, val)
				rhs -= val * m.lower
			}
		}
		bStd[currRow] = rhs
		currRow++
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
		if m.isFree {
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

// etaVector represents an elementary matrix update (E).
// B_new^-1 = E * B_old^-1
// Using slice views into the main solver arena reduces GC activity.
type etaVector struct {
	leavingIdx int       // Pivot row index
	pivot      float64   // Pivot element value
	idxs       []int     // Indices of non-zeros in the update vector
	vals       []float64 // Values of non-zeros
}

type revisedSimplex struct {
	c     []float64
	A     *cscMatrix
	b     []float64
	m, n  int
	basis []int // Indices of columns currently in the basis

	// Linear Algebra State
	lu       *mat.LU     // Dense LU factorization of the Basis matrix
	etaChain []etaVector // Chain of sparse updates (Product Form of Inverse)
	matB     *mat.Dense  // Buffer for the dense Basis matrix

	// Memory Arena for Eta Vectors
	etaIdxBuffer []int
	etaValBuffer []float64

	// Optimization State
	isBasic         []bool    // Lookup table: isBasic[col] == true
	pricingScanHead int       // Cursor for Partial Pricing
	colWeights      []float64 // Weights for Devex Pricing (Steepest Edge)

	// Pre-allocated Dense Vectors (reused to avoid allocation in loops)
	vecPi, vecCb, vecD, vecX, vecTmp, vecAj *mat.VecDense
}

func newSimplex(c []float64, A *cscMatrix, b []float64) *revisedSimplex {
	estNNZ := int(float64(A.m) * 0.1 * RefactorInterval)
	if estNNZ < 1024 {
		estNNZ = 1024
	}

	s := &revisedSimplex{
		c: c, A: A, b: b, m: A.m, n: A.n,
		lu:           new(mat.LU),
		matB:         mat.NewDense(A.m, A.m, nil),
		vecPi:        mat.NewVecDense(A.m, nil),
		vecCb:        mat.NewVecDense(A.m, nil),
		vecD:         mat.NewVecDense(A.m, nil),
		vecX:         mat.NewVecDense(A.m, nil),
		vecTmp:       mat.NewVecDense(A.m, nil),
		vecAj:        mat.NewVecDense(A.m, nil),
		etaChain:     make([]etaVector, 0, RefactorInterval),
		etaIdxBuffer: make([]int, 0, estNNZ),
		etaValBuffer: make([]float64, 0, estNNZ),
		isBasic:      make([]bool, A.n),
		colWeights:   make([]float64, A.n),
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
// It resets the Eta chain, cleaning up accumulated errors.
func (s *revisedSimplex) refactorize() {
	s.matB.Zero()
	for j, colIdx := range s.basis {
		if colIdx < s.n {
			// Copy column from sparse Matrix A
			for ptr := s.A.colPtr[colIdx]; ptr < s.A.colPtr[colIdx+1]; ptr++ {
				s.matB.Set(s.A.rowIdx[ptr], j, s.A.values[ptr])
			}
		} else {
			// Artificial variable handling (from Phase I).
			// Represents unit vector e_k.
			row := colIdx - s.n
			if row >= 0 && row < s.m {
				s.matB.Set(row, j, 1.0)
			}
		}
	}
	s.lu.Reset()
	s.lu.Factorize(s.matB)

	// Clear sparse updates
	s.etaChain = s.etaChain[:0]
	s.etaIdxBuffer = s.etaIdxBuffer[:0]
	s.etaValBuffer = s.etaValBuffer[:0]
}

// solvePrimal computes x = B^-1 * v using the Eta chain and LU factorization.
// Formula: x = E_k * ... * E_1 * (LU^-1 * v)
func (s *revisedSimplex) solvePrimal(v *mat.VecDense, target *mat.VecDense) error {
	// 1. Solve with base LU
	if err := s.lu.SolveVecTo(target, false, v); err != nil {
		return err
	}
	data := target.RawVector().Data

	// 2. Apply Eta updates (Sparse Forward Solve)
	for _, eta := range s.etaChain {
		pivotVal := eta.pivot
		if math.Abs(pivotVal) < 1e-20 {
			return errors.New("singular pivot in eta")
		}
		leavingVal := data[eta.leavingIdx]
		mult := leavingVal / pivotVal
		data[eta.leavingIdx] = mult
		for k, idx := range eta.idxs {
			data[idx] -= eta.vals[k] * mult
		}
	}
	return nil
}

// solveDual computes pi = B^-T * c using reverse Eta chain.
// Formula: pi = LU^-T * (E_1^T * ... * E_k^T * c)
func (s *revisedSimplex) solveDual(c *mat.VecDense, target *mat.VecDense) error {
	data := s.vecTmp.RawVector().Data
	copy(data, c.RawVector().Data)

	// 1. Apply Eta updates in reverse order (Sparse Backward Solve)
	for i := len(s.etaChain) - 1; i >= 0; i-- {
		eta := s.etaChain[i]
		pivotVal := eta.pivot
		if math.Abs(pivotVal) < 1e-20 {
			return errors.New("singular pivot in eta")
		}
		sum := 0.0
		for k, idx := range eta.idxs {
			sum += eta.vals[k] * data[idx]
		}
		data[eta.leavingIdx] = (data[eta.leavingIdx] - sum) / pivotVal
	}

	// 2. Solve with base LU transposed
	return s.lu.SolveVecTo(target, true, s.vecTmp)
}

// optimize executes the simplex iterations (Phase II).
func (s *revisedSimplex) optimize(initialBasis []int) ([]float64, float64, SolverStatus, error) {
	s.basis = make([]int, len(initialBasis))
	copy(s.basis, initialBasis)

	// Initialize basic lookup
	for i := range s.isBasic {
		s.isBasic[i] = false
	}
	for _, bIdx := range s.basis {
		if bIdx < s.n {
			s.isBasic[bIdx] = true
		}
	}

	s.refactorize()
	s.computeInitialWeights()

	rhsVec := mat.NewVecDense(s.m, s.b)
	s.pricingScanHead = 0

	// Maximum iterations safety break
	maxIter := s.m*100 + 10000

	for iter := 0; iter < maxIter; iter++ {
		// Maintenance: Refactor basis periodically
		if iter > 0 && iter%RefactorInterval == 0 {
			s.refactorize()
			s.computeInitialWeights() // Reset Devex weights to strictly valid values
		}

		// Step 1: Solve for Primal Solution (x = B^-1 * b)
		if err := s.solvePrimal(rhsVec, s.vecX); err != nil {
			// If numerical instability occurs, try immediate refactor
			s.refactorize()
			s.computeInitialWeights()
			if err = s.solvePrimal(rhsVec, s.vecX); err != nil {
				return nil, 0, StatusInfeasible, fmt.Errorf("singular basis: %v", err)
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
			return nil, 0, StatusInfeasible, fmt.Errorf("singular dual: %v", err)
		}

		// Step 3: Pricing (Select Entering Variable)
		// Uses Partial Pricing + Devex Steepest Edge Approximation
		piData := s.vecPi.RawVector().Data
		enteringCol := -1
		bestScore := -1.0

		scannedCount := 0
		foundCandidateInBlock := false
		currIdx := s.pricingScanHead

		for scannedCount < s.n {
			if currIdx >= s.n {
				currIdx = 0
			}

			if !s.isBasic[currIdx] {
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

			currIdx++
			scannedCount++

			// Break early if we found a candidate in this block (Partial Pricing)
			if scannedCount%PartialPricingBlock == 0 && foundCandidateInBlock {
				break
			}
		}
		s.pricingScanHead = currIdx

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

		// Push Update to Eta Chain (PFI)
		pivot := dData[leavingIdx]
		startPos := len(s.etaIdxBuffer)

		for i, val := range dData {
			if i == leavingIdx {
				continue
			}
			if math.Abs(val) > SparsityEpsilon {
				s.etaIdxBuffer = append(s.etaIdxBuffer, i)
				s.etaValBuffer = append(s.etaValBuffer, val)
			}
		}

		s.etaChain = append(s.etaChain, etaVector{
			leavingIdx: leavingIdx,
			pivot:      pivot,
			idxs:       s.etaIdxBuffer[startPos:],
			vals:       s.etaValBuffer[startPos:],
		})
	}

	return nil, 0, StatusDidNotConverge, nil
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
	initialBasis := make([]int, s.m)
	for i := 0; i < s.m; i++ {
		initialBasis[i] = s.n + i // Artificial variables are initial basis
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

	// Note: Any remaining artificial variables correspond to redundant constraints.
	// We leave them in; the main solver handles them as e_k vectors.

	return basis, StatusOptimal
}
