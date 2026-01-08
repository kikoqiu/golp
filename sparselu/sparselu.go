package sparselu

import (
	"fmt"
	"math"
)

// ============================================================================
// 1. Public Interface & Data Structures
// ============================================================================

// LinearSolver defines the generic behavior for a linear system solver.
type LinearSolver interface {
	Factorize(A *CSCMatrix) error
	Solve(x, b []float64) error
	SolveTransposed(x, b []float64) error
	// Update performs a basis update using the Product Form of Inverse (PFI) strategy.
	// colIdx is the index in the basis (0..m-1) that is leaving.
	// d is the pivot column vector B^-1 * a_entering.
	Update(colIdx int, d []float64) error
	Reset()
	NNZ() int
}

// SingularityError specifically identifies which column caused singularity.
type SingularityError struct {
	ColIndex int
}

func (e *SingularityError) Error() string {
	return fmt.Sprintf("sparselu: singular matrix at column %d", e.ColIndex)
}

// CSCMatrix represents a matrix in Compressed Sparse Column format.
type CSCMatrix struct {
	Values []float64 // Ax
	RowIdx []int     // Ai
	ColPtr []int     // Ap
	M, N   int
}

// NewCSCMatrix helper.
func NewCSCMatrix(m, n int, colPtr, rowIdx []int, values []float64) *CSCMatrix {
	return &CSCMatrix{M: m, N: n, ColPtr: colPtr, RowIdx: rowIdx, Values: values}
}

// ============================================================================
// 2. Sparse LU Solver Implementation
// ============================================================================

const (
	// defaultPivotTol is the Markowitz threshold.
	defaultPivotTol = 0.1
	// growthFactor estimates the fill-in. Memory is pre-allocated as NNZ(A) * growthFactor.
	growthFactor = 5
	// MinimumPivotLimit defines the smallest acceptable pivot value.
	MinimumPivotLimit = 1e-13 //1e-13
)

// etaUpdate represents a single elementary matrix update (Eta vector).
// This corresponds to a column replacement in the basis.
type etaUpdate struct {
	leavingIdx int       // The basis index that was replaced
	pivot      float64   // The pivot element for this update
	idxs       []int     // Non-zero indices of the update vector
	vals       []float64 // Values of the update vector
}

// SparseLU implements LinearSolver using Left-Looking Markowitz Threshold Pivoting
// and Product Form of Inverse (PFI) for basis updates.
type SparseLU struct {
	// Factorization Data
	L    *CSCMatrix
	U    *CSCMatrix
	P    []int // P[i] = k (Row k mapped to i)
	Pinv []int // Pinv[k] = i

	// PFI Update State
	updates []etaUpdate
	// workUpdate stores temporary update vector values
	workUpdateIdx []int
	workUpdateVal []float64

	// Configuration
	PivotTol float64

	// Internal Workspace
	workX     []float64 // Dense accumulator
	workXi    []int     // Reachability stack (Topological order)
	workVis   []int     // Visited map (Cookie)
	workVisID int       // Cookie ID

	// Iterative DFS Workspace
	workStack []int // Stack for nodes
	workEnum  []int // Iterator index for each column (simulates stack frame PC)

	// Markowitz Workspace
	rowCounts []int
}

// NewSparseLU creates a new solver.
func NewSparseLU() *SparseLU {
	return &SparseLU{
		PivotTol:      defaultPivotTol,
		L:             &CSCMatrix{},
		U:             &CSCMatrix{},
		updates:       make([]etaUpdate, 0, 100),
		workUpdateIdx: make([]int, 0, 1024),
		workUpdateVal: make([]float64, 0, 1024),
	}
}

// NNZ returns total non-zeros in factors + updates.
func (s *SparseLU) NNZ() int {
	nz := len(s.L.Values) + len(s.U.Values)
	for _, up := range s.updates {
		nz += len(up.vals)
	}
	return nz
}

// Reset clears state but retains memory capacity.
func (s *SparseLU) Reset() {
	s.L.Values = s.L.Values[:0]
	s.L.RowIdx = s.L.RowIdx[:0]
	s.L.ColPtr = s.L.ColPtr[:0]
	s.L.M, s.L.N = 0, 0

	s.U.Values = s.U.Values[:0]
	s.U.RowIdx = s.U.RowIdx[:0]
	s.U.ColPtr = s.U.ColPtr[:0]
	s.U.M, s.U.N = 0, 0

	s.updates = s.updates[:0]
	s.workUpdateIdx = s.workUpdateIdx[:0]
	s.workUpdateVal = s.workUpdateVal[:0]
}

// ensureWorkspace allocates buffers.
func (s *SparseLU) ensureWorkspace(n int, estNNZ int) {
	if len(s.workX) < n {
		s.workX = make([]float64, n)
		s.workXi = make([]int, n)
		s.workVis = make([]int, n)

		// DFS stacks
		s.workStack = make([]int, n)
		s.workEnum = make([]int, n)

		s.P = make([]int, n)
		s.Pinv = make([]int, n)
		s.rowCounts = make([]int, n)
	}

	targetCap := estNNZ * growthFactor
	if cap(s.L.Values) < targetCap {
		s.L.Values = make([]float64, 0, targetCap)
		s.L.RowIdx = make([]int, 0, targetCap)
		s.U.Values = make([]float64, 0, targetCap)
		s.U.RowIdx = make([]int, 0, targetCap)
	}

	for i := 0; i < n; i++ {
		s.P[i] = i
		s.Pinv[i] = i
		s.workX[i] = 0.0
		s.rowCounts[i] = 0
	}
}

// Factorize performs the decomposition.
func (s *SparseLU) Factorize(A *CSCMatrix) error {
	if A.M != A.N {
		return fmt.Errorf("sparselu: dimension mismatch (%d x %d)", A.M, A.N)
	}
	n := A.N
	s.Reset()
	s.ensureWorkspace(n, len(A.Values))

	// 0. Pre-calc Row Degrees for Markowitz
	for _, row := range A.RowIdx {
		if row < n {
			s.rowCounts[row]++
		}
	}

	s.L.M, s.L.N = n, n
	s.U.M, s.U.N = n, n
	s.L.ColPtr = append(s.L.ColPtr, 0)
	s.U.ColPtr = append(s.U.ColPtr, 0)

	// --- Main Loop ---
	for k := 0; k < n; k++ {
		// 1. Symbolic Analysis (Iterative DFS) & Scatter
		top := s.dfsAndScatter(A, k, n)

		// 2. Numerical Update (Left-Looking)
		// Optimization: Local variables for BCE (Bounds Check Elimination)
		lColPtr := s.L.ColPtr
		lRowIdx := s.L.RowIdx
		lValues := s.L.Values

		for i := top; i < n; i++ {
			j := s.workXi[i]
			if j < k {
				val := s.workX[j]

				start := lColPtr[j]
				end := lColPtr[j+1]

				for p := start; p < end; p++ {
					s.workX[lRowIdx[p]] -= lValues[p] * val
				}
			}
		}

		// 3. Markowitz Pivoting
		pivotRow, diagVal, err := s.findPivot(k, top, n)
		if err != nil {
			return err
		}

		// 4. Row Interchange
		if pivotRow != k {
			s.swapRows(k, pivotRow)
		}

		// 5. Separation
		s.workX[k] = 0.0
		s.U.Values = append(s.U.Values, diagVal)
		s.U.RowIdx = append(s.U.RowIdx, k)

		invDiag := 1.0 / diagVal

		for i := top; i < n; i++ {
			row := s.workXi[i]
			if row == k {
				continue
			}

			val := s.workX[row]
			s.workX[row] = 0.0

			if math.Abs(val) < 1e-15 {
				continue
			}

			if row < k {
				s.U.Values = append(s.U.Values, val)
				s.U.RowIdx = append(s.U.RowIdx, row)
			} else {
				val *= invDiag
				s.L.Values = append(s.L.Values, val)
				s.L.RowIdx = append(s.L.RowIdx, row)
			}
		}

		s.U.ColPtr = append(s.U.ColPtr, len(s.U.Values))
		s.L.ColPtr = append(s.L.ColPtr, len(s.L.Values))
	}

	return nil
}

// Update records an elementary transformation.
// In PFI, the basis inverse is updated by B_new^-1 = E * B_old^-1.
// d is the vector B_old^-1 * a_entering.
func (s *SparseLU) Update(colIdx int, d []float64) error {
	pivot := d[colIdx]

	if math.Abs(pivot) < MinimumPivotLimit {
		return fmt.Errorf("sparselu update: singular pivot in update")
	}

	// Capture non-zeros for the sparse update structure
	startPos := len(s.workUpdateIdx)
	for i, v := range d {
		if i == colIdx {
			continue
		}
		if math.Abs(v) > MinimumPivotLimit {
			s.workUpdateIdx = append(s.workUpdateIdx, i)
			s.workUpdateVal = append(s.workUpdateVal, v)
		}
	}

	s.updates = append(s.updates, etaUpdate{
		leavingIdx: colIdx,
		pivot:      pivot,
		idxs:       s.workUpdateIdx[startPos:],
		vals:       s.workUpdateVal[startPos:],
	})

	return nil
}

func (s *SparseLU) findPivot(k, top, n int) (int, float64, error) {
	maxVal := 0.0
	for i := top; i < n; i++ {
		row := s.workXi[i]
		if row >= k {
			absVal := math.Abs(s.workX[row])
			if absVal > maxVal {
				maxVal = absVal
			}
		}
	}

	if maxVal < MinimumPivotLimit {
		return -1, 0, &SingularityError{ColIndex: k}
	}

	threshold := maxVal * s.PivotTol
	bestPivotRow := -1
	minDegree := math.MaxInt32
	bestValMagnitude := -1.0

	for i := top; i < n; i++ {
		row := s.workXi[i]
		if row >= k {
			val := math.Abs(s.workX[row])
			if val >= threshold && val > MinimumPivotLimit {
				originalRow := s.P[row]
				degree := s.rowCounts[originalRow]

				if degree < minDegree {
					minDegree = degree
					bestPivotRow = row
					bestValMagnitude = val
				} else if degree == minDegree {
					if val > bestValMagnitude {
						bestPivotRow = row
						bestValMagnitude = val
					}
				}
			}
		}
	}

	if bestPivotRow == -1 {
		return -1, 0, &SingularityError{ColIndex: k}
	}

	return bestPivotRow, s.workX[bestPivotRow], nil
}

func (s *SparseLU) swapRows(k, pivotRow int) {
	s.workX[k], s.workX[pivotRow] = s.workX[pivotRow], s.workX[k]

	origK := s.P[k]
	origP := s.P[pivotRow]
	s.P[k] = origP
	s.P[pivotRow] = origK
	s.Pinv[origK] = pivotRow
	s.Pinv[origP] = k

	lRows := s.L.RowIdx
	lColPtr := s.L.ColPtr
	// Only scan columns < k, as L is not yet built for >= k
	for j := 0; j < k; j++ {
		start := lColPtr[j]
		end := lColPtr[j+1]
		for p := start; p < end; p++ {
			r := lRows[p]
			if r == k {
				lRows[p] = pivotRow
			} else if r == pivotRow {
				lRows[p] = k
			}
		}
	}
}

// dfsAndScatter using Iterative DFS.
func (s *SparseLU) dfsAndScatter(A *CSCMatrix, k int, n int) int {
	top := n
	s.workVisID++

	start := A.ColPtr[k]
	end := A.ColPtr[k+1]

	for p := start; p < end; p++ {
		origRow := A.RowIdx[p]
		permRow := s.Pinv[origRow]
		s.workX[permRow] += A.Values[p]

		if s.workVis[permRow] != s.workVisID {
			top = s.dfsIterative(permRow, k, top)
		}
	}
	return top
}

// dfsIterative implements a non-recursive Topological Sort.
// It uses workStack and workEnum to simulate the call stack.
func (s *SparseLU) dfsIterative(rootNode int, k int, top int) int {
	// 1. Push root node
	stackPtr := 0
	s.workStack[0] = rootNode
	s.workVis[rootNode] = s.workVisID

	// Initialize iterator for root
	if rootNode < k {
		s.workEnum[rootNode] = s.L.ColPtr[rootNode]
	} else {
		// Node >= k has no L part yet, so no children in the elimination graph
		s.workEnum[rootNode] = 0 // Irrelevant value, logic below handles checks
	}

	// 2. Loop until stack empty
	lColPtr := s.L.ColPtr
	lRowIdx := s.L.RowIdx

	for stackPtr >= 0 {
		// Peek current node
		u := s.workStack[stackPtr]

		// If u >= k, it is a leaf in the dependency graph (no L column computed yet)
		if u >= k {
			stackPtr-- // Pop
			top--      // Prepend to topological order
			s.workXi[top] = u
			continue
		}

		// Iterate children of u from where we left off
		start := s.workEnum[u]
		end := lColPtr[u+1]

		foundUnvisitedChild := false

		// Resume traversal of column u
		var p int
		for p = start; p < end; p++ {
			v := lRowIdx[p]
			if s.workVis[v] != s.workVisID {
				// Found unvisited child
				s.workVis[v] = s.workVisID

				// Save state for u (so we resume from next element p+1)
				s.workEnum[u] = p + 1

				// Push child v
				stackPtr++
				s.workStack[stackPtr] = v

				// Initialize iterator for v
				if v < k {
					s.workEnum[v] = lColPtr[v]
				}

				foundUnvisitedChild = true
				break // Break to process child immediately (Depth First)
			}
		}

		if !foundUnvisitedChild {
			// All children processed (or no children)
			stackPtr--
			top--
			s.workXi[top] = u
		}
	}

	return top
}

// ============================================================================
// 3. Solve Methods
// ============================================================================

func (s *SparseLU) Solve(x, b []float64) error {
	n := s.L.N
	if len(x) != n || len(b) != n {
		return fmt.Errorf("sparselu: dimension mismatch")
	}

	for i := 0; i < n; i++ {
		s.workX[i] = b[s.P[i]]
	}
	copy(x, s.workX[:n])

	lVals := s.L.Values
	lRows := s.L.RowIdx
	lCols := s.L.ColPtr

	for j := 0; j < n; j++ {
		xj := x[j]
		if math.Abs(xj) > 1e-20 {
			start := lCols[j]
			end := lCols[j+1]
			for p := start; p < end; p++ {
				x[lRows[p]] -= lVals[p] * xj
			}
		}
	}

	uVals := s.U.Values
	uRows := s.U.RowIdx
	uCols := s.U.ColPtr

	for j := n - 1; j >= 0; j-- {
		uStart := uCols[j]
		uEnd := uCols[j+1]
		diagVal := uVals[uStart]

		x[j] *= (1.0 / diagVal)
		xj := x[j]

		for p := uStart + 1; p < uEnd; p++ {
			x[uRows[p]] -= uVals[p] * xj
		}
	}

	// 4. Apply Updates (PFI: E_k * ... * E_1 * x_lu)
	// x_new = E * x_old
	// x_p' = x_p / pivot
	// x_i' = x_i - val_i * x_p'
	for _, up := range s.updates {
		pivotVal := up.pivot
		leavingVal := x[up.leavingIdx]
		mult := leavingVal / pivotVal
		x[up.leavingIdx] = mult
		for k, idx := range up.idxs {
			x[idx] -= up.vals[k] * mult
		}
	}

	// --- Check for numerical stability ---
	for _, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("numerical explosion")
		}
	}

	return nil
}

func (s *SparseLU) SolveTransposed(x, b []float64) error {
	n := s.L.N
	if len(x) != n || len(b) != n {
		return fmt.Errorf("sparselu: dimension mismatch")
	}

	copy(x, b)

	// 1. Apply Updates Transposed (Reverse Order)
	// y = E^T * x
	// y_p = (x_p - sum(val_i * x_i)) / pivot
	// y_i = x_i (for i != p)
	for i := len(s.updates) - 1; i >= 0; i-- {
		up := s.updates[i]
		pivotVal := up.pivot
		sum := 0.0
		for k, idx := range up.idxs {
			sum += up.vals[k] * x[idx]
		}
		x[up.leavingIdx] = (x[up.leavingIdx] - sum) / pivotVal
	}

	// 2. Forward Solve U^T (Backward on U)
	uVals := s.U.Values
	uRows := s.U.RowIdx
	uCols := s.U.ColPtr

	for j := 0; j < n; j++ {
		uStart := uCols[j]
		uEnd := uCols[j+1]
		diagVal := uVals[uStart]

		sum := 0.0
		for p := uStart + 1; p < uEnd; p++ {
			sum += uVals[p] * x[uRows[p]]
		}
		x[j] = (x[j] - sum) / diagVal
	}

	lVals := s.L.Values
	lRows := s.L.RowIdx
	lCols := s.L.ColPtr

	for j := n - 1; j >= 0; j-- {
		start := lCols[j]
		end := lCols[j+1]
		sum := 0.0
		for p := start; p < end; p++ {
			sum += lVals[p] * x[lRows[p]]
		}
		x[j] -= sum
	}

	for k := 0; k < n; k++ {
		s.workX[k] = x[s.Pinv[k]]
	}
	copy(x, s.workX[:n])

	// --- Check for numerical stability ---
	for _, v := range x {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("numerical explosion")
		}
	}

	return nil
}
