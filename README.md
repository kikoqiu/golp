# High-Performance Linear Programming Solver in Pure Go

A pure Go implementation of the **Revised Simplex Method**, optimized for performance and numerical stability. This solver is designed to handle linear programming problems with sparse constraints, employing advanced techniques found in commercial solvers like CPLEX or Gurobi, but implemented entirely in Go without CGO dependencies.

## Features

*   **Revised Simplex Method**: More efficient than the standard tableau method for sparse problems.
*   **Sparse Matrix Storage**: Uses **CSC (Compressed Sparse Column)** format to minimize memory usage and maximize cache locality.
*   **Product Form of the Inverse (PFI)**: Updates the basis inverse using **Eta vectors**, achieving $O(NNZ)$ updates instead of $O(m^2)$ or $O(m^3)$.
*   **Numerical Robustness**:
    *   **Geometric Mean Scaling**: Pre-conditions the matrix to reduce condition numbers.
    *   **Harris Two-Pass Ratio Test**: Handles degeneracy and prevents cycling.
    *   **Refactorization**: Periodically rebuilds the basis factorization to clean up accumulated floating-point errors.
*   **Advanced Pricing**: Implements **Devex (Steepest Edge Approximation)** to select the best entering variable, significantly reducing iteration counts.
*   **Garbage Collection Optimization**: Uses a custom memory arena for Eta vectors to reduce GC pressure during iterations.

## Usage

### Defining a Problem

The solver minimizes the objective function $c^T x$. If you need to maximize, negate the objective coefficients.

**Example Problem:**
```text
Minimize: -3x - 2y - 4z
Subject to:
  x + y + z <= 100
  2x + z    <= 50
  y + 2z    <= 60
  x, y, z   >= 0
```

### Go Code

```go
package main

import (
	"fmt"
	"github.com/kikoqiu/golp"
)

func main() {
	// 1. Define Objective Function (c)
	c := []float64{-3, -2, -4}

	// 2. Define Inequality Constraints (A_ub * x <= b_ub)
	// Matrix is flattened row-major:
	// Row 0: 1x + 1y + 1z
	// Row 1: 2x + 0y + 1z
	// Row 2: 0y + 1y + 2z
	aUb := []float64{
		1, 1, 1,
		2, 0, 1,
		0, 1, 2,
	}
	bUb := []float64{100, 50, 60}

	// 3. Create Problem Instance
	// Bounds can be nil (defaults to 0 <= x < +Inf)
	p := golp.NewProblem(c, aUb, bUb, nil, nil, nil)

	// 4. Solve
	solution, err := golp.Solve(p)
	if err != nil {
		panic(err)
	}

	// 5. Output Results
	fmt.Printf("Status: %s\n", solution.Status())       // "Optimal"
	fmt.Printf("Objective Value: %.4f\n", solution.ObjValue)
	fmt.Printf("Variables: %.4f\n", solution.X)
}
```

### Advanced: Variable Bounds

You can define specific bounds for variables (e.g., $-5 \le x_0 \le 10$, or free variables).

```go
bounds := []golp.Bounds{
    {Lower: -5, Upper: 10},        // x0
    {Lower: 0, Upper: math.Inf(1)},// x1 (Standard)
    {Lower: math.Inf(-1), Upper: math.Inf(1)}, // x2 (Free variable)
}
p := golp.NewProblem(c, aUb, bUb, aEq, bEq, bounds)
```

## 🛠 Implementation Details

### 1. Data Structures
The core constraint matrix $A$ is stored in **Compressed Sparse Column (CSC)** format. This is crucial because the Simplex method predominantly performs column operations (pricing, extracting columns). CSC allows accessing column $j$ in $O(1)$ time and iterating its non-zeros efficiently.

### 2. The Revised Simplex Engine
Instead of maintaining the full tableau $A_{ij}$, we only maintain the basis inverse $B^{-1}$.
*   **Phase I**: Solves an auxiliary problem (minimizing artificial variables) to find an initial feasible basis.
*   **Phase II**: Optimizes the original objective.

### 3. Product Form of the Inverse (PFI)
Recomputing $(B_{new})^{-1}$ from scratch costs $O(m^3)$. Instead, we represent the inverse as a chain of elementary matrices (Eta vectors):
$B_k^{-1} = E_k \times E_{k-1} \times \dots \times E_1 \times B_0^{-1}$
This allows updates in roughly $O(NNZ)$ time. When the chain gets too long (defined by `RefactorInterval=60`), we collapse it by performing a fresh LU factorization.

### 4. Pricing Strategy
We use **Partial Pricing** combined with **Devex**.
*   **Partial Pricing**: Only scans a block of columns (256) at a time to keep data in CPU L1/L2 cache.
*   **Devex**: Maintains approximate weights for columns to estimate the "steepest edge". This is computationally cheaper than full Steepest Edge but converges much faster than the naive Dantzig rule.

## Limitations & Known Issues

While this solver is robust for small to medium-sized problems, it has architectural limits compared to commercial tools (Gurobi, CPLEX) or mature open-source solvers (SOPLEX, HiGHS).

1.  **Dense LU Factorization**:
    *   **Issue**: The code uses `gonum/mat` for the base LU factorization. Gonum implements **Dense** LU decomposition.
    *   **Impact**: Even if your problem is sparse, the basis matrix $B$ is treated as dense during refactorization. This limits the solver to problems where the number of constraints ($m$) is roughly $< 2000$. Beyond that, memory usage $O(m^2)$ and factorization time $O(m^3)$ become prohibitive.
    *   **Solution**: A future upgrade would require implementing a **Sparse LU (e.g., Markowitz pivoting)**.

2.  **Single-Threaded**:
    *   The solver runs sequentially. Parallelizing the Simplex method is notoriously difficult, but parallel pricing could be added.

3.  **No MPS/LP File Parser**:
    *   Currently, you must define problems programmatically. There is no built-in reader for standard `.mps` or `.lp` files.

4.  **No Presolve**:
    *   Commercial solvers have massive presolve phases (removing redundant rows, fixing variables). This solver does only basic standardization.

## Roadmap

*   [x] (Partial) Implement **Sparse LU Decomposition** to handle large-scale constraints. 
*   [x] Add `.mps` file reader.
*   [ ] Implement Dual Simplex method (better for adding cuts/constraints dynamically).
*   [x] Add basic Presolve routines.

## License

This project is licensed under the MIT License.

---

**Disclaimer**: This code is provided for educational purposes and for use in production environments where problem sizes are moderate. For mission-critical, large-scale (10k+ constraints) optimization, consider using bindings to C++ solvers like HiGHS or commercial alternatives.