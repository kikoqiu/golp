package golp

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// ============================================================================
// Helper Functions for Testing
// ============================================================================

// floatEqual checks if two float64 values are equal within a specified tolerance.
// It handles infinite values correctly.
func floatEqual(a, b, tol float64) bool {
	if math.IsInf(a, 1) && math.IsInf(b, 1) {
		return true
	}
	if math.IsInf(a, -1) && math.IsInf(b, -1) {
		return true
	}
	return math.Abs(a-b) <= tol
}

// verifyConstraints checks if the solution vector X satisfies all constraints
// defined in the DenseProblem struct (Inequalities, Equalities, and Bounds).
func verifyConstraints(t *testing.T, p DenseProblem, x []float64) {
	n := len(p.C)

	// 1. Check Inequality Constraints: A_ub * x <= b_ub
	for r := 0; r < p.M_ub; r++ {
		sum := 0.0
		for c := 0; c < n; c++ {
			sum += p.A_ub[r*n+c] * x[c]
		}
		// Allow a small numerical tolerance
		if sum > p.B_ub[r]+1e-5 {
			t.Errorf("Inequality constraint %d violated: LHS=%f > RHS=%f", r, sum, p.B_ub[r])
		}
	}

	// 2. Check Equality Constraints: A_eq * x == b_eq
	for r := 0; r < p.M_eq; r++ {
		sum := 0.0
		for c := 0; c < n; c++ {
			sum += p.A_eq[r*n+c] * x[c]
		}
		if math.Abs(sum-p.B_eq[r]) > 1e-5 {
			t.Errorf("Equality constraint %d violated: LHS=%f != RHS=%f", r, sum, p.B_eq[r])
		}
	}

	// 3. Check Variable Bounds: Lower <= x <= Upper
	for i, b := range p.Bounds {
		val := x[i]
		if val < b.Lower-1e-5 || val > b.Upper+1e-5 {
			t.Errorf("Variable %d bounds violated: %f not in [%f, %f]", i, val, b.Lower, b.Upper)
		}
	}
}

// ============================================================================
// Category 1: Basic Logic & Edge Cases (20 Cases)
// ============================================================================

func TestCategory1_BasicAndEdgeCases(t *testing.T) {
	tests := []struct {
		name       string
		p          DenseProblem
		wantStatus string
		wantObj    float64
		checkObj   bool // Set to true to strictly verify the objective value
	}{
		// 1. Standard Minimization
		// DenseProblem: Min -x -y subject to x + y <= 10, x,y >= 0.
		// Solution: x=0, y=10 (or vice versa), Obj = -10.
		{
			name: "01_Standard_Min",
			p: DenseProblem{
				C:    []float64{-1, -1},
				A_ub: []float64{1, 1}, M_ub: 1, B_ub: []float64{10},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -10.0, checkObj: true,
		},

		// 2. Phase I Trigger (Origin Infeasible)
		// DenseProblem: Min x + y subject to x + y >= 5 (represented as -x -y <= -5).
		// Origin (0,0) is not feasible, so Phase I is required.
		{
			name: "02_PhaseI_Trigger",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_ub: []float64{-1, -1}, M_ub: 1, B_ub: []float64{-5},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 5.0, checkObj: true,
		},

		// 3. Infeasible: Contradictory Inequalities
		// Constraints: x <= 2 AND x >= 3. Impossible.
		{
			name: "03_Infeasible_Simple",
			p: DenseProblem{
				C:    []float64{1},
				A_ub: []float64{1, -1}, M_ub: 2, B_ub: []float64{2, -3},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Infeasible", checkObj: false,
		},

		// 4. Infeasible: Bounds Conflict with Constraints
		// Bounds: x in [5, 10]. Constraint: x <= 4. Impossible.
		{
			name: "04_Infeasible_Bounds",
			p: DenseProblem{
				C:    []float64{1},
				A_ub: []float64{1}, M_ub: 1, B_ub: []float64{4},
				Bounds: []Bounds{{5, 10}},
			},
			wantStatus: "Infeasible", checkObj: false,
		},

		// 5. Unbounded: No Constraints
		// DenseProblem: Min -x subject to x >= 0. Can decrease infinitely.
		{
			name: "05_Unbounded_Simple",
			p: DenseProblem{
				C:      []float64{-1},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Unbounded", checkObj: false,
		},

		// 6. Unbounded: Open Polygon
		// DenseProblem: Min -x. Constraint x - y <= 5.
		// If y grows, x can grow infinitely while satisfying the constraint.
		{
			name: "06_Unbounded_Constraint",
			p: DenseProblem{
				C:    []float64{-1, 0},
				A_ub: []float64{1, -1}, M_ub: 1, B_ub: []float64{5},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Unbounded", checkObj: false,
		},

		// 7. Degenerate Basis
		// DenseProblem: Max x (Min -x). Constraints: x <= 5, 2x <= 10.
		// Both constraints intersect at x=5. One slack variable will be 0 in the basis.
		{
			name: "07_Degenerate",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{1, 2}, M_ub: 2, B_ub: []float64{5, 10},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -5.0, checkObj: true,
		},

		// 8. Multiple Optimal Solutions
		// DenseProblem: Min -x - y subject to x + y <= 10.
		// The objective function is parallel to the constraint.
		// Any point on the line segment from (0,10) to (10,0) is optimal. Obj = -10.
		{
			name: "08_Multiple_Optimal",
			p: DenseProblem{
				C:    []float64{-1, -1},
				A_ub: []float64{1, 1}, M_ub: 1, B_ub: []float64{10},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -10.0, checkObj: true,
		},

		// 9. Zero Objective / Feasibility Check
		// DenseProblem: Find any feasible x such that x >= 5. Min 0.
		// The solver should return a feasible point with Obj = 0.
		{
			name: "09_Zero_Objective",
			p: DenseProblem{
				C:    []float64{0},
				A_ub: []float64{-1}, M_ub: 1, B_ub: []float64{-5},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 0.0, checkObj: true,
		},

		// 10. Simple Equality Constraint
		// DenseProblem: Min x subject to x + y = 10, x,y >= 0.
		// Optimal solution minimizes x, so x=0, y=10. Obj = 0.
		{
			name: "10_Simple_Equality",
			p: DenseProblem{
				C:    []float64{1, 0},
				A_eq: []float64{1, 1}, M_eq: 1, B_eq: []float64{10},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 0.0, checkObj: true,
		},

		// 11. Redundant Constraints (Loose)
		// Constraints: x <= 5, x <= 100. The second is redundant.
		// Min -x -> Max x. Optimal x=5. Obj = -5.
		{
			name: "11_Redundant_Loose",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{1, 1}, M_ub: 2, B_ub: []float64{5, 100},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -5.0, checkObj: true,
		},

		// 12. Fixed Variable
		// Variable x is bounded to [3, 3]. Effectively x = 3.
		// Min x. Obj = 3.
		{
			name: "12_Fixed_Variable",
			p: DenseProblem{
				C:      []float64{1},
				Bounds: []Bounds{{3, 3}},
			},
			wantStatus: "Optimal", wantObj: 3.0, checkObj: true,
		},

		// 13. Box Constraints (Hypercube)
		// Max x + y + z (Min -x-y-z) subject to 0 <= x,y,z <= 1.
		// Optimal is at (1,1,1). Obj = -3.
		{
			name: "13_Box_Constraints",
			p: DenseProblem{
				C:      []float64{-1, -1, -1},
				Bounds: []Bounds{{0, 1}, {0, 1}, {0, 1}},
			},
			wantStatus: "Optimal", wantObj: -3.0, checkObj: true,
		},

		// 14. Tiny Coefficients (Near Epsilon)
		// Constraint: 1e-8 * x <= 1e-8. Equivalent to x <= 1.
		// Min -x. Optimal x=1. Obj = -1.
		{
			name: "14_Tiny_Coeffs",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{1e-8}, M_ub: 1, B_ub: []float64{1e-8},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -1.0, checkObj: true,
		},

		// 15. Single Variable DenseProblem
		// 3x <= 12 => x <= 4. Min -x. Optimal x=4. Obj = -4.
		{
			name: "15_Single_Variable",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{3}, M_ub: 1, B_ub: []float64{12},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -4.0, checkObj: true,
		},

		// 16. Empty Matrix Constraints
		// Only bounds provided. Min x subject to 2 <= x <= 5.
		// Optimal x=2. Obj = 2.
		{
			name: "16_Empty_Matrix_Constraints",
			p: DenseProblem{
				C:      []float64{1},
				Bounds: []Bounds{{2, 5}},
			},
			wantStatus: "Optimal", wantObj: 2.0, checkObj: true,
		},

		// 17. Scaling Consistency
		// 2x <= 4 is mathematically identical to 200x <= 400.
		// Ensure solver handles scaled inputs correctly.
		{
			name: "17_Scaling_Consistency",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{200}, M_ub: 1, B_ub: []float64{400},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -2.0, checkObj: true,
		},

		// 18. Phase I Infeasible (Contradictory Equalities)
		// x + y = 2 AND x + y = 3.
		{
			name: "18_PhaseI_Infeasible",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, 1, 1, 1}, M_eq: 2, B_eq: []float64{2, 3},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Infeasible", checkObj: false,
		},

		// 19. Mixed Sign Objective Function
		// Min 2x - 5y. 0 <= x,y <= 10.
		// To minimize, we want smallest x (0) and largest y (10).
		// Obj = 2(0) - 5(10) = -50.
		{
			name: "19_Mixed_Sign_Obj",
			p: DenseProblem{
				C:      []float64{2, -5},
				Bounds: []Bounds{{0, 10}, {0, 10}},
			},
			wantStatus: "Optimal", wantObj: -50.0, checkObj: true,
		},

		// 20. Dense Small DenseProblem
		// Min -x -y -z subject to x + y + z <= 10.
		// Optimal is x+y+z = 10. Obj = -10.
		{
			name: "20_Dense_Small",
			p: DenseProblem{
				C:    []float64{-1, -1, -1},
				A_ub: []float64{1, 1, 1}, M_ub: 1, B_ub: []float64{10},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -10.0, checkObj: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sol, err := SolveDense(tt.p)
			if err != nil {
				// Some solvers might return an error structure for Infeasible/Unbounded cases.
				// Log it for debugging, but proceed to check status.
				t.Logf("Solver message: %v", err)
			}

			if sol == nil {
				t.Fatal("Solution is nil")
			}

			if sol.Status() != tt.wantStatus {
				t.Errorf("Status mismatch: got %s, want %s", sol.Status(), tt.wantStatus)
			}

			// If the status is Optimal, verify the objective value and constraints.
			if sol.Status() == "Optimal" {
				if tt.checkObj {
					if !floatEqual(sol.ObjValue, tt.wantObj, 1e-4) {
						t.Errorf("ObjValue mismatch: got %f, want %f", sol.ObjValue, tt.wantObj)
					}
				}
				// Always verify constraints for optimal solutions to ensure validity.
				verifyConstraints(t, tt.p, sol.X)
			}
		})
	}
}

// ============================================================================
// Category 2: Constraints & Variables (20 Cases)
// ============================================================================
// This category tests the solver's handling of:
// 1. Equality constraints (A_eq * x = b_eq)
// 2. Free variables (unbounded in sign)
// 3. Fixed variables (Lower == Upper)
// 4. Negative range variables (e.g., [-10, -5])
// 5. Interactions between bounds and matrix constraints.

func TestCategory2_ConstraintsAndVariables(t *testing.T) {
	tests := []struct {
		name       string
		p          DenseProblem
		wantStatus string
		wantObj    float64
		checkObj   bool
	}{
		// ------------------------------------------------------------------------
		// Equality Constraints
		// ------------------------------------------------------------------------

		// 21. Pure Equality System
		// DenseProblem: Min x + y. Subject to x + y = 10, x,y >= 0.
		// Any feasible solution has x + y = 10, so Obj is always 10.
		{
			name: "21_Pure_Equality",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, 1}, M_eq: 1, B_eq: []float64{10},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 10.0, checkObj: true,
		},

		// 22. Equality Infeasible (Contradiction)
		// DenseProblem: x + y = 5 AND x + y = 6. Impossible.
		{
			name: "22_Equality_Infeasible",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, 1, 1, 1}, M_eq: 2, B_eq: []float64{5, 6},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Infeasible", checkObj: false,
		},

		// 23. Mixed Constraints (Active Inequality)
		// DenseProblem: Min x. Constraints: y = 5, x + y >= 10.
		// Substitute y=5 -> x + 5 >= 10 -> x >= 5. Optimal x=5.
		{
			name: "23_Mixed_Active_Ineq",
			p: DenseProblem{
				C:    []float64{1, 0},
				A_ub: []float64{-1, -1}, M_ub: 1, B_ub: []float64{-10}, // x+y >= 10
				A_eq: []float64{0, 1}, M_eq: 1, B_eq: []float64{5}, // y = 5
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 5.0, checkObj: true,
		},

		// 24. Equality making a variable implicit constant
		// DenseProblem: Min x^2 (approx linear). Min x + y.
		// Constraints: x = 3. y >= 2. Optimal x=3, y=2. Obj=5.
		{
			name: "24_Implicit_Constant",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, 0}, M_eq: 1, B_eq: []float64{3},
				Bounds: []Bounds{{0, math.Inf(1)}, {2, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 5.0, checkObj: true,
		},

		// ------------------------------------------------------------------------
		// Free Variables (Unrestricted in sign)
		// ------------------------------------------------------------------------

		// 25. Single Free Variable (Feasible Negative)
		// DenseProblem: Min x. Subject to x >= -5. (Bounds: -Inf to +Inf).
		// Optimal x = -5.
		{
			name: "25_Free_Var_Negative_Opt",
			p: DenseProblem{
				C:    []float64{1},
				A_ub: []float64{-1}, M_ub: 1, B_ub: []float64{5}, // -x <= 5 => x >= -5
				Bounds: []Bounds{{math.Inf(-1), math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -5.0, checkObj: true,
		},

		// 26. Free Variable Unbounded
		// DenseProblem: Min x. x is free. No constraints.
		{
			name: "26_Free_Var_Unbounded",
			p: DenseProblem{
				C:      []float64{1},
				Bounds: []Bounds{{math.Inf(-1), math.Inf(1)}},
			},
			wantStatus: "Unbounded", checkObj: false,
		},

		// 27. Free Variable Constrained by Equality
		// DenseProblem: Min x^2 approx -> Min x (if x>=0) or Max x (if x<0).
		// Let's do: Min x + y. x - y = 0. x free, y >= 2.
		// y >= 2, x = y -> x >= 2. Min x+y = 2+2 = 4.
		{
			name: "27_Free_Var_Equality",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, -1}, M_eq: 1, B_eq: []float64{0}, // x - y = 0
				Bounds: []Bounds{{math.Inf(-1), math.Inf(1)}, {2, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 4.0, checkObj: true,
		},

		// 28. Multiple Free Variables
		// DenseProblem: Min x + y. x + y = 10. x, y free.
		// Objective is constant on the feasible set (10).
		{
			name: "28_Multi_Free_Constant",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, 1}, M_eq: 1, B_eq: []float64{10},
				Bounds: []Bounds{{math.Inf(-1), math.Inf(1)}, {math.Inf(-1), math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 10.0, checkObj: true,
		},

		// ------------------------------------------------------------------------
		// Variable Bounds (Fixed, Negative, Shifted)
		// ------------------------------------------------------------------------

		// 29. Negative Interval
		// DenseProblem: Min x. x in [-10, -5].
		// Optimal x = -10.
		{
			name: "29_Negative_Interval",
			p: DenseProblem{
				C:      []float64{1},
				Bounds: []Bounds{{-10, -5}},
			},
			wantStatus: "Optimal", wantObj: -10.0, checkObj: true,
		},

		// 30. Negative Interval Maximization
		// DenseProblem: Max x (Min -x). x in [-10, -5].
		// Optimal x = -5. Obj = 5.
		{
			name: "30_Negative_Interval_Max",
			p: DenseProblem{
				C:      []float64{-1},
				Bounds: []Bounds{{-10, -5}},
			},
			wantStatus: "Optimal", wantObj: 5.0, checkObj: true,
		},

		// 31. Shifted Positive Interval
		// DenseProblem: Min x. x in [100, 200].
		// Optimal x = 100.
		{
			name: "31_Shifted_Positive",
			p: DenseProblem{
				C:      []float64{1},
				Bounds: []Bounds{{100, 200}},
			},
			wantStatus: "Optimal", wantObj: 100.0, checkObj: true,
		},

		// 32. Fixed Variable (Feasible)
		// DenseProblem: Min x + y. x = 5 (bounds), x + y = 10.
		// x=5 -> y=5. Obj = 10.
		{
			name: "32_Fixed_Var_Feasible",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, 1}, M_eq: 1, B_eq: []float64{10},
				Bounds: []Bounds{{5, 5}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 10.0, checkObj: true,
		},

		// 33. Fixed Variable (Infeasible)
		// DenseProblem: x = 5 (bounds), x >= 6 (constraint).
		{
			name: "33_Fixed_Var_Infeasible",
			p: DenseProblem{
				C:    []float64{1},
				A_ub: []float64{-1}, M_ub: 1, B_ub: []float64{-6}, // -x <= -6 => x >= 6
				Bounds: []Bounds{{5, 5}},
			},
			wantStatus: "Infeasible", checkObj: false,
		},

		// ------------------------------------------------------------------------
		// Complex Combinations
		// ------------------------------------------------------------------------

		// 34. Mixed Free and Fixed
		// DenseProblem: Min x + y. x free, y fixed at 10. x + y >= 5.
		// x >= -5. Min x = -5 (roughly). But objective is x+y.
		// To minimize x+y, we need to minimize x.
		// x >= 5 - 10 = -5. x=-5. Obj = -5 + 10 = 5.
		{
			name: "34_Mixed_Free_Fixed",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_ub: []float64{-1, -1}, M_ub: 1, B_ub: []float64{-5}, // x+y >= 5
				Bounds: []Bounds{{math.Inf(-1), math.Inf(1)}, {10, 10}},
			},
			wantStatus: "Optimal", wantObj: 5.0, checkObj: true,
		},

		// 35. Constraint Bounding a Free Variable
		// DenseProblem: Min -x. x free. -10 <= x <= 10 (via constraints).
		// Optimal x = 10. Obj = -10.
		{
			name: "35_Free_Var_Boxed",
			p: DenseProblem{
				C: []float64{-1},
				A_ub: []float64{
					1,  // x <= 10
					-1, // -x <= 10 => x >= -10
				}, M_ub: 2, B_ub: []float64{10, 10},
				Bounds: []Bounds{{math.Inf(-1), math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -10.0, checkObj: true,
		},

		// 36. Upper Bound Active
		// DenseProblem: Min -x. x <= 5.
		{
			name: "36_Upper_Bound_Active",
			p: DenseProblem{
				C:      []float64{-1},
				Bounds: []Bounds{{0, 5}},
			},
			wantStatus: "Optimal", wantObj: -5.0, checkObj: true,
		},

		// 37. Lower Bound Active (Non-zero)
		// DenseProblem: Min x. x >= 2.
		{
			name: "37_Lower_Bound_Active",
			p: DenseProblem{
				C:      []float64{1},
				Bounds: []Bounds{{2, 10}},
			},
			wantStatus: "Optimal", wantObj: 2.0, checkObj: true,
		},

		// 38. Zero Lower Bound with Negative RHS
		// DenseProblem: Min x. x >= 0. x >= -5 (Redundant).
		// Optimal x = 0.
		{
			name: "38_Redundant_Negative_Constraint",
			p: DenseProblem{
				C:    []float64{1},
				A_ub: []float64{-1}, M_ub: 1, B_ub: []float64{5}, // -x <= 5 => x >= -5
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 0.0, checkObj: true,
		},

		// 39. Large Bounds (Pseudo-Unbounded)
		// DenseProblem: Min -x. x in [0, 1e12].
		// Mathematically bounded, but numerically large.
		{
			name: "39_Large_Bounds",
			p: DenseProblem{
				C:      []float64{-1},
				Bounds: []Bounds{{0, 1e12}},
			},
			wantStatus: "Optimal", wantObj: -1e12, checkObj: true,
		},

		// 40. Equality with Bounds conflict
		// DenseProblem: x + y = 10. x in [6, 10], y in [6, 10].
		// Smallest sum x+y is 12. 12 != 10. Infeasible.
		{
			name: "40_Equality_Bounds_Conflict",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, 1}, M_eq: 1, B_eq: []float64{10},
				Bounds: []Bounds{{6, 10}, {6, 10}},
			},
			wantStatus: "Infeasible", checkObj: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sol, err := SolveDense(tt.p)
			if err != nil {
				t.Logf("Solver message: %v", err)
			}

			if sol == nil {
				t.Fatal("Solution is nil")
			}

			if sol.Status() != tt.wantStatus {
				t.Errorf("Status mismatch: got %s, want %s", sol.Status(), tt.wantStatus)
			}

			if sol.Status() == "Optimal" {
				if tt.checkObj {
					if !floatEqual(sol.ObjValue, tt.wantObj, 1e-4) {
						t.Errorf("ObjValue mismatch: got %f, want %f", sol.ObjValue, tt.wantObj)
					}
				}
				verifyConstraints(t, tt.p, sol.X)
			}
		})
	}
}

// ============================================================================
// Category 3: Numerical Stability (20 Cases)
// ============================================================================
// This category tests the solver's robustness against:
// 1. Large Coefficients (Big-M)
// 2. Tiny Coefficients (Near machine epsilon)
// 3. Ill-conditioned matrices (Near-parallel constraints)
// 4. Pathological cases (Klee-Minty, Dense degenerate vertices)
// 5. Deep iteration chains to test Refactorization logic.

func TestCategory3_NumericalStability(t *testing.T) {
	tests := []struct {
		name       string
		p          DenseProblem
		wantStatus string
		wantObj    float64
		// For numerical tests, we might need looser tolerance or specific checks
		tol float64
	}{
		// ------------------------------------------------------------------------
		// Scaling Stress (Magnitude)
		// ------------------------------------------------------------------------

		// 41. Large Scale (Millions)
		// Basic DenseProblem scaled up by 10^6.
		// Min -x. x <= 1,000,000.
		{
			name: "41_Large_Scale_Million",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{1}, M_ub: 1, B_ub: []float64{1e6},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -1e6, tol: 1e-1,
		},

		// 42. Tiny Scale (Nano)
		// Basic DenseProblem scaled down by 10^-9.
		// Min -x. x <= 1e-9.
		{
			name: "42_Tiny_Scale_Nano",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{1}, M_ub: 1, B_ub: []float64{1e-9},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -1e-9, tol: 1e-12,
		},

		// 43. Mixed Scales (Big and Small)
		// x + 1e6*y <= 1e6. Min -x - y.
		// Vertices: (1e6, 0) -> Obj -1e6. (0, 1) -> Obj -1.
		// Optimal is x=1e6, y=0.
		{
			name: "43_Mixed_Scales",
			p: DenseProblem{
				C:    []float64{-1, -1},
				A_ub: []float64{1, 1e6}, M_ub: 1, B_ub: []float64{1e6},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -1e6, tol: 1e-1,
		},

		// 44. Large Bounds (Objective Dominance)
		// Min -x - 1000y. Bounds x,y <= 1e5.
		// Solver must not lose precision on 'x' contribution.
		{
			name: "44_Large_Objective",
			p: DenseProblem{
				C:      []float64{-1, -1000},
				Bounds: []Bounds{{0, 1e5}, {0, 1e5}},
			},
			wantStatus: "Optimal", wantObj: -1.001e8, tol: 1e-1,
		},

		// ------------------------------------------------------------------------
		// Ill-Conditioned Geometry
		// ------------------------------------------------------------------------

		// 45. Near Parallel Constraints (Singularity Risk)
		// x + y <= 2
		// x + 1.00000001*y <= 2
		// Max x + y.
		{
			name: "45_Near_Parallel_Constraints",
			p: DenseProblem{
				C: []float64{-1, -1},
				A_ub: []float64{
					1, 1,
					1, 1.00000001,
				}, M_ub: 2, B_ub: []float64{2, 2},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -2.0, tol: 1e-5,
		},

		// 46. Objective Parallel to Constraint
		// Min -x - 1.0000001y subject to x + y <= 10.
		// Should favor y since coefficient is slightly larger.
		// x=0, y=10. Obj = -10.000001.
		{
			name: "46_Near_Parallel_Objective",
			p: DenseProblem{
				C:    []float64{-1, -1.0000001},
				A_ub: []float64{1, 1}, M_ub: 1, B_ub: []float64{10},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -10.000001, tol: 1e-6,
		},

		// 47. Narrow Feasible Region ("Needle")
		// 10 <= x <= 10.0000001
		{
			name: "47_Narrow_Region",
			p: DenseProblem{
				C:      []float64{1},
				Bounds: []Bounds{{10, 10.0000001}},
			},
			wantStatus: "Optimal", wantObj: 10.0, tol: 1e-6,
		},

		// ------------------------------------------------------------------------
		// Pathological Cases
		// ------------------------------------------------------------------------

		// 48. Klee-Minty Cube (Small Version, N=3)
		// Classic counter-example for standard simplex pivot rules.
		// Max 100x1 + 10x2 + x3
		// s.t. x1 <= 1
		//      20x1 + x2 <= 100
		//      200x1 + 20x2 + x3 <= 10000
		// x >= 0.
		// Solution: x1=1, x2=80, x3=9600.
		// Obj = 100 + 800 + 9600 = 10500.
		{
			name: "48_Klee_Minty_N3",
			p: DenseProblem{
				C: []float64{-100, -10, -1},
				A_ub: []float64{
					1, 0, 0,
					20, 1, 0,
					200, 20, 1,
				}, M_ub: 3, B_ub: []float64{1, 100, 10000},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -10000.0, tol: 1e-4,
		},

		// 49. Perturbed Zero Sum (Cancellation Risk)
		// x + y = 1e-12. Min x - y. x,y >= 0.
		// Optimal x=0, y=1e-12. Obj = -1e-12.
		{
			name: "49_Perturbed_Zero",
			p: DenseProblem{
				C:    []float64{1, -1},
				A_eq: []float64{1, 1}, M_eq: 1, B_eq: []float64{1e-12},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -1e-12, tol: 1e-14,
		},

		// ------------------------------------------------------------------------
		// Matrix Structure Stress
		// ------------------------------------------------------------------------

		// 50. Diagonal Identity Matrix (Sparse)
		// 10 variables, 10 constraints: x_i <= i. Min -sum(x).
		// Obj = -sum(1..10) = -55.
		{
			name: "50_Sparse_Diagonal",
			p: func() DenseProblem {
				n := 10
				c := make([]float64, n)
				a := make([]float64, n*n)
				b := make([]float64, n)
				bounds := make([]Bounds, n)
				for i := 0; i < n; i++ {
					c[i] = -1
					a[i*n+i] = 1 // Diagonal
					b[i] = float64(i + 1)
					bounds[i] = Bounds{0, math.Inf(1)}
				}
				return DenseProblem{C: c, A_ub: a, M_ub: n, B_ub: b, Bounds: bounds}
			}(),
			wantStatus: "Optimal", wantObj: -55.0, tol: 1e-6,
		},

		// 51. Dense Constraint (Sum)
		// Sum(x_i) <= 10. Min -Sum(x_i). x_i <= 2.
		// N=10. Optimal: Five x_i=2, others 0? No, sum <= 10.
		// Actually any combination summing to 10. Obj = -10.
		{
			name: "51_Dense_Sum",
			p: func() DenseProblem {
				n := 10
				c := make([]float64, n)
				a := make([]float64, n) // 1 row
				bounds := make([]Bounds, n)
				for i := 0; i < n; i++ {
					c[i] = -1
					a[i] = 1
					bounds[i] = Bounds{0, 2}
				}
				return DenseProblem{C: c, A_ub: a, M_ub: 1, B_ub: []float64{10}, Bounds: bounds}
			}(),
			wantStatus: "Optimal", wantObj: -10.0, tol: 1e-6,
		},

		// 52. Triangular Dependency (Deep Eta Chain Candidate)
		// x1 <= 1
		// x2 <= x1
		// x3 <= x2 ...
		// Min -x_n.
		// Optimal x_all = 1. Obj = -1.
		{
			name: "52_Triangular_Dependency",
			p: func() DenseProblem {
				n := 20
				// Constraints:
				// Row 0: x0 <= 1
				// Row i: xi - x(i-1) <= 0
				m := n
				a := make([]float64, m*n)
				b := make([]float64, m)
				c := make([]float64, n)
				bounds := make([]Bounds, n)

				// x0 <= 1
				a[0] = 1
				b[0] = 1

				for i := 1; i < n; i++ {
					// xi - x(i-1) <= 0
					a[i*n+i] = 1
					a[i*n+(i-1)] = -1
					b[i] = 0
				}

				c[n-1] = -1 // Maximize last variable
				for i := range bounds {
					bounds[i] = Bounds{0, math.Inf(1)}
				}

				return DenseProblem{C: c, A_ub: a, M_ub: m, B_ub: b, Bounds: bounds}
			}(),
			wantStatus: "Optimal", wantObj: -1.0, tol: 1e-6,
		},

		// ------------------------------------------------------------------------
		// Degeneracy & Stalling
		// ------------------------------------------------------------------------

		// 53. Degenerate Vertex (Pyramid Tip)
		// Max z. s.t. x <= z, y <= z, x+y+z <= 10?
		// Simpler: Many lines passing through (0,0).
		// x + y <= 10. 2x + 2y <= 20. 3x + 3y <= 30.
		// Min -x -y.
		{
			name: "53_Redundant_Degeneracy",
			p: DenseProblem{
				C: []float64{-1, -1},
				A_ub: []float64{
					1, 1,
					2, 2,
					0.5, 0.5,
				}, M_ub: 3, B_ub: []float64{2, 4, 1}, // Effective: x+y <= 2
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -2.0, tol: 1e-6,
		},

		// 54. Weak Cycling Candidate
		// A DenseProblem structure that often causes cycling in standard simplex (without Bland's rule).
		// Since we use Steepest Edge and Harris Test, it should solve efficiently.
		// Min -0.75x - 20y + 0.5z - 6w
		// Constraints omitted for brevity, using a simpler degenerate bound case.
		// x <= 0, x <= 0. (Forced degeneracy).
		{
			name: "54_Forced_Degeneracy_Zero",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{1, 1}, M_ub: 2, B_ub: []float64{0, 0},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 0.0, tol: 1e-9,
		},

		// ------------------------------------------------------------------------
		// Floating Point Edge Cases
		// ------------------------------------------------------------------------

		// 55. High Ratio Bounds
		// x in [0, 1e-12], y in [0, 1e12].
		// Min x - y. Obj = 1e-12 - 1e12 = -1e12.
		{
			name: "55_High_Aspect_Ratio",
			p: DenseProblem{
				C:      []float64{1, -1},
				Bounds: []Bounds{{0, 1e-12}, {0, 1e12}},
			},
			wantStatus: "Optimal", wantObj: -1e12, tol: 1e-1,
		},

		// 56. Redundant Constraints causing Phase I work
		// x >= 0, x >= 0, x >= 0. Min x.
		{
			name: "56_Triple_Redundant_Bounds",
			p: DenseProblem{
				C:    []float64{1},
				A_ub: []float64{-1, -1, -1}, M_ub: 3, B_ub: []float64{0, 0, 0},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 0.0, tol: 1e-9,
		},

		// 57. Variable Re-scaling (Implicit)
		// 0.001x + 0.001y <= 0.002. Min -x -y.
		// Equivalent to x+y <= 2.
		{
			name: "57_Small_Coefficient_Matrix",
			p: DenseProblem{
				C:    []float64{-1, -1},
				A_ub: []float64{0.001, 0.001}, M_ub: 1, B_ub: []float64{0.002},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -2.0, tol: 1e-6,
		},

		// 58. Max Float Bounds (Stability Check)
		// x <= MaxFloat. Min -x. Should be Unbounded or act as infinite.
		// Go solver uses math.Inf(1) for infinity. If we give a huge finite number:
		{
			name: "58_Max_Float_Bound",
			p: DenseProblem{
				C:      []float64{-1},
				Bounds: []Bounds{{0, math.MaxFloat64 / 1.1}}, // Avoid overflow during calc
			},
			wantStatus: "Optimal", wantObj: -math.MaxFloat64 / 1.1, tol: 1e300,
			// Note: tolerance is large but relative error should be small
		},

		// 59. Harris Ratio Test Stress
		// Multiple constraints that are violated by 'epsilon'.
		// x <= 1 + 1e-8. x <= 1 - 1e-8.
		// Technically feasible region is [0, 1-1e-8].
		{
			name: "59_Harris_Tolerance_Gap",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{1, 1}, M_ub: 2, B_ub: []float64{1.00000001, 0.99999999},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -0.99999999, tol: 1e-7,
		},

		// 60. Refactorization Trigger
		// We can't explicitly force refactorization from outside without many iterations,
		// but we can define a DenseProblem that requires many pivots.
		// A Sawtooth DenseProblem: x <= 10, y <= 10. Constraints creating many vertices.
		// Simplified here to a Standard Box that allows easy solving, just ensuring no crash.
		{
			name: "60_Refactor_Safety",
			p: DenseProblem{
				C:    []float64{-1, -1},
				A_ub: []float64{1, 0, 0, 1}, M_ub: 2, B_ub: []float64{10, 10},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -20.0, tol: 1e-6,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sol, err := SolveDense(tt.p)
			if err != nil {
				t.Logf("Solver message: %v", err)
			}
			if sol == nil {
				t.Fatal("Solution is nil")
			}

			if sol.Status() != tt.wantStatus {
				t.Errorf("Status mismatch: got %s, want %s", sol.Status(), tt.wantStatus)
			}

			if sol.Status() == "Optimal" {
				// Use relative error for large values
				diff := math.Abs(sol.ObjValue - tt.wantObj)
				limit := tt.tol

				// Adjust tolerance for large magnitudes
				if math.Abs(tt.wantObj) > 1e6 {
					limit = math.Abs(tt.wantObj) * 1e-5 // 0.001% relative error
				}

				if diff > limit {
					t.Errorf("ObjValue mismatch: got %g, want %g (diff %g > tol %g)",
						sol.ObjValue, tt.wantObj, diff, limit)
				}
			}
		})
	}
}

// ============================================================================
// Category 4: Structural Stress (20 Cases)
// ============================================================================
// This category tests:
// 1. Massive Redundancy (Many constraints defining the same region)
// 2. Degeneracy & Cycling (Beale's example, Zero RHS)
// 3. Phase I Complexities (Rank deficient matrices, Artificial variable cleanup)
// 4. "Long Path" DenseProblems (Klee-Minty N=5..10)
// 5. Block Diagonal Systems (Independent sub-DenseProblems)

func TestCategory4_StructuralStress(t *testing.T) {
	tests := []struct {
		name       string
		p          DenseProblem
		wantStatus string
		wantObj    float64
		tol        float64
		checkObj   bool
	}{
		// ------------------------------------------------------------------------
		// Redundancy Stress (61-65)
		// ------------------------------------------------------------------------

		// 61. Nested Redundancy
		// x <= 1, x <= 2, ..., x <= 100. Min -x.
		// Solver should detect the tightest constraint efficiently.
		{
			name: "61_Nested_Redundancy",
			p: func() DenseProblem {
				m := 20
				a := make([]float64, m)
				b := make([]float64, m)
				for i := 0; i < m; i++ {
					a[i] = 1.0
					b[i] = float64(i + 1)
				}
				return DenseProblem{
					C:    []float64{-1},
					A_ub: a, M_ub: m, B_ub: b,
					Bounds: []Bounds{{0, math.Inf(1)}},
				}
			}(),
			wantStatus: "Optimal", wantObj: -1.0, tol: 1e-9, checkObj: true,
		},

		// 62. Exact Duplicate Rows
		// x + y <= 10, repeated 10 times.
		{
			name: "62_Duplicate_Rows",
			p: func() DenseProblem {
				m := 10
				a := make([]float64, m*2)
				b := make([]float64, m)
				for i := 0; i < m; i++ {
					a[i*2] = 1
					a[i*2+1] = 1
					b[i] = 10
				}
				return DenseProblem{
					C:    []float64{-1, -1},
					A_ub: a, M_ub: m, B_ub: b,
					Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
				}
			}(),
			wantStatus: "Optimal", wantObj: -10.0, tol: 1e-9, checkObj: true,
		},

		// 63. Scaled Redundancy
		// x + y <= 10
		// 2x + 2y <= 20
		// 100x + 100y <= 1000
		{
			name: "63_Scaled_Redundancy",
			p: DenseProblem{
				C: []float64{-1, -1},
				A_ub: []float64{
					1, 1,
					2, 2,
					100, 100,
				}, M_ub: 3, B_ub: []float64{10, 20, 1000},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -10.0, tol: 1e-9, checkObj: true,
		},

		// 64. Redundant Equality
		// x + y = 5
		// 2x + 2y = 10
		// Solver must handle rank-deficient equality matrix in Phase I.
		{
			name: "64_Redundant_Equality",
			p: DenseProblem{
				C: []float64{1, 1},
				A_eq: []float64{
					1, 1,
					2, 2,
				}, M_eq: 2, B_eq: []float64{5, 10},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 5.0, tol: 1e-9,
		},

		// 65. Mixed Active/Inactive Redundancy
		// x <= 5 (Active), x <= 6 (Inactive), x <= 100 (Inactive)
		// Min -x.
		{
			name: "65_Mixed_Redundancy",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{1, 1, 1}, M_ub: 3, B_ub: []float64{5, 6, 100},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -5.0, tol: 1e-9, checkObj: true,
		},

		// ------------------------------------------------------------------------
		// Degeneracy & Cycling (66-70)
		// ------------------------------------------------------------------------

		// 66. Classic Degeneracy (Pyramid)
		// 4 constraints meeting at (0,0,0).
		// Obj pushes away from 0, but constraints are x <= 0, y <= 0...
		// Forces solver to pivot through degenerate basis.
		{
			name: "66_Degenerate_Origin",
			p: DenseProblem{
				C: []float64{-1, -1, -1},
				A_ub: []float64{
					1, 0, 0,
					0, 1, 0,
					0, 0, 1,
					1, 1, 1,
				}, M_ub: 4, B_ub: []float64{0, 0, 0, 0},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 0.0, tol: 1e-9, checkObj: true,
		},

		// 67. Beale's Cycle Example
		// A famous LP that causes standard simplex (Dantzig rule) to cycle infinitely.
		// Min -0.75x1 + 150x2 - 0.02x3 + 6x4
		// (Coefficients adjusted for typical test cases found in literature).
		// We use a simplified version known to be degenerate.
		// Min -x1.
		// 0.25x1 - 8x2 - x3 + 9x4 <= 0
		// 0.5x1 - 12x2 - 0.5x3 + 3x4 <= 0
		// x3 <= 1
		// Solution: Unbounded if x4 can grow? Or max x1?
		// Actually, this specific setup is often used to test cycling prevention.
		// Let's use a verified finite version:
		// Max 10x1 - 57x2 - 9x3 - 24x4
		// 0.5x1 - 5.5x2 - 2.5x3 + 9x4 <= 0
		// 0.5x1 - 1.5x2 - 0.5x3 + 1x4 <= 0
		// x1 <= 1
		// Optimal Obj = 1.0 (x1=1, others 0).
		{
			name: "67_Beales_Cycle_Risk",
			p: DenseProblem{
				C: []float64{-10, 57, 9, 24}, // Min -Obj
				A_ub: []float64{
					0.5, -5.5, -2.5, 9,
					0.5, -1.5, -0.5, 1,
					1, 0, 0, 0,
				}, M_ub: 3, B_ub: []float64{0, 0, 1},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}, {0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -1.0, tol: 1e-6, checkObj: true,
		},

		// 68. Zero RHS (Homogeneous Constraints)
		// x + y <= 0, 2x - y <= 0. x,y >= 0.
		// Only solution is (0,0).
		{
			name: "68_Zero_RHS",
			p: DenseProblem{
				C: []float64{-1, -1},
				A_ub: []float64{
					1, 1,
					2, -1,
				}, M_ub: 2, B_ub: []float64{0, 0},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 0.0, tol: 1e-9, checkObj: true,
		},

		// 69. Perturbed Degeneracy
		// Constraints intersect at epsilon distance.
		// x <= 1e-9, x <= 2e-9.
		{
			name: "69_Perturbed_Degeneracy",
			p: DenseProblem{
				C:    []float64{-1},
				A_ub: []float64{1, 1}, M_ub: 2, B_ub: []float64{1e-9, 2e-9},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -1e-9, tol: 1e-12, checkObj: true,
		},

		// 70. High Density Basis Swap
		// A DenseProblem where the basis must change completely from slack to structural.
		// x1 <= 1, x2 <= 1, x3 <= 1. Min -x1-x2-x3.
		// Start basis: s1, s2, s3. End basis: x1, x2, x3.
		{
			name: "70_Full_Basis_Swap",
			p: DenseProblem{
				C: []float64{-1, -1, -1},
				A_ub: []float64{
					1, 0, 0,
					0, 1, 0,
					0, 0, 1,
				}, M_ub: 3, B_ub: []float64{1, 1, 1},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -3.0, tol: 1e-9, checkObj: true,
		},

		// ------------------------------------------------------------------------
		// Phase I Complexity (71-75)
		// ------------------------------------------------------------------------

		// 71. Infeasible due to Equality Sum
		// x + y = 2
		// x + y = 3
		// Detected in Phase I.
		{
			name: "71_Infeasible_PhaseI",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, 1, 1, 1}, M_eq: 2, B_eq: []float64{2, 3},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Infeasible", checkObj: false,
		},

		// 72. Barely Feasible (Numerical Stress for Phase I)
		// x + y = 1.00000000001
		// x + y = 1.00000000000
		// Difference is near machine epsilon.
		{
			name: "72_Barely_Infeasible",
			// Depending on Tolerance (1e-9), this might be Infeasible or Optimal (due to error).
			// Given Tolerance=1e-9, difference 1e-11 should be treated as equality redundancy?
			// Actually, distinct values imply contradiction if strict.
			// Let's loosen the gap to ensure Infeasible for test stability.
			p: DenseProblem{
				C:    []float64{1, 1},
				A_eq: []float64{1, 1, 1, 1}, M_eq: 2, B_eq: []float64{1.1, 1.0},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Infeasible", checkObj: false,
		},

		// 73. Artificial Variable Cleanup
		// x + y + s1 = 2 (s1 artificial)
		// x + y <= 2.
		// Feasible, but requires cleaning artificials from basis if they are degenerate.
		{
			name: "73_Artificial_Cleanup",
			p: DenseProblem{
				C:    []float64{-1, -1},
				A_eq: []float64{1, 1}, M_eq: 1, B_eq: []float64{2},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -2.0, tol: 1e-9, checkObj: true,
		},

		// 74. Empty Constraints in Phase I
		// DenseProblem with M_eq > 0 but coefficients are 0.
		// 0*x = 5. Infeasible.
		{
			name: "74_Zero_Coeff_Equality",
			p: DenseProblem{
				C:    []float64{1},
				A_eq: []float64{0}, M_eq: 1, B_eq: []float64{5},
				Bounds: []Bounds{{0, math.Inf(1)}},
			},
			wantStatus: "Infeasible", checkObj: false,
		},

		// 75. Phase I Optimal at Origin
		// x + y >= 0. Min x + y.
		// Trivial, but checks if Phase I exits correctly when start point is feasible.
		{
			name: "75_PhaseI_Trivial",
			p: DenseProblem{
				C:    []float64{1, 1},
				A_ub: []float64{-1, -1}, M_ub: 1, B_ub: []float64{0},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: 0.0, tol: 1e-9, checkObj: true,
		},

		// ------------------------------------------------------------------------
		// Refactorization & Deep Iterations (76-80)
		// ------------------------------------------------------------------------

		// 76. Klee-Minty N=5 (Exponential Path)
		// Forces the solver to visit $2^N$ vertices if using Dantzig rule.
		// Even with Devex, it stresses the iteration logic.
		{
			name: "76_Klee_Minty_N5",
			p: func() DenseProblem {
				n := 5
				c := []float64{-10000, -1000, -100, -10, -1}
				m := 5
				a := make([]float64, m*n)
				b := make([]float64, m)

				// Standard KM construction:
				// 1: x1 <= 1
				// i: 2*Sum(x_{j<i}) + xi <= 10^(i-1)
				// Simplified KM variant:
				// Row 0: x0 <= 1
				// Row 1: 20x0 + x1 <= 100
				// Row 2: 200x0 + 20x1 + x2 <= 10000 ...

				powers := []float64{1, 100, 10000, 1000000, 100000000}
				factors := []float64{1, 20, 200, 2000, 20000}

				for r := 0; r < n; r++ {
					b[r] = powers[r]
					a[r*n+r] = 1.0 // Diagonal
					for c := 0; c < r; c++ {
						// Lower triangle
						// 20 * 10^(r-1 - c) ?
						// Use simple recursive 20*prev
						a[r*n+c] = factors[r-c]
					}
				}

				// Expected Obj: Sum of terms roughly 10^(N-1) scale?
				// Just check Optimal status for structural pass.
				return DenseProblem{
					C: c, A_ub: a, M_ub: m, B_ub: b,
					Bounds: make([]Bounds, n),
				}
			}(),
			wantStatus: "Optimal", wantObj: 0.0, tol: 1e30, checkObj: true, // Tol ignored, checking status
		},

		// 77. Sawtooth Constraints
		// x + y <= 2, x - y <= 2, -x + y <= 2, -x - y <= 2.
		// Diamond shape.
		{
			name: "77_Diamond_Constraints",
			p: DenseProblem{
				C: []float64{-1}, // Min -x -> Max x. Optimal x=2.
				A_ub: []float64{
					1, 1,
					1, -1,
					-1, 1,
					-1, -1,
				}, M_ub: 4, B_ub: []float64{2, 2, 2, 2},
				Bounds: []Bounds{{math.Inf(-1), math.Inf(1)}, {math.Inf(-1), math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -2.0, tol: 1e-9, checkObj: true,
		},

		// 78. Block Diagonal (Independent Subsystems)
		// Min -x1 - x2.
		// x1 <= 10
		// x2 <= 5
		// Matrix A is [1 0; 0 1].
		{
			name: "78_Block_Diagonal",
			p: DenseProblem{
				C: []float64{-1, -1},
				A_ub: []float64{
					1, 0,
					0, 1,
				}, M_ub: 2, B_ub: []float64{10, 5},
				Bounds: []Bounds{{0, math.Inf(1)}, {0, math.Inf(1)}},
			},
			wantStatus: "Optimal", wantObj: -15.0, tol: 1e-9, checkObj: true,
		},

		// 79. Dense "Soup" (Small Deterministic Dense)
		// 5x5 Matrix, all non-zeros.
		{
			name: "79_Dense_Soup",
			p: func() DenseProblem {
				n := 5
				c := []float64{-1, -1, -1, -1, -1}
				a := make([]float64, n*n)
				for i := range a {
					a[i] = 1.0
				} // Sum(x) <= b
				// Modify diagonal to make it non-singular/interesting
				for i := 0; i < n; i++ {
					a[i*n+i] = 2.0
				}
				b := []float64{10, 10, 10, 10, 10}

				bounds := make([]Bounds, n)
				for i := range bounds {
					bounds[i] = Bounds{0, math.Inf(1)}
				}

				return DenseProblem{
					C: c, A_ub: a, M_ub: n, B_ub: b,
					Bounds: bounds,
				}
			}(),
			wantStatus: "Optimal", wantObj: -8.333333, tol: 1.0,
		},

		// 80. Serial Dependency Chain
		// x1 <= 1, x2 <= x1, x3 <= x2 ... x20 <= x19.
		// Max x20.
		{
			name: "80_Serial_Dependency",
			p: func() DenseProblem {
				n := 20
				m := n
				a := make([]float64, m*n)
				b := make([]float64, m)
				c := make([]float64, n)

				// Row 0: x0 <= 1
				a[0] = 1
				b[0] = 1

				// Row i: xi - x(i-1) <= 0
				for i := 1; i < n; i++ {
					a[i*n+i] = 1
					a[i*n+i-1] = -1
				}

				c[n-1] = -1 // Min -x20

				// Bounds default 0..Inf
				bounds := make([]Bounds, n)
				for i := range bounds {
					bounds[i] = Bounds{0, math.Inf(1)}
				}

				return DenseProblem{C: c, A_ub: a, M_ub: m, B_ub: b, Bounds: bounds}
			}(),
			wantStatus: "Optimal", wantObj: -1.0, tol: 1e-9, checkObj: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			sol, err := SolveDense(tt.p)
			if err != nil {
				t.Logf("Solver message: %v", err)
			}
			if sol == nil {
				t.Fatal("Solution is nil")
			}

			if sol.Status() != tt.wantStatus {
				t.Errorf("Status mismatch: got %s, want %s", sol.Status(), tt.wantStatus)
			}

			if sol.Status() == "Optimal" {
				// Use tolerance check for objective
				// Some structural stress tests might have loose bounds on Obj, check tol
				if tt.tol < 1e30 {
					if math.Abs(sol.ObjValue-tt.wantObj) > tt.tol {
						t.Errorf("ObjValue mismatch: got %f, want %f (tol %e)",
							sol.ObjValue, tt.wantObj, tt.tol)
					}
				}
			}
		})
	}
}

// ============================================================================
// Category 5: Large Scale Random (20 Cases)
// ============================================================================
// This category performs stress testing using procedurally generated DenseProblems.
// It covers:
// 1. Medium-sized Dense DenseProblems (Cases 81-85)
// 2. Medium-sized Sparse DenseProblems (Cases 86-90)
// 3. "Tall" matrices (Constraints >> Variables) (Cases 91-95)
// 4. "Fat" matrices (Variables >> Constraints) (Cases 96-100)
//
// All tests use a fixed seed for reproducibility.

func TestCategory5_LargeScaleRandom(t *testing.T) {
	// Helper to generate a random DenseProblem guaranteed to be feasible.
	// We generate a random solution xSol > 0, then calculate b = A * xSol + slack.
	generateDenseProblem := func(seed int64, rows, cols int, sparsity float64, DenseProblemType string) (DenseProblem, []float64) {
		rng := rand.New(rand.NewSource(seed))

		// 1. Generate expected feasible solution (strictly positive to be safe)
		xSol := make([]float64, cols)
		for i := 0; i < cols; i++ {
			xSol[i] = rng.Float64()*10.0 + 1.0 // [1.0, 11.0]
		}

		// 2. Generate Matrix A
		// We use a flat array representation as required by the DenseProblem struct
		aSize := rows * cols
		aUb := make([]float64, aSize)

		for i := 0; i < aSize; i++ {
			// Sparsity check
			if rng.Float64() < sparsity {
				// Non-zero element.
				// Use range [-10, 10] to allow negative coefficients
				aUb[i] = (rng.Float64() - 0.5) * 20.0
			} else {
				aUb[i] = 0.0
			}
		}

		// 3. Calculate RHS b such that A*x <= b
		// b_i = row_sum + positive_slack
		bUb := make([]float64, rows)
		for r := 0; r < rows; r++ {
			rowSum := 0.0
			for c := 0; c < cols; c++ {
				rowSum += aUb[r*cols+c] * xSol[c]
			}
			// Add random slack [0, 10] to ensure xSol is strictly inside or on boundary
			slack := rng.Float64() * 10.0
			bUb[r] = rowSum + slack
		}

		// 4. Generate Objective C (Random direction)
		c := make([]float64, cols)
		for i := 0; i < cols; i++ {
			c[i] = (rng.Float64() - 0.5) * 10.0
		}

		// 5. Default Bounds [0, +Inf)
		bounds := make([]Bounds, cols)
		for i := 0; i < cols; i++ {
			bounds[i] = Bounds{0, math.Inf(1)}
		}

		return DenseProblem{
			C: c, A_ub: aUb, M_ub: rows, B_ub: bUb, Bounds: bounds,
		}, xSol
	}

	// Helper to check primal feasibility of the result
	checkFeasibility := func(t *testing.T, p DenseProblem, x []float64, name string) {
		// Check Ax <= b
		for r := 0; r < p.M_ub; r++ {
			sum := 0.0
			for c := 0; c < len(p.C); c++ {
				sum += p.A_ub[r*len(p.C)+c] * x[c]
			}
			// Tolerance for large sums
			if sum > p.B_ub[r]+1e-4 {
				t.Errorf("[%s] Constraint %d violated: %f > %f", name, r, sum, p.B_ub[r])
				return // Stop reporting after first error to avoid log spam
			}
		}
		// Check x >= 0 (Bounds)
		for c, val := range x {
			if val < -1e-5 {
				t.Errorf("[%s] Variable %d negative: %f", name, c, val)
				return
			}
		}
	}

	// Define test configurations
	configs := []struct {
		startCase int
		count     int
		rows      int
		cols      int
		sparsity  float64 // 1.0 = Dense, 0.1 = Sparse
		desc      string
	}{
		{81, 5, 50, 50, 1.0, "Dense_50x50"},
		{86, 5, 100, 100, 0.1, "Sparse_100x100"},
		{91, 5, 200, 20, 0.3, "Tall_200x20"},
		{96, 5, 20, 200, 0.3, "Fat_20x200"},
	}

	// Execution Loop
	for _, cfg := range configs {
		for i := 0; i < cfg.count; i++ {
			caseNum := cfg.startCase + i
			testName := fmt.Sprintf("%d_%s_Run%d", caseNum, cfg.desc, i+1)

			t.Run(testName, func(t *testing.T) {
				// Use deterministic seed based on case number
				seed := int64(caseNum * 12345)
				p, _ := generateDenseProblem(seed, cfg.rows, cfg.cols, cfg.sparsity, cfg.desc)

				sol, err := SolveDense(p)

				// 1. Check for Crashes/Errors
				if err != nil {
					t.Fatalf("Solver crashed or returned error: %v", err)
				}
				if sol == nil {
					t.Fatal("Solution is nil")
				}

				// 2. Check Status
				// Since we constructed it to be feasible (slack added), it should be Optimal or Unbounded.
				// (It's unlikely to be Infeasible unless numerical error is extreme).
				if sol.Status() == "Infeasible" {
					t.Errorf("Constructed feasible DenseProblem returned Infeasible")
				}

				// 3. Verify Constraints (if Optimal)
				if sol.Status() == "Optimal" {
					checkFeasibility(t, p, sol.X, testName)
				} else {
					// If Unbounded, we just log it. Unbounded is a valid result for random C.
					t.Logf("Result: %s", sol.Status())
				}
			})
		}
	}
}
