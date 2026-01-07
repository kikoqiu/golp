package golp

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
)

// LoadMPSFromPath reads an MPS file from disk and returns a SparseProblem.
func LoadMPSFromPath(path string) (SparseProblem, error) {
	f, err := os.Open(path)
	if err != nil {
		return SparseProblem{}, err
	}
	defer f.Close()
	return LoadMPS(f)
}

// LoadMPS parses an MPS formatted input and constructs a SparseProblem.
// Note: This reader handles standard MPS sections: NAME, ROWS, COLUMNS, RHS, BOUNDS.
// RANGES are not currently supported in this implementation.
// 'G' (>=) rows are converted to '<=' by negating coefficients and RHS.
func LoadMPS(r io.Reader) (SparseProblem, error) {
	scanner := bufio.NewScanner(r)

	// Temporary data structures
	type rowDef struct {
		index int    // internal index within its type (eq or ub)
		typ   string // "E", "L", "G", "N"
	}

	rowMap := make(map[string]rowDef) // Map row name -> definition
	colMap := make(map[string]int)    // Map col name -> index
	var colNames []string             // Keep order of columns

	// Sparse matrix triples storage: (rowIndex, colIndex, value)
	type element struct {
		rowName string
		colName string
		val     float64
	}
	var elements []element

	// RHS storage: rowName -> value
	rhsMap := make(map[string]float64)

	// Bounds storage: colName -> Bound info
	type boundUpdate struct {
		typ string
		val float64
	}
	boundsMap := make(map[string][]boundUpdate)

	objRowName := ""
	currentSection := ""

	// Parsing loop
	for scanner.Scan() {
		line := scanner.Text()
		// Skip comments
		if strings.HasPrefix(line, "*") {
			continue
		}
		// Handle empty lines
		if strings.TrimSpace(line) == "" {
			continue
		}

		// MPS fields are fixed width, but many modern files are free-format.
		// We use Fields() to handle both spaces and tabs.
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}

		// Check for section headers (start at column 0 in strict MPS, but checking field 0 is robust)
		// Usually headers don't have leading whitespace in strict format, but Fields() eats it.
		// However, in MPS, data lines typically start with whitespace.
		firstWord := fields[0]
		if !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "\t") {
			// Likely a section header
			currentSection = firstWord
			if currentSection == "ENDATA" {
				break
			}
			continue
		}

		switch currentSection {
		case "ROWS":
			if len(fields) < 2 {
				return SparseProblem{}, fmt.Errorf("invalid ROWS line: %s", line)
			}
			typ := fields[0]
			name := fields[1]

			if typ == "N" {
				if objRowName == "" {
					objRowName = name // First N row is usually the objective
				}
			} else {
				rowMap[name] = rowDef{typ: typ, index: -1} // Index assigned later
			}

		case "COLUMNS":
			// Standard format: [Field1: Ignored] [Field2: ColName] [Field3: RowName] [Field4: Val] [Field5: RowName] [Field6: Val]
			// But using strings.Fields, indices depend on content.
			// Usually: ColName RowName Val (RowName Val)
			if len(fields) < 3 {
				continue
			}
			colName := fields[0]

			// Register column if new
			if _, exists := colMap[colName]; !exists {
				colMap[colName] = len(colNames)
				colNames = append(colNames, colName)
			}

			// Read pairs
			for i := 1; i < len(fields); i += 2 {
				if i+1 >= len(fields) {
					break
				}
				rowName := fields[i]
				valStr := fields[i+1]
				val, err := strconv.ParseFloat(valStr, 64)
				if err != nil {
					return SparseProblem{}, fmt.Errorf("invalid float in COLUMNS: %s", valStr)
				}
				elements = append(elements, element{rowName, colName, val})
			}

		case "RHS":
			// Format: [Field1: RHSName(Ignored)] [Field2: RowName] [Field3: Val] ...
			if len(fields) < 3 {
				continue
			}
			// We iterate pairs starting from field 1
			for i := 1; i < len(fields); i += 2 {
				if i+1 >= len(fields) {
					break
				}
				rowName := fields[i]
				valStr := fields[i+1]
				val, err := strconv.ParseFloat(valStr, 64)
				if err != nil {
					return SparseProblem{}, fmt.Errorf("invalid float in RHS: %s", valStr)
				}
				rhsMap[rowName] = val
			}

		case "BOUNDS":
			// Format: [Type] [BndName(Ignored)] [ColName] [Val]
			if len(fields) < 3 {
				continue
			}
			bType := fields[0]
			colName := fields[2]

			val := 0.0
			if len(fields) >= 4 {
				if v, err := strconv.ParseFloat(fields[3], 64); err == nil {
					val = v
				}
			}

			boundsMap[colName] = append(boundsMap[colName], boundUpdate{bType, val})

		case "RANGES":
			// Not implemented for this simplified solver
			continue
		}
	}

	if err := scanner.Err(); err != nil {
		return SparseProblem{}, err
	}

	// ==========================================================
	// Convert to SparseProblem Struct
	// ==========================================================

	n := len(colNames)

	// 1. Separate Eq and Ub rows and assign indices
	mEq := 0
	mUb := 0

	// Re-map rowMap to include final indices
	finalRowMap := make(map[string]rowDef)
	for name, def := range rowMap {
		if def.typ == "E" {
			finalRowMap[name] = rowDef{index: mEq, typ: "E"}
			mEq++
		} else if def.typ == "L" || def.typ == "G" {
			finalRowMap[name] = rowDef{index: mUb, typ: def.typ}
			mUb++
		}
	}

	// 2. Initialize structures
	c := make([]float64, n)
	var aEq []Entry
	bEq := make([]float64, mEq)
	var aUb []Entry
	bUb := make([]float64, mUb)

	// 3. Fill Matrix and Objective
	for _, el := range elements {
		colIdx := colMap[el.colName]

		if el.rowName == objRowName {
			c[colIdx] += el.val
			continue
		}

		rDef, exists := finalRowMap[el.rowName]
		if !exists {
			// Row might be a free row (N) that isn't the objective, ignore.
			continue
		}

		if rDef.typ == "E" {
			// A_eq * x == b_eq
			aEq = append(aEq, Entry{Row: rDef.index, Col: colIdx, Val: el.val})
		} else if rDef.typ == "L" {
			// A_ub * x <= b_ub
			aUb = append(aUb, Entry{Row: rDef.index, Col: colIdx, Val: el.val})
		} else if rDef.typ == "G" {
			// MPS: ax >= b  -->  golp: -ax <= -b
			aUb = append(aUb, Entry{Row: rDef.index, Col: colIdx, Val: -el.val})
		}
	}

	// 4. Fill RHS
	for name, val := range rhsMap {
		rDef, exists := finalRowMap[name]
		if !exists {
			continue
		}

		if rDef.typ == "E" {
			bEq[rDef.index] = val
		} else if rDef.typ == "L" {
			bUb[rDef.index] = val
		} else if rDef.typ == "G" {
			// Flip sign for >= to <= conversion
			bUb[rDef.index] = -val
		}
	}

	// 5. Build Bounds
	// Default MPS bounds are 0 <= x < +Inf
	finalBounds := make([]Bounds, n)
	for i := 0; i < n; i++ {
		finalBounds[i] = Bounds{Lower: 0, Upper: math.Inf(1)}
	}

	for colName, updates := range boundsMap {
		idx, exists := colMap[colName]
		if !exists {
			continue
		}

		for _, u := range updates {
			switch u.typ {
			case "LO": // Lower bound
				finalBounds[idx].Lower = u.val
			case "UP": // Upper bound
				finalBounds[idx].Upper = u.val
			case "FX": // Fixed variable
				finalBounds[idx].Lower = u.val
				finalBounds[idx].Upper = u.val
			case "FR": // Free variable (-Inf, +Inf)
				finalBounds[idx].Lower = math.Inf(-1)
				finalBounds[idx].Upper = math.Inf(1)
			case "MI": // Minus infinity (Lower = -Inf)
				finalBounds[idx].Lower = math.Inf(-1)
			case "PL": // Plus infinity (Upper = +Inf)
				finalBounds[idx].Upper = math.Inf(1)
			}
		}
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
	}, nil
}
