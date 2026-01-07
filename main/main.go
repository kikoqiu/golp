package main

import (
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	// Replace "your-module/golp" with the actual import path of your golp package
	"github.com/kikoqiu/golp"
)

// ============================================================================
// CONFIGURATION & TYPES
// ============================================================================

// CLIConfig holds command line arguments.
type CLIConfig struct {
	FilePath string
	Format   string
}

// OutputSchema defines the standard structure for JSON serialization.
type OutputSchema struct {
	Timestamp      string             `json:"timestamp"`
	Filename       string             `json:"filename"`
	Status         string             `json:"status"`
	ObjectiveValue float64            `json:"objective_value"`
	Variables      map[string]float64 `json:"variables,omitempty"`
	ExecutionTime  string             `json:"execution_time"`
}

// ============================================================================
// MAIN ENTRY POINT
// ============================================================================

func main() {
	// 1. Parse Command Line Arguments
	config := parseFlags()

	// 2. Load MPS File
	start := time.Now()

	// Ensure file exists
	if _, err := os.Stat(config.FilePath); os.IsNotExist(err) {
		fatalf("Error: File not found: %s", config.FilePath)
	}

	fmt.Fprintf(os.Stderr, "Loading MPS file: %s...\n", config.FilePath)
	problem, err := golp.LoadMPSFromPath(config.FilePath)
	if err != nil {
		fatalf("Error parsing MPS file: %v", err)
	}

	// 3. Solve the Problem
	fmt.Fprintf(os.Stderr, "Solving (%d vars, %d constraints)...\n", len(problem.C), problem.M_eq+problem.M_ub)
	solution, err := golp.SolveSparse(problem)
	if err != nil {
		fatalf("Error solving problem: %v", err)
	}

	duration := time.Since(start)

	// 4. Generate Output Data
	outData := buildOutput(config.FilePath, solution, duration)

	// 5. Render Output based on Format
	switch config.Format {
	case "json":
		renderJSON(outData)
	case "csv":
		renderCSV(outData)
	case "human":
		renderHuman(outData)
	default:
		fatalf("Unknown format: %s. Use 'json', 'csv', or 'human'.", config.Format)
	}
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

func parseFlags() CLIConfig {
	// Define flags
	formatPtr := flag.String("format", "human", "Output format: json, csv, human")

	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "Usage: %s [options] <file.mps>\n", os.Args[0])
		fmt.Fprintf(os.Stderr, "\nOptions:\n")
		flag.PrintDefaults()
	}

	flag.Parse()

	// Get positional argument (the file path)
	args := flag.Args()
	if len(args) < 1 {
		flag.Usage()
		os.Exit(1)
	}

	return CLIConfig{
		FilePath: args[0],
		Format:   *formatPtr,
	}
}

func buildOutput(path string, sol *golp.Solution, duration time.Duration) OutputSchema {
	// Note: Since the Problem struct in the previous definition doesn't store
	// variable names from the MPS file, we generate synthetic names (x_0, x_1...).
	vars := make(map[string]float64)
	if sol.X != nil {
		for i, val := range sol.X {
			name := fmt.Sprintf("x_%d", i)
			vars[name] = val
		}
	}

	return OutputSchema{
		Timestamp:      time.Now().Format(time.RFC3339),
		Filename:       filepath.Base(path),
		Status:         sol.Status(),
		ObjectiveValue: sol.ObjValue,
		Variables:      vars,
		ExecutionTime:  duration.String(),
	}
}

// fatalf prints an error message to stderr and exits with code 1.
func fatalf(format string, args ...interface{}) {
	fmt.Fprintf(os.Stderr, format+"\n", args...)
	os.Exit(1)
}

// ============================================================================
// RENDERERS
// ============================================================================

func renderJSON(data OutputSchema) {
	encoder := json.NewEncoder(os.Stdout)
	encoder.SetIndent("", "  ")
	if err := encoder.Encode(data); err != nil {
		fatalf("Error encoding JSON: %v", err)
	}
}

func renderCSV(data OutputSchema) {
	w := csv.NewWriter(os.Stdout)
	defer w.Flush()

	// Header section for Metadata
	w.Write([]string{"# METADATA", "VALUE"})
	w.Write([]string{"Filename", data.Filename})
	w.Write([]string{"Status", data.Status})
	w.Write([]string{"Objective", fmt.Sprintf("%f", data.ObjectiveValue)})
	w.Write([]string{"ExecutionTime", data.ExecutionTime})
	w.Write([]string{}) // Empty line

	// Variables section
	w.Write([]string{"VARIABLE", "VALUE"})

	// Note: Map iteration order is random in Go.
	// For CSV, it's often better to sort, but for simplicity here we iterate.
	// (In a real app, you would sort by index).
	for i := 0; i < len(data.Variables); i++ {
		key := fmt.Sprintf("x_%d", i)
		val := data.Variables[key]
		w.Write([]string{key, fmt.Sprintf("%.9f", val)})
	}
}

func renderHuman(data OutputSchema) {
	fmt.Println("========================================")
	fmt.Printf(" SOLVER RESULTS: %s\n", data.Filename)
	fmt.Println("========================================")
	fmt.Printf(" Status:         %s\n", data.Status)
	fmt.Printf(" Objective Value: %.6f\n", data.ObjectiveValue)
	fmt.Printf(" Execution Time:  %s\n", data.ExecutionTime)
	fmt.Println("----------------------------------------")

	if len(data.Variables) > 0 {
		fmt.Println(" Variables:")
		// Printing only non-zero variables for brevity in human view is a common practice,
		// but here we print all or limit to a reasonable number if huge.
		count := 0
		limit := 50 // Avoid flooding terminal if problem is huge

		for i := 0; i < len(data.Variables); i++ {
			key := fmt.Sprintf("x_%d", i)
			val := data.Variables[key]

			// Optional: Only print non-zeros
			// if math.Abs(val) < 1e-9 { continue }

			fmt.Printf("   %-10s = % .6f\n", key, val)
			count++
			if count >= limit {
				fmt.Printf("   ... (%d more variables hidden)\n", len(data.Variables)-limit)
				break
			}
		}
	} else {
		fmt.Println(" No variables to display (Infeasible or Unbounded?)")
	}
	fmt.Println("========================================")
}
