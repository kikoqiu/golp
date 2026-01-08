package main

import (
	"bufio"
	"bytes"
	"context"
	_ "embed"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"html/template"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/kikoqiu/golp"
)

//go:embed report_template.html
var reportTemplateStr string

// ============================================================================
// CONFIGURATION & TYPES
// ============================================================================

type CLIConfig struct {
	InputPath  string
	OutputPath string
	Format     string
	Timeout    time.Duration
	IsWorker   bool
	WorkerFile string
	Reset      bool // New: Reset output file
	Threads    int  // New: Number of concurrent workers
}

type OutputSchema struct {
	Timestamp      string             `json:"timestamp"`
	Filename       string             `json:"filename"`
	Status         string             `json:"status"`
	ObjectiveValue float64            `json:"objective_value"`
	Variables      map[string]float64 `json:"variables,omitempty"`
	ExecutionTime  string             `json:"execution_time"`
	ExecutionSec   float64            `json:"execution_seconds"`
	ErrorMessage   string             `json:"error_message,omitempty"`
}

type ReportData struct {
	Title      string
	JSFileName string
}

// ============================================================================
// MAIN ENTRY POINT
// ============================================================================

func main() {
	config := parseFlags()

	// --- 1. WORKER MODE ---
	if config.IsWorker {
		runWorker(config.WorkerFile)
		return
	}

	// --- 2. CHECK INPUT TYPE ---
	info, err := os.Stat(config.InputPath)
	if os.IsNotExist(err) {
		fatalf("Error: Input path not found: %s", config.InputPath)
	}

	if info.IsDir() {
		// --- 3. DIRECTORY MODE ---
		runDirectoryMode(config)
	} else {
		// --- 4. SINGLE FILE MODE ---
		runSingleFileMode(config)
	}
}

// ============================================================================
// DIRECTORY MODE (Master)
// ============================================================================

func runDirectoryMode(config CLIConfig) {
	// 1. Reset Logic
	if config.Reset {
		fmt.Printf("Reset flag set. Removing existing output file: %s\n", config.OutputPath)
		os.Remove(config.OutputPath)
	}

	// 2. Collect Tasks
	entries, err := os.ReadDir(config.InputPath)
	if err != nil {
		fatalf("Error reading directory: %v", err)
	}

	var tasks []string
	for _, entry := range entries {
		if !entry.IsDir() && strings.HasSuffix(strings.ToLower(entry.Name()), ".mps") {
			tasks = append(tasks, filepath.Join(config.InputPath, entry.Name()))
		}
	}

	if len(tasks) == 0 {
		fmt.Println("No .mps files found in directory.")
		return
	}

	// 3. Load Checkpoint (Resume)
	processedFiles := loadCheckpoint(config.OutputPath)

	fmt.Printf("Found %d tasks. Previously processed: %d. Saving to: %s\n", len(tasks), len(processedFiles), config.OutputPath)
	fmt.Printf("Concurrency: %d threads. Timeout: %v\n", config.Threads, config.Timeout)

	// 4. Open Output File
	outFile, err := os.OpenFile(config.OutputPath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		fatalf("Error opening output file: %v", err)
	}

	// 5. Execution Logic (Worker Pool)
	selfExe, err := os.Executable()
	if err != nil {
		fatalf("Error getting executable path: %v", err)
	}

	// Filter tasks that are already done
	var pendingTasks []string
	for _, t := range tasks {
		if !processedFiles[filepath.Base(t)] {
			pendingTasks = append(pendingTasks, t)
		}
	}

	totalPending := len(pendingTasks)
	if totalPending == 0 {
		fmt.Println("All tasks completed.")
		outFile.Close()
		generateReport(config.InputPath, config.OutputPath)
		return
	}

	// Channels for Worker Pool
	jobs := make(chan string, totalPending)
	results := make(chan OutputSchema, totalPending)
	var wg sync.WaitGroup

	// Start Workers
	for w := 0; w < config.Threads; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for taskPath := range jobs {
				// Run subprocess. If threads > 1, suppress individual progress bars (quiet=true)
				quietMode := config.Threads > 1
				// Note: currentIdx/total are only relevant for display in single-thread mode
				res := runSubprocess(selfExe, taskPath, config.Timeout, 0, 0, quietMode)
				results <- res
			}
		}()
	}

	// Push Jobs
	for _, t := range pendingTasks {
		jobs <- t
	}
	close(jobs)

	// Waiter Goroutine: Close results when all workers done
	go func() {
		wg.Wait()
		close(results)
	}()

	// 6. Collect Results & Update UI
	finishedCount := 0

	// Create a buffered writer for better performance
	writer := bufio.NewWriter(outFile)

	for res := range results {
		finishedCount++

		// Write to disk
		if resBytes, err := json.Marshal(res); err == nil {
			writer.Write(resBytes)
			writer.WriteByte('\n')
			writer.Flush() // Ensure data is safe
		} else {
			fmt.Printf("\nError marshalling result object: %v\n", err)
		}

		// Update UI
		if config.Threads > 1 {
			// Compact progress bar for multi-threaded mode
			pct := float64(finishedCount) / float64(totalPending) * 100
			fmt.Printf("\r[Progress: %d/%d (%.1f%%)] Last: %-20s | Status: %s   ",
				finishedCount, totalPending, pct,
				truncateString(res.Filename, 20),
				res.Status,
			)
		} else {
			// Single thread mode has already printed its detailed output in runSubprocess
		}
	}

	// Cleanup
	writer.Flush()
	outFile.Close()
	fmt.Println("\n\nDirectory processing complete.")

	// 7. Generate Report
	generateReport(config.InputPath, config.OutputPath)
}

func generateReport(inputDir, jsonlPath string) {
	fmt.Println("Generating HTML report...")

	absDir, _ := filepath.Abs(inputDir)
	dirName := filepath.Base(absDir)
	timestamp := time.Now().Format("20060102_150405")

	baseName := fmt.Sprintf("%s-%s", dirName, timestamp)
	jsFileName := baseName + ".js"
	htmlFileName := baseName + ".html"

	results, err := readAllResults(jsonlPath)
	if err != nil {
		fmt.Printf("Error reading results for report: %v\n", err)
		return
	}

	jsonBytes, err := json.Marshal(results)
	if err != nil {
		fmt.Printf("Error marshalling report data: %v\n", err)
		return
	}

	jsContent := fmt.Sprintf(
		"(function(){\n  if(window.loadBenchmarkData) {\n    window.loadBenchmarkData(\"%s\", %s);\n  }\n})();",
		baseName,
		string(jsonBytes),
	)

	if err := os.WriteFile(jsFileName, []byte(jsContent), 0644); err != nil {
		fmt.Printf("Error writing JS file: %v\n", err)
		return
	}

	tmpl, err := template.New("report").Parse(reportTemplateStr)
	if err != nil {
		fmt.Printf("Error parsing HTML template: %v\n", err)
		return
	}

	var htmlBuf bytes.Buffer
	reportData := ReportData{
		Title:      baseName,
		JSFileName: jsFileName,
	}

	if err := tmpl.Execute(&htmlBuf, reportData); err != nil {
		fmt.Printf("Error executing template: %v\n", err)
		return
	}

	if err := os.WriteFile(htmlFileName, htmlBuf.Bytes(), 0644); err != nil {
		fmt.Printf("Error writing HTML file: %v\n", err)
		return
	}

	fmt.Printf("Report generated:\n  - JS:   %s\n  - HTML: %s\n", jsFileName, htmlFileName)
}

func readAllResults(path string) ([]OutputSchema, error) {
	var results []OutputSchema
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	const maxCapacity = 1024 * 1024 * 10
	buf := make([]byte, maxCapacity)
	scanner.Buffer(buf, maxCapacity)

	for scanner.Scan() {
		line := scanner.Bytes()
		jsonStart := extractJSON(line)
		if jsonStart == nil {
			continue
		}
		var res OutputSchema
		if err := json.Unmarshal(jsonStart, &res); err == nil {
			results = append(results, res)
		}
	}
	return results, scanner.Err()
}

// runSubprocess executes the worker.
// If quiet=true, it suppresses the per-second ticker output (for multi-threaded mode).
func runSubprocess(exePath, taskPath string, timeout time.Duration, currentIdx, total int, quiet bool) OutputSchema {
	var ctx context.Context
	var cancel context.CancelFunc

	if timeout > 0 {
		ctx, cancel = context.WithTimeout(context.Background(), timeout)
	} else {
		ctx, cancel = context.WithCancel(context.Background())
	}
	defer cancel()

	filename := filepath.Base(taskPath)
	startTime := time.Now()

	cmd := exec.CommandContext(ctx, exePath, "-worker", "-file", taskPath)

	var stdoutBuf, stderrBuf bytes.Buffer
	cmd.Stdout = &stdoutBuf
	cmd.Stderr = &stderrBuf

	if err := cmd.Start(); err != nil {
		if !quiet {
			printProgressLine(currentIdx, total, filename, "START_ERR", 0)
			fmt.Println()
		}
		return errorResult(filename, startTime, "Failed to start: "+err.Error())
	}

	doneCh := make(chan error, 1)
	go func() { doneCh <- cmd.Wait() }()

	var ticker *time.Ticker
	var tickerCh <-chan time.Time

	if !quiet {
		ticker = time.NewTicker(200 * time.Millisecond)
		tickerCh = ticker.C
		defer ticker.Stop()
	}

	var cmdErr error

Loop:
	for {
		select {
		case cmdErr = <-doneCh:
			break Loop
		case <-ctx.Done():
			cmdErr = ctx.Err()
			break Loop
		case t := <-tickerCh: // Will only fire if !quiet
			elapsed := t.Sub(startTime).Round(time.Second)
			printProgressLine(currentIdx, total, filename, "Running", elapsed)
		}
	}

	duration := time.Since(startTime)

	// Determine Result
	finalStatus := "Unknown"
	var finalObj float64 = 0.0
	var finalErr string = ""
	var result OutputSchema

	if ctx.Err() == context.DeadlineExceeded {
		finalStatus = "TIMEOUT"
		finalErr = "Process execution timed out"
	} else if cmdErr != nil {
		finalStatus = "ERROR"
		errOutput := strings.TrimSpace(stderrBuf.String())
		if errOutput != "" {
			finalErr = errOutput
		} else {
			finalErr = cmdErr.Error()
		}
	} else {
		rawOutput := stdoutBuf.Bytes()
		jsonBytes := extractJSON(rawOutput)

		if jsonBytes == nil {
			finalStatus = "JSON_ERR"
			finalErr = "Invalid output. Stderr: " + stderrBuf.String() + " Stdout: " + string(rawOutput)
		} else {
			if err := json.Unmarshal(jsonBytes, &result); err != nil {
				finalStatus = "JSON_ERR"
				finalErr = "Unmarshal fail: " + err.Error() + " | Raw: " + string(jsonBytes)
			} else {
				finalStatus = result.Status
				finalObj = result.ObjectiveValue
				finalErr = result.ErrorMessage
			}
		}
	}

	// Only print the detailed result line if we are in single-thread mode
	if !quiet {
		printProgressResult(currentIdx, total, filename, finalStatus, duration, finalObj, finalErr)
	}

	if result.Filename == "" {
		result = OutputSchema{
			Timestamp:      startTime.Format(time.RFC3339),
			Filename:       filename,
			Status:         finalStatus,
			ErrorMessage:   finalErr,
			ExecutionTime:  duration.String(),
			ExecutionSec:   duration.Seconds(),
			ObjectiveValue: finalObj,
		}
	} else {
		result.ExecutionTime = duration.String()
		result.ExecutionSec = duration.Seconds()
	}

	return result
}

func extractJSON(raw []byte) []byte {
	marker := []byte(`{"timestamp"`)
	idx := bytes.Index(raw, marker)
	if idx == -1 {
		return nil
	}
	return raw[idx:]
}

func printProgressLine(idx, total int, name, status string, elapsed time.Duration) {
	const nameLen = 25
	if len(name) > nameLen {
		name = name[:nameLen-3] + "..."
	}
	fmt.Printf("\r[%d/%d] %-25s | Time: %-6s | Status: %-10s", idx, total, name, elapsed.String(), status)
}

func printProgressResult(idx, total int, name, status string, duration time.Duration, obj float64, errDetails string) {
	const nameLen = 25
	if len(name) > nameLen {
		name = name[:nameLen-3] + "..."
	}

	summary := fmt.Sprintf("Obj: %.2f", obj)
	if status == "TIMEOUT" || status == "ERROR" || status == "JSON_ERR" {
		summary = "No Result"
	}

	fmt.Printf("\r[%d/%d] %-25s | Time: %-6s | %-10s | %-20s  \n", idx, total, name, duration.Round(time.Millisecond).String(), status, summary)

	if errDetails != "" {
		fmt.Printf("        Error: %s\n", truncateString(strings.ReplaceAll(errDetails, "\n", " "), 120))
	}
}

// ============================================================================
// SINGLE FILE MODE
// ============================================================================

func runSingleFileMode(config CLIConfig) {
	fmt.Fprintf(os.Stderr, "Processing single file: %s\n", config.InputPath)

	var ctx context.Context
	var cancel context.CancelFunc

	if config.Timeout > 0 {
		fmt.Fprintf(os.Stderr, "Timeout: %s\n", config.Timeout)
		ctx, cancel = context.WithTimeout(context.Background(), config.Timeout)
	} else {
		fmt.Fprintf(os.Stderr, "Timeout: None\n")
		ctx, cancel = context.WithCancel(context.Background())
	}
	defer cancel()

	resultChan := make(chan OutputSchema, 1)
	startTime := time.Now()

	go func() {
		resultChan <- solveDirectly(config.InputPath)
	}()

	var result OutputSchema

	select {
	case res := <-resultChan:
		res.ExecutionTime = time.Since(startTime).String()
		result = res
	case <-ctx.Done():
		duration := time.Since(startTime)
		result = OutputSchema{
			Timestamp:     startTime.Format(time.RFC3339),
			Filename:      filepath.Base(config.InputPath),
			Status:        "Timeout",
			ErrorMessage:  "Execution exceeded timeout limit",
			ExecutionTime: duration.String(),
		}
	}

	switch config.Format {
	case "json":
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		enc.Encode(result)
	case "csv":
		renderSingleCSV(result)
	default:
		renderSingleHuman(result)
	}
}

func solveDirectly(path string) OutputSchema {
	problem, err := golp.LoadMPSFromPath(path)
	if err != nil {
		return OutputSchema{
			Filename:     filepath.Base(path),
			Status:       "Error",
			ErrorMessage: err.Error(),
		}
	}
	sol, err := golp.SolveSparse(problem)
	if err != nil {
		return OutputSchema{
			Filename:     filepath.Base(path),
			Status:       "Error",
			ErrorMessage: err.Error(),
		}
	}

	vars := make(map[string]float64)
	if sol.X != nil {
		for i, val := range sol.X {
			vars[fmt.Sprintf("x_%d", i)] = val
		}
	}

	return OutputSchema{
		Timestamp:      time.Now().Format(time.RFC3339),
		Filename:       filepath.Base(path),
		Status:         sol.Status(),
		ObjectiveValue: sol.ObjValue,
		Variables:      vars,
	}
}

// ============================================================================
// WORKER MODE
// ============================================================================

func runWorker(filePath string) {
	problem, err := golp.LoadMPSFromPath(filePath)
	if err != nil {
		failWorker(filePath, "LoadMPS Failed: "+err.Error())
		return
	}

	sol, err := golp.SolveSparse(problem)
	if err != nil {
		failWorker(filePath, "SolveSparse Failed: "+err.Error())
		return
	}

	vars := make(map[string]float64)
	if sol.X != nil {
		for i, val := range sol.X {
			vars[fmt.Sprintf("x_%d", i)] = val
		}
	}

	out := OutputSchema{
		Timestamp:      time.Now().Format(time.RFC3339),
		Filename:       filepath.Base(filePath),
		Status:         sol.Status(),
		ObjectiveValue: sol.ObjValue,
		Variables:      vars,
		ExecutionTime:  "0s",
		ExecutionSec:   0,
	}

	json.NewEncoder(os.Stdout).Encode(out)
}

func failWorker(path, reason string) {
	out := OutputSchema{
		Timestamp:    time.Now().Format(time.RFC3339),
		Filename:     filepath.Base(path),
		Status:       "Error",
		ErrorMessage: reason,
	}
	json.NewEncoder(os.Stdout).Encode(out)
}

// ============================================================================
// HELPERS
// ============================================================================

func loadCheckpoint(path string) map[string]bool {
	processed := make(map[string]bool)
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		return processed
	}
	defer f.Close()

	scanner := bufio.NewScanner(f)
	const maxCapacity = 1024 * 1024
	buf := make([]byte, maxCapacity)
	scanner.Buffer(buf, maxCapacity)

	for scanner.Scan() {
		line := scanner.Bytes()
		jsonStart := extractJSON(line)
		if jsonStart == nil {
			continue
		}

		var meta struct {
			Filename string `json:"filename"`
		}
		if err := json.Unmarshal(jsonStart, &meta); err == nil && meta.Filename != "" {
			processed[filepath.Base(meta.Filename)] = true
		}
	}
	return processed
}

func errorResult(filename string, start time.Time, msg string) OutputSchema {
	d := time.Since(start)
	return OutputSchema{
		Timestamp:     start.Format(time.RFC3339),
		Filename:      filename,
		Status:        "Error",
		ErrorMessage:  msg,
		ExecutionTime: d.String(),
		ExecutionSec:  d.Seconds(),
	}
}

func parseFlags() CLIConfig {
	isWorker := flag.Bool("worker", false, "Internal worker flag")
	workerFile := flag.String("file", "", "Worker file input")
	outputPtr := flag.String("output", "results.jsonl", "Directory mode output file")
	formatPtr := flag.String("format", "human", "Single file output format")
	resetPtr := flag.Bool("reset", false, "Reset output file if exists")
	threadPtr := flag.Int("thread", 2, "Number of concurrent threads")
	timeoutPtr := flag.Int("timeout", -1, "Timeout in seconds (-1 for default)")

	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "Usage: %s [options] <file_or_directory>\n", os.Args[0])
		flag.PrintDefaults()
	}

	flag.Parse()

	if *isWorker {
		return CLIConfig{IsWorker: true, WorkerFile: *workerFile}
	}

	args := flag.Args()
	if len(args) < 1 {
		flag.Usage()
		os.Exit(1)
	}
	inputPath := args[0]

	var finalTimeout time.Duration
	info, err := os.Stat(inputPath)
	isDir := (err == nil && info.IsDir())

	if *timeoutPtr == -1 {
		if isDir {
			finalTimeout = 120 * time.Second
		} else {
			finalTimeout = 0
		}
	} else {
		if *timeoutPtr <= 0 {
			finalTimeout = 0
		} else {
			finalTimeout = time.Duration(*timeoutPtr) * time.Second
		}
	}

	// Ensure at least 1 thread
	threads := *threadPtr
	if threads < 1 {
		threads = 1
	}

	return CLIConfig{
		InputPath:  inputPath,
		OutputPath: *outputPtr,
		Format:     *formatPtr,
		Timeout:    finalTimeout,
		Reset:      *resetPtr,
		Threads:    threads,
	}
}

func fatalf(format string, args ...interface{}) {
	fmt.Fprintf(os.Stderr, format+"\n", args...)
	os.Exit(1)
}

func truncateString(str string, num int) string {
	if len(str) > num {
		return str[0:num-3] + "..."
	}
	return str
}

func renderSingleHuman(data OutputSchema) {
	fmt.Println("========================================")
	fmt.Printf(" SOLVER RESULTS: %s\n", data.Filename)
	fmt.Println("========================================")
	fmt.Printf(" Status:         %s\n", data.Status)
	if data.ErrorMessage != "" {
		fmt.Printf(" Error:          %s\n", data.ErrorMessage)
	}
	fmt.Printf(" Objective Value: %.6f\n", data.ObjectiveValue)
	fmt.Printf(" Execution Time:  %s\n", data.ExecutionTime)
	fmt.Println("----------------------------------------")
	if len(data.Variables) > 0 {
		count := 0
		for k, v := range data.Variables {
			fmt.Printf("   %-10s = % .6f\n", k, v)
			count++
			if count >= 50 {
				fmt.Println("   ... (more variables hidden)")
				break
			}
		}
	}
}

func renderSingleCSV(data OutputSchema) {
	w := csv.NewWriter(os.Stdout)
	defer w.Flush()
	w.Write([]string{"Filename", "Status", "Objective", "Time", "Error"})
	w.Write([]string{
		data.Filename,
		data.Status,
		fmt.Sprintf("%f", data.ObjectiveValue),
		data.ExecutionTime,
		data.ErrorMessage,
	})
}
