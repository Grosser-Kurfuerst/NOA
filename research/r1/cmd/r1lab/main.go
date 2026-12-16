package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/harness"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/selfcheck"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/verify"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "r1lab:", err)
		os.Exit(exitCode(err))
	}
}

func exitCode(err error) int {
	switch {
	case errors.Is(err, modelio.ErrInvalidArgs), errors.Is(err, verify.ErrInvalidArgs):
		return 2
	case errors.Is(err, modelio.ErrOutputExists), errors.Is(err, verify.ErrOutputExists):
		return 3
	case errors.Is(err, modelio.ErrBlocked), errors.Is(err, verify.ErrBlocked):
		return 5
	case errors.Is(err, modelio.ErrInvalid), errors.Is(err, verify.ErrInvalid), errors.Is(err, modelio.ErrInvalidCases),
		errors.Is(err, modelio.ErrInvalidModel), errors.Is(err, modelio.ErrUnsupportedModel),
		errors.Is(err, modelio.ErrInvalidState), errors.Is(err, modelio.ErrInvalidEdit), errors.Is(err, modelio.ErrSourceMutated):
		return 4
	default:
		return 4
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return fmt.Errorf("%w: expected subcommand inspect|selfcheck|smoke|run|verify", modelio.ErrInvalidArgs)
	}
	switch args[0] {
	case "inspect":
		return cmdInspect(args[1:])
	case "selfcheck":
		return cmdSelfcheck(args[1:])
	case "smoke":
		return cmdCaseRun("smoke", args[1:])
	case "run":
		return cmdCaseRun("run", args[1:])
	case "verify":
		return cmdVerify(args[1:])
	default:
		return fmt.Errorf("%w: unknown subcommand %q", modelio.ErrInvalidArgs, args[0])
	}
}

func newFlagSet(name string) *flag.FlagSet {
	fs := flag.NewFlagSet(name, flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	return fs
}

func parseKVFormat(s string) (qwen35.KVFormat, string, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "f16":
		return qwen35.KVF16, "f16", nil
	case "f32":
		return qwen35.KVF32, "f32", nil
	default:
		return 0, "", fmt.Errorf("%w: unsupported --kv-format %q (R1 supports f16/f32)", modelio.ErrInvalidArgs, s)
	}
}

func reserveOutDir(path string) error {
	if path == "" {
		return fmt.Errorf("%w: --out is required", modelio.ErrInvalidArgs)
	}
	if err := os.Mkdir(path, 0755); err != nil {
		if os.IsExist(err) {
			return fmt.Errorf("%w: %s", modelio.ErrOutputExists, path)
		}
		return fmt.Errorf("%w: create output dir %s: %v", modelio.ErrInvalid, path, err)
	}
	return nil
}

func writeFailureStatus(outDir, errorClass string, failures []string, budget harness.BudgetInfo, startedUTC string) {
	if failures == nil {
		failures = []string{}
	}
	status := map[string]any{
		"status":                         map[bool]string{true: "blocked", false: "invalid"}[errorClass == "blocked"],
		"pending_independent_acceptance": false,
		"checks":                         map[string]bool{},
		"counts":                         map[string]int{},
		"failures":                       failures,
		"budget":                         budget,
		"artifacts":                      map[string]string{},
		"error_class":                    errorClass,
		"started_utc":                    startedUTC,
		"ended_utc":                      harness.TimestampNow(),
	}
	_ = harness.WriteJSONAtomic(filepath.Join(outDir, "status.json"), status)
}

func cmdInspect(args []string) error {
	fs := newFlagSet("inspect")
	modelPath := fs.String("model", "", "model GGUF path")
	outPath := fs.String("out", "", "optional output JSON file")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w: %v", modelio.ErrInvalidArgs, err)
	}
	if fs.NArg() != 0 || *modelPath == "" {
		return fmt.Errorf("%w: inspect requires --model PATH and no positional args", modelio.ErrInvalidArgs)
	}
	if *outPath != "" {
		if _, err := os.Stat(*outPath); err == nil {
			return fmt.Errorf("%w: %s", modelio.ErrOutputExists, *outPath)
		}
	}
	info, layout, err := modelio.InspectModel(*modelPath)
	if err != nil {
		return err
	}
	payload := struct {
		Model  modelio.ModelInfo `json:"model"`
		Layout map[string]any    `json:"layout"`
	}{
		Model: info,
		Layout: map[string]any{
			"elements": layout.Elements, "bytes": layout.Bytes, "rank": layout.Rank,
			"state_size": layout.StateSize, "gdn_heads": layout.GDNHeads,
			"conv_layers": layout.ConvLayers, "top_heads": layout.TopHeads,
			"slots": layout.Slots,
		},
	}
	data, err := json.MarshalIndent(payload, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if *outPath == "" {
		_, err = os.Stdout.Write(data)
		return err
	}
	f, err := os.OpenFile(*outPath, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		if os.IsExist(err) {
			return fmt.Errorf("%w: %s", modelio.ErrOutputExists, *outPath)
		}
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

func cmdSelfcheck(args []string) error {
	fs := newFlagSet("selfcheck")
	modelPath := fs.String("model", "", "model GGUF path")
	outDir := fs.String("out", "", "output directory (must not exist)")
	kv := fs.String("kv-format", "f16", "KV format f16|f32")
	seed := fs.Int64("seed", 42, "fixture/control seed")
	maxWall := fs.Float64("max-wall-seconds", 3600, "hard wall limit")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w: %v", modelio.ErrInvalidArgs, err)
	}
	if fs.NArg() != 0 || *modelPath == "" || *outDir == "" || *maxWall <= 0 {
		return fmt.Errorf("%w: selfcheck requires --model, --out, and positive --max-wall-seconds", modelio.ErrInvalidArgs)
	}
	format, formatName, err := parseKVFormat(*kv)
	if err != nil {
		return err
	}
	if err := reserveOutDir(*outDir); err != nil {
		return err
	}
	exe, err := os.Executable()
	if err != nil {
		return fmt.Errorf("%w: resolve executable: %v", modelio.ErrInvalid, err)
	}
	runID := os.Getenv("R1_RUN_ID")
	if runID == "" {
		parent := filepath.Base(filepath.Dir(filepath.Clean(*outDir)))
		if parent == "." || parent == string(os.PathSeparator) || parent == "" {
			runID = "selfcheck"
		} else {
			runID = parent
		}
	}
	return selfcheck.Run(selfcheck.Options{
		ModelPath: *modelPath, OutDir: *outDir, KVFormat: format, FormatName: formatName,
		Seed: *seed, MaxWallSeconds: *maxWall, SourceSHA: os.Getenv("NOA_R1_SOURCE_SHA256"),
		RunID: runID, CLIArgs: append([]string(nil), os.Args...), ExePath: exe,
	})
}

type runThresholds struct {
	SchemaVersion       string             `json:"schema_version"`
	ModelSHA256         string             `json:"model_sha256"`
	YuukaCommit         string             `json:"yuuka_commit"`
	KVFormat            string             `json:"kv_format"`
	PrimaryFormatChoice string             `json:"primary_format_choice"`
	NoaSourceSHA256     string             `json:"noa_source_sha256"`
	Seed                int64              `json:"seed"`
	SelfcheckPass       bool               `json:"selfcheck_pass"`
	SelfcheckItemIDs    []int              `json:"selfcheck_item_ids"`
	SelfcheckItemPass   map[string]bool    `json:"selfcheck_item_pass"`
	RecomputeAtol       float64            `json:"recompute_atol"`
	TRope               float64            `json:"T_rope"`
	TRopeF16            float64            `json:"T_rope_f16"`
	NegativeControls    map[string]bool    `json:"negative_controls"`
	NoiseEnvelope       map[string]float64 `json:"noise_envelope"`
}

type runThresholdsManifest struct {
	SchemaVersion   string `json:"schema_version"`
	Stage           string `json:"stage"`
	RunID           string `json:"run_id"`
	YuukaCommit     string `json:"yuuka_commit"`
	NoaSourceSHA256 string `json:"noa_source_sha256"`
	Seed            int64  `json:"seed"`
	KVFormat        string `json:"kv_format"`
	Model           struct {
		SHA256 string `json:"sha256"`
	} `json:"model"`
	Thresholds *struct {
		Path   string `json:"path"`
		SHA256 string `json:"sha256"`
	} `json:"thresholds"`
	ArtifactSHA256 map[string]string `json:"artifact_sha256"`
}

type runThresholdsStatus struct {
	Status     string            `json:"status"`
	Checks     map[string]bool   `json:"checks"`
	Failures   []string          `json:"failures"`
	ErrorClass string            `json:"error_class"`
	Artifacts  map[string]string `json:"artifacts"`
}

type runThresholdsSelfcheck struct {
	SchemaVersion string `json:"schema_version"`
	RunID         string `json:"run_id"`
	ModelSHA256   string `json:"model_sha256"`
	KVFormat      string `json:"kv_format"`
	Seed          int64  `json:"seed"`
	AllPass       bool   `json:"all_pass"`
	Items         []struct {
		ID   int  `json:"id"`
		Pass bool `json:"pass"`
	} `json:"items"`
}

func readThresholdParentJSON(path string, dst any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("%w: read %s: %v", modelio.ErrBlocked, path, err)
	}
	if err := json.Unmarshal(data, dst); err != nil {
		return fmt.Errorf("%w: parse %s: %v", modelio.ErrInvalid, path, err)
	}
	return nil
}

func hashThresholdTree(root string, exclude map[string]bool) (map[string]string, error) {
	out := map[string]string{}
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		if exclude[rel] {
			return nil
		}
		h, err := harness.HashFile(path)
		if err != nil {
			return err
		}
		out[rel] = h
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func thresholdMapsEqual(a, b map[string]string) bool {
	if len(a) != len(b) {
		return false
	}
	for k, v := range a {
		if b[k] != v {
			return false
		}
	}
	return true
}

func validateThresholdsProvenance(thresholdsPath, thresholdsSHA string, th runThresholds, modelSHA, sourceSHA, kvFormat string) error {
	absThresholds, err := filepath.Abs(filepath.Clean(thresholdsPath))
	if err != nil {
		return fmt.Errorf("%w: resolve thresholds path: %v", modelio.ErrInvalid, err)
	}
	if filepath.Base(absThresholds) != "thresholds.json" {
		return fmt.Errorf("%w: thresholds file must be named thresholds.json in its selfcheck directory", modelio.ErrInvalid)
	}
	parent := filepath.Dir(absThresholds)
	var pm runThresholdsManifest
	if err := readThresholdParentJSON(filepath.Join(parent, "manifest.json"), &pm); err != nil {
		return err
	}
	var ps runThresholdsStatus
	if err := readThresholdParentJSON(filepath.Join(parent, "status.json"), &ps); err != nil {
		return err
	}
	var sc runThresholdsSelfcheck
	if err := readThresholdParentJSON(filepath.Join(parent, "selfcheck.json"), &sc); err != nil {
		return err
	}
	actual, err := hashThresholdTree(parent, nil)
	if err != nil {
		return fmt.Errorf("%w: walk selfcheck parent: %v", modelio.ErrBlocked, err)
	}
	manifestExpected := map[string]string{}
	for k, v := range actual {
		if k != "manifest.json" && k != "status.json" {
			manifestExpected[k] = v
		}
	}
	if !thresholdMapsEqual(pm.ArtifactSHA256, manifestExpected) {
		return fmt.Errorf("%w: selfcheck parent manifest artifact hashes do not match directory contents", modelio.ErrInvalid)
	}
	statusExpected := map[string]string{}
	for k, v := range actual {
		if k != "status.json" {
			statusExpected[k] = v
		}
	}
	if !thresholdMapsEqual(ps.Artifacts, statusExpected) {
		return fmt.Errorf("%w: selfcheck parent status artifacts do not match directory contents", modelio.ErrInvalid)
	}
	if ps.Artifacts["manifest.json"] != actual["manifest.json"] {
		return fmt.Errorf("%w: selfcheck parent manifest hash mismatch in status.artifacts", modelio.ErrInvalid)
	}
	if pm.SchemaVersion != "r1-1a-v1" || sc.SchemaVersion != "r1-1a-selfcheck-v1" || th.SchemaVersion != "r1-1a-thresholds-v1" {
		return fmt.Errorf("%w: thresholds/parent schema version mismatch", modelio.ErrInvalid)
	}
	if pm.Stage != "selfcheck" {
		return fmt.Errorf("%w: thresholds parent stage %q is not selfcheck", modelio.ErrInvalid, pm.Stage)
	}
	if pm.RunID == "" || sc.RunID != pm.RunID {
		return fmt.Errorf("%w: thresholds parent run_id mismatch/empty", modelio.ErrInvalid)
	}
	if pm.Thresholds == nil || pm.Thresholds.Path != "thresholds.json" || pm.Thresholds.SHA256 != thresholdsSHA {
		return fmt.Errorf("%w: thresholds parent manifest threshold reference mismatch", modelio.ErrInvalid)
	}
	if actual["thresholds.json"] != thresholdsSHA || actual["selfcheck.json"] == "" {
		return fmt.Errorf("%w: thresholds/selfcheck file hash mismatch", modelio.ErrInvalid)
	}
	if ps.Status != "pass" || len(ps.Failures) != 0 || ps.ErrorClass != "" || len(ps.Checks) == 0 {
		return fmt.Errorf("%w: selfcheck parent status is not a clean pass", modelio.ErrInvalid)
	}
	for k, v := range ps.Checks {
		if !v {
			return fmt.Errorf("%w: selfcheck parent status check %s is false", modelio.ErrInvalid, k)
		}
	}
	for _, req := range []string{"all_10_items_pass", "thresholds_published", "fixture_verify_pass", "artifact_hash_chain", "recompute_atol_fixed", "no_old_r0_threshold_used"} {
		if !ps.Checks[req] {
			return fmt.Errorf("%w: selfcheck parent status missing required check %s", modelio.ErrInvalid, req)
		}
	}
	if !sc.AllPass || len(sc.Items) != 10 {
		return fmt.Errorf("%w: selfcheck.json all_pass/length invalid", modelio.ErrInvalid)
	}
	passByID := map[int]bool{}
	for _, it := range sc.Items {
		if it.ID < 1 || it.ID > 10 || passByID[it.ID] {
			return fmt.Errorf("%w: selfcheck.json invalid/duplicate item id %d", modelio.ErrInvalid, it.ID)
		}
		if !it.Pass {
			return fmt.Errorf("%w: selfcheck.json item %d failed", modelio.ErrInvalid, it.ID)
		}
		passByID[it.ID] = it.Pass
	}
	for i := 1; i <= 10; i++ {
		if !passByID[i] {
			return fmt.Errorf("%w: selfcheck.json missing item %d", modelio.ErrInvalid, i)
		}
	}
	if !th.SelfcheckPass || len(th.SelfcheckItemIDs) != 10 || len(th.SelfcheckItemPass) != 10 {
		return fmt.Errorf("%w: thresholds selfcheck summary incomplete", modelio.ErrInvalid)
	}
	idSeen := map[int]bool{}
	for _, id := range th.SelfcheckItemIDs {
		if id < 1 || id > 10 || idSeen[id] {
			return fmt.Errorf("%w: thresholds selfcheck_item_ids invalid", modelio.ErrInvalid)
		}
		idSeen[id] = true
	}
	for i := 1; i <= 10; i++ {
		if !idSeen[i] || !th.SelfcheckItemPass[strconv.Itoa(i)] {
			return fmt.Errorf("%w: thresholds selfcheck item %d not pass", modelio.ErrInvalid, i)
		}
	}
	for k, v := range th.SelfcheckItemPass {
		if !v {
			return fmt.Errorf("%w: thresholds selfcheck item %s false", modelio.ErrInvalid, k)
		}
	}
	if th.ModelSHA256 != modelSHA || pm.Model.SHA256 != modelSHA || sc.ModelSHA256 != modelSHA {
		return fmt.Errorf("%w: thresholds/parent model sha mismatch", modelio.ErrInvalid)
	}
	if th.YuukaCommit != modelio.YuukaCommit || pm.YuukaCommit != modelio.YuukaCommit {
		return fmt.Errorf("%w: thresholds/parent yuuka commit mismatch", modelio.ErrInvalid)
	}
	if !strings.EqualFold(th.KVFormat, kvFormat) || !strings.EqualFold(pm.KVFormat, kvFormat) || !strings.EqualFold(sc.KVFormat, kvFormat) {
		return fmt.Errorf("%w: thresholds/parent kv format mismatch", modelio.ErrInvalid)
	}
	if sourceSHA == "" || th.NoaSourceSHA256 != sourceSHA || pm.NoaSourceSHA256 != sourceSHA {
		return fmt.Errorf("%w: thresholds/parent source sha mismatch", modelio.ErrInvalid)
	}
	if th.Seed != pm.Seed || th.Seed != sc.Seed {
		return fmt.Errorf("%w: thresholds/parent seed mismatch", modelio.ErrInvalid)
	}
	expectedNeg := []string{"negative_shuffle_rejected", "negative_sign_rejected", "same_path_deterministic", "top1_consistent"}
	if len(th.NegativeControls) == 0 {
		return fmt.Errorf("%w: thresholds negative_controls empty", modelio.ErrInvalid)
	}
	for _, k := range expectedNeg {
		if v, ok := th.NegativeControls[k]; !ok || !v {
			return fmt.Errorf("%w: thresholds negative control %s missing or false", modelio.ErrInvalid, k)
		}
	}
	for k, v := range th.NegativeControls {
		if !v {
			return fmt.Errorf("%w: thresholds negative control %s is false", modelio.ErrInvalid, k)
		}
	}
	const expectedTRope = 9.5367431640625e-07
	const expectedTRopeF16 = 0.0019540786743164062
	if th.RecomputeAtol != 1e-10 || math.IsNaN(th.RecomputeAtol) || math.IsInf(th.RecomputeAtol, 0) {
		return fmt.Errorf("%w: thresholds recompute_atol %g != 1e-10", modelio.ErrInvalid, th.RecomputeAtol)
	}
	if th.TRope != expectedTRope || th.TRopeF16 != expectedTRopeF16 {
		return fmt.Errorf("%w: thresholds T_rope/T_rope_f16 do not match preset spec", modelio.ErrInvalid)
	}
	if th.NoiseEnvelope == nil {
		return fmt.Errorf("%w: thresholds noise_envelope missing", modelio.ErrInvalid)
	}
	for _, k := range []string{"logits_max_abs", "kl"} {
		v, ok := th.NoiseEnvelope[k]
		if !ok || math.IsNaN(v) || math.IsInf(v, 0) || v < 0 || v != 0 {
			return fmt.Errorf("%w: thresholds noise_envelope %s invalid", modelio.ErrInvalid, k)
		}
	}
	return nil
}

func validateRunThresholds(path, modelPath, kvFormat, sourceSHA string) (*harness.ThresholdRef, error) {
	if path == "" {
		return nil, fmt.Errorf("%w: run requires --thresholds", modelio.ErrInvalidArgs)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("%w: read thresholds %s: %v", modelio.ErrBlocked, path, err)
	}
	var th runThresholds
	if err := json.Unmarshal(data, &th); err != nil {
		return nil, fmt.Errorf("%w: parse thresholds: %v", modelio.ErrInvalid, err)
	}
	modelSHA, err := modelio.FileSHA256(modelPath)
	if err != nil {
		return nil, fmt.Errorf("%w: hash model: %v", modelio.ErrBlocked, err)
	}
	sha, err := harness.HashFile(path)
	if err != nil {
		return nil, fmt.Errorf("%w: hash thresholds: %v", modelio.ErrInvalid, err)
	}
	if err := validateThresholdsProvenance(path, sha, th, modelSHA, sourceSHA, kvFormat); err != nil {
		return nil, err
	}
	absPath, err := filepath.Abs(filepath.Clean(path))
	if err != nil {
		return nil, fmt.Errorf("%w: resolve thresholds path: %v", modelio.ErrInvalid, err)
	}
	return &harness.ThresholdRef{Path: absPath, SHA256: sha}, nil
}

func parseCaseIDs(s string) ([]string, error) {
	if strings.TrimSpace(s) == "" {
		return nil, fmt.Errorf("%w: --case-ids must be non-empty", modelio.ErrInvalidArgs)
	}
	parts := strings.Split(s, ",")
	out := make([]string, 0, len(parts))
	seen := map[string]bool{}
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			return nil, fmt.Errorf("%w: empty case id in --case-ids", modelio.ErrInvalidArgs)
		}
		if seen[p] {
			return nil, fmt.Errorf("%w: duplicate case id %q", modelio.ErrInvalidArgs, p)
		}
		seen[p] = true
		out = append(out, p)
	}
	return out, nil
}

func batchTokenCounts(cases []harness.Case, mode string, maxNew int) (prefillTokens, decodeTokens float64) {
	for _, c := range cases {
		resolved, _ := c.ResolveMode(mode)
		oldLen := len(c.PrefixIDs) + len(c.RemovedIDs) + len(c.SuffixIDs)
		editedLen := len(c.PrefixIDs) + len(c.SuffixIDs)
		prefillTokens += float64(oldLen + editedLen + 4*len(c.QueryIDs))
		if resolved == "generate" {
			decodeTokens += float64(4 * (maxNew - 1))
		}
	}
	return prefillTokens, decodeTokens
}

func cmdCaseRun(stage string, args []string) error {
	startedUTC := harness.TimestampNow()
	started := time.Now()
	fs := newFlagSet(stage)
	modelPath := fs.String("model", "", "model GGUF path")
	casesPath := fs.String("cases", "", "R0 explore cases JSONL path")
	caseIDsFlag := fs.String("case-ids", "", "comma-separated case IDs")
	outDir := fs.String("out", "", "output directory (must not exist)")
	kv := fs.String("kv-format", "f16", "KV format f16|f32")
	maxNew := fs.Int("max-new-tokens", 32, "maximum new tokens")
	seed := fs.Int64("seed", 42, "seed")
	mode := fs.String("mode", "auto", "probe|generate|auto")
	stateStats := fs.Bool("state-stats", true, "write states.csv")
	defaultMaxWall := 3600.0
	if stage == "run" {
		defaultMaxWall = 0
	}
	maxWall := fs.Float64("max-wall-seconds", defaultMaxWall, "hard wall limit")
	thresholdsPath := ""
	sharePrefix := false
	if stage == "run" {
		fs.StringVar(&thresholdsPath, "thresholds", "", "frozen thresholds JSON from matching selfcheck")
		fs.BoolVar(&sharePrefix, "share-prefix", false, "shared prefix optimization (disabled in R1-1A)")
	}
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w: %v", modelio.ErrInvalidArgs, err)
	}
	if fs.NArg() != 0 || *modelPath == "" || *casesPath == "" || *outDir == "" || *caseIDsFlag == "" {
		return fmt.Errorf("%w: %s requires --model, --cases, --case-ids, --out", modelio.ErrInvalidArgs, stage)
	}
	if *maxNew < 1 {
		return fmt.Errorf("%w: --max-new-tokens must be >= 1", modelio.ErrInvalidArgs)
	}
	if *maxWall <= 0 {
		return fmt.Errorf("%w: --max-wall-seconds must be > 0", modelio.ErrInvalidArgs)
	}
	if stage == "run" && thresholdsPath == "" {
		return fmt.Errorf("%w: run requires --thresholds", modelio.ErrInvalidArgs)
	}
	if sharePrefix {
		return fmt.Errorf("%w: --share-prefix is disabled in R1-1A (requires accepted selfcheck #2(b)/#6/#8 gate)", modelio.ErrInvalidArgs)
	}
	if *mode != "probe" && *mode != "generate" && *mode != "auto" {
		return fmt.Errorf("%w: invalid --mode %q", modelio.ErrInvalidArgs, *mode)
	}
	format, formatName, err := parseKVFormat(*kv)
	if err != nil {
		return err
	}
	ids, err := parseCaseIDs(*caseIDsFlag)
	if err != nil {
		return err
	}
	if err := reserveOutDir(*outDir); err != nil {
		return err
	}
	blocked := func(errClass string, err error) error {
		writeFailureStatus(*outDir, errClass, []string{err.Error()}, harness.BudgetInfo{}, startedUTC)
		if errClass == "blocked" {
			return fmt.Errorf("%w: %v", modelio.ErrBlocked, err)
		}
		return fmt.Errorf("%w: %v", modelio.ErrInvalid, err)
	}
	// Preflight cases and budget before model loading.
	caseSet, err := harness.LoadExperimentCases(*casesPath, ids)
	if err != nil {
		if errors.Is(err, modelio.ErrBlocked) {
			return blocked("blocked", err)
		}
		return blocked("invalid", err)
	}
	estimated, err := harness.EstimateBatchSeconds(caseSet.Cases, *mode, *maxNew)
	if err != nil {
		return blocked("blocked", err)
	}
	prefillTokens, decodeTokens := batchTokenCounts(caseSet.Cases, *mode, *maxNew)
	budget := harness.NewBudget(*maxWall, estimated, 0, prefillTokens, decodeTokens)
	if estimated > *maxWall {
		writeFailureStatus(*outDir, "blocked", []string{fmt.Sprintf("estimated %.1fs exceeds max wall %.1fs", estimated, *maxWall)}, budget, startedUTC)
		return fmt.Errorf("%w: estimated %.1fs exceeds max-wall-seconds %.1fs", modelio.ErrBlocked, estimated, *maxWall)
	}
	sourceSHA := os.Getenv("NOA_R1_SOURCE_SHA256")
	var thresholdRef *harness.ThresholdRef
	if stage == "run" {
		thresholdRef, err = validateRunThresholds(thresholdsPath, *modelPath, formatName, sourceSHA)
		if err != nil {
			if errors.Is(err, modelio.ErrBlocked) {
				return blocked("blocked", err)
			}
			return blocked("invalid", err)
		}
	}
	loaded, err := modelio.LoadModel(*modelPath)
	if err != nil {
		if errors.Is(err, modelio.ErrBlocked) {
			return blocked("blocked", err)
		}
		return blocked("invalid", err)
	}
	defer loaded.Close()
	for _, c := range caseSet.Cases {
		if err := harness.ValidateCaseForModel(c, loaded.Model.Config.VocabSize, loaded.Model.Config.ContextLength, *maxNew); err != nil {
			if errors.Is(err, modelio.ErrBlocked) {
				return blocked("blocked", err)
			}
			return blocked("invalid", err)
		}
	}
	outcomes := make([]*harness.CaseOutcome, 0, len(caseSet.Cases))
	status := "pass"
	errorClass := ""
	var failures []string
	elapsed := func() float64 { return time.Since(started).Seconds() }
	for _, c := range caseSet.Cases {
		oldLen := len(c.PrefixIDs) + len(c.RemovedIDs) + len(c.SuffixIDs)
		editedLen := len(c.PrefixIDs) + len(c.SuffixIDs)
		resolved, _ := c.ResolveMode(*mode)
		caseEst := harness.EstimateCaseSeconds(oldLen, editedLen, len(c.QueryIDs), *maxNew, resolved)
		if elapsed()+caseEst > *maxWall {
			status = "blocked"
			errorClass = "blocked"
			failures = append(failures, fmt.Sprintf("next case %s would exceed wall limit", c.CaseID))
			break
		}
		outcome, err := harness.ExecuteCase(loaded, c, harness.CaseExecOptions{
			Mode: *mode, MaxNewTokens: *maxNew, KVFormat: format,
			StateStats: *stateStats, ModelName: filepath.Base(*modelPath),
		})
		if err != nil {
			if errors.Is(err, modelio.ErrBlocked) {
				status = "blocked"
				errorClass = "blocked"
			} else {
				status = "invalid"
				errorClass = "invalid"
			}
			failures = append(failures, err.Error())
			break
		}
		outcomes = append(outcomes, outcome)
		if elapsed() > *maxWall {
			status = "blocked"
			errorClass = "blocked"
			failures = append(failures, fmt.Sprintf("wall limit exceeded after case %s", c.CaseID))
			break
		}
	}
	elapsedNow := elapsed()
	budget = harness.NewBudget(*maxWall, estimated, elapsedNow, prefillTokens, decodeTokens)
	if elapsedNow > *maxWall {
		status = "blocked"
		errorClass = "blocked"
		if len(failures) == 0 {
			failures = append(failures, "wall limit exceeded")
		}
	}
	if status == "pass" && len(outcomes) != len(caseSet.Cases) {
		status = "blocked"
		errorClass = "blocked"
	}
	if status == "pass" && !budget.Fits {
		status = "blocked"
		errorClass = "blocked"
		if len(failures) == 0 {
			failures = append(failures, "budget fits=false")
		}
	}
	if status == "pass" {
		if err := harness.ValidateBudget(budget); err != nil {
			status = "invalid"
			errorClass = "invalid"
			failures = append(failures, "budget record invalid: "+err.Error())
		}
	}
	endedUTC := harness.TimestampNow()
	outStatus, err := harness.WriteRunDir(harness.RunOutputOptions{
		OutDir: *outDir, Stage: stage, RunID: os.Getenv("R1_RUN_ID"),
		CreatedUTC: startedUTC, StartedUTC: startedUTC, EndedUTC: endedUTC,
		StartedAt: started, HardWallLimit: *maxWall,
		Loaded: loaded, Cases: caseSet.Cases, CasesSource: *caseSet, Outcomes: outcomes,
		CLIArgs: append([]string(nil), os.Args...), Seed: *seed, KVFormat: formatName,
		MaxNewTokens: *maxNew, Mode: *mode, StateStats: *stateStats, SharePrefix: false,
		Thresholds: thresholdRef, Budget: budget, SourceSHA: sourceSHA,
		Status: status, Failures: failures, ErrorClass: errorClass,
	})
	if err != nil {
		return fmt.Errorf("%w: write output: %v", modelio.ErrInvalid, err)
	}
	if outStatus.Status != "pass" {
		if outStatus.ErrorClass == "blocked" {
			return fmt.Errorf("%w: measurement blocked", modelio.ErrBlocked)
		}
		return fmt.Errorf("%w: measurement invalid", modelio.ErrInvalid)
	}
	return nil
}

func cmdVerify(args []string) error {
	fs := newFlagSet("verify")
	outDir := fs.String("out", "", "existing output directory to verify read-only")
	modelPath := fs.String("model", "", "model GGUF path")
	thresholds := fs.String("thresholds", "", "frozen thresholds JSON")
	recompute := fs.Float64("recompute-atol", 0, "fixed FP64 recompute atol (fixture only)")
	replay := fs.Int("replay-case-count", 0, "number of cases to replay with model")
	resultOut := fs.String("result-out", "", "verify result JSON path (must not exist)")
	if err := fs.Parse(args); err != nil {
		return fmt.Errorf("%w: %v", verify.ErrInvalidArgs, err)
	}
	if fs.NArg() != 0 || *outDir == "" || *modelPath == "" {
		return fmt.Errorf("%w: verify requires --out and --model", verify.ErrInvalidArgs)
	}
	recomputeSet := false
	fs.Visit(func(f *flag.Flag) {
		if f.Name == "recompute-atol" {
			recomputeSet = true
		}
	})
	_, err := verify.Run(verify.Options{
		OutDir: *outDir, ModelPath: *modelPath, ThresholdsPath: *thresholds,
		RecomputeAtol: *recompute, RecomputeAtolSet: recomputeSet,
		ReplayCaseCount: *replay, ResultOut: *resultOut,
	})
	return err
}
