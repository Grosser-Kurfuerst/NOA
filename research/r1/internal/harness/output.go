package harness

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/modelio"
	"github.com/Grosser-Kurfuerst/NOA/research/r1/internal/statekit"
	"github.com/yuuka-ai/yuuka/model/qwen35"
)

// PairedColumns is the exact paired.csv header in spec order.
var PairedColumns = []string{
	"task_id", "case_id", "kind", "delta", "d", "position", "family", "direction", "split",
	"kl_A", "kl_B", "kl_C", "kl_D", "top1_A", "top1_B", "top1_C", "top1_D",
	"preferred_token_A", "preferred_token_B", "preferred_token_C", "preferred_token_D",
	"kv_increment", "rec_increment", "joint_increment", "M_KV", "M_S", "interaction",
	"G", "kv_restore_delta", "kl_D_to_add", "kl_A_to_add", "negative_clamps",
	"question_start_position", "prefill_old_s", "prefill_edited_s", "snapshot_old_s",
	"snapshot_edited_s", "drop_s", "restore_total_s", "probe_total_s", "generate_total_s",
	"elapsed_s", "error",
}

// StateColumns is the exact states.csv header.
var StateColumns = []string{
	"case_id", "task_id", "kind", "distance", "model", "kv_format",
	"channel", "layer", "head", "num", "den", "rel",
}

// ThresholdRef records a thresholds file path and SHA-256.
type ThresholdRef struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
}

// ModelManifest mirrors the model subset of manifest.json.
type ModelManifest struct {
	Path            string        `json:"path"`
	SHA256          string        `json:"sha256"`
	Architecture    string        `json:"architecture"`
	Quantization    string        `json:"quantization"`
	Config          qwen35.Config `json:"config"`
	FullLayers      []int         `json:"full_layers"`
	RecurrentLayers []int         `json:"recurrent_layers"`
	VocabSize       int           `json:"vocab_size"`
}

// TokenizerManifest mirrors the tokenizer subset of manifest.json.
type TokenizerManifest struct {
	Model          string `json:"model"`
	Pre            string `json:"pre"`
	Vocab          int    `json:"vocab"`
	EOS            int32  `json:"eos"`
	TemplateSHA256 string `json:"template_sha256"`
}

// CasesManifest records the selected input cases.
type CasesManifest struct {
	Path         string   `json:"path"`
	SHA256       string   `json:"sha256"`
	OutputSHA256 string   `json:"output_sha256"`
	CaseIDs      []string `json:"case_ids"`
	Count        int      `json:"count"`
}

// Manifest is the output manifest.json schema.
type Manifest struct {
	SchemaVersion   string            `json:"schema_version"`
	Stage           string            `json:"stage"`
	RunID           string            `json:"run_id"`
	CreatedUTC      string            `json:"created_utc"`
	Model           ModelManifest     `json:"model"`
	Tokenizer       TokenizerManifest `json:"tokenizer"`
	YuukaCommit     string            `json:"yuuka_commit"`
	NoaSourceSHA256 string            `json:"noa_source_sha256"`
	CLIArgs         []string          `json:"cli_args"`
	Seed            int64             `json:"seed"`
	KVFormat        string            `json:"kv_format"`
	MaxNewTokens    int               `json:"max_new_tokens"`
	Mode            string            `json:"mode"`
	StateStats      bool              `json:"state_stats"`
	SharePrefix     bool              `json:"share_prefix"`
	Cases           CasesManifest     `json:"cases"`
	Thresholds      *ThresholdRef     `json:"thresholds"`
	Budget          BudgetInfo        `json:"budget"`
	Environment     map[string]any    `json:"environment"`
	ArtifactSHA256  map[string]string `json:"artifact_sha256"`
}

// StatusCounts mirrors status.json counts.
type StatusCounts struct {
	Cases             int `json:"cases"`
	Groups            int `json:"groups"`
	PairedRows        int `json:"paired_rows"`
	StateRows         int `json:"state_rows"`
	ExpectedStateRows int `json:"expected_state_rows"`
	LogitFiles        int `json:"logit_files"`
}

// Status is the output status.json schema.
type Status struct {
	Status                       string            `json:"status"`
	PendingIndependentAcceptance bool              `json:"pending_independent_acceptance"`
	Checks                       map[string]bool   `json:"checks"`
	Counts                       StatusCounts      `json:"counts"`
	Failures                     []string          `json:"failures"`
	Budget                       BudgetInfo        `json:"budget"`
	Artifacts                    map[string]string `json:"artifacts"`
	ErrorClass                   string            `json:"error_class"`
	StartedUTC                   string            `json:"started_utc"`
	EndedUTC                     string            `json:"ended_utc"`
}

// RunOutputOptions configures writing one output directory (fixture/smoke/run).
type RunOutputOptions struct {
	OutDir        string
	Stage         string
	RunID         string
	CreatedUTC    string
	StartedUTC    string
	EndedUTC      string
	StartedAt     time.Time
	HardWallLimit float64
	Loaded        *modelio.Loaded
	Cases         []Case
	CasesSource   CaseSet
	Outcomes      []*CaseOutcome
	CLIArgs       []string
	Seed          int64
	KVFormat      string
	MaxNewTokens  int
	Mode          string
	StateStats    bool
	SharePrefix   bool
	Thresholds    *ThresholdRef
	Budget        BudgetInfo
	SourceSHA     string
	Status        string
	Failures      []string
	ErrorClass    string
	ExtraChecks   map[string]bool
}

// HashFile returns the hex SHA-256 of path.
func HashFile(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// WriteJSONAtomic writes v as indented JSON via a temporary file and rename.
func WriteJSONAtomic(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return fmt.Errorf("%w: encode %s: %v", modelio.ErrInvalid, filepath.Base(path), err)
	}
	data = append(data, '\n')
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, "."+filepath.Base(path)+".tmp-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	cleanup := func() {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
	}
	if _, err := tmp.Write(data); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Sync(); err != nil {
		cleanup()
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Rename(tmpName, path); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

// WriteJSONL writes rows as one JSON object per line; non-finite values fail
// during JSON encoding before the file is written.
func WriteJSONL(path string, rows []any) error {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	for _, row := range rows {
		if err := enc.Encode(row); err != nil {
			return fmt.Errorf("%w: encode %s: %v", modelio.ErrInvalid, filepath.Base(path), err)
		}
	}
	return os.WriteFile(path, []byte(b.String()), 0644)
}

func formatFloat(v float64) string {
	return strconv.FormatFloat(v, 'g', -1, 64)
}

// writePairedCSV writes paired rows with the exact spec header.
func writePairedCSV(path string, rows []PairedRow) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	if err := w.Write(PairedColumns); err != nil {
		return err
	}
	for _, r := range rows {
		rec := []string{
			r.TaskID, r.CaseID, r.Kind, strconv.Itoa(r.Delta), strconv.Itoa(r.D), r.Position, r.Family, r.Direction, r.Split,
			formatFloat(r.KLA), formatFloat(r.KLB), formatFloat(r.KLC), formatFloat(r.KLD),
			strconv.Itoa(r.Top1A), strconv.Itoa(r.Top1B), strconv.Itoa(r.Top1C), strconv.Itoa(r.Top1D),
			strconv.FormatInt(int64(r.PreferredTokenA), 10), strconv.FormatInt(int64(r.PreferredTokenB), 10),
			strconv.FormatInt(int64(r.PreferredTokenC), 10), strconv.FormatInt(int64(r.PreferredTokenD), 10),
			formatFloat(r.KVIncrement), formatFloat(r.RecIncrement), formatFloat(r.JointIncrement),
			formatFloat(r.MKV), formatFloat(r.MS), formatFloat(r.Interaction), formatFloat(r.G),
			formatFloat(r.KVRestoreDelta), formatFloat(r.KLDToAdd), formatFloat(r.KLAToAdd),
			strconv.Itoa(r.NegativeClamps), strconv.Itoa(r.QuestionStartPosition),
			formatFloat(r.PrefillOldS), formatFloat(r.PrefillEditedS), formatFloat(r.SnapshotOldS),
			formatFloat(r.SnapshotEditedS), formatFloat(r.DropS), formatFloat(r.RestoreTotalS),
			formatFloat(r.ProbeTotalS), formatFloat(r.GenerateTotalS), formatFloat(r.ElapsedS), r.Error,
		}
		if err := w.Write(rec); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

func writeStatesCSV(path string, rows []statekit.StateRow) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		return err
	}
	defer f.Close()
	w := csv.NewWriter(f)
	if err := w.Write(StateColumns); err != nil {
		return err
	}
	for _, r := range rows {
		rec := []string{
			r.CaseID, r.TaskID, r.Kind, strconv.Itoa(r.Distance), r.Model, r.KVFormat,
			r.Channel, strconv.Itoa(r.Layer), strconv.Itoa(r.Head),
			formatFloat(r.Num), formatFloat(r.Den), formatFloat(r.Rel),
		}
		if err := w.Write(rec); err != nil {
			return err
		}
	}
	w.Flush()
	return w.Error()
}

type logitIndexEntry struct {
	CaseID string `json:"case_id"`
	Group  string `json:"group"`
	Path   string `json:"path"`
	Vocab  int    `json:"vocab"`
	DType  string `json:"dtype"`
	Bytes  int    `json:"bytes"`
	SHA256 string `json:"sha256"`
}

func writeLogits(outDir, caseID, group string, vocab int, logits []float32) (logitIndexEntry, error) {
	entry := logitIndexEntry{CaseID: caseID, Group: group, Vocab: vocab, DType: "float32-le"}
	if len(logits) != vocab {
		return entry, fmt.Errorf("%w: %s/%s logits length %d != vocab %d", modelio.ErrInvalid, caseID, group, len(logits), vocab)
	}
	raw := make([]byte, len(logits)*4)
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return entry, fmt.Errorf("%w: %s/%s logit %d non-finite", modelio.ErrInvalid, caseID, group, i)
		}
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	rel := filepath.ToSlash(filepath.Join("logits", caseID, group+".f32"))
	abs := filepath.Join(outDir, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(abs), 0755); err != nil {
		return entry, err
	}
	if err := os.WriteFile(abs, raw, 0644); err != nil {
		return entry, err
	}
	sum := sha256.Sum256(raw)
	entry.Path = rel
	entry.Bytes = len(raw)
	entry.SHA256 = hex.EncodeToString(sum[:])
	return entry, nil
}

func writeCasesJSONL(path string, cases []Case) (string, error) {
	var b strings.Builder
	for _, c := range cases {
		if len(c.RawLine) == 0 {
			return "", fmt.Errorf("%w: case %s has no raw line", modelio.ErrInvalid, c.CaseID)
		}
		b.Write(c.RawLine)
		b.WriteByte('\n')
	}
	data := []byte(b.String())
	if err := os.WriteFile(path, data, 0644); err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:]), nil
}

// EnvInfo collects runtime environment metadata without secrets.
func EnvInfo() map[string]any {
	memKB := int64(0)
	if data, err := os.ReadFile("/proc/meminfo"); err == nil {
		for _, line := range strings.Split(string(data), "\n") {
			if strings.HasPrefix(line, "MemTotal:") {
				fields := strings.Fields(line)
				if len(fields) >= 2 {
					if v, err := strconv.ParseInt(fields[1], 10, 64); err == nil {
						memKB = v
					}
				}
				break
			}
		}
	}
	return map[string]any{
		"go_version":      runtime.Version(),
		"goos":            runtime.GOOS,
		"goarch":          runtime.GOARCH,
		"gomaxprocs":      runtime.GOMAXPROCS(0),
		"gogc":            os.Getenv("GOGC"),
		"godebug":         os.Getenv("GODEBUG"),
		"num_cpu":         runtime.NumCPU(),
		"memory_total_kb": memKB,
	}
}

func manifestFromOptions(o RunOutputOptions) Manifest {
	loaded := o.Loaded
	info := loaded.Info
	manifest := Manifest{
		SchemaVersion:   "r1-1a-v1",
		Stage:           o.Stage,
		RunID:           o.RunID,
		CreatedUTC:      o.CreatedUTC,
		YuukaCommit:     info.YuukaCommit,
		NoaSourceSHA256: o.SourceSHA,
		CLIArgs:         append([]string(nil), o.CLIArgs...),
		Seed:            o.Seed,
		KVFormat:        o.KVFormat,
		MaxNewTokens:    o.MaxNewTokens,
		Mode:            o.Mode,
		StateStats:      o.StateStats,
		SharePrefix:     o.SharePrefix,
		Thresholds:      o.Thresholds,
		Budget:          o.Budget,
		Environment:     EnvInfo(),
		ArtifactSHA256:  map[string]string{},
	}
	manifest.Model = ModelManifest{
		Path: info.Path, SHA256: info.SHA256, Architecture: info.Architecture,
		Quantization: info.Quantization, Config: info.Config,
		FullLayers:      append([]int(nil), info.FullLayers...),
		RecurrentLayers: append([]int(nil), info.RecurrentLayers...),
		VocabSize:       info.VocabSize,
	}
	manifest.Tokenizer = TokenizerManifest{
		Model: info.TokenizerModel, Pre: info.TokenizerPre, Vocab: info.VocabSize,
		EOS: info.EOS, TemplateSHA256: info.TemplateSHA256,
	}
	ids := make([]string, 0, len(o.Cases))
	for _, c := range o.Cases {
		ids = append(ids, c.CaseID)
	}
	manifest.Cases = CasesManifest{
		Path: o.CasesSource.Path, SHA256: o.CasesSource.SHA256,
		CaseIDs: ids, Count: len(o.Cases),
	}
	return manifest
}

func collectArtifacts(root string, exclude map[string]bool) (map[string]string, error) {
	out := make(map[string]string)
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
		h, err := HashFile(path)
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

func validateOutcomeForOutput(o *CaseOutcome, loaded *modelio.Loaded, maxNew int) error {
	if o == nil {
		return fmt.Errorf("%w: nil outcome", modelio.ErrInvalid)
	}
	if loaded == nil || loaded.Model == nil || loaded.Model.Config == nil || loaded.Tokenizer == nil {
		return fmt.Errorf("%w: nil loaded model", modelio.ErrInvalid)
	}
	if len(o.Groups) != 4 {
		return fmt.Errorf("%w: %s: group row count %d != 4", modelio.ErrInvalid, o.Case.CaseID, len(o.Groups))
	}
	seen := map[string]bool{}
	for _, g := range o.Groups {
		if seen[g.Group] {
			return fmt.Errorf("%w: duplicate group row %s/%s", modelio.ErrInvalid, o.Case.CaseID, g.Group)
		}
		seen[g.Group] = true
		if g.KLAtoG < 0 || math.IsNaN(g.KLAtoG) || math.IsInf(g.KLAtoG, 0) {
			return fmt.Errorf("%w: %s/%s invalid KL", modelio.ErrInvalid, o.Case.CaseID, g.Group)
		}
		if g.Generated {
			res := GenResult{
				FirstTokenID: g.FirstTokenID, GeneratedIDs: g.GeneratedIDs, AnswerIDs: g.AnswerIDs,
				GeneratedTokens: g.GeneratedTokens, AnswerTokens: g.AnswerTokens,
				EOSHit: g.EOSHit, StopReason: g.StopReason, Text: g.Text,
			}
			if err := ValidateGenResultForModel(res, maxNew, loaded.Model.Config.VocabSize, loaded.Tokenizer.EOSToken(), loaded.Tokenizer); err != nil {
				return err
			}
		} else {
			if g.GeneratedIDs == nil || g.AnswerIDs == nil {
				return fmt.Errorf("%w: probe group %s/%s has nil generation arrays", modelio.ErrInvalid, o.Case.CaseID, g.Group)
			}
			if len(g.GeneratedIDs) != 0 || len(g.AnswerIDs) != 0 || g.GeneratedTokens != 0 || g.AnswerTokens != 0 ||
				g.EOSHit || g.StopReason != "" || g.Text != "" || g.Error != "" {
				return fmt.Errorf("%w: probe group %s/%s has generation fields", modelio.ErrInvalid, o.Case.CaseID, g.Group)
			}
		}
	}
	if o.Pair.KLA != 0 || o.Pair.Top1A != 0 {
		return fmt.Errorf("%w: %s: A reference metrics not zero", modelio.ErrInvalid, o.Case.CaseID)
	}
	for _, v := range []float64{o.Pair.KLA, o.Pair.KLB, o.Pair.KLC, o.Pair.KLD, o.Pair.KVIncrement,
		o.Pair.RecIncrement, o.Pair.JointIncrement, o.Pair.MKV, o.Pair.MS, o.Pair.Interaction,
		o.Pair.G, o.Pair.KVRestoreDelta, o.Pair.KLDToAdd, o.Pair.KLAToAdd} {
		if math.IsNaN(v) || math.IsInf(v, 0) || v < 0 && (v == o.Pair.KLDToAdd || v == o.Pair.KLAToAdd || v == o.Pair.KLB || v == o.Pair.KLC || v == o.Pair.KLD || v == o.Pair.KLA) {
			return fmt.Errorf("%w: %s: invalid non-negative metric", modelio.ErrInvalid, o.Case.CaseID)
		}
	}
	return nil
}

// WriteRunDir writes a complete fixture/smoke/run output directory and its
// manifest/status hash chain. The directory must have been created newly by
// the caller.
func WriteRunDir(opts RunOutputOptions) (*Status, error) {
	if opts.OutDir == "" || opts.Loaded == nil {
		return nil, fmt.Errorf("%w: output options require out dir and loaded model", modelio.ErrInvalidArgs)
	}
	if opts.Status != "pass" && opts.Status != "blocked" && opts.Status != "invalid" {
		return nil, fmt.Errorf("%w: invalid status %q", modelio.ErrInvalidArgs, opts.Status)
	}
	if opts.MaxNewTokens < 1 {
		return nil, fmt.Errorf("%w: max_new_tokens must be >= 1", modelio.ErrInvalidArgs)
	}
	if opts.Stage == "run" {
		if opts.Thresholds == nil || strings.TrimSpace(opts.Thresholds.Path) == "" || opts.Thresholds.SHA256 == "" {
			return nil, fmt.Errorf("%w: run stage requires manifest.thresholds reference", modelio.ErrInvalid)
		}
		actualThresholdSHA, err := HashFile(opts.Thresholds.Path)
		if err != nil {
			return nil, fmt.Errorf("%w: run thresholds file unreadable: %v", modelio.ErrInvalid, err)
		}
		if actualThresholdSHA != opts.Thresholds.SHA256 {
			return nil, fmt.Errorf("%w: run manifest.thresholds sha mismatch", modelio.ErrInvalid)
		}
	}
	for _, o := range opts.Outcomes {
		if err := validateOutcomeForOutput(o, opts.Loaded, opts.MaxNewTokens); err != nil {
			return nil, err
		}
	}
	// Write cases.jsonl from raw selected lines.
	casesOutSHA, err := writeCasesJSONL(filepath.Join(opts.OutDir, "cases.jsonl"), opts.Cases)
	if err != nil {
		return nil, err
	}
	groupRows := make([]GroupRow, 0, len(opts.Outcomes)*4)
	pairedRows := make([]PairedRow, 0, len(opts.Outcomes))
	stateRows := make([]statekit.StateRow, 0, len(opts.Outcomes)*(opts.Loaded.Layout.GDNHeads+opts.Loaded.Layout.ConvLayers))
	for _, o := range opts.Outcomes {
		groupRows = append(groupRows, o.Groups...)
		pairedRows = append(pairedRows, o.Pair)
		stateRows = append(stateRows, o.States...)
	}
	groupAny := make([]any, 0, len(groupRows))
	for i := range groupRows {
		groupAny = append(groupAny, groupRows[i])
	}
	if err := WriteJSONL(filepath.Join(opts.OutDir, "groups.jsonl"), groupAny); err != nil {
		return nil, err
	}
	if err := writePairedCSV(filepath.Join(opts.OutDir, "paired.csv"), pairedRows); err != nil {
		return nil, err
	}
	if opts.StateStats {
		if err := writeStatesCSV(filepath.Join(opts.OutDir, "states.csv"), stateRows); err != nil {
			return nil, err
		}
	}
	entries := make([]logitIndexEntry, 0, len(opts.Outcomes)*4)
	for _, o := range opts.Outcomes {
		for _, g := range []string{"A", "B", "C", "D"} {
			lg, ok := o.Logits[g]
			if !ok {
				return nil, fmt.Errorf("%w: %s missing %s logits", modelio.ErrInvalid, o.Case.CaseID, g)
			}
			entry, err := writeLogits(opts.OutDir, o.Case.CaseID, g, opts.Loaded.Model.Config.VocabSize, lg)
			if err != nil {
				return nil, err
			}
			entries = append(entries, entry)
		}
	}
	if err := WriteJSONAtomic(filepath.Join(opts.OutDir, "logits_index.json"), entries); err != nil {
		return nil, err
	}

	// Final wall-clock gate after all measurement data files are written and
	// before manifest/status publication.
	if !opts.StartedAt.IsZero() && opts.HardWallLimit > 0 {
		finalElapsed := time.Since(opts.StartedAt).Seconds()
		if finalElapsed > opts.Budget.ElapsedSeconds {
			opts.Budget.ElapsedSeconds = finalElapsed
			opts.Budget.RemainingSeconds = opts.Budget.LimitSeconds - finalElapsed
			opts.Budget.Fits = opts.Budget.EstimatedSeconds <= opts.Budget.LimitSeconds && finalElapsed <= opts.Budget.LimitSeconds
		}
		if finalElapsed > opts.HardWallLimit || finalElapsed > opts.Budget.LimitSeconds {
			if opts.Status == "pass" {
				opts.Status = "blocked"
				opts.ErrorClass = "blocked"
			}
			opts.Failures = append(opts.Failures, "wall limit exceeded before final publish")
		}
	}

	manifest := manifestFromOptions(opts)
	manifest.Cases.OutputSHA256 = casesOutSHA
	// Artifact hashes: all files except manifest/status.
	exclude := map[string]bool{"manifest.json": true, "status.json": true}
	artifacts, err := collectArtifacts(opts.OutDir, exclude)
	if err != nil {
		return nil, err
	}
	manifest.ArtifactSHA256 = artifacts
	if err := WriteJSONAtomic(filepath.Join(opts.OutDir, "manifest.json"), manifest); err != nil {
		return nil, err
	}
	// Recompute status artifacts to include manifest.json.
	allArtifacts, err := collectArtifacts(opts.OutDir, map[string]bool{"status.json": true})
	if err != nil {
		return nil, err
	}

	// Compute checks honestly from the written rows.
	rowsPerCase := opts.Loaded.Layout.GDNHeads + opts.Loaded.Layout.ConvLayers
	expectedStates := 0
	if opts.StateStats {
		expectedStates = len(opts.Cases) * rowsPerCase
	}
	groupKeySeen := map[string]bool{}
	uniqueGroups := true
	for _, g := range groupRows {
		key := g.CaseID + "/" + g.Group
		if groupKeySeen[key] {
			uniqueGroups = false
		}
		groupKeySeen[key] = true
	}
	stateKeySeen := map[string]bool{}
	uniqueStates := true
	for _, s := range stateRows {
		key := fmt.Sprintf("%s/%s/%d/%d", s.CaseID, s.Channel, s.Layer, s.Head)
		if stateKeySeen[key] {
			uniqueStates = false
		}
		stateKeySeen[key] = true
	}
	positionsOK := true
	aRefOK := true
	generationOK := true
	for _, o := range opts.Outcomes {
		edited := len(o.Case.PrefixIDs) + len(o.Case.SuffixIDs)
		qLen := len(o.Case.QueryIDs)
		for _, g := range o.Groups {
			if g.QuestionStartPosition != edited || g.KVLenAfterProbe != edited+qLen || g.StatePosAfter != edited+qLen {
				positionsOK = false
			}
			if g.Group == "A" && (g.KLAtoG != 0 || g.Top1Mismatch != 0) {
				aRefOK = false
			}
			if g.Generated {
				res := GenResult{
					FirstTokenID: g.FirstTokenID, GeneratedIDs: g.GeneratedIDs, AnswerIDs: g.AnswerIDs,
					GeneratedTokens: g.GeneratedTokens, AnswerTokens: g.AnswerTokens,
					EOSHit: g.EOSHit, StopReason: g.StopReason, Text: g.Text,
				}
				if err := ValidateGenResultForModel(res, opts.MaxNewTokens, opts.Loaded.Model.Config.VocabSize, opts.Loaded.Tokenizer.EOSToken(), opts.Loaded.Tokenizer); err != nil {
					generationOK = false
				}
			}
		}
	}
	budgetErr := ValidateBudget(opts.Budget)
	checks := map[string]bool{
		"files_written":            true,
		"artifact_hashes_recorded": len(manifest.ArtifactSHA256) > 0,
		"case_count_match":         len(opts.Outcomes) == len(opts.Cases),
		"group_count_match":        len(groupRows) == len(opts.Outcomes)*4 && uniqueGroups,
		"paired_count_match":       len(pairedRows) == len(opts.Outcomes),
		"state_row_count_match":    !opts.StateStats || (len(stateRows) == expectedStates && uniqueStates),
		"logit_count_match":        len(entries) == len(groupRows),
		"finite_values":            true,
		"a_reference_zero":         aRefOK,
		"positions_valid":          positionsOK,
		"generation_valid":         generationOK,
		"budget_record_valid":      budgetErr == nil,
		"budget_fits":              opts.Budget.Fits && opts.Budget.ElapsedSeconds <= opts.Budget.LimitSeconds,
	}
	for k, v := range opts.ExtraChecks {
		checks[k] = v
	}
	status := opts.Status
	errorClass := opts.ErrorClass
	failures := append([]string(nil), opts.Failures...)
	if status == "pass" {
		if budgetErr != nil {
			status = "invalid"
			errorClass = "invalid"
			failures = append(failures, "budget record invalid: "+budgetErr.Error())
		} else if !opts.Budget.Fits || opts.Budget.ElapsedSeconds > opts.Budget.LimitSeconds {
			status = "blocked"
			errorClass = "blocked"
			failures = append(failures, "wall budget check failed at final publish")
		}
	}
	if status == "pass" {
		for k, v := range checks {
			if !v {
				status = "invalid"
				errorClass = "invalid"
				failures = append(failures, "check failed: "+k)
			}
		}
	}
	if errorClass == "" {
		if status == "invalid" {
			errorClass = "invalid"
		} else if status == "blocked" {
			errorClass = "blocked"
		}
	}
	if failures == nil {
		failures = []string{}
	}
	st := &Status{
		Status:                       status,
		PendingIndependentAcceptance: status == "pass",
		Checks:                       checks,
		Counts: StatusCounts{
			Cases:             len(opts.Cases),
			Groups:            len(groupRows),
			PairedRows:        len(pairedRows),
			StateRows:         len(stateRows),
			ExpectedStateRows: expectedStates,
			LogitFiles:        len(entries),
		},
		Failures:   failures,
		Budget:     opts.Budget,
		Artifacts:  allArtifacts,
		ErrorClass: errorClass,
		StartedUTC: opts.StartedUTC,
		EndedUTC:   opts.EndedUTC,
	}
	if err := WriteJSONAtomic(filepath.Join(opts.OutDir, "status.json"), st); err != nil {
		return nil, err
	}
	return st, nil
}

// SortedArtifactKeys returns sorted keys for deterministic logs/reports.
func SortedArtifactKeys(m map[string]string) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// TimestampNow returns UTC RFC3339Nano used in manifest/status.
func TimestampNow() string { return time.Now().UTC().Format(time.RFC3339Nano) }
