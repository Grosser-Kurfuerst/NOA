package verify

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// Verify-local sentinel errors (verify must not import NOA internal packages).
var (
	ErrInvalidArgs  = errors.New("verify: invalid arguments")
	ErrOutputExists = errors.New("verify: result output already exists")
	ErrBlocked      = errors.New("verify: blocked")
	ErrInvalid      = errors.New("verify: invalid")
)

const (
	pinnedYuukaCommit  = "8d76d5e236da3934d12b7eb197acf0868c4eacf4"
	fixedRecomputeAtol = 1e-10
	klNegTol           = 1e-12
)

var caseIDRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9._-]*$`)

// Options configures Run.
type Options struct {
	OutDir           string
	ModelPath        string
	ThresholdsPath   string
	RecomputeAtol    float64
	RecomputeAtolSet bool
	ReplayCaseCount  int
	ResultOut        string
}

// Result is verify-result.json.
type Result struct {
	Status     string          `json:"status"`
	Checks     map[string]bool `json:"checks"`
	Mismatches []string        `json:"mismatches"`
	Recomputed map[string]any  `json:"recomputed,omitempty"`
	Replay     map[string]any  `json:"replay,omitempty"`
}

var pairedColumns = []string{
	"task_id", "case_id", "kind", "delta", "d", "position", "family", "direction", "split",
	"kl_A", "kl_B", "kl_C", "kl_D", "top1_A", "top1_B", "top1_C", "top1_D",
	"preferred_token_A", "preferred_token_B", "preferred_token_C", "preferred_token_D",
	"kv_increment", "rec_increment", "joint_increment", "M_KV", "M_S", "interaction",
	"G", "kv_restore_delta", "kl_D_to_add", "kl_A_to_add", "negative_clamps",
	"question_start_position", "prefill_old_s", "prefill_edited_s", "snapshot_old_s",
	"snapshot_edited_s", "drop_s", "restore_total_s", "probe_total_s", "generate_total_s",
	"elapsed_s", "error",
}

var stateColumns = []string{
	"case_id", "task_id", "kind", "distance", "model", "kv_format",
	"channel", "layer", "head", "num", "den", "rel",
}

var logitIndexKeys = []string{"case_id", "group", "path", "vocab", "dtype", "bytes", "sha256"}

type vConfig struct {
	Architecture          string
	BlockCount            int
	ContextLength         int
	HiddenSize            int
	FFNSize               int
	HeadCount             int
	KVHeadCount           int
	HeadDim               int
	ValueDim              int
	RoPEDim               int
	RoPESections          [4]int
	RoPEFreqBase          float64
	RMSNormEps            float32
	VocabSize             int
	SSMConvKernel         int
	SSMStateSize          int
	SSMGroupCount         int
	SSMTimeStepRank       int
	SSMInnerSize          int
	FullAttentionInterval int
}

type vManifest struct {
	SchemaVersion string `json:"schema_version"`
	Stage         string `json:"stage"`
	RunID         string `json:"run_id"`
	CreatedUTC    string `json:"created_utc"`
	Model         struct {
		Path            string  `json:"path"`
		SHA256          string  `json:"sha256"`
		Architecture    string  `json:"architecture"`
		Quantization    string  `json:"quantization"`
		Config          vConfig `json:"config"`
		FullLayers      []int   `json:"full_layers"`
		RecurrentLayers []int   `json:"recurrent_layers"`
		VocabSize       int     `json:"vocab_size"`
	} `json:"model"`
	Tokenizer struct {
		Model          string `json:"model"`
		Pre            string `json:"pre"`
		Vocab          int    `json:"vocab"`
		EOS            int32  `json:"eos"`
		TemplateSHA256 string `json:"template_sha256"`
	} `json:"tokenizer"`
	YuukaCommit     string   `json:"yuuka_commit"`
	NoaSourceSHA256 string   `json:"noa_source_sha256"`
	CLIArgs         []string `json:"cli_args"`
	Seed            int64    `json:"seed"`
	KVFormat        string   `json:"kv_format"`
	MaxNewTokens    int      `json:"max_new_tokens"`
	Mode            string   `json:"mode"`
	StateStats      bool     `json:"state_stats"`
	SharePrefix     bool     `json:"share_prefix"`
	Cases           struct {
		Path         string   `json:"path"`
		SHA256       string   `json:"sha256"`
		OutputSHA256 string   `json:"output_sha256"`
		CaseIDs      []string `json:"case_ids"`
		Count        int      `json:"count"`
	} `json:"cases"`
	Thresholds *struct {
		Path   string `json:"path"`
		SHA256 string `json:"sha256"`
	} `json:"thresholds"`
	Budget         map[string]any    `json:"budget"`
	Environment    map[string]any    `json:"environment"`
	ArtifactSHA256 map[string]string `json:"artifact_sha256"`
}

type vStatus struct {
	Status                       string            `json:"status"`
	PendingIndependentAcceptance bool              `json:"pending_independent_acceptance"`
	Checks                       map[string]bool   `json:"checks"`
	Counts                       map[string]any    `json:"counts"`
	Failures                     []string          `json:"failures"`
	Budget                       map[string]any    `json:"budget"`
	Artifacts                    map[string]string `json:"artifacts"`
	ErrorClass                   string            `json:"error_class"`
	StartedUTC                   string            `json:"started_utc"`
	EndedUTC                     string            `json:"ended_utc"`
}

type vCase struct {
	CaseID, TaskID, Split, Kind, Family, Direction, Position string
	Delta, D                                                 int
	P, X, S, Q                                               []int32
	RawLine                                                  string
}

type vGroup struct {
	CaseID                string  `json:"case_id"`
	TaskID                string  `json:"task_id"`
	Kind                  string  `json:"kind"`
	Group                 string  `json:"group"`
	Generated             bool    `json:"generated"`
	FirstTokenID          int32   `json:"first_token_id"`
	PreferredTokenA       int32   `json:"preferred_token_A"`
	Top1Mismatch          int     `json:"top1_mismatch"`
	KLAtoG                float64 `json:"kl_A_to_g"`
	KL                    float64 `json:"kl"`
	QuestionStartPosition int     `json:"question_start_position"`
	KVLenAfterProbe       int     `json:"kv_len_after_probe"`
	StatePosAfter         int     `json:"state_pos_after"`
	ProbeS                float64 `json:"probe_s"`
	RestoreS              float64 `json:"restore_s"`
	GenerateS             float64 `json:"generate_s"`
	GeneratedIDs          []int32 `json:"generated_ids"`
	AnswerIDs             []int32 `json:"answer_ids"`
	GeneratedTokens       int     `json:"generated_tokens"`
	AnswerTokens          int     `json:"answer_tokens"`
	EOSHit                bool    `json:"eos_hit"`
	StopReason            string  `json:"stop_reason"`
	Text                  string  `json:"text"`
	Mode                  string  `json:"mode"`
	Error                 string  `json:"error"`
}

type vPaired struct {
	TaskID, CaseID, Kind, Position, Family, Direction, Split   string
	Delta, D                                                   int
	KLA, KLB, KLC, KLD                                         float64
	Top1A, Top1B, Top1C, Top1D                                 int
	PreferredA, PreferredB, PreferredC, PreferredD             int32
	KVIncrement, RecIncrement, JointIncrement                  float64
	MKV, MS, Interaction, G, KVRestoreDelta                    float64
	KLDToAdd, KLAToAdd                                         float64
	NegativeClamps                                             int
	QuestionStartPosition                                      int
	PrefillOldS, PrefillEditedS, SnapshotOldS, SnapshotEditedS float64
	DropS, RestoreTotalS, ProbeTotalS, GenerateTotalS          float64
	ElapsedS                                                   float64
	Error                                                      string
}

type logitEntry struct {
	CaseID string `json:"case_id"`
	Group  string `json:"group"`
	Path   string `json:"path"`
	Vocab  int    `json:"vocab"`
	DType  string `json:"dtype"`
	Bytes  int    `json:"bytes"`
	SHA256 string `json:"sha256"`
}

type vThresholds struct {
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
	NoiseEnvelope       map[string]float64 `json:"noise_envelope"`
	TRope               float64            `json:"T_rope"`
	TRopeF16            float64            `json:"T_rope_f16"`
	RecomputeAtol       float64            `json:"recompute_atol"`
	NegativeControls    map[string]bool    `json:"negative_controls"`
}

func shaFile(path string) (string, error) {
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

func readJSONFile(path string, dst any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, dst)
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func walkArtifacts(root string, exclude map[string]bool) (map[string]string, error) {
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
		h, err := shaFile(path)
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

func parseIDs(raw json.RawMessage, field string) ([]int32, error) {
	t := strings.TrimSpace(string(raw))
	if len(t) == 0 || t[0] != '[' {
		return nil, fmt.Errorf("%s must be an integer array", field)
	}
	var vals []int64
	if err := json.Unmarshal(raw, &vals); err != nil {
		return nil, fmt.Errorf("%s: %w", field, err)
	}
	if vals == nil {
		return nil, fmt.Errorf("%s is null", field)
	}
	out := make([]int32, len(vals))
	for i, v := range vals {
		if v < 0 || v > math.MaxInt32 {
			return nil, fmt.Errorf("%s[%d]=%d out of range", field, i, v)
		}
		out[i] = int32(v)
	}
	return out, nil
}

// Parse independent cases.jsonl using only stdlib.
func parseCases(path string, vocab int) ([]vCase, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []vCase
	seen := map[string]bool{}
	for ln, line := range strings.Split(string(data), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var m map[string]json.RawMessage
		if err := json.Unmarshal([]byte(line), &m); err != nil {
			return nil, fmt.Errorf("cases line %d: invalid JSON: %w", ln+1, err)
		}
		str := func(k string, req bool) (string, error) {
			raw, ok := m[k]
			if !ok {
				if req {
					return "", fmt.Errorf("missing %s", k)
				}
				return "", nil
			}
			s := strings.TrimSpace(string(raw))
			if s == "null" {
				if req {
					return "", fmt.Errorf("%s is null", k)
				}
				return "", nil
			}
			var v string
			if err := json.Unmarshal(raw, &v); err != nil {
				return "", fmt.Errorf("%s must be string", k)
			}
			if req && v == "" {
				return "", fmt.Errorf("%s empty", k)
			}
			return v, nil
		}
		var c vCase
		if c.CaseID, err = str("case_id", true); err != nil {
			return nil, fmt.Errorf("cases line %d: %w", ln+1, err)
		}
		if !caseIDRE.MatchString(c.CaseID) {
			return nil, fmt.Errorf("cases line %d: invalid case_id %q", ln+1, c.CaseID)
		}
		if seen[c.CaseID] {
			return nil, fmt.Errorf("duplicate case_id %q", c.CaseID)
		}
		seen[c.CaseID] = true
		if c.TaskID, err = str("task_id", true); err != nil {
			return nil, fmt.Errorf("cases line %d: %w", ln+1, err)
		}
		if c.Split, err = str("split", true); err != nil {
			return nil, fmt.Errorf("cases line %d: %w", ln+1, err)
		}
		if c.Split != "explore" {
			return nil, fmt.Errorf("case %s split %q is not explore", c.CaseID, c.Split)
		}
		if c.Kind, err = str("kind", false); err != nil {
			return nil, err
		}
		if c.Family, err = str("family", false); err != nil {
			return nil, err
		}
		if c.Family == "" {
			if rawSrc, ok := m["source"]; ok {
				var src map[string]json.RawMessage
				if json.Unmarshal(rawSrc, &src) == nil {
					if rawFam, ok := src["family"]; ok {
						var fam string
						if json.Unmarshal(rawFam, &fam) == nil {
							c.Family = fam
						}
					}
				}
			}
		}
		if c.Direction, err = str("direction", false); err != nil {
			return nil, err
		}
		if c.Position, err = str("position", false); err != nil {
			return nil, err
		}
		arrays := []struct {
			k   string
			dst *[]int32
		}{{"prefix_ids", &c.P}, {"removed_ids", &c.X}, {"suffix_ids", &c.S}, {"query_ids", &c.Q}}
		for _, a := range arrays {
			raw, ok := m[a.k]
			if !ok {
				return nil, fmt.Errorf("case %s missing %s", c.CaseID, a.k)
			}
			ids, err := parseIDs(raw, a.k)
			if err != nil {
				return nil, fmt.Errorf("case %s: %w", c.CaseID, err)
			}
			for i, id := range ids {
				if id < 0 || int(id) >= vocab {
					return nil, fmt.Errorf("case %s %s[%d]=%d out of vocab %d", c.CaseID, a.k, i, id, vocab)
				}
			}
			*a.dst = ids
		}
		if len(c.Q) == 0 {
			return nil, fmt.Errorf("case %s query is empty", c.CaseID)
		}
		if raw, ok := m["delta"]; ok && strings.TrimSpace(string(raw)) != "null" {
			var v int
			if err := json.Unmarshal(raw, &v); err != nil || v != len(c.X) {
				return nil, fmt.Errorf("case %s delta mismatch", c.CaseID)
			}
		}
		if raw, ok := m["d"]; ok && strings.TrimSpace(string(raw)) != "null" {
			var v int
			if err := json.Unmarshal(raw, &v); err != nil || v != len(c.S) {
				return nil, fmt.Errorf("case %s d mismatch", c.CaseID)
			}
		}
		c.Delta = len(c.X)
		c.D = len(c.S)
		c.RawLine = strings.TrimSpace(line)
		out = append(out, c)
	}
	return out, nil
}

func logSoftmax(logits []float32) ([]float64, error) {
	if len(logits) == 0 {
		return nil, fmt.Errorf("empty logits")
	}
	maxVal := math.Inf(-1)
	for i, v := range logits {
		f := float64(v)
		if !finite(f) {
			return nil, fmt.Errorf("non-finite logit at %d", i)
		}
		if f > maxVal {
			maxVal = f
		}
	}
	sum := 0.0
	for _, v := range logits {
		sum += math.Exp(float64(v) - maxVal)
	}
	if !finite(sum) || sum <= 0 {
		return nil, fmt.Errorf("invalid softmax denominator")
	}
	ls := maxVal + math.Log(sum)
	out := make([]float64, len(logits))
	for i, v := range logits {
		out[i] = float64(v) - ls
		if !finite(out[i]) {
			return nil, fmt.Errorf("non-finite log probability")
		}
	}
	return out, nil
}

func vKL(ref, other []float32) (float64, bool, error) {
	if len(ref) != len(other) || len(ref) == 0 {
		return 0, false, fmt.Errorf("KL vectors length mismatch")
	}
	lp, err := logSoftmax(ref)
	if err != nil {
		return 0, false, err
	}
	lg, err := logSoftmax(other)
	if err != nil {
		return 0, false, err
	}
	sum := 0.0
	for i := range lp {
		sum += math.Exp(lp[i]) * (lp[i] - lg[i])
	}
	if !finite(sum) {
		return 0, false, fmt.Errorf("non-finite KL")
	}
	if sum < -klNegTol {
		return 0, false, fmt.Errorf("KL below -1e-12: %g", sum)
	}
	if sum < 0 {
		return 0, true, nil
	}
	return sum, false, nil
}

func vTop1(logits []float32) (int32, error) {
	if len(logits) == 0 {
		return 0, fmt.Errorf("empty logits")
	}
	best := 0
	for i, v := range logits {
		if !finite(float64(v)) {
			return 0, fmt.Errorf("non-finite logit at %d", i)
		}
		if i == 0 || v > logits[best] {
			best = i
		}
	}
	return int32(best), nil
}

type vMetrics struct {
	KLA, KLB, KLC, KLD                        float64
	KVIncrement, RecIncrement, JointIncrement float64
	MKV, MS, Interaction, G                   float64
	KLDToAdd, KLAToAdd                        float64
	NegativeClamps                            int
	Top1A, Top1B, Top1C, Top1D                int32
	MisA, MisB, MisC, MisD                    int
}

func computeMetrics(logits map[string][]float32) (vMetrics, error) {
	var m vMetrics
	a, b, c, d := logits["A"], logits["B"], logits["C"], logits["D"]
	if len(a) == 0 || len(a) != len(b) || len(a) != len(c) || len(a) != len(d) {
		return m, fmt.Errorf("logits vectors invalid or mismatched")
	}
	ea, ca, err := vKL(a, a)
	if err != nil || ea != 0 {
		return m, fmt.Errorf("E_A must be zero: %v %g", err, ea)
	}
	if ca {
		m.NegativeClamps++
	}
	eb, cb, err := vKL(a, b)
	if err != nil {
		return m, err
	}
	ec, cc, err := vKL(a, c)
	if err != nil {
		return m, err
	}
	ed, cd, err := vKL(a, d)
	if err != nil {
		return m, err
	}
	for _, v := range []bool{cb, cc, cd} {
		if v {
			m.NegativeClamps++
		}
	}
	m.KLA, m.KLB, m.KLC, m.KLD = 0, eb, ec, ed
	m.KVIncrement = eb - ea
	m.RecIncrement = ec - ea
	m.JointIncrement = ed - ea
	m.MKV = ((eb - ea) + (ed - ec)) / 2
	m.MS = ((ec - ea) + (ed - eb)) / 2
	m.Interaction = ed - eb - ec + ea
	m.G = ed - ec
	ta, err := vTop1(a)
	if err != nil {
		return m, err
	}
	tb, err := vTop1(b)
	if err != nil {
		return m, err
	}
	tc, err := vTop1(c)
	if err != nil {
		return m, err
	}
	td, err := vTop1(d)
	if err != nil {
		return m, err
	}
	m.Top1A, m.Top1B, m.Top1C, m.Top1D = ta, tb, tc, td
	if ta != tb {
		m.MisB = 1
	}
	if ta != tc {
		m.MisC = 1
	}
	if ta != td {
		m.MisD = 1
	}
	zadd := make([]float32, len(a))
	for i := range a {
		zadd[i] = (b[i] + c[i]) - a[i]
		if !finite(float64(zadd[i])) {
			return m, fmt.Errorf("additive logit non-finite")
		}
	}
	kda, cda, err := vKL(d, zadd)
	if err != nil {
		return m, err
	}
	kaa, caa, err := vKL(a, zadd)
	if err != nil {
		return m, err
	}
	if cda {
		m.NegativeClamps++
	}
	if caa {
		m.NegativeClamps++
	}
	m.KLDToAdd, m.KLAToAdd = kda, kaa
	return m, nil
}

func approxEqual(a, b, atol float64) bool {
	if !finite(a) || !finite(b) {
		return false
	}
	return math.Abs(a-b) <= atol
}

func parseCSVMap(path string) (map[string]map[string]string, []string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	r := csv.NewReader(f)
	r.FieldsPerRecord = -1
	records, err := r.ReadAll()
	if err != nil {
		return nil, nil, err
	}
	if len(records) == 0 {
		return nil, nil, fmt.Errorf("empty csv")
	}
	header := records[0]
	out := map[string]map[string]string{}
	for i, rec := range records[1:] {
		if len(rec) != len(header) {
			return nil, nil, fmt.Errorf("row %d has %d columns, want %d", i+1, len(rec), len(header))
		}
		m := map[string]string{}
		for j, h := range header {
			m[h] = rec[j]
		}
		key := m["case_id"]
		if key == "" {
			return nil, nil, fmt.Errorf("row %d missing case_id", i+1)
		}
		if _, dup := out[key]; dup {
			return nil, nil, fmt.Errorf("duplicate case_id %q", key)
		}
		out[key] = m
	}
	return out, header, nil
}

func headerEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

type vParentManifest struct {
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

type vParentStatus struct {
	Status     string            `json:"status"`
	Checks     map[string]bool   `json:"checks"`
	Failures   []string          `json:"failures"`
	ErrorClass string            `json:"error_class"`
	Artifacts  map[string]string `json:"artifacts"`
}

type vParentSelfcheck struct {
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

const (
	verifyTRope    = 9.5367431640625e-07
	verifyTRopeF16 = 0.0019540786743164062
)

func verifyThresholdsParent(thPath, thSHA string, th vThresholds, modelSHA, sourceSHA, format string) []string {
	var issues []string
	add := func(f string, a ...any) { issues = append(issues, fmt.Sprintf(f, a...)) }
	abs, err := filepath.Abs(filepath.Clean(thPath))
	if err != nil {
		add("thresholds path resolve: %v", err)
		return issues
	}
	if filepath.Base(abs) != "thresholds.json" {
		add("thresholds file is not named thresholds.json")
		return issues
	}
	parent := filepath.Dir(abs)
	var pm vParentManifest
	var ps vParentStatus
	var sc vParentSelfcheck
	for _, item := range []struct {
		name string
		dst  any
	}{{"manifest.json", &pm}, {"status.json", &ps}, {"selfcheck.json", &sc}} {
		if err := readJSONFile(filepath.Join(parent, item.name), item.dst); err != nil {
			add("thresholds parent missing/unreadable %s: %v", item.name, err)
		}
	}
	if len(issues) > 0 {
		return issues
	}
	actual, err := walkArtifacts(parent, nil)
	if err != nil {
		add("walk thresholds parent: %v", err)
		return issues
	}
	manifestExpected := map[string]string{}
	statusExpected := map[string]string{}
	for k, v := range actual {
		if k != "manifest.json" && k != "status.json" {
			manifestExpected[k] = v
		}
		if k != "status.json" {
			statusExpected[k] = v
		}
	}
	if !mapsEqual(pm.ArtifactSHA256, manifestExpected) {
		add("thresholds parent manifest artifact hash chain mismatch")
	}
	if !mapsEqual(ps.Artifacts, statusExpected) {
		add("thresholds parent status artifact hash chain mismatch")
	}
	if ps.Artifacts["manifest.json"] != actual["manifest.json"] {
		add("thresholds parent manifest hash mismatch in status.artifacts")
	}
	if actual["thresholds.json"] != thSHA {
		add("thresholds file hash mismatch in parent artifact chain")
	}
	if pm.SchemaVersion != "r1-1a-v1" || sc.SchemaVersion != "r1-1a-selfcheck-v1" || th.SchemaVersion != "r1-1a-thresholds-v1" {
		add("thresholds/parent schema version mismatch")
	}
	if pm.Stage != "selfcheck" {
		add("thresholds parent stage %q is not selfcheck", pm.Stage)
	}
	if pm.RunID == "" || sc.RunID != pm.RunID {
		add("thresholds parent run_id mismatch/empty")
	}
	if pm.Thresholds == nil || pm.Thresholds.Path != "thresholds.json" || pm.Thresholds.SHA256 != thSHA {
		add("thresholds parent manifest threshold reference mismatch")
	}
	if ps.Status != "pass" || len(ps.Failures) != 0 || ps.ErrorClass != "" || len(ps.Checks) == 0 {
		add("selfcheck parent status is not a clean pass")
	}
	for k, v := range ps.Checks {
		if !v {
			add("selfcheck parent status check %s is false", k)
		}
	}
	for _, req := range []string{"all_10_items_pass", "thresholds_published", "fixture_verify_pass", "artifact_hash_chain", "recompute_atol_fixed", "no_old_r0_threshold_used"} {
		if !ps.Checks[req] {
			add("selfcheck parent status missing required check %s", req)
		}
	}
	if !sc.AllPass || len(sc.Items) != 10 {
		add("selfcheck.json all_pass/length invalid")
	}
	seenIDs := map[int]bool{}
	for _, it := range sc.Items {
		if it.ID < 1 || it.ID > 10 || seenIDs[it.ID] {
			add("selfcheck.json invalid/duplicate item id %d", it.ID)
			continue
		}
		if !it.Pass {
			add("selfcheck.json item %d failed", it.ID)
		}
		seenIDs[it.ID] = true
	}
	for i := 1; i <= 10; i++ {
		if !seenIDs[i] {
			add("selfcheck.json missing item %d", i)
		}
	}
	if !th.SelfcheckPass || len(th.SelfcheckItemIDs) != 10 || len(th.SelfcheckItemPass) != 10 {
		add("thresholds selfcheck summary incomplete")
	}
	thIDs := map[int]bool{}
	for _, id := range th.SelfcheckItemIDs {
		if id < 1 || id > 10 || thIDs[id] {
			add("thresholds selfcheck_item_ids invalid")
			continue
		}
		thIDs[id] = true
	}
	for i := 1; i <= 10; i++ {
		if !thIDs[i] || !th.SelfcheckItemPass[strconv.Itoa(i)] {
			add("thresholds selfcheck item %d not pass", i)
		}
	}
	for k, v := range th.SelfcheckItemPass {
		if !v {
			add("thresholds selfcheck item %s false", k)
		}
	}
	if th.ModelSHA256 != modelSHA || pm.Model.SHA256 != modelSHA || sc.ModelSHA256 != modelSHA {
		add("thresholds/parent model sha mismatch")
	}
	if th.YuukaCommit != pinnedYuukaCommit || pm.YuukaCommit != pinnedYuukaCommit {
		add("thresholds/parent yuuka commit mismatch")
	}
	if !strings.EqualFold(th.KVFormat, format) || !strings.EqualFold(pm.KVFormat, format) || !strings.EqualFold(sc.KVFormat, format) {
		add("thresholds/parent kv format mismatch")
	}
	if sourceSHA == "" || th.NoaSourceSHA256 != sourceSHA || pm.NoaSourceSHA256 != sourceSHA {
		add("thresholds/parent source sha mismatch")
	}
	if th.Seed != pm.Seed || th.Seed != sc.Seed {
		add("thresholds/parent seed mismatch")
	}
	for _, k := range []string{"negative_shuffle_rejected", "negative_sign_rejected", "same_path_deterministic", "top1_consistent"} {
		if v, ok := th.NegativeControls[k]; !ok || !v {
			add("thresholds negative control %s missing or false", k)
		}
	}
	for k, v := range th.NegativeControls {
		if !v {
			add("thresholds negative control %s is false", k)
		}
	}
	if th.RecomputeAtol != fixedRecomputeAtol || !finite(th.RecomputeAtol) {
		add("thresholds recompute_atol mismatch")
	}
	if th.TRope != verifyTRope || th.TRopeF16 != verifyTRopeF16 || !finite(th.TRope) || !finite(th.TRopeF16) {
		add("thresholds T_rope/T_rope_f16 do not match preset spec")
	}
	for _, k := range []string{"logits_max_abs", "kl"} {
		v, ok := th.NoiseEnvelope[k]
		if !ok || !finite(v) || v < 0 || v != 0 {
			add("thresholds noise_envelope %s invalid", k)
		}
	}
	return issues
}

type vBudget struct {
	Limit, Estimated, Elapsed, Remaining float64
	PrefillRate, DecodeRate              float64
	EstimationModel                      string
	Fits                                 bool
}

func budgetNumber(m map[string]any, key string) (float64, bool) {
	raw, ok := m[key]
	if !ok {
		return 0, false
	}
	var v float64
	switch x := raw.(type) {
	case float64:
		v = x
	case int:
		v = float64(x)
	case int64:
		v = float64(x)
	default:
		return 0, false
	}
	if !finite(v) {
		return 0, false
	}
	return v, true
}

func parseVerifyBudget(m map[string]any) (vBudget, []string) {
	var b vBudget
	var issues []string
	if m == nil {
		return b, []string{"budget object missing"}
	}
	vars := []struct {
		name string
		dst  *float64
	}{{"limit_seconds", &b.Limit}, {"estimated_seconds", &b.Estimated}, {"elapsed_seconds", &b.Elapsed}, {"remaining_seconds", &b.Remaining}, {"prefill_rate", &b.PrefillRate}, {"decode_rate", &b.DecodeRate}}
	for _, it := range vars {
		v, ok := budgetNumber(m, it.name)
		if !ok {
			issues = append(issues, "budget "+it.name+" missing/non-finite/non-number")
			continue
		}
		*it.dst = v
	}
	em, ok := m["estimation_model"].(string)
	if !ok || em == "" {
		issues = append(issues, "budget estimation_model missing/empty")
	}
	b.EstimationModel = em
	fits, ok := m["fits"].(bool)
	if !ok {
		issues = append(issues, "budget fits missing/non-bool")
	}
	b.Fits = fits
	if len(issues) > 0 {
		return b, issues
	}
	if b.Limit <= 0 || b.Estimated < 0 || b.Elapsed < 0 || b.PrefillRate < 0 || b.DecodeRate < 0 {
		issues = append(issues, "budget numeric fields out of range")
	}
	if math.Abs(b.Remaining-(b.Limit-b.Elapsed)) > 1e-9 {
		issues = append(issues, fmt.Sprintf("budget remaining_seconds %g != limit-elapsed %g", b.Remaining, b.Limit-b.Elapsed))
	}
	wantFits := b.Estimated <= b.Limit && b.Elapsed <= b.Limit
	if b.Fits != wantFits {
		issues = append(issues, fmt.Sprintf("budget fits=%v inconsistent with estimated/elapsed/limit", b.Fits))
	}
	return b, issues
}

func budgetsEqual(a, b vBudget) bool {
	return a.Limit == b.Limit && a.Estimated == b.Estimated && a.Elapsed == b.Elapsed &&
		a.Remaining == b.Remaining && a.PrefillRate == b.PrefillRate && a.DecodeRate == b.DecodeRate &&
		a.EstimationModel == b.EstimationModel && a.Fits == b.Fits
}

func pathWithinDir(base, target string) bool {
	rel, err := filepath.Rel(base, target)
	if err != nil {
		return false
	}
	if rel == "." {
		return true
	}
	return rel != ".." && !strings.HasPrefix(rel, ".."+string(os.PathSeparator)) && !filepath.IsAbs(rel)
}

func resolveContainmentPath(path string) (string, error) {
	abs, err := filepath.Abs(filepath.Clean(path))
	if err != nil {
		return "", err
	}
	parent := filepath.Dir(abs)
	resolvedParent, err := filepath.EvalSymlinks(parent)
	if err != nil {
		resolvedParent = parent
	}
	candidate := filepath.Join(resolvedParent, filepath.Base(abs))
	if fi, lerr := os.Lstat(abs); lerr == nil && fi.Mode()&os.ModeSymlink != 0 {
		if target, rerr := filepath.EvalSymlinks(abs); rerr == nil {
			return target, nil
		}
		if link, rerr := os.Readlink(abs); rerr == nil {
			if !filepath.IsAbs(link) {
				link = filepath.Join(filepath.Dir(abs), link)
			}
			lp := filepath.Dir(filepath.Clean(link))
			if rp, e := filepath.EvalSymlinks(lp); e == nil {
				link = filepath.Join(rp, filepath.Base(filepath.Clean(link)))
			}
			return filepath.Clean(link), nil
		}
	}
	return candidate, nil
}

var allowedExploreRel = []string{
	"b/matrix/cases.jsonl",
	"b/distance/cases.jsonl",
	"supplement/position/cases.jsonl",
	"supplement/behavior/cases.jsonl",
	"c/explore.jsonl",
}

const (
	frozenR0RunID        = "20261215T060127Z"
	fixtureCaseID        = "fixture-main"
	fixtureTaskID        = "fixture-task"
	fixtureKind          = "FIXTURE"
	fixtureFamily        = "selfcheck"
	fixturePosition      = "fixture"
	fixtureCPrefixLen    = 32
	fixtureCRemovedLen   = 16
	fixtureCSuffixLen    = 32
	fixtureCQueryLen     = 8
	fixtureCMaxNewTokens = 2
)

func defaultFrozenExploreRoot() (string, error) {
	home, err := os.UserHomeDir()
	if err != nil {
		return "", fmt.Errorf("%w: resolve user home for frozen R0 cases root: %v", ErrBlocked, err)
	}
	return filepath.Join(home, "noa-research", "runs", frozenR0RunID), nil
}

func allowedExploreRelInRoot(absPath, rootAbs string) string {
	for _, rel := range allowedExploreRel {
		if absPath == filepath.Join(rootAbs, filepath.FromSlash(rel)) {
			return rel
		}
	}
	return ""
}

// verifyCasesSourceWithRoot binds manifest.cases.path (both lexical absolute
// path and symlink real target) to one of the five explore files directly
// under the frozen R0 run directory, then rechecks source SHA and selected raw
// lines. Tests may inject an isolated temporary root through this internal
// helper; the CLI only uses the default frozen root.
func verifyCasesSourceWithRoot(manifest vManifest, cases []vCase, frozenRoot string) (bool, bool, bool, []string) {
	path := manifest.Cases.Path
	if path == "" || strings.Contains(strings.ToLower(path), "holdout") {
		return false, false, false, []string{"cases source path missing or forbidden holdout"}
	}
	abs, err := filepath.Abs(filepath.Clean(path))
	if err != nil {
		return false, false, false, []string{fmt.Sprintf("cases source path resolve: %v", err)}
	}
	if strings.Contains(strings.ToLower(abs), "holdout") {
		return false, false, false, []string{"cases source path is forbidden holdout"}
	}
	if frozenRoot == "" {
		return false, false, false, []string{"frozen R0 cases root is empty"}
	}
	rootAbs, err := filepath.Abs(filepath.Clean(frozenRoot))
	if err != nil {
		return false, false, false, []string{fmt.Sprintf("resolve frozen R0 cases root: %v", err)}
	}
	if strings.Contains(strings.ToLower(rootAbs), "holdout") {
		return false, false, false, []string{"frozen R0 cases root forbidden holdout"}
	}
	rel := allowedExploreRelInRoot(abs, rootAbs)
	if rel == "" {
		return false, false, false, []string{fmt.Sprintf("cases source path is not one of the five allowed explore files directly under frozen R0 root %s: %s", rootAbs, abs)}
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return false, false, false, []string{fmt.Sprintf("cases source symlink resolve failed: %v", err)}
	}
	rootResolved, err := filepath.EvalSymlinks(rootAbs)
	if err != nil {
		return false, false, false, []string{fmt.Sprintf("frozen R0 cases root symlink resolve failed: %v", err)}
	}
	expectedResolved := filepath.Join(rootResolved, filepath.FromSlash(rel))
	if strings.Contains(strings.ToLower(resolved), "holdout") || resolved != expectedResolved {
		return false, false, false, []string{fmt.Sprintf("cases source realpath is not the frozen R0 allowed file: %s -> %s (want %s)", abs, resolved, expectedResolved)}
	}
	info, err := os.Stat(resolved)
	if err != nil || !info.Mode().IsRegular() {
		return false, false, false, []string{fmt.Sprintf("cases source is not a regular file: %s", resolved)}
	}
	data, err := os.ReadFile(resolved)
	if err != nil {
		return true, false, false, []string{fmt.Sprintf("read source cases: %v", err)}
	}
	pathOK := true
	var issues []string
	sum := sha256.Sum256(data)
	shaOK := hex.EncodeToString(sum[:]) == manifest.Cases.SHA256 && manifest.Cases.SHA256 != ""
	if !shaOK {
		issues = append(issues, fmt.Sprintf("cases source sha %s != manifest %s", hex.EncodeToString(sum[:]), manifest.Cases.SHA256))
	}
	sourceLine := map[string]string{}
	rowsOK := true
	for ln, line := range strings.Split(string(data), "\n") {
		trim := strings.TrimSpace(line)
		if trim == "" {
			continue
		}
		var obj struct {
			CaseID string `json:"case_id"`
		}
		if err := json.Unmarshal([]byte(trim), &obj); err != nil || obj.CaseID == "" {
			rowsOK = false
			issues = append(issues, fmt.Sprintf("source cases line %d invalid JSON/case_id", ln+1))
			continue
		}
		if _, dup := sourceLine[obj.CaseID]; dup {
			rowsOK = false
			issues = append(issues, fmt.Sprintf("source cases duplicate case_id %s", obj.CaseID))
			continue
		}
		sourceLine[obj.CaseID] = trim
	}
	for _, c := range cases {
		raw, ok := sourceLine[c.CaseID]
		if !ok || raw != c.RawLine {
			rowsOK = false
			issues = append(issues, fmt.Sprintf("case %s raw line does not match selected source line", c.CaseID))
		}
	}
	return pathOK, shaOK, rowsOK, issues
}

// fixtureCanonicalRawLine independently reconstructs the exact JSON line
// emitted by selfcheck for the fixed short fixture (P=32/X=16/S=32/Q=8).
func fixtureCanonicalRawLine(ids []int32) ([]byte, error) {
	if len(ids) != fixtureCPrefixLen+fixtureCRemovedLen+fixtureCSuffixLen+fixtureCQueryLen {
		return nil, fmt.Errorf("fixture ids length %d", len(ids))
	}
	lineObj := map[string]any{
		"case_id": fixtureCaseID, "task_id": fixtureTaskID, "split": "explore",
		"kind": fixtureKind, "family": fixtureFamily, "direction": "", "position": fixturePosition,
		"delta": fixtureCRemovedLen, "d": fixtureCSuffixLen,
		"prefix_ids":  ids[:fixtureCPrefixLen],
		"removed_ids": ids[fixtureCPrefixLen : fixtureCPrefixLen+fixtureCRemovedLen],
		"suffix_ids":  ids[fixtureCPrefixLen+fixtureCRemovedLen : fixtureCPrefixLen+fixtureCRemovedLen+fixtureCSuffixLen],
		"query_ids":   ids[fixtureCPrefixLen+fixtureCRemovedLen+fixtureCSuffixLen:],
	}
	return json.Marshal(lineObj)
}

// verifyFixtureContract accepts only artifacts matching the selfcheck-only
// fixture contract, without depending on parent selfcheck.json/thresholds.json
// (which are published only after item 10 completes). It verifies origin
// markers, sample identity/geometry, fixed model-tokenizer-derived input,
// canonical raw line and source/output hashes.
func verifyFixtureContract(manifest vManifest, status vStatus, cases []vCase, actualFiles map[string]string, outDir, modelPath string) (bool, []string) {
	var issues []string
	fail := func(format string, args ...any) {
		issues = append(issues, fmt.Sprintf(format, args...))
	}
	if manifest.SchemaVersion != "r1-1a-v1" {
		fail("fixture manifest schema_version=%q", manifest.SchemaVersion)
	}
	if manifest.Stage != "fixture" {
		fail("stage is %q", manifest.Stage)
	}
	if len(manifest.CLIArgs) != 1 || manifest.CLIArgs[0] != "selfcheck-fixture" {
		fail("fixture cli_args=%v", manifest.CLIArgs)
	}
	if manifest.Cases.Path != "fixture" {
		fail("fixture cases.path=%q", manifest.Cases.Path)
	}
	if manifest.Cases.Count != 1 || len(manifest.Cases.CaseIDs) != 1 || manifest.Cases.CaseIDs[0] != fixtureCaseID {
		fail("fixture cases identity/count mismatch")
	}
	if manifest.Mode != "generate" {
		fail("fixture mode=%q", manifest.Mode)
	}
	if manifest.MaxNewTokens != fixtureCMaxNewTokens {
		fail("fixture max_new_tokens=%d", manifest.MaxNewTokens)
	}
	if !manifest.StateStats || manifest.SharePrefix {
		fail("fixture state_stats/share_prefix mismatch")
	}
	if manifest.Thresholds != nil {
		fail("fixture manifest thresholds must be null")
	}
	if !status.Checks["fixture_stage"] {
		fail("fixture status check fixture_stage missing or false")
	}
	if len(cases) != 1 {
		fail("fixture case count=%d", len(cases))
		return false, issues
	}
	c := cases[0]
	if c.CaseID != fixtureCaseID || c.TaskID != fixtureTaskID || c.Split != "explore" ||
		c.Kind != fixtureKind || c.Family != fixtureFamily || c.Direction != "" || c.Position != fixturePosition ||
		c.Delta != fixtureCRemovedLen || c.D != fixtureCSuffixLen {
		fail("fixture sample identity/metadata mismatch")
	}
	if len(c.P) != fixtureCPrefixLen || len(c.X) != fixtureCRemovedLen || len(c.S) != fixtureCSuffixLen || len(c.Q) != fixtureCQueryLen {
		fail("fixture sample geometry mismatch P=%d X=%d S=%d Q=%d", len(c.P), len(c.X), len(c.S), len(c.Q))
	}
	tok, closeFn, tokVocab, tokEOS, err := openTokenizerOnly(modelPath)
	if err != nil {
		fail("fixture tokenizer load: %v", err)
		return false, issues
	}
	defer closeFn()
	if tokVocab != manifest.Tokenizer.Vocab || tokEOS != manifest.Tokenizer.EOS {
		fail("fixture tokenizer vocab/eos %d/%d != manifest %d/%d", tokVocab, tokEOS, manifest.Tokenizer.Vocab, manifest.Tokenizer.EOS)
	}
	ids, err := expectedFixtureTokens(tok)
	if err != nil {
		fail("fixture expected tokens: %v", err)
	} else {
		raw, err := fixtureCanonicalRawLine(ids)
		if err != nil {
			fail("fixture canonical line: %v", err)
		} else {
			if string(c.RawLine) != string(raw) {
				fail("fixture case raw line does not match canonical selfcheck fixture input")
			}
			rawSum := sha256.Sum256(raw)
			rawSHA := hex.EncodeToString(rawSum[:])
			if manifest.Cases.SHA256 == "" || manifest.Cases.SHA256 != rawSHA {
				fail("fixture manifest cases.sha256 does not match canonical raw line hash")
			}
			fileRaw, readErr := os.ReadFile(filepath.Join(outDir, "cases.jsonl"))
			if readErr != nil {
				fail("read fixture cases.jsonl: %v", readErr)
			} else if string(fileRaw) != string(raw)+"\n" {
				fail("fixture cases.jsonl is not the canonical line plus single newline")
			}
			wantOutSHA := sha256.Sum256(append(append([]byte(nil), raw...), '\n'))
			if manifest.Cases.OutputSHA256 == "" || manifest.Cases.OutputSHA256 != hex.EncodeToString(wantOutSHA[:]) {
				fail("fixture manifest cases.output_sha256 does not match canonical cases.jsonl")
			}
			if actualFiles["cases.jsonl"] != manifest.Cases.OutputSHA256 || actualFiles["cases.jsonl"] != hex.EncodeToString(wantOutSHA[:]) {
				fail("fixture cases.jsonl artifact hash mismatch")
			}
		}
	}
	return len(issues) == 0, issues
}

// Run reads and independently validates an output directory. It never writes
// inside OutDir; verify output goes to ResultOut (exclusive create) or stdout.
func Run(opts Options) (*Result, error) {
	return runWithFrozenRoot(opts, "")
}

// runWithFrozenRoot is the internal verification entry used by tests to
// inject an isolated temporary frozen R0 root. Production Run always uses the
// default frozen R0 directory; there is no CLI/env override.
func runWithFrozenRoot(opts Options, frozenRoot string) (*Result, error) {
	if opts.RecomputeAtolSet && opts.ThresholdsPath != "" {
		return nil, fmt.Errorf("%w: --thresholds and --recompute-atol are mutually exclusive", ErrInvalidArgs)
	}
	if !opts.RecomputeAtolSet && opts.ThresholdsPath == "" {
		return nil, fmt.Errorf("%w: one of --thresholds or --recompute-atol is required", ErrInvalidArgs)
	}
	if opts.RecomputeAtolSet && (opts.RecomputeAtol != fixedRecomputeAtol || math.IsNaN(opts.RecomputeAtol) || math.IsInf(opts.RecomputeAtol, 0)) {
		return nil, fmt.Errorf("%w: --recompute-atol must equal the fixed %g", ErrInvalidArgs, fixedRecomputeAtol)
	}
	if opts.ReplayCaseCount < 0 {
		return nil, fmt.Errorf("%w: --replay-case-count must be >= 0", ErrInvalidArgs)
	}
	if opts.OutDir == "" || opts.ModelPath == "" {
		return nil, fmt.Errorf("%w: --out and --model are required", ErrInvalidArgs)
	}
	info, err := os.Stat(opts.OutDir)
	if err != nil || !info.IsDir() {
		return nil, fmt.Errorf("%w: output dir missing: %s", ErrBlocked, opts.OutDir)
	}
	outAbs, err := filepath.Abs(filepath.Clean(opts.OutDir))
	if err != nil {
		return nil, fmt.Errorf("%w: resolve output dir: %v", ErrBlocked, err)
	}
	outResolved, err := filepath.EvalSymlinks(outAbs)
	if err != nil {
		return nil, fmt.Errorf("%w: resolve output dir symlink: %v", ErrBlocked, err)
	}
	if opts.ResultOut != "" {
		resAbs, err := filepath.Abs(filepath.Clean(opts.ResultOut))
		if err != nil {
			return nil, fmt.Errorf("%w: resolve result-out: %v", ErrInvalidArgs, err)
		}
		resResolved, err := resolveContainmentPath(opts.ResultOut)
		if err != nil {
			return nil, fmt.Errorf("%w: resolve result-out symlink: %v", ErrInvalidArgs, err)
		}
		if pathWithinDir(outResolved, resResolved) || pathWithinDir(outAbs, resAbs) || pathWithinDir(outResolved, resAbs) || pathWithinDir(outAbs, resResolved) {
			return nil, fmt.Errorf("%w: --result-out %s points inside verified output directory %s", ErrInvalidArgs, opts.ResultOut, opts.OutDir)
		}
		if _, err := os.Lstat(opts.ResultOut); err == nil {
			return nil, fmt.Errorf("%w: %s", ErrOutputExists, opts.ResultOut)
		}
	}
	if _, err := os.Stat(opts.ModelPath); err != nil {
		return nil, fmt.Errorf("%w: model missing: %v", ErrBlocked, err)
	}
	atol := fixedRecomputeAtol
	if opts.RecomputeAtolSet {
		atol = opts.RecomputeAtol
	}
	result := &Result{Checks: map[string]bool{}, Mismatches: []string{}}
	mismatch := func(format string, args ...any) {
		msg := fmt.Sprintf(format, args...)
		result.Mismatches = append(result.Mismatches, msg)
	}
	check := func(name string, ok bool, format string, args ...any) {
		if prev, exists := result.Checks[name]; exists {
			result.Checks[name] = prev && ok
		} else {
			result.Checks[name] = ok
		}
		if !ok {
			mismatch(format, args...)
		}
	}

	// Basic hash-chain and manifest/status reads.
	var manifest vManifest
	if err := readJSONFile(filepath.Join(opts.OutDir, "manifest.json"), &manifest); err != nil {
		return nil, fmt.Errorf("%w: read manifest: %v", ErrBlocked, err)
	}
	var status vStatus
	if err := readJSONFile(filepath.Join(opts.OutDir, "status.json"), &status); err != nil {
		return nil, fmt.Errorf("%w: read status: %v", ErrBlocked, err)
	}
	if opts.RecomputeAtolSet && manifest.Stage != "fixture" {
		return nil, fmt.Errorf("%w: --recompute-atol is only allowed for fixture stage", ErrInvalidArgs)
	}
	actualFiles, err := walkArtifacts(opts.OutDir, nil)
	if err != nil {
		return nil, fmt.Errorf("%w: walk output: %v", ErrBlocked, err)
	}
	// status.artifacts must cover every actual file except status.json.
	statusArtifactsExpected := map[string]string{}
	for k, v := range actualFiles {
		if k != "status.json" {
			statusArtifactsExpected[k] = v
		}
	}
	check("status_artifacts_complete", mapsEqual(status.Artifacts, statusArtifactsExpected), "status.artifacts do not match actual output files")
	manifestExpected := map[string]string{}
	for k, v := range actualFiles {
		if k != "manifest.json" && k != "status.json" {
			manifestExpected[k] = v
		}
	}
	check("manifest_artifact_hash_chain", mapsEqual(manifest.ArtifactSHA256, manifestExpected), "manifest.artifact_sha256 does not match non-manifest outputs")
	if status.Artifacts["manifest.json"] != actualFiles["manifest.json"] {
		check("manifest_hash_in_status", false, "status.artifacts manifest hash mismatch")
	} else {
		result.Checks["manifest_hash_in_status"] = true
	}
	check("status_pass", status.Status == "pass", "status=%q is not pass", status.Status)
	check("pending_independent_acceptance", status.PendingIndependentAcceptance, "status.pending_independent_acceptance is false")
	check("no_failures", len(status.Failures) == 0, "status.failures is non-empty")
	check("error_class_empty", status.ErrorClass == "", "status.error_class=%q", status.ErrorClass)
	allChecksTrue := true
	for k, v := range status.Checks {
		if !v {
			allChecksTrue = false
			mismatch("status check failed: %s", k)
		}
	}
	result.Checks["status_checks_all_true"] = allChecksTrue
	if len(status.Checks) == 0 {
		result.Checks["status_checks_all_true"] = false
		mismatch("status.checks is empty")
	}
	// Model SHA and manifest identity.
	modelSHA, err := shaFile(opts.ModelPath)
	if err != nil {
		return nil, fmt.Errorf("%w: hash model: %v", ErrBlocked, err)
	}
	check("model_sha_matches_manifest", modelSHA == manifest.Model.SHA256, "model sha %s != manifest %s", modelSHA, manifest.Model.SHA256)
	check("yuuka_commit_pinned", manifest.YuukaCommit == pinnedYuukaCommit, "yuuka commit %q != pinned %s", manifest.YuukaCommit, pinnedYuukaCommit)
	check("stage_valid", manifest.Stage == "fixture" || manifest.Stage == "smoke" || manifest.Stage == "run", "invalid stage %q", manifest.Stage)
	check("manifest_created", manifest.CreatedUTC != "" && manifest.RunID != "" && manifest.StartedOK(status.StartedUTC, status.EndedUTC), "manifest/status timestamps empty or invalid")
	check("tokenizer_manifest_fields", manifest.Tokenizer.Vocab > 0 && manifest.Tokenizer.Vocab == manifest.Model.Config.VocabSize && manifest.Tokenizer.EOS >= 0 && int(manifest.Tokenizer.EOS) < manifest.Tokenizer.Vocab, "manifest tokenizer vocab/eos invalid or inconsistent")

	// Budget consistency: manifest and status budgets must both be complete,
	// finite, internally consistent, equal, and compatible with pass status.
	manifestBudget, mBudgetIssues := parseVerifyBudget(manifest.Budget)
	statusBudget, sBudgetIssues := parseVerifyBudget(status.Budget)
	check("budget_manifest_fields", len(mBudgetIssues) == 0, "manifest budget invalid: %s", strings.Join(mBudgetIssues, "; "))
	check("budget_status_fields", len(sBudgetIssues) == 0, "status budget invalid: %s", strings.Join(sBudgetIssues, "; "))
	check("budget_manifest_status_consistent", len(mBudgetIssues) == 0 && len(sBudgetIssues) == 0 && budgetsEqual(manifestBudget, statusBudget), "manifest/status budget records inconsistent")
	if status.Status == "pass" {
		ok := len(sBudgetIssues) == 0 && statusBudget.Fits && statusBudget.Elapsed <= statusBudget.Limit && statusBudget.Estimated <= statusBudget.Limit
		check("budget_pass_within_limit", ok, "pass status budget exceeds limit or fits=false")
	} else {
		result.Checks["budget_pass_within_limit"] = true
	}

	// Thresholds check (or fixed recompute tolerance for fixture).
	if opts.ThresholdsPath != "" {
		var th vThresholds
		if err := readJSONFile(opts.ThresholdsPath, &th); err != nil {
			return nil, fmt.Errorf("%w: read thresholds: %v", ErrBlocked, err)
		}
		thSHA, err := shaFile(opts.ThresholdsPath)
		if err != nil {
			return nil, fmt.Errorf("%w: hash thresholds: %v", ErrBlocked, err)
		}
		provIssues := verifyThresholdsParent(opts.ThresholdsPath, thSHA, th, modelSHA, manifest.NoaSourceSHA256, manifest.KVFormat)
		if len(provIssues) > 0 {
			check("thresholds_provenance", false, "thresholds provenance invalid: %s", strings.Join(provIssues, "; "))
		} else {
			result.Checks["thresholds_provenance"] = true
		}
		check("thresholds_model_sha", th.ModelSHA256 == manifest.Model.SHA256 && th.ModelSHA256 == modelSHA, "thresholds model sha mismatch")
		check("thresholds_yuuka_commit", th.YuukaCommit == manifest.YuukaCommit && th.YuukaCommit == pinnedYuukaCommit, "thresholds yuuka commit mismatch")
		check("thresholds_kv_format", strings.EqualFold(th.KVFormat, manifest.KVFormat), "thresholds format %q != manifest %q", th.KVFormat, manifest.KVFormat)
		check("thresholds_source_sha", th.NoaSourceSHA256 != "" && th.NoaSourceSHA256 == manifest.NoaSourceSHA256, "thresholds source sha mismatch")
		check("thresholds_selfcheck_pass", th.SelfcheckPass && len(th.SelfcheckItemIDs) == 10 && len(th.SelfcheckItemPass) == 10, "thresholds selfcheck not passed")
		for i := 1; i <= 10; i++ {
			if !th.SelfcheckItemPass[strconv.Itoa(i)] {
				check("thresholds_selfcheck_pass", false, "thresholds item %d not pass", i)
			}
		}
		check("thresholds_recompute_atol", th.RecomputeAtol == fixedRecomputeAtol, "thresholds recompute_atol=%g != %g", th.RecomputeAtol, fixedRecomputeAtol)
		limitsOK := th.TRope == verifyTRope && th.TRopeF16 == verifyTRopeF16 && finite(th.TRope) && finite(th.TRopeF16)
		negOK := len(th.NegativeControls) > 0
		for _, k := range []string{"negative_shuffle_rejected", "negative_sign_rejected", "same_path_deterministic", "top1_consistent"} {
			if !th.NegativeControls[k] {
				negOK = false
			}
		}
		for _, v := range th.NegativeControls {
			if !v {
				negOK = false
			}
		}
		check("thresholds_limits", limitsOK, "thresholds numeric limits do not match preset spec")
		check("thresholds_negative_controls", negOK, "thresholds negative controls missing or false")
		if manifest.Stage == "run" {
			if manifest.Thresholds == nil {
				check("manifest_thresholds_ref", false, "run manifest missing thresholds reference")
			} else {
				refOK := manifest.Thresholds.Path != "" && manifest.Thresholds.SHA256 == thSHA && sameFileReference(manifest.Thresholds.Path, opts.ThresholdsPath)
				check("manifest_thresholds_ref", refOK, "run manifest thresholds reference missing/mismatch")
			}
		} else if manifest.Thresholds != nil {
			refOK := manifest.Thresholds.SHA256 == thSHA && (manifest.Thresholds.Path == "" || sameFileReference(manifest.Thresholds.Path, opts.ThresholdsPath))
			check("manifest_thresholds_ref", refOK, "manifest thresholds sha/path mismatch")
		}
		if th.RecomputeAtol == fixedRecomputeAtol {
			atol = th.RecomputeAtol
		} else {
			atol = fixedRecomputeAtol
		}
	} else {
		result.Checks["thresholds_source_sha"] = true
		result.Checks["thresholds_selfcheck_pass"] = true
	}
	if manifest.Stage == "run" && opts.ThresholdsPath == "" {
		check("run_requires_thresholds", false, "run stage requires --thresholds")
	}

	// Cases.
	casesPath := filepath.Join(opts.OutDir, "cases.jsonl")
	cases, err := parseCases(casesPath, manifest.Model.Config.VocabSize)
	if err != nil {
		check("cases_valid", false, "cases invalid: %v", err)
		return finishResult(opts, result, atol)
	}
	result.Checks["cases_valid"] = true
	caseByID := map[string]vCase{}
	ids := make([]string, 0, len(cases))
	for _, c := range cases {
		caseByID[c.CaseID] = c
		ids = append(ids, c.CaseID)
	}
	check("cases_count_match", manifest.Cases.Count == len(cases) && manifest.Cases.Count > 0, "manifest cases count %d != %d", manifest.Cases.Count, len(cases))
	check("cases_ids_match", strings.Join(manifest.Cases.CaseIDs, ",") == strings.Join(ids, ","), "manifest case_ids/order do not match cases.jsonl")
	if manifest.Cases.OutputSHA256 != "" && actualFiles["cases.jsonl"] != manifest.Cases.OutputSHA256 {
		check("cases_output_sha", false, "cases.jsonl sha != manifest output_sha256")
	} else {
		result.Checks["cases_output_sha"] = true
	}
	check("cases_source_not_holdout", !strings.Contains(strings.ToLower(manifest.Cases.Path), "holdout"), "manifest cases path contains holdout")
	if manifest.Stage == "fixture" {
		fixOK, fixIssues := verifyFixtureContract(manifest, status, cases, actualFiles, opts.OutDir, opts.ModelPath)
		fixMsg := strings.Join(fixIssues, "; ")
		check("fixture_contract", fixOK, "fixture contract invalid: %s", fixMsg)
		// No external R0 source applies to selfcheck fixture; expose the
		// contract result on the source checks too so fixture bypasses fail
		// all source-binding gates.
		check("cases_source_path", fixOK, "fixture contract/source path invalid: %s", fixMsg)
		check("cases_source_sha", fixOK, "fixture contract/source sha invalid: %s", fixMsg)
		check("cases_source_rows", fixOK, "fixture contract/source rows invalid: %s", fixMsg)
	} else {
		root := frozenRoot
		if root == "" {
			var rootErr error
			root, rootErr = defaultFrozenExploreRoot()
			if rootErr != nil {
				check("cases_source_path", false, "resolve frozen R0 cases root: %v", rootErr)
				check("cases_source_sha", false, "resolve frozen R0 cases root: %v", rootErr)
				check("cases_source_rows", false, "resolve frozen R0 cases root: %v", rootErr)
				root = ""
			}
		}
		if root != "" {
			pathOK, shaOK, rowsOK, srcIssues := verifyCasesSourceWithRoot(manifest, cases, root)
			check("cases_source_path", pathOK, "cases source path invalid: %s", strings.Join(srcIssues, "; "))
			check("cases_source_sha", shaOK, "cases source sha invalid: %s", strings.Join(srcIssues, "; "))
			check("cases_source_rows", rowsOK, "cases source rows mismatch: %s", strings.Join(srcIssues, "; "))
		}
	}
	for _, c := range cases {
		if len(c.P)+len(c.X)+len(c.S) > manifest.Model.Config.ContextLength {
			check("cases_fit_context", false, "case %s old length exceeds context", c.CaseID)
		}
		if len(c.P)+len(c.S)+len(c.Q)+manifest.MaxNewTokens > manifest.Model.Config.ContextLength {
			check("cases_fit_context", false, "case %s edited+Q+maxNew exceeds context", c.CaseID)
		}
	}
	if _, ok := result.Checks["cases_fit_context"]; !ok {
		result.Checks["cases_fit_context"] = true
	}

	// Logits index and files.
	var entries []logitEntry
	if err := readJSONFile(filepath.Join(opts.OutDir, "logits_index.json"), &entries); err != nil {
		check("logits_index_valid", false, "logits_index invalid: %v", err)
		return finishResult(opts, result, atol)
	}
	check("logits_index_valid", true, "")
	logitsByCase := map[string]map[string][]float32{}
	indexPaths := map[string]bool{}
	indexEntries := map[string]logitEntry{}
	logitsFilesOK := true
	for _, e := range entries {
		key := e.CaseID + "/" + e.Group
		if _, dup := indexEntries[key]; dup {
			check("logit_index_unique", false, "duplicate logits index entry %s", key)
		}
		indexEntries[key] = e
		if e.CaseID == "" || (e.Group != "A" && e.Group != "B" && e.Group != "C" && e.Group != "D") {
			check("logit_index_fields", false, "invalid logits index case/group %q/%q", e.CaseID, e.Group)
			continue
		}
		if e.Vocab != manifest.Model.Config.VocabSize || e.DType != "float32-le" || e.Bytes != e.Vocab*4 {
			check("logit_index_fields", false, "invalid logits index fields for %s", key)
		}
		if filepath.IsAbs(e.Path) || strings.Contains(e.Path, "..") || strings.Contains(e.Path, "\\") {
			check("logit_index_path", false, "unsafe logits path %q", e.Path)
			continue
		}
		if indexPaths[e.Path] {
			check("logit_index_path", false, "duplicate logits path %q", e.Path)
		}
		indexPaths[e.Path] = true
		raw, err := os.ReadFile(filepath.Join(opts.OutDir, filepath.FromSlash(e.Path)))
		if err != nil {
			logitsFilesOK = false
			check("logits_files_exist", false, "missing logits file %s: %v", e.Path, err)
			continue
		}
		sum := sha256.Sum256(raw)
		if hex.EncodeToString(sum[:]) != e.SHA256 || actualFiles[e.Path] != e.SHA256 {
			check("logits_sha", false, "logits sha mismatch for %s", e.Path)
		}
		if e.Path != filepath.ToSlash(filepath.Join("logits", e.CaseID, e.Group+".f32")) {
			check("logit_index_path", false, "unexpected logits path %q", e.Path)
		}
		if len(raw) != e.Vocab*4 {
			check("logits_bytes", false, "logits bytes mismatch for %s", key)
			continue
		}
		vec := make([]float32, e.Vocab)
		for i := range vec {
			vec[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
			if !finite(float64(vec[i])) {
				check("logits_finite", false, "non-finite logit in %s at %d", key, i)
				break
			}
		}
		if logitsByCase[e.CaseID] == nil {
			logitsByCase[e.CaseID] = map[string][]float32{}
		}
		logitsByCase[e.CaseID][e.Group] = vec
	}
	result.Checks["logits_files_exist"] = logitsFilesOK
	if !logitsFilesOK {
		// failure was already reported above when the file read failed
	}
	for _, k := range []string{"logit_index_unique", "logit_index_fields", "logit_index_path", "logits_sha", "logits_bytes", "logits_finite"} {
		if _, ok := result.Checks[k]; !ok {
			result.Checks[k] = true
		}
	}
	// Ensure expected logits file set exactly matches index and no extra files.
	logitActual := map[string]bool{}
	for p := range actualFiles {
		if strings.HasPrefix(p, "logits/") {
			logitActual[p] = true
		}
	}
	expectedLogitPaths := map[string]bool{}
	for k, e := range indexEntries {
		if caseByID[e.CaseID].CaseID == "" && e.CaseID != "" {
			// case membership checked below
			_ = k
		}
		expectedLogitPaths[e.Path] = true
	}
	check("logits_file_set", mapsEqualBool(logitActual, expectedLogitPaths), "logits file set differs from logits_index.json")
	check("logit_entry_count", len(indexEntries) == len(cases)*4, "logits index entries %d != %d", len(indexEntries), len(cases)*4)

	// Groups.
	groupRaw, err := os.ReadFile(filepath.Join(opts.OutDir, "groups.jsonl"))
	if err != nil {
		check("groups_valid", false, "read groups: %v", err)
		return finishResult(opts, result, atol)
	}
	groupByKey := map[string]vGroup{}
	var parsedGroups []vGroup
	requiredGroupKeys := []string{"case_id", "task_id", "kind", "group", "generated", "first_token_id",
		"preferred_token_A", "top1_mismatch", "kl_A_to_g", "kl", "question_start_position",
		"kv_len_after_probe", "state_pos_after", "probe_s", "restore_s", "generate_s",
		"generated_ids", "answer_ids", "generated_tokens", "answer_tokens", "eos_hit",
		"stop_reason", "text", "mode", "error"}
	for ln, line := range strings.Split(string(groupRaw), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var rawMap map[string]json.RawMessage
		if err := json.Unmarshal([]byte(line), &rawMap); err != nil {
			check("groups_valid", false, "groups line %d invalid JSON: %v", ln+1, err)
			continue
		}
		for _, k := range requiredGroupKeys {
			if _, ok := rawMap[k]; !ok {
				check("groups_fields", false, "groups line %d missing field %s", ln+1, k)
			}
		}
		var g vGroup
		if err := json.Unmarshal([]byte(line), &g); err != nil {
			check("groups_valid", false, "groups line %d unmarshal: %v", ln+1, err)
			continue
		}
		key := g.CaseID + "/" + g.Group
		if _, dup := groupByKey[key]; dup {
			check("groups_unique", false, "duplicate group row %s", key)
			continue
		}
		groupByKey[key] = g
		parsedGroups = append(parsedGroups, g)
	}
	// Load the matching tokenizer for generation text validation even when
	// replay-case-count is 0. Probe-only outputs require no tokenizer load.
	needTokenizer := false
	for _, g := range parsedGroups {
		if g.Generated || g.Mode == "generate" {
			needTokenizer = true
			break
		}
	}
	var answerDecode func([]int32) (string, error)
	if needTokenizer {
		decoder, closeDecoder, tokVocab, tokEOS, tokErr := openTokenizerOnly(opts.ModelPath)
		if closeDecoder != nil {
			defer closeDecoder()
		}
		if tokErr != nil {
			check("groups_generation_tokenizer", false, "open tokenizer for answer decode: %v", tokErr)
		} else {
			check("groups_generation_tokenizer", tokVocab == manifest.Tokenizer.Vocab && tokEOS == manifest.Tokenizer.EOS, "model tokenizer vocab/eos %d/%d != manifest %d/%d", tokVocab, tokEOS, manifest.Tokenizer.Vocab, manifest.Tokenizer.EOS)
			answerDecode = decoder.Decode
		}
	}
	for _, g := range parsedGroups {
		key := g.CaseID + "/" + g.Group
		c, ok := caseByID[g.CaseID]
		if !ok {
			check("groups_case_ids", false, "groups contains unknown case_id %q", g.CaseID)
			continue
		}
		edited := len(c.P) + len(c.S)
		qLen := len(c.Q)
		if !finite(g.KLAtoG) || !finite(g.KL) || g.KLAtoG < 0 || g.KL != g.KLAtoG {
			check("groups_metrics", false, "%s invalid group KL fields", key)
		}
		if !finite(g.ProbeS) || !finite(g.RestoreS) || !finite(g.GenerateS) || g.ProbeS < 0 || g.RestoreS < 0 || g.GenerateS < 0 {
			check("groups_timings", false, "%s invalid timings", key)
		}
		if g.QuestionStartPosition != edited || g.KVLenAfterProbe != edited+qLen || g.StatePosAfter != edited+qLen {
			check("groups_positions", false, "%s position fields invalid", key)
		}
		if g.PreferredTokenA < 0 || int(g.PreferredTokenA) >= manifest.Model.Config.VocabSize || g.FirstTokenID < 0 || int(g.FirstTokenID) >= manifest.Model.Config.VocabSize {
			check("groups_tokens_range", false, "%s token fields out of range", key)
		}
		if g.Top1Mismatch != 0 && g.Top1Mismatch != 1 {
			check("groups_top1", false, "%s top1_mismatch not 0/1", key)
		}
		if g.Group == "A" && (g.KLAtoG != 0 || g.Top1Mismatch != 0) {
			check("groups_a_reference", false, "%s A reference fields non-zero", key)
		}
		if g.Error != "" {
			check("groups_error_empty", false, "%s error field non-empty", key)
		}
		resolvedMode := manifest.Mode
		if resolvedMode == "" || resolvedMode == "auto" {
			if c.Kind == "BEHAVIOR" || strings.HasPrefix(c.CaseID, "c-") {
				resolvedMode = "generate"
			} else {
				resolvedMode = "probe"
			}
		}
		if g.Mode != resolvedMode || (g.Mode != "probe" && g.Mode != "generate") {
			check("groups_mode", false, "%s mode %q != resolved %q", key, g.Mode, resolvedMode)
		}
		if g.Mode == "probe" {
			if g.Generated || g.GeneratedIDs == nil || g.AnswerIDs == nil || len(g.GeneratedIDs) != 0 || len(g.AnswerIDs) != 0 ||
				g.GeneratedTokens != 0 || g.AnswerTokens != 0 || g.EOSHit || g.StopReason != "" || g.Text != "" || g.GenerateS != 0 {
				check("groups_probe_fields", false, "%s probe generation fields invalid", key)
			}
		} else {
			if !g.Generated {
				check("groups_generate_flag", false, "%s generate row generated=false", key)
			}
			genErr := validateGenForModel(g, manifest.MaxNewTokens, manifest.Model.Config.VocabSize, manifest.Tokenizer.EOS, answerDecode)
			if genErr != nil {
				check("groups_generation", false, "%s generation invalid: %v", key, genErr)
			}
			if len(g.GeneratedIDs) > 0 && g.FirstTokenID != g.GeneratedIDs[0] {
				check("groups_first_token", false, "%s first_token_id != generated_ids[0]", key)
			}
			if len(g.AnswerIDs) == 0 && g.Text != "" {
				check("groups_text", false, "%s text non-empty with zero answer tokens", key)
			}
		}
		if g.Kind != c.Kind || g.TaskID != c.TaskID {
			check("groups_metadata", false, "%s metadata mismatch", key)
		}
	}
	for _, k := range []string{"groups_valid", "groups_fields", "groups_unique", "groups_case_ids", "groups_metrics",
		"groups_timings", "groups_positions", "groups_tokens_range", "groups_top1", "groups_a_reference",
		"groups_error_empty", "groups_mode", "groups_probe_fields", "groups_generate_flag", "groups_generation",
		"groups_generation_tokenizer", "groups_first_token", "groups_text", "groups_metadata"} {
		if _, ok := result.Checks[k]; !ok {
			result.Checks[k] = true
		}
	}
	check("groups_count_match", len(groupByKey) == len(cases)*4, "group rows %d != %d", len(groupByKey), len(cases)*4)
	for _, c := range cases {
		for _, g := range []string{"A", "B", "C", "D"} {
			if _, ok := groupByKey[c.CaseID+"/"+g]; !ok {
				check("groups_case_set", false, "missing group row %s/%s", c.CaseID, g)
			}
		}
	}
	if _, ok := result.Checks["groups_case_set"]; !ok {
		result.Checks["groups_case_set"] = true
	}

	// Paired CSV and independent metric recomputation.
	pairedByCase, header, err := parseCSVMap(filepath.Join(opts.OutDir, "paired.csv"))
	if err != nil {
		check("paired_valid", false, "paired.csv: %v", err)
		return finishResult(opts, result, atol)
	}
	check("paired_header", headerEqual(header, pairedColumns), "paired.csv header mismatch")
	check("paired_count_match", len(pairedByCase) == len(cases), "paired rows %d != %d", len(pairedByCase), len(cases))
	expectedMetricFields := map[string]bool{
		"kl_A": true, "kl_B": true, "kl_C": true, "kl_D": true, "kv_increment": true,
		"rec_increment": true, "joint_increment": true, "M_KV": true, "M_S": true,
		"interaction": true, "G": true, "kv_restore_delta": true, "kl_D_to_add": true, "kl_A_to_add": true,
	}
	for _, c := range cases {
		row, ok := pairedByCase[c.CaseID]
		if !ok {
			check("paired_case_set", false, "paired missing case %s", c.CaseID)
			continue
		}
		if row["task_id"] != c.TaskID || row["kind"] != c.Kind || row["split"] != c.Split ||
			row["position"] != c.Position || row["family"] != c.Family || row["direction"] != c.Direction ||
			row["error"] != "" {
			check("paired_metadata", false, "case %s paired metadata mismatch", c.CaseID)
		}
		delta, err1 := strconv.Atoi(row["delta"])
		d, err2 := strconv.Atoi(row["d"])
		if err1 != nil || err2 != nil || delta != c.Delta || d != c.D {
			check("paired_lengths", false, "case %s paired delta/d mismatch", c.CaseID)
		}
		logits := logitsByCase[c.CaseID]
		if len(logits) != 4 {
			check("paired_metrics", false, "case %s missing logits for recompute", c.CaseID)
			continue
		}
		cm, err := computeMetrics(logits)
		if err != nil {
			check("paired_metrics", false, "case %s metric recompute: %v", c.CaseID, err)
			continue
		}
		parsedFloats := map[string]float64{}
		for f := range expectedMetricFields {
			v, err := strconv.ParseFloat(row[f], 64)
			if err != nil || !finite(v) {
				check("paired_floats", false, "case %s invalid float %s=%q", c.CaseID, f, row[f])
				continue
			}
			parsedFloats[f] = v
		}
		recomputed := map[string]float64{
			"kl_A": cm.KLA, "kl_B": cm.KLB, "kl_C": cm.KLC, "kl_D": cm.KLD,
			"kv_increment": cm.KVIncrement, "rec_increment": cm.RecIncrement, "joint_increment": cm.JointIncrement,
			"M_KV": cm.MKV, "M_S": cm.MS, "interaction": cm.Interaction, "G": cm.G,
			"kv_restore_delta": cm.G, "kl_D_to_add": cm.KLDToAdd, "kl_A_to_add": cm.KLAToAdd,
		}
		for f, want := range recomputed {
			if got, ok := parsedFloats[f]; ok && !approxEqual(want, got, atol) {
				check("paired_metrics", false, "case %s %s recorded=%g recomputed=%g diff=%g", c.CaseID, f, got, want, math.Abs(got-want))
			}
		}
		check("paired_kl_nonnegative", cm.KLA >= 0 && cm.KLB >= 0 && cm.KLC >= 0 && cm.KLD >= 0 && cm.KLDToAdd >= 0 && cm.KLAToAdd >= 0, "case %s negative KL recomputed", c.CaseID)
		if row["negative_clamps"] != strconv.Itoa(cm.NegativeClamps) {
			check("paired_negative_clamps", false, "case %s negative_clamps=%q recomputed=%d", c.CaseID, row["negative_clamps"], cm.NegativeClamps)
		}
		// Integer columns.
		top := []int{cm.MisA, cm.MisB, cm.MisC, cm.MisD}
		for i, name := range []string{"top1_A", "top1_B", "top1_C", "top1_D"} {
			if row[name] != strconv.Itoa(top[i]) {
				check("paired_top1", false, "case %s %s mismatch", c.CaseID, name)
			}
		}
		preferred := []int32{cm.Top1A, cm.Top1B, cm.Top1C, cm.Top1D}
		for i, name := range []string{"preferred_token_A", "preferred_token_B", "preferred_token_C", "preferred_token_D"} {
			if row[name] != strconv.FormatInt(int64(preferred[i]), 10) {
				check("paired_preferred", false, "case %s %s mismatch", c.CaseID, name)
			}
		}
		if row["question_start_position"] != strconv.Itoa(len(c.P)+len(c.S)) {
			check("paired_positions", false, "case %s question_start_position mismatch", c.CaseID)
		}
		for _, name := range []string{"prefill_old_s", "prefill_edited_s", "snapshot_old_s", "snapshot_edited_s", "drop_s", "restore_total_s", "probe_total_s", "generate_total_s", "elapsed_s"} {
			v, err := strconv.ParseFloat(row[name], 64)
			if err != nil || !finite(v) || v < 0 {
				check("paired_timings", false, "case %s invalid timing %s", c.CaseID, name)
			}
		}
		// Cross-check groups rows against recomputed metrics and paired row.
		for i, grp := range []string{"A", "B", "C", "D"} {
			g, ok := groupByKey[c.CaseID+"/"+grp]
			if !ok {
				continue
			}
			wantKL := []float64{cm.KLA, cm.KLB, cm.KLC, cm.KLD}[i]
			if !approxEqual(g.KLAtoG, wantKL, atol) || !approxEqual(g.KL, wantKL, atol) {
				check("groups_metrics_match_logits", false, "case %s group %s KL mismatch", c.CaseID, grp)
			}
			if g.PreferredTokenA != cm.Top1A || g.Top1Mismatch != top[i] {
				check("groups_top1_match_logits", false, "case %s group %s top1 mismatch", c.CaseID, grp)
			}
			if grp == "A" || g.Mode == "probe" {
				if g.FirstTokenID != preferred[i] {
					check("groups_first_token_probe", false, "case %s group %s first_token_id != argmax", c.CaseID, grp)
				}
			}
			if g.Mode == "generate" && len(g.GeneratedIDs) > 0 && g.FirstTokenID != preferred[i] {
				check("groups_first_token_generate", false, "case %s group %s first_token_id != argmax", c.CaseID, grp)
			}
		}
		// Independent recompute results stored for diagnostics.
		if result.Recomputed == nil {
			result.Recomputed = map[string]any{}
		}
		result.Recomputed[c.CaseID] = map[string]any{
			"kl_A": cm.KLA, "kl_B": cm.KLB, "kl_C": cm.KLC, "kl_D": cm.KLD,
			"G": cm.G, "interaction": cm.Interaction, "kl_D_to_add": cm.KLDToAdd, "kl_A_to_add": cm.KLAToAdd,
			"negative_clamps": cm.NegativeClamps,
		}
	}
	for _, k := range []string{"paired_case_set", "paired_metadata", "paired_lengths", "paired_metrics", "paired_floats",
		"paired_kl_nonnegative", "paired_negative_clamps", "paired_top1", "paired_preferred", "paired_positions",
		"paired_timings", "groups_metrics_match_logits", "groups_top1_match_logits", "groups_first_token_probe",
		"groups_first_token_generate"} {
		if _, ok := result.Checks[k]; !ok {
			result.Checks[k] = true
		}
	}

	// States CSV independent structural and formula validation.
	expectedRowsPerCase := 0
	recLayers := map[int]bool{}
	rank := manifest.Model.Config.SSMTimeStepRank
	for layer := 0; layer < manifest.Model.Config.BlockCount; layer++ {
		if (layer+1)%manifest.Model.Config.FullAttentionInterval != 0 {
			recLayers[layer] = true
		}
	}
	if manifest.StateStats {
		expectedRowsPerCase = len(recLayers) * (rank + 1)
	}
	actualStateRows := 0
	if manifest.StateStats {
		f, err := os.Open(filepath.Join(opts.OutDir, "states.csv"))
		if err != nil {
			check("states_valid", false, "open states.csv: %v", err)
		} else {
			r := csv.NewReader(f)
			records, rerr := r.ReadAll()
			f.Close()
			if rerr != nil || len(records) == 0 {
				check("states_valid", false, "read states.csv: %v", rerr)
			} else {
				check("states_header", headerEqual(records[0], stateColumns), "states.csv header mismatch")
				seen := map[string]bool{}
				for ri, rec := range records[1:] {
					actualStateRows++
					if len(rec) != len(stateColumns) {
						check("states_valid", false, "states row %d wrong column count", ri+1)
						continue
					}
					rm := map[string]string{}
					for j, h := range stateColumns {
						rm[h] = rec[j]
					}
					c, ok := caseByID[rm["case_id"]]
					if !ok {
						check("states_case_ids", false, "states unknown case %q", rm["case_id"])
						continue
					}
					key := fmt.Sprintf("%s/%s/%s/%s", rm["case_id"], rm["channel"], rm["layer"], rm["head"])
					if seen[key] {
						check("states_unique", false, "duplicate states key %s", key)
					}
					seen[key] = true
					layer, errL := strconv.Atoi(rm["layer"])
					head, errH := strconv.Atoi(rm["head"])
					if errL != nil || errH != nil || !recLayers[layer] {
						check("states_keys", false, "states row invalid layer/head %s", key)
						continue
					}
					if rm["channel"] == "gdn" {
						if head < 0 || head >= rank {
							check("states_keys", false, "states gdn head out of range %s", key)
						}
					} else if rm["channel"] == "conv" {
						if head != -1 {
							check("states_keys", false, "states conv head must be -1 %s", key)
						}
					} else {
						check("states_keys", false, "states invalid channel %q", rm["channel"])
					}
					dist, errD := strconv.Atoi(rm["distance"])
					if errD != nil || dist != c.D || rm["task_id"] != c.TaskID || rm["kind"] != c.Kind ||
						rm["kv_format"] != manifest.KVFormat {
						check("states_metadata", false, "states metadata mismatch %s", key)
					}
					num, e1 := strconv.ParseFloat(rm["num"], 64)
					den, e2 := strconv.ParseFloat(rm["den"], 64)
					rel, e3 := strconv.ParseFloat(rm["rel"], 64)
					if e1 != nil || e2 != nil || e3 != nil || !finite(num) || !finite(den) || !finite(rel) || num < 0 || den < 0 || rel < 0 {
						check("states_values", false, "states invalid value %s", key)
						continue
					}
					floorDen := den
					if floorDen < 1e-8 {
						floorDen = 1e-8
					}
					wantRel := num / floorDen
					if !approxEqual(rel, wantRel, atol) {
						check("states_values", false, "states rel mismatch %s: %g vs %g", key, rel, wantRel)
					}
				}
				expectedKeys := map[string]bool{}
				for _, c := range cases {
					for layer := range recLayers {
						expectedKeys[fmt.Sprintf("%s/conv/%d/-1", c.CaseID, layer)] = true
						for head := 0; head < rank; head++ {
							expectedKeys[fmt.Sprintf("%s/gdn/%d/%d", c.CaseID, layer, head)] = true
						}
					}
				}
				check("states_key_set", len(seen) == len(expectedKeys), "states rows seen=%d expected=%d", len(seen), len(expectedKeys))
				for k := range expectedKeys {
					if !seen[k] {
						check("states_key_set", false, "states missing key %s", k)
						break
					}
				}
			}
		}
		for _, k := range []string{"states_valid", "states_header", "states_case_ids", "states_unique", "states_keys", "states_metadata", "states_values", "states_key_set"} {
			if _, ok := result.Checks[k]; !ok {
				result.Checks[k] = true
			}
		}
	}
	// Status counts.
	wantCounts := map[string]int{
		"cases": len(cases), "groups": len(groupByKey), "paired_rows": len(pairedByCase),
		"state_rows": actualStateRows, "expected_state_rows": len(cases) * expectedRowsPerCase,
		"logit_files": len(entries),
	}
	check("status_counts", countsEqual(status.Counts, wantCounts), "status.counts mismatch: %v vs %v", status.Counts, wantCounts)

	// Replay path after all file checks pass so a broken file chain is reported first.
	if opts.ReplayCaseCount > len(cases) {
		return nil, fmt.Errorf("%w: --replay-case-count %d exceeds case count %d", ErrInvalidArgs, opts.ReplayCaseCount, len(cases))
	}
	if opts.ReplayCaseCount > 0 {
		if len(result.Mismatches) > 0 {
			result.Replay = map[string]any{"skipped": "file/metric checks failed"}
		} else {
			replayInfo, repErrs := runReplay(opts, manifest, cases, groupByKey, pairedByCase, logitsByCase, atol)
			result.Replay = replayInfo
			if len(repErrs) > 0 {
				check("replay_consistency", false, "replay mismatches: %s", strings.Join(repErrs, "; "))
			} else {
				result.Checks["replay_consistency"] = true
			}
		}
	}
	if len(result.Mismatches) > 0 {
		result.Status = "invalid"
	} else {
		result.Status = "pass"
	}
	if err := finishResultWrites(opts, result, atol); err != nil {
		return nil, err
	}
	if len(result.Mismatches) > 0 {
		return result, fmt.Errorf("%w: verification found %d mismatches", ErrInvalid, len(result.Mismatches))
	}
	return result, nil
}

func finishResult(opts Options, result *Result, atol float64) (*Result, error) {
	if len(result.Mismatches) > 0 {
		result.Status = "invalid"
	} else {
		result.Status = "pass"
	}
	if err := finishResultWrites(opts, result, atol); err != nil {
		return nil, err
	}
	if len(result.Mismatches) > 0 {
		return result, fmt.Errorf("%w: verification found %d mismatches", ErrInvalid, len(result.Mismatches))
	}
	return result, nil
}

func finishResultWrites(opts Options, result *Result, atol float64) error {
	if result.Checks == nil {
		result.Checks = map[string]bool{}
	}
	if result.Mismatches == nil {
		result.Mismatches = []string{}
	}
	if len(result.Mismatches) == 0 {
		result.Status = "pass"
	}
	data, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if opts.ResultOut != "" {
		f, err := os.OpenFile(opts.ResultOut, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
		if err != nil {
			if os.IsExist(err) {
				return fmt.Errorf("%w: %s", ErrOutputExists, opts.ResultOut)
			}
			return err
		}
		if _, err := f.Write(data); err != nil {
			f.Close()
			return err
		}
		return f.Close()
	}
	_, err = os.Stdout.Write(data)
	return err
}

func mapsEqual(a, b map[string]string) bool {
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

func mapsEqualBool(a, b map[string]bool) bool {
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

func countsEqual(actual map[string]any, want map[string]int) bool {
	for k, w := range want {
		raw, ok := actual[k]
		if !ok {
			return false
		}
		switch v := raw.(type) {
		case float64:
			if int(v) != w || float64(int(v)) != v {
				return false
			}
		case int:
			if v != w {
				return false
			}
		default:
			return false
		}
	}
	return len(actual) == len(want)
}

// StartedOK is a tiny helper to avoid importing time just for emptiness check.
func (m vManifest) StartedOK(a, b string) bool { return a != "" && b != "" }

func validateGen(g vGroup, maxNew int) error {
	if g.StopReason != "eos" && g.StopReason != "max_new_tokens" {
		return fmt.Errorf("invalid stop_reason %q", g.StopReason)
	}
	if len(g.GeneratedIDs) != g.GeneratedTokens || len(g.AnswerIDs) != g.AnswerTokens {
		return fmt.Errorf("token counts do not match slices")
	}
	if g.GeneratedTokens < 1 || g.GeneratedTokens > maxNew {
		return fmt.Errorf("generated_tokens %d outside 1..%d", g.GeneratedTokens, maxNew)
	}
	if len(g.GeneratedIDs) == 0 {
		return fmt.Errorf("empty generated_ids")
	}
	if (g.StopReason == "eos") != g.EOSHit {
		return fmt.Errorf("stop_reason/eos_hit mismatch")
	}
	if g.StopReason == "max_new_tokens" && (g.GeneratedTokens != maxNew || g.EOSHit) {
		return fmt.Errorf("max_new_tokens length mismatch")
	}
	wantAnswer := g.GeneratedTokens
	if g.EOSHit {
		wantAnswer--
	}
	if g.AnswerTokens != wantAnswer {
		return fmt.Errorf("answer_tokens mismatch")
	}
	if g.FirstTokenID != g.GeneratedIDs[0] {
		return fmt.Errorf("first_token_id mismatch")
	}
	for i := 0; i < g.AnswerTokens; i++ {
		if g.AnswerIDs[i] != g.GeneratedIDs[i] {
			return fmt.Errorf("answer_ids not prefix of generated_ids")
		}
	}
	for _, id := range g.GeneratedIDs {
		if id < 0 {
			return fmt.Errorf("negative generated token id")
		}
	}
	return nil
}

func sameFileReference(a, b string) bool {
	absA, errA := filepath.Abs(filepath.Clean(a))
	absB, errB := filepath.Abs(filepath.Clean(b))
	if errA == nil && errB == nil && absA == absB {
		return true
	}
	ia, ea := os.Stat(a)
	ib, eb := os.Stat(b)
	if ea == nil && eb == nil && os.SameFile(ia, ib) {
		return true
	}
	if errA == nil && errB == nil {
		ra, rerrA := filepath.EvalSymlinks(absA)
		rb, rerrB := filepath.EvalSymlinks(absB)
		if rerrA == nil && rerrB == nil && ra == rb {
			return true
		}
	}
	return false
}

func validateGenForModel(g vGroup, maxNew, vocab int, eos int32, decode func([]int32) (string, error)) error {
	if vocab <= 0 {
		return fmt.Errorf("invalid vocab size %d", vocab)
	}
	if eos < 0 || int(eos) >= vocab {
		return fmt.Errorf("invalid EOS token %d for vocab %d", eos, vocab)
	}
	if err := validateGen(g, maxNew); err != nil {
		return err
	}
	for i, id := range g.GeneratedIDs {
		if id < 0 || int(id) >= vocab {
			return fmt.Errorf("generated_ids[%d]=%d outside vocab [0,%d)", i, id, vocab)
		}
	}
	if g.StopReason == "eos" {
		last := g.GeneratedIDs[len(g.GeneratedIDs)-1]
		if last != eos {
			return fmt.Errorf("stop_reason=eos but final generated token %d != EOS %d", last, eos)
		}
		for i := 0; i < len(g.GeneratedIDs)-1; i++ {
			if g.GeneratedIDs[i] == eos {
				return fmt.Errorf("EOS token %d appears mid-generation at index %d", eos, i)
			}
		}
	} else {
		for i, id := range g.GeneratedIDs {
			if id == eos {
				return fmt.Errorf("EOS token %d appears in max_new_tokens generation at index %d", eos, i)
			}
		}
	}
	if decode != nil {
		text, err := decode(g.AnswerIDs)
		if err != nil {
			return fmt.Errorf("decode answer_ids: %v", err)
		}
		if text != g.Text {
			return fmt.Errorf("text %q does not equal Decode(answer_ids) %q", g.Text, text)
		}
	}
	return nil
}
